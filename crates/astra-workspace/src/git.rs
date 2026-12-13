//! Git CLI plumbing for [`crate::GitWorkspaceCheckpointProvider`].
//!
//! Everything goes through the `git` binary (`tokio::process::Command`) —
//! no libgit2. Every command runs as `git -C <root>` so the
//! caller's cwd never matters, and all user-owned git state (index,
//! branches, HEAD) stays untouched: capture only ever touches a temp index
//! plus two short-lived temp files inside the git dir.

use std::ffi::{OsStr, OsString};
use std::path::{Component, Path, PathBuf};
use std::process::ExitStatus;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use tokio::process::Command;
use tracing::{debug, trace, warn};

use astra_error::{Error, Result};

const GIT_MISSING: &str = "git binary not found";
const COMMIT_MESSAGE: &str = "astra checkpoint";

/// Upper bound for one git invocation. Checkpoint commands are local and
/// fast; a hang means a stuck helper outside our control (gpg passphrase
/// prompt, credential prompt, network-mounted repo). Without this bound the
/// host's start path (which awaits checkpoint creation before the Run is
/// cancellable) blocks admission forever and the user must restart the app.
const GIT_TIMEOUT: Duration = Duration::from_secs(30);

/// Per-file size cap for untracked inclusion: 2 MiB.
const UNTRACKED_MAX_FILE_BYTES: u64 = 2 * 1024 * 1024;

/// Embedded exclusion list for untracked selection: binary / media /
/// database / document / build-artifact extensions are never captured.
/// `.gitignore` still applies first via `--exclude-standard`.
const UNTRACKED_EXCLUDED_EXTENSIONS: &[&str] = &[
    // images
    "png", "jpg", "jpeg", "gif", "bmp", "webp", "ico", "tif", "tiff", "heic", "svgz",
    // audio / video
    "mp3", "wav", "flac", "ogg", "m4a", "mp4", "mov", "avi", "mkv", "webm",
    // archives / native binaries
    "zip", "tar", "gz", "bz2", "xz", "7z", "rar", "jar", "war", "class", "bin", "exe", "dll", "so",
    "dylib", "o", "obj", "a", "lib", "wasm", // documents
    "pdf", "doc", "docx", "xls", "xlsx", "ppt", "pptx", "odt", "ods", // databases
    "sqlite", "sqlite3", "db", "mdb", "dbf", // fonts / design sources
    "ttf", "otf", "woff", "woff2", "eot", "psd", "ai", "sketch",
];

/// Well-known directory names that are never walked for untracked capture
/// (defense in depth on top of `--exclude-standard` / `.gitignore`).
const UNTRACKED_EXCLUDED_DIRS: &[&str] = &[
    "node_modules",
    "target",
    "dist",
    "build",
    "out",
    "vendor",
    ".venv",
    "venv",
    "__pycache__",
];

/// Run `git -C <root> <args>` with extra env vars, returning trimmed stdout.
/// Non-zero exit and spawn failures both map to [`Error::Storage`].
async fn git(root: &Path, args: &[&OsStr], envs: &[(&str, &OsStr)]) -> Result<String> {
    trace!(root = %root.display(), args = ?args, "git");
    let resolved = astra_process::resolve("git").await;
    let mut cmd = Command::new(&resolved.program);
    cmd.arg("-C").arg(root).args(args);
    for (key, value) in envs {
        cmd.env(key, value);
    }
    // kill_on_drop: a timed-out output future drops the Child; without
    // this the spawned git process would survive as a zombie.
    cmd.kill_on_drop(true);
    astra_process::hide_console_window(&mut cmd);
    let verb = args.first().and_then(|a| a.to_str()).unwrap_or("git");
    let out = match tokio::time::timeout(GIT_TIMEOUT, cmd.output()).await {
        Ok(out) => out.map_err(|e| {
            if e.kind() == std::io::ErrorKind::NotFound {
                Error::Storage(GIT_MISSING.to_owned())
            } else {
                Error::Storage(format!("failed to spawn git: {e}"))
            }
        })?,
        Err(_) => {
            return Err(Error::Storage(format!(
                "git {verb} timed out after {:?} (stuck credential/gpg helper or locked repository)",
                GIT_TIMEOUT
            )));
        }
    };
    if !out.status.success() {
        return Err(git_failed(args, &out.status, &out.stderr));
    }
    Ok(String::from_utf8_lossy(&out.stdout).into_owned())
}

fn git_failed(args: &[&OsStr], status: &ExitStatus, stderr: &[u8]) -> Error {
    let verb = args.first().and_then(|a| a.to_str()).unwrap_or("git");
    Error::Storage(format!(
        "git {verb} failed ({status}): {}",
        String::from_utf8_lossy(stderr).trim()
    ))
}

/// Index-scoped env: point commands at the temp index, never the user's.
fn index_env(index: &Path) -> [(&str, &OsStr); 1] {
    [("GIT_INDEX_FILE", index.as_os_str())]
}

/// True when `root` is inside a git work tree. The `git binary not found`
/// case propagates (a hard environment failure); a non-repo root is a
/// plain `false` so callers can raise the semantic "not a git repository"
/// error themselves.
async fn is_git_worktree(root: &Path) -> Result<bool> {
    match git(
        root,
        &["rev-parse".as_ref(), "--is-inside-work-tree".as_ref()],
        &[],
    )
    .await
    {
        Ok(out) => Ok(out.trim() == "true"),
        Err(Error::Storage(msg)) if msg.starts_with(GIT_MISSING) => Err(Error::Storage(msg)),
        Err(_) => Ok(false),
    }
}

/// Current HEAD sha, or `None` for an unborn branch (no commits yet).
/// Repo existence is checked before this runs; only the unborn case lands here.
async fn head_commit(root: &Path) -> Result<Option<String>> {
    match git(
        root,
        &[
            "rev-parse".as_ref(),
            "--verify".as_ref(),
            "-q".as_ref(),
            "HEAD".as_ref(),
        ],
        &[],
    )
    .await
    {
        Ok(sha) => Ok(Some(sha.trim().to_owned())),
        Err(_) => Ok(None),
    }
}

pub(super) async fn capture(root: &Path) -> Result<String> {
    if !is_git_worktree(root).await? {
        return Err(Error::Other(format!(
            "not a git repository: {}",
            root.display()
        )));
    }
    let git_dir = PathBuf::from(
        git(
            root,
            &["rev-parse".as_ref(), "--absolute-git-dir".as_ref()],
            &[],
        )
        .await?
        .trim(),
    );

    let stamp = unique_suffix();
    let index_path = git_dir.join(format!("astra-ckpt-index-{stamp}"));
    let spec_path = git_dir.join(format!("astra-ckpt-spec-{stamp}"));
    // Short-lived temp files under the git dir (never `.git/info/exclude`);
    // dropped on every exit path.
    let _temp = TempFiles(vec![index_path.clone(), spec_path.clone()]);

    // Seed the temp index from HEAD (empty baseline for a repo with no
    // commits yet) so `add --update` refreshes tracked content only.
    let head = head_commit(root).await?;
    if head.is_some() {
        git(
            root,
            &["read-tree".as_ref(), "HEAD".as_ref()],
            &index_env(&index_path),
        )
        .await?;
    }
    git(
        root,
        &["add".as_ref(), "--update".as_ref()],
        &index_env(&index_path),
    )
    .await?;

    let kept = select_untracked(root, &index_path).await?;
    if !kept.is_empty() {
        write_spec_file(&spec_path, &kept).await?;
        // NUL-separated pathspec file: survives spaces/newlines in filenames.
        let from_file: OsString = format!("--pathspec-from-file={}", spec_path.display()).into();
        git(
            root,
            &[
                "add".as_ref(),
                from_file.as_os_str(),
                "--pathspec-file-nul".as_ref(),
                "--".as_ref(),
            ],
            &index_env(&index_path),
        )
        .await?;
    }

    let tree = git(root, &["write-tree".as_ref()], &index_env(&index_path))
        .await?
        .trim()
        .to_owned();

    // Fixed author/committer: capture must not depend on the user's git
    // identity (and must never surface their identity in checkpoints).
    let envs: Vec<(&str, &OsStr)> = vec![
        ("GIT_AUTHOR_NAME", OsStr::new("Astra")),
        ("GIT_AUTHOR_EMAIL", OsStr::new("astra@localhost")),
        ("GIT_COMMITTER_NAME", OsStr::new("Astra")),
        ("GIT_COMMITTER_EMAIL", OsStr::new("astra@localhost")),
    ];
    let mut args: Vec<&OsStr> = vec![
        "commit-tree".as_ref(),
        OsStr::new(tree.as_str()),
        "-m".as_ref(),
        COMMIT_MESSAGE.as_ref(),
    ];
    if let Some(head) = &head {
        args.push("-p".as_ref());
        args.push(OsStr::new(head.as_str()));
    }
    let commit = git(root, &args, &envs).await?.trim().to_owned();
    debug!(commit = %commit, tree = %tree, parent = head.as_deref(), "detached checkpoint commit created");
    Ok(commit)
}

pub(super) async fn restore(root: &Path, commit: &str) -> Result<()> {
    if !is_git_worktree(root).await? {
        return Err(Error::Other(format!(
            "not a git repository: {}",
            root.display()
        )));
    }
    // v1 limitation: worktree-only restore —
    // agent-created untracked files are NOT deleted and the index is NOT
    // restored. Idempotent toward the snapshot state.
    git(
        root,
        &[
            "restore".as_ref(),
            "--source".as_ref(),
            OsStr::new(commit),
            "--worktree".as_ref(),
            "--".as_ref(),
            ".".as_ref(),
        ],
        &[],
    )
    .await?;
    Ok(())
}

/// List untracked files (`--others --exclude-standard`, relative to the
/// repo root) and keep only small text-like candidates.
async fn select_untracked(root: &Path, index: &Path) -> Result<Vec<String>> {
    let raw = git(
        root,
        &[
            "ls-files".as_ref(),
            "--others".as_ref(),
            "--exclude-standard".as_ref(),
            "-z".as_ref(),
        ],
        &index_env(index),
    )
    .await?;
    let mut kept = Vec::new();
    for entry in raw.split('\0').filter(|s| !s.is_empty()) {
        if is_excluded(Path::new(entry)) {
            trace!(path = %entry, "untracked file excluded by embedded list");
            continue;
        }
        match tokio::fs::metadata(root.join(entry)).await {
            Ok(md) if md.is_file() && md.len() <= UNTRACKED_MAX_FILE_BYTES => {
                kept.push(entry.to_owned());
            }
            Ok(md) => {
                debug!(path = %entry, size = md.len(), "untracked file skipped (size cap or non-regular)");
            }
            Err(e) => {
                warn!(path = %entry, error = %e, "untracked file vanished during capture; skipped");
            }
        }
    }
    Ok(kept)
}

async fn write_spec_file(spec_path: &Path, kept: &[String]) -> Result<()> {
    let mut spec = Vec::new();
    for path in kept {
        spec.extend_from_slice(path.as_bytes());
        spec.push(0);
    }
    tokio::fs::write(spec_path, &spec)
        .await
        .map_err(|e| Error::Storage(format!("write pathspec file: {e}")))
}

fn is_excluded(rel: &Path) -> bool {
    for comp in rel.components() {
        let Component::Normal(name) = comp else {
            continue;
        };
        let name = name.to_string_lossy();
        if UNTRACKED_EXCLUDED_DIRS
            .iter()
            .any(|dir| name.eq_ignore_ascii_case(dir))
        {
            return true;
        }
    }
    rel.extension().is_some_and(|ext| {
        UNTRACKED_EXCLUDED_EXTENSIONS
            .iter()
            .any(|e| ext.eq_ignore_ascii_case(e))
    })
}

fn unique_suffix() -> String {
    static COUNTER: AtomicU64 = AtomicU64::new(1);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or_default();
    format!("{nanos:x}-{}", COUNTER.fetch_add(1, Ordering::Relaxed))
}

/// Best-effort temp file cleanup; leftovers inside the git dir are harmless.
struct TempFiles(Vec<PathBuf>);

impl Drop for TempFiles {
    fn drop(&mut self) {
        for path in &self.0 {
            let _ = std::fs::remove_file(path);
        }
    }
}
