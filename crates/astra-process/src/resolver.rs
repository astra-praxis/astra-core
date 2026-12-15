//! Program resolution: turn a bare command name into an absolute path before
//! spawn, using the same resolution order the user's own terminal would.
//!
//! Resolution tiers (first hit wins):
//!
//! 1. name with a path separator → launched as-is (caller decides);
//! 2. host `PATH` + [`FALLBACK_PATH`] dirs → as-is (direct spawn will work);
//! 3. login shell `$SHELL -lc "command -v …"` → absolute path + its parent
//!    dir prepended to the child `PATH` (covers PATH setups in login rc
//!    files); on Windows the counterpart is `where <name>` via `%COMSPEC%`;
//! 4. version-manager shim dirs (fnm default alias, volta, asdf, pnpm, nvm
//!    latest) → absolute path + parent prepend (stable, deterministic —
//!    fnm's per-shell `fnm_multishells` dirs are deliberately avoided);
//! 5. interactive login shell `$SHELL -li -c …` → covers rc-file-only PATH
//!    setups (e.g. fnm initialized in `.zshrc`); last resort, stricter
//!    timeout.
//!
//! Results (positive and negative) are cached per process: the user's PATH
//! at app launch is what the shell sees anyway.

use std::sync::Mutex;
use std::time::Duration;

/// Fallback `PATH` for children when the host process itself has none.
/// Covers the common tool locations **on macOS/Linux**; Windows builds its
/// fallback list from environment variables instead (see
/// [`fallback_path_dirs`]) because `:`-separated unix paths are meaningless
/// there.
pub const FALLBACK_PATH: &str = "/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin:/opt/homebrew/bin";

const SHELL_RESOLVE_TIMEOUT: Duration = Duration::from_secs(3);
const SHELL_RESOLVE_INTERACTIVE_TIMEOUT: Duration = Duration::from_secs(6);

/// A program name resolved (or not) to a launchable form.
#[derive(Debug, Clone, PartialEq)]
pub struct ResolvedProgram {
    /// Path to launch: the resolved absolute path, or the original name when
    /// nothing matched (`resolved == false`; spawn will fail with ENOENT).
    pub program: String,
    /// Directory of the resolved binary, prepended to the child's `PATH` so
    /// shebang re-resolution inside the child works (e.g. `npx` is a symlink
    /// to `npx-cli.js` with `#!/usr/bin/env node` — the child needs the node
    /// bin dir on PATH even though the direct spawn no longer does).
    pub path_prepend: Option<std::path::PathBuf>,
    /// Whether the name was actually found somewhere; `false` means the
    /// original name was kept as-is.
    pub resolved: bool,
}

impl ResolvedProgram {
    fn as_is(program: &str) -> Self {
        Self {
            program: program.to_owned(),
            path_prepend: None,
            resolved: false,
        }
    }
}

// ===== Cache =====

/// Cache of bare-name resolution results across spawns (positive and
/// negative): the login-shell lookup costs one shell startup, and a name
/// that cannot be resolved now will not resolve later in the same process
/// (the user's PATH at app launch is what the shell sees anyway). The sync
/// variant caches positives only — its negative result would wrongly mask
/// what the async shell probes could still find.
static RESOLVED_PROGRAMS: std::sync::OnceLock<
    Mutex<std::collections::HashMap<String, Option<ResolvedProgram>>>,
> = std::sync::OnceLock::new();

static RESOLVED_PROGRAMS_SYNC: std::sync::OnceLock<
    Mutex<std::collections::HashMap<String, ResolvedProgram>>,
> = std::sync::OnceLock::new();

fn resolved_cache() -> &'static Mutex<std::collections::HashMap<String, Option<ResolvedProgram>>> {
    RESOLVED_PROGRAMS.get_or_init(|| Mutex::new(std::collections::HashMap::new()))
}

fn resolved_cache_sync() -> &'static Mutex<std::collections::HashMap<String, ResolvedProgram>> {
    RESOLVED_PROGRAMS_SYNC.get_or_init(|| Mutex::new(std::collections::HashMap::new()))
}

// ===== Public entry points =====

/// Resolve the spawn program before launch. See the module docs for the
/// tier list. Unresolvable names are returned as-is (`resolved == false`).
pub async fn resolve(program: &str) -> ResolvedProgram {
    if program.contains('/') || program.contains('\\') {
        return ResolvedProgram::as_is(program);
    }
    if let Some(cached) = resolved_cache()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .get(program)
        .cloned()
    {
        return cached.unwrap_or_else(|| ResolvedProgram::as_is(program));
    }
    let host_dirs = host_search_dirs();
    let resolved = if let Some(rp) = resolve_in_dirs(program, &host_dirs) {
        Some(rp)
    } else if let Some(abs) = shell_resolve(program).await {
        Some(ResolvedProgram {
            program: abs.clone(),
            path_prepend: std::path::Path::new(&abs)
                .parent()
                .map(std::path::Path::to_path_buf),
            resolved: true,
        })
    } else if let Some(abs) = find_executable_in_dirs(program, &shim_dir_candidates()) {
        // Version-manager installs whose PATH setup only runs in interactive
        // shells (fnm/nvm in .zshrc): the stable shim/alias dirs are scanned
        // directly before paying for an interactive-shell probe.
        Some(ResolvedProgram {
            program: abs.to_string_lossy().into_owned(),
            path_prepend: abs.parent().map(std::path::Path::to_path_buf),
            resolved: true,
        })
    } else {
        shell_resolve_interactive(program)
            .await
            .map(|abs| ResolvedProgram {
                program: abs.clone(),
                path_prepend: std::path::Path::new(&abs)
                    .parent()
                    .map(std::path::Path::to_path_buf),
                resolved: true,
            })
    };
    tracing::debug!(program, resolved = ?resolved.as_ref().map(|r| &r.program), "process: program resolution");
    resolved_cache()
        .lock()
        .unwrap()
        .insert(program.to_owned(), resolved.clone());
    resolved.unwrap_or_else(|| ResolvedProgram::as_is(program))
}

/// Synchronous subset of [`resolve`]: filesystem tiers only (host PATH +
/// fallback dirs + shim dirs), no shell probing, positives-only caching.
/// For sync callers that cannot await the shell probes.
pub fn resolve_sync(program: &str) -> ResolvedProgram {
    if program.contains('/') || program.contains('\\') {
        return ResolvedProgram::as_is(program);
    }
    if let Some(cached) = resolved_cache_sync()
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .get(program)
        .cloned()
    {
        return cached;
    }
    let found = find_executable_in_dirs(program, &host_search_dirs())
        .or_else(|| find_executable_in_dirs(program, &shim_dir_candidates()));
    let Some(abs) = found else {
        return ResolvedProgram::as_is(program);
    };
    let resolved = ResolvedProgram {
        program: abs.to_string_lossy().into_owned(),
        path_prepend: abs.parent().map(std::path::Path::to_path_buf),
        resolved: true,
    };
    resolved_cache_sync()
        .lock()
        .unwrap()
        .insert(program.to_owned(), resolved.clone());
    resolved
}

/// Host `PATH` dirs plus [`FALLBACK_PATH`]: GUI hosts often miss tool
/// directories the terminal has, so the fallback list participates in the
/// search, not only in the child env.
fn host_search_dirs() -> Vec<std::path::PathBuf> {
    let mut dirs = std::env::var("PATH")
        .map(|p| std::env::split_paths(&p).collect::<Vec<_>>())
        .unwrap_or_default();
    dirs.extend(std::env::split_paths(std::ffi::OsStr::new(FALLBACK_PATH)));
    dirs
}

// ===== Search =====

/// Tier-1 mapping: search `dirs` for `program` and resolve to the absolute
/// path. Bare-name spawns are looked up by the OS against the CALLING
/// process's PATH (posix_spawnp / execvp ignore the child env we set), so a
/// hit in FALLBACK_PATH with a GUI-minimal host PATH would spawn ENOENT —
/// the absolute path is required, not optional.
fn resolve_in_dirs(program: &str, dirs: &[std::path::PathBuf]) -> Option<ResolvedProgram> {
    find_executable_in_dirs(program, dirs).map(|abs| ResolvedProgram {
        program: abs.to_string_lossy().into_owned(),
        path_prepend: abs.parent().map(std::path::Path::to_path_buf),
        resolved: true,
    })
}

/// Search `dirs` for an executable **file** named `name` (first hit wins).
///
/// Windows: bare names are tried with each `PATHEXT` extension first
/// (`.COM`/`.EXE`/... — how `cmd` resolves them), then as-is (an explicitly
/// typed extension like `node.exe`, or an extensionless file — kept so
/// direct full-path spawns that worked before keep working). On unix the
/// file must carry an executable bit.
pub fn find_executable_in_dirs(
    name: &str,
    dirs: &[std::path::PathBuf],
) -> Option<std::path::PathBuf> {
    #[cfg(unix)]
    fn is_executable(md: &std::fs::Metadata) -> bool {
        use std::os::unix::fs::PermissionsExt;
        md.permissions().mode() & 0o111 != 0
    }
    #[cfg(not(unix))]
    fn is_executable(_md: &std::fs::Metadata) -> bool {
        true
    }

    // Candidate name suffixes, in cmd-like resolution order.
    #[cfg(windows)]
    let suffixes: Vec<String> = {
        let pattext = std::env::var("PATHEXT").unwrap_or_else(|_| ".COM;.EXE;.BAT;.CMD".into());
        let mut suffixes: Vec<String> = pattext
            .split(';')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| s.to_ascii_lowercase())
            .collect();
        suffixes.push(String::new());
        suffixes
    };
    #[cfg(not(windows))]
    let suffixes: [&str; 1] = [""];

    dirs.iter().find_map(|dir| {
        for suffix in &suffixes {
            let candidate = dir.join(format!("{name}{suffix}"));
            if let Ok(md) = std::fs::metadata(&candidate) {
                if md.is_file() && is_executable(&md) {
                    return Some(candidate);
                }
            }
        }
        None
    })
}

// ===== Shell probing =====

/// Resolve a bare command name the way the user's own terminal would:
/// `$SHELL -lc "command -v <name>"`. Only a single-line absolute path is
/// accepted; anything else (not found, aliases, functions, multi-line
/// output) yields `None`. The name is restricted to shell-safe characters
/// before interpolation into the command string.
async fn shell_resolve(program: &str) -> Option<String> {
    #[cfg(windows)]
    return shell_resolve_windows(program).await;
    #[cfg(not(windows))]
    {
        let shell = std::env::var("SHELL").unwrap_or_else(|_| "/bin/sh".into());
        shell_resolve_with(&shell, program, false).await
    }
}

/// Last-resort resolution through an interactive login shell: catches PATH
/// setups that only run for interactive sessions (fnm/nvm in `.zshrc`).
/// Heavier and potentially noisy, hence guarded by a stricter timeout.
async fn shell_resolve_interactive(program: &str) -> Option<String> {
    #[cfg(windows)]
    return shell_resolve_windows(program).await;
    #[cfg(not(windows))]
    {
        let shell = std::env::var("SHELL").unwrap_or_else(|_| "/bin/sh".into());
        shell_resolve_with(&shell, program, true).await
    }
}

/// Windows counterpart of the unix login-shell probe: `where <name>` via
/// `%COMSPEC%` resolves bare names against `PATH` + `PATHEXT` and prints
/// full paths. `SHELL` does not exist on Windows, so the unix mechanism is
/// dead weight there; `where` is its native equivalent.
#[cfg(windows)]
async fn shell_resolve_windows(program: &str) -> Option<String> {
    if program.is_empty()
        || !program
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
    {
        return None;
    }
    let shell = std::env::var("COMSPEC").unwrap_or_else(|_| "cmd.exe".into());
    // `where` runs through console-subsystem cmd.exe: suppress the transient
    // console window when the host is a GUI process (Windows only).
    let mut command = tokio::process::Command::new(&shell);
    crate::hide_console_window(&mut command);
    let output = command
        .arg("/C")
        .arg(format!("where {program}"))
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .output();
    let output = tokio::time::timeout(SHELL_RESOLVE_TIMEOUT, output)
        .await
        .ok()?
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let out = String::from_utf8_lossy(&output.stdout);
    // `where` may list several matches in PATH order; the first one wins.
    let line = out.lines().next()?.trim();
    // Accept only an absolute Windows path: UNC (\\server\…) or a drive
    // letter (X:\…).
    if line.len() > 2 && (line.starts_with("\\\\") || line.as_bytes()[1] == b':') {
        Some(line.to_owned())
    } else {
        None
    }
}

async fn shell_resolve_with(shell: &str, program: &str, interactive: bool) -> Option<String> {
    if program.is_empty()
        || !program
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
    {
        return None;
    }
    let script = format!("command -v {program}");
    let mut command = tokio::process::Command::new(shell);
    command.arg("-l");
    if interactive {
        command.arg("-i");
    }
    let output = command
        .arg("-c")
        .arg(&script)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::null())
        .output();
    // A pathological rc file must not stall server connects.
    let output = tokio::time::timeout(
        if interactive {
            SHELL_RESOLVE_INTERACTIVE_TIMEOUT
        } else {
            SHELL_RESOLVE_TIMEOUT
        },
        output,
    )
    .await
    .ok()?
    .ok()?;
    if !output.status.success() {
        return None;
    }
    let out = String::from_utf8_lossy(&output.stdout);
    let line = out.lines().next()?.trim();
    if line.starts_with('/') && out.lines().count() == 1 {
        Some(line.to_owned())
    } else {
        None
    }
}

// ===== Shim dirs =====

/// Well-known version-manager bin directories, used when neither the host
/// PATH nor a login shell can locate the program (fnm/nvm PATH setup often
/// lives only in interactive rc files). Only stable, non-session paths are
/// listed — fnm's per-shell `fnm_multishells` dirs are deliberately avoided.
pub fn shim_dir_candidates() -> Vec<std::path::PathBuf> {
    #[cfg(unix)]
    {
        match home_dir() {
            Some(home) => shim_dir_candidates_with(&home),
            None => Vec::new(),
        }
    }
    #[cfg(windows)]
    {
        windows_shim_dirs(&WindowsEnv::from_env())
    }
}

/// Home directory across platforms: `HOME` on unix, `USERPROFILE` fallback
/// for Windows (where `HOME` is usually unset).
fn home_dir() -> Option<std::path::PathBuf> {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(std::path::PathBuf::from)
}

/// Unix version-manager shim dirs (fnm/nvm/asdf/pnpm/volta). Windows uses
/// [`windows_shim_dirs`] instead.
#[cfg(unix)]
fn shim_dir_candidates_with(home: &std::path::Path) -> Vec<std::path::PathBuf> {
    let mut dirs = vec![
        home.join(".local/share/fnm/aliases/default/bin"),
        // Older fnm installs (macOS) and the pnpm global home.
        home.join("Library/fnm/aliases/default/bin"),
        home.join(".volta/bin"),
        home.join(".asdf/shims"),
        home.join(".local/share/pnpm"),
        home.join("Library/pnpm"),
        home.join(".npm-global/bin"),
        home.join(".cargo/bin"),
        home.join(".local/bin"),
    ];
    // fnm also publishes each version under node-versions; add every version
    // (sorted) as a fallback for hosts where the default alias is missing.
    for base in [
        home.join(".local/share/fnm/node-versions"),
        home.join("Library/fnm/node-versions"),
    ] {
        let mut versions = child_dirs_sorted(&base);
        versions.sort_by_key(|p| node_version_key(p));
        for v in versions {
            dirs.push(v.join("installation/bin"));
        }
    }
    // nvm keeps one bin dir per installed version; prefer the highest
    // version present (numeric-aware: lexical order would rank v9 over
    // v20). Good enough for a spawn fallback.
    let nvm_root = home.join(".nvm/versions/node");
    if let Some(latest) = child_dirs_sorted(&nvm_root)
        .into_iter()
        .max_by_key(|p| node_version_key(p))
    {
        dirs.push(latest.join("bin"));
    }
    // User-configured nvm dir (NVM_DIR) wins over the default location.
    if let Some(nvm_dir) = std::env::var_os("NVM_DIR") {
        for v in child_dirs_sorted(&std::path::PathBuf::from(nvm_dir).join("versions/node")) {
            dirs.push(v.join("bin"));
        }
    }
    dirs
}

/// Direct child directories of `root`, unsorted.
fn child_dirs_sorted(root: &std::path::Path) -> Vec<std::path::PathBuf> {
    let Ok(entries) = std::fs::read_dir(root) else {
        return Vec::new();
    };
    entries
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.is_dir())
        .collect()
}

/// Numeric sort key for an nvm version dir name (`v20.11.0`): each dot
/// segment parses as a number (non-numeric segments count as 0), so `v20`
/// correctly outranks `v9` where lexical order would not.
fn node_version_key(path: &std::path::Path) -> Vec<u64> {
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let name = name.strip_prefix('v').unwrap_or(&name);
    name.split('.')
        .map(|seg| seg.parse::<u64>().unwrap_or(0))
        .collect()
}

// ===== Windows environment-derived dirs (P0-5) =====

/// Windows locations that matter for resolving tools. Kept as a plain data
/// struct (populated from env vars) so the dir-list builders are pure and
/// unit-testable on any platform.
#[derive(Debug, Default, Clone)]
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) struct WindowsEnv {
    pub home: Option<std::path::PathBuf>,
    pub appdata: Option<std::path::PathBuf>,
    pub localappdata: Option<std::path::PathBuf>,
    pub programfiles: Option<std::path::PathBuf>,
    pub programfiles_x86: Option<std::path::PathBuf>,
    pub system_root: Option<std::path::PathBuf>,
}

impl WindowsEnv {
    #[cfg_attr(not(windows), allow(dead_code))]
    fn from_env() -> Self {
        let var = |name: &str| std::env::var_os(name).map(std::path::PathBuf::from);
        Self {
            home: home_dir(),
            appdata: var("APPDATA"),
            localappdata: var("LOCALAPPDATA"),
            programfiles: var("ProgramFiles"),
            programfiles_x86: var("ProgramFiles(x86)"),
            system_root: var("SystemRoot"),
        }
    }
}

/// Default search dirs for Windows when the host `PATH` is missing/empty.
/// Covers the standard install locations of PowerShell, Node.js (including
/// nvm-windows' `Program Files\nodejs` symlink), npm/pnpm, Volta, fnm,
/// Python (per-version dirs + `Scripts`) and Git.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn windows_fallback_dirs(env: &WindowsEnv) -> Vec<std::path::PathBuf> {
    let mut dirs: Vec<std::path::PathBuf> = Vec::new();
    if let Some(w) = &env.system_root {
        dirs.push(w.join("System32"));
        // powershell.exe lives here; also the readable location for its
        // version probe when PATH is empty.
        dirs.push(w.join("System32").join("WindowsPowerShell").join("v1.0"));
        dirs.push(w.clone());
    }
    if let Some(pf) = &env.programfiles {
        dirs.push(pf.join("PowerShell").join("7"));
        dirs.push(pf.join("nodejs"));
        dirs.push(pf.join("Git").join("cmd"));
        dirs.push(pf.join("Git").join("bin"));
    }
    if let Some(pf86) = &env.programfiles_x86 {
        dirs.push(pf86.join("Git").join("cmd"));
    }
    if let Some(roaming) = &env.appdata {
        dirs.push(roaming.join("npm"));
        // fnm's data dir on Windows is %APPDATA%\fnm.
        dirs.push(roaming.join("fnm"));
    }
    if let Some(local) = &env.localappdata {
        dirs.push(local.join("pnpm"));
        dirs.push(local.join("Volta").join("bin"));
        dirs.push(local.join("Microsoft").join("WindowsApps"));
        dirs.push(local.join("Programs").join("Git").join("cmd"));
        dirs.push(local.join("Programs").join("Python").join("Launcher"));
        dirs.extend(python_version_dirs(&local.join("Programs").join("Python")));
    }
    if let Some(home) = &env.home {
        dirs.push(home.join(".cargo").join("bin"));
        dirs.push(home.join("scoop").join("shims"));
        dirs.push(home.join(".local").join("bin"));
    }
    dirs
}

/// `%LOCALAPPDATA%\Programs\Python\Python3xx` (+ its `Scripts`), highest
/// version first so the newest interpreter wins the fallback lookup.
#[cfg_attr(not(windows), allow(dead_code))]
fn python_version_dirs(root: &std::path::Path) -> Vec<std::path::PathBuf> {
    let mut versions: Vec<std::path::PathBuf> = child_dirs_sorted(root)
        .into_iter()
        .filter(|p| {
            p.file_name()
                .map(|n| n.to_string_lossy().starts_with("Python"))
                .unwrap_or(false)
        })
        .collect();
    versions.sort_by_key(|p| python_version_key(p));
    versions.reverse();
    let mut dirs = Vec::new();
    for dir in versions {
        dirs.push(dir.join("Scripts"));
        dirs.push(dir);
    }
    dirs
}

/// Numeric sort key for a Windows Python directory name (`Python312` → 312,
/// `Python39` → 39). Dots are ignored so `Python3.12`-style names work too.
fn python_version_key(path: &std::path::Path) -> u64 {
    let name = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_default();
    let digits: String = name
        .strip_prefix("Python")
        .unwrap_or(&name)
        .chars()
        .filter(|c| c.is_ascii_digit())
        .collect();
    digits.parse::<u64>().unwrap_or(0)
}

/// Version-manager shim dirs on Windows (replaces the unix list, whose
/// `~/.local/share/fnm`-style layouts do not exist there).
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn windows_shim_dirs(env: &WindowsEnv) -> Vec<std::path::PathBuf> {
    let mut dirs: Vec<std::path::PathBuf> = Vec::new();
    if let Some(home) = &env.home {
        dirs.push(home.join(".cargo").join("bin"));
        dirs.push(home.join("scoop").join("shims"));
        dirs.push(home.join(".local").join("bin"));
    }
    if let Some(roaming) = &env.appdata {
        dirs.push(roaming.join("npm"));
        // nvm-windows keeps one dir per version directly under %APPDATA%\nvm
        // (node.exe lives in the version dir, no bin/ subdir). Prefer the
        // highest version, like the unix nvm handling.
        let nvm_root = roaming.join("nvm");
        let mut versions = child_dirs_sorted(&nvm_root);
        versions.sort_by_key(|p| node_version_key(p));
        if let Some(latest) = versions.pop() {
            dirs.push(latest);
        }
    }
    if let Some(local) = &env.localappdata {
        dirs.push(local.join("pnpm"));
        dirs.push(local.join("Volta").join("bin"));
    }
    dirs
}

// ===== Child PATH construction =====

/// Platform fallback dirs: the unix constant on macOS/Linux, environment-
/// derived Windows locations on Windows.
pub fn fallback_path_dirs() -> Vec<std::path::PathBuf> {
    #[cfg(unix)]
    {
        std::env::split_paths(FALLBACK_PATH).collect()
    }
    #[cfg(windows)]
    {
        windows_fallback_dirs(&WindowsEnv::from_env())
    }
}

/// Child `PATH` value: the resolved binary's dir (if any) leads, then the
/// host `PATH` (or [`fallback_path_dirs`] when the host has none). Shared by
/// the launcher and by spawn paths that need full env control (astra-mcp D10
/// whitelist).
pub fn child_path(path_prepend: Option<&std::path::Path>) -> std::ffi::OsString {
    let mut dirs: Vec<std::path::PathBuf> = Vec::new();
    if let Some(dir) = path_prepend {
        dirs.push(dir.to_path_buf());
    }
    match std::env::var_os("PATH") {
        Some(p) if !p.is_empty() => dirs.extend(std::env::split_paths(&p)),
        _ => dirs.extend(fallback_path_dirs()),
    }
    std::env::join_paths(&dirs).unwrap_or_else(|_| {
        dirs.first()
            .map(|d| d.as_os_str().to_owned())
            .unwrap_or_default()
    })
}

/// Fully enriched child `PATH`: version-manager shim dirs + fallback dirs
/// lead, then the host `PATH`. For spawn paths that run user commands through
/// a shell — the shell's own lookup (`pandoc`, `npx`, …) happens against this
/// list, so GUI-launched hosts get the same toolset the user's terminal has.
pub fn enriched_path() -> std::ffi::OsString {
    let mut dirs: Vec<std::path::PathBuf> = Vec::new();
    dirs.extend(shim_dir_candidates());
    dirs.extend(fallback_path_dirs());
    if let Some(host_path) = std::env::var_os("PATH") {
        if !host_path.is_empty() {
            dirs.extend(std::env::split_paths(&host_path));
        }
    }
    let mut seen = std::collections::HashSet::new();
    dirs.retain(|d| seen.insert(d.clone()));
    std::env::join_paths(&dirs).unwrap_or_else(|_| {
        // Never return an empty PATH: an empty value breaks every child
        // spawn (posix_spawnp lookup fails) far from the actual cause.
        let fallback = fallback_path_dirs();
        std::env::join_paths(&fallback).unwrap_or_default()
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::ProcessError;
    use crate::launcher::command;

    // -- find_executable_in_dirs ------------------------------------------

    #[test]
    fn find_executable_hits_first_match() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tool");
        std::fs::write(&path, b"#!/bin/sh\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        let found = find_executable_in_dirs("tool", &[dir.path().to_path_buf()]);
        assert_eq!(found, Some(path));
    }

    #[test]
    fn find_executable_skips_non_executable_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tool");
        std::fs::write(&path, b"data").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o644)).unwrap();
        }
        #[cfg(unix)]
        assert_eq!(
            find_executable_in_dirs("tool", &[dir.path().to_path_buf()]),
            None
        );
        // Non-unix treats any file as executable.
        #[cfg(not(unix))]
        assert!(find_executable_in_dirs("tool", &[dir.path().to_path_buf()]).is_some());
    }

    #[test]
    fn find_executable_skips_directory_entry() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join("tool")).unwrap();
        assert_eq!(
            find_executable_in_dirs("tool", &[dir.path().to_path_buf()]),
            None
        );
    }

    #[test]
    fn find_executable_missing_yields_none() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(
            find_executable_in_dirs("missing_tool", &[dir.path().to_path_buf()]),
            None
        );
    }

    // -- Windows PATHEXT resolution ---------------------------------------

    #[cfg(windows)]
    #[test]
    fn find_executable_resolves_pathtext_extension() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tool.exe");
        std::fs::write(&path, b"MZ").unwrap();
        let found = find_executable_in_dirs("tool", &[dir.path().to_path_buf()]);
        assert_eq!(found, Some(path));
    }

    #[cfg(windows)]
    #[test]
    fn find_executable_prefers_pathtext_over_extensionless() {
        let dir = tempfile::tempdir().unwrap();
        let plain = dir.path().join("tool");
        std::fs::write(&plain, b"data").unwrap();
        let exe = dir.path().join("tool.cmd");
        std::fs::write(&exe, b"@echo off").unwrap();
        let found = find_executable_in_dirs("tool", &[dir.path().to_path_buf()]);
        assert_eq!(found, Some(exe));
    }

    #[cfg(windows)]
    #[test]
    fn find_executable_typed_extension_tried_as_is() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tool.exe");
        std::fs::write(&path, b"MZ").unwrap();
        let found = find_executable_in_dirs("tool.exe", &[dir.path().to_path_buf()]);
        assert_eq!(found, Some(path));
    }

    #[test]
    fn find_executable_prefers_earlier_dir() {
        let first = tempfile::tempdir().unwrap();
        let second = tempfile::tempdir().unwrap();
        for dir in [first.path(), second.path()] {
            let path = dir.join("tool");
            std::fs::write(&path, b"#!/bin/sh\n").unwrap();
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
            }
        }
        let dirs = [first.path().to_path_buf(), second.path().to_path_buf()];
        assert_eq!(
            find_executable_in_dirs("tool", &dirs),
            Some(first.path().join("tool"))
        );
    }

    // -- shell_resolve_with -------------------------------------------------

    // 依赖宿主存在 /bin/sh（`command -v` 语义），Windows 无此路径
    #[cfg(unix)]
    #[tokio::test]
    async fn shell_resolve_finds_sh_via_fixed_shell() {
        // Fixed shell: independent of the host's $SHELL.
        let resolved = shell_resolve_with("/bin/sh", "sh", false).await;
        let path = resolved.expect("sh must resolve on unix hosts");
        // usrmerge distros (Ubuntu 24.04+) answer `/usr/bin/sh` where `/bin/sh`
        // is a symlink, so assert the binary rather than one literal path.
        assert!(std::path::Path::new(&path).is_absolute(), "{path}");
        assert_eq!(
            std::path::Path::new(&path)
                .file_name()
                .and_then(|n| n.to_str()),
            Some("sh")
        );
        assert!(std::path::Path::new(&path).exists(), "{path}");
    }

    #[tokio::test]
    async fn shell_resolve_unknown_command_yields_none() {
        assert_eq!(
            shell_resolve_with("/bin/sh", "definitely_not_a_cmd_xyz", false).await,
            None
        );
    }

    #[tokio::test]
    async fn shell_resolve_rejects_injection_name() {
        // `;` is outside the shell-safe whitelist, so the name never reaches
        // the shell at all.
        assert_eq!(shell_resolve_with("/bin/sh", "bad;rm", false).await, None);
        assert_eq!(shell_resolve_with("/bin/sh", "bad$(x)", false).await, None);
        assert_eq!(shell_resolve_with("/bin/sh", "", false).await, None);
    }

    // -- resolve / resolve_sync guards (cache-free tiers) -------------------

    #[tokio::test]
    async fn resolve_keeps_path_forms_as_is() {
        // Path forms bypass the cache and resolution entirely.
        let r = resolve("./tool").await;
        assert_eq!(r.program, "./tool");
        assert_eq!(r.path_prepend, None);
        assert!(!r.resolved);
        let r = resolve("/usr/bin/tool").await;
        assert_eq!(r.program, "/usr/bin/tool");
        assert!(!r.resolved);
    }

    #[test]
    fn resolve_sync_keeps_path_forms_as_is() {
        let r = resolve_sync("/usr/bin/git");
        assert_eq!(r.program, "/usr/bin/git");
        assert!(!r.resolved);
    }

    // `sh` 以 bare name 存在于 unix 宿主 PATH；Windows 下查找不走
    // PATHEXT（sh.exe 不会命中），此断言目前仅适用 unix
    #[cfg(unix)]
    #[test]
    fn resolve_sync_finds_shell_available_program() {
        // `sh` lives on the host PATH (even the minimal GUI one), so the
        // sync filesystem tiers must resolve it.
        let r = resolve_sync("sh");
        assert!(r.resolved, "sh should resolve: {r:?}");
    }

    #[test]
    fn resolve_in_dirs_returns_absolute_path_outside_host_path() {
        // GUI regression: a program found only in a fallback dir
        // (/opt/homebrew/bin, ~/.cargo/bin, ...) with a minimal host PATH
        // ("/usr/bin:/bin:...") must resolve to the absolute path — a bare
        // name would be looked up by the OS against the caller's PATH and
        // spawn ENOENT (rust-lang/rust#37519 semantics).
        let temp = tempfile::tempdir().unwrap();
        let bin = temp.path().join("bin");
        std::fs::create_dir_all(&bin).unwrap();
        let tool = bin.join("pandoc");
        std::fs::write(&tool, b"#!/bin/sh\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&tool, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        let rp = resolve_in_dirs("pandoc", &[bin]).expect("tier-1 hit");
        assert!(rp.resolved);
        assert!(std::path::Path::new(&rp.program).is_absolute());
        assert_eq!(rp.path_prepend.as_deref(), Some(tool.parent().unwrap()));
    }

    // -- shim_dir_candidates -------------------------------------------------

    #[cfg(unix)]
    #[test]
    fn shim_dir_candidates_finds_fnm_default_alias() {
        let home = tempfile::tempdir().unwrap();
        let bin = home.path().join(".local/share/fnm/aliases/default/bin");
        std::fs::create_dir_all(&bin).unwrap();
        let npx = bin.join("npx");
        std::fs::write(&npx, b"#!/usr/bin/env node\n").unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&npx, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        let dirs = shim_dir_candidates_with(home.path());
        assert_eq!(find_executable_in_dirs("npx", &dirs), Some(npx));
    }

    #[cfg(unix)]
    #[test]
    fn shim_dir_candidates_picks_highest_nvm_version() {
        let home = tempfile::tempdir().unwrap();
        for v in ["v18.0.0", "v20.11.0", "v9.0.0"] {
            let bin = home.path().join(".nvm/versions/node").join(v).join("bin");
            std::fs::create_dir_all(&bin).unwrap();
        }
        let dirs = shim_dir_candidates_with(home.path());
        assert!(dirs.contains(&home.path().join(".nvm/versions/node/v20.11.0/bin")));
    }

    // -- launcher -------------------------------------------------------------

    #[tokio::test]
    async fn command_runs_simple_program() {
        let out = command("sh")
            .arg("-c")
            .arg("echo ok")
            .output()
            .await
            .expect("output");
        assert!(out.status.success());
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "ok");
    }

    #[tokio::test]
    async fn command_reports_structured_not_found() {
        let err = command("definitely_missing_xyz_123")
            .output()
            .await
            .expect_err("should not resolve");
        match err {
            ProcessError::NotFound { program, searched } => {
                assert_eq!(program, "definitely_missing_xyz_123");
                assert!(searched.contains("version-manager"), "searched: {searched}");
            }
            other => panic!("expected NotFound, got: {other:?}"),
        }
    }

    #[tokio::test]
    async fn command_sees_enriched_child_path() {
        // The child PATH the builder sets must resolve tools that the host
        // (GUI-like) PATH may miss — this is the pandoc-class fix.
        let out = command("sh")
            .arg("-c")
            .arg("command -v sh >/dev/null && echo path-ok")
            .output()
            .await
            .expect("output");
        assert!(out.status.success());
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "path-ok");
    }

    #[tokio::test]
    async fn command_respects_env_clear_and_explicit_env() {
        let out = command("sh")
            .arg("-c")
            .arg("test -z \"$HOME_PROBE\" && echo cleared")
            .env_clear()
            .env("HOME_PROBE", "x")
            .env("HOME_PROBE", "")
            .output()
            .await
            .expect("output");
        // env_clear wipes the inherited env; the explicit var is then set to
        // empty, so the probe must see an empty value (present but empty).
        assert!(
            out.status.success(),
            "stderr: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "cleared");
    }

    // -- child_path / enriched_path -------------------------------------------

    #[test]
    fn child_path_leads_with_prepend_dir() {
        let dir = tempfile::tempdir().unwrap();
        let path = child_path(Some(dir.path()));
        let parts: Vec<_> = std::env::split_paths(&path).collect();
        assert_eq!(parts.first(), Some(&dir.path().to_path_buf()));
    }

    // 断言的是 FALLBACK_PATH 的 unix 目录（macOS/Linux GUI 场景），
    // Windows 上这些路径无意义
    #[cfg(unix)]
    #[test]
    fn enriched_path_contains_fallback_and_shim_dirs() {
        let path = enriched_path();
        let parts: Vec<_> = std::env::split_paths(&path).collect();
        assert!(parts.contains(&std::path::PathBuf::from("/opt/homebrew/bin")));
        assert!(parts.contains(&std::path::PathBuf::from("/usr/bin")));
    }

    // -- windows dir builders (pure, runnable on any platform) -------------

    fn sample_windows_env(home: &std::path::Path) -> WindowsEnv {
        WindowsEnv {
            home: Some(home.to_path_buf()),
            appdata: Some(home.join("AppData/Roaming")),
            localappdata: Some(home.join("AppData/Local")),
            programfiles: Some(home.join("Program Files")),
            programfiles_x86: Some(home.join("Program Files (x86)")),
            system_root: Some(home.join("Windows")),
        }
    }

    #[test]
    fn windows_fallback_dirs_cover_common_toolchains() {
        let home = tempfile::tempdir().unwrap();
        let env = sample_windows_env(home.path());
        let dirs = windows_fallback_dirs(&env);

        // PowerShell (both editions), Node.js, npm, pnpm, Volta, Git, Python
        // launcher, System32 and the PowerShell 5.1 dir.
        assert!(dirs.contains(&home.path().join("Windows/System32")));
        assert!(dirs.contains(&home.path().join("Windows/System32/WindowsPowerShell/v1.0")));
        assert!(dirs.contains(&home.path().join("Program Files/PowerShell/7")));
        assert!(dirs.contains(&home.path().join("Program Files/nodejs")));
        assert!(dirs.contains(&home.path().join("Program Files/Git/cmd")));
        assert!(dirs.contains(&home.path().join("AppData/Roaming/npm")));
        assert!(dirs.contains(&home.path().join("AppData/Local/pnpm")));
        assert!(dirs.contains(&home.path().join("AppData/Local/Volta/bin")));
        assert!(dirs.contains(&home.path().join("AppData/Local/Programs/Python/Launcher")));
    }

    #[test]
    fn windows_fallback_finds_python_versions_highest_first() {
        let home = tempfile::tempdir().unwrap();
        let py_root = home.path().join("AppData/Local/Programs/Python");
        for v in ["Python39", "Python312", "Python311"] {
            std::fs::create_dir_all(py_root.join(v).join("Scripts")).unwrap();
        }
        let env = sample_windows_env(home.path());
        let dirs = windows_fallback_dirs(&env);
        let idx_312 = dirs
            .iter()
            .position(|d| d.ends_with("Python312/Scripts"))
            .expect("Python312 Scripts present");
        let idx_311 = dirs
            .iter()
            .position(|d| d.ends_with("Python311/Scripts"))
            .expect("Python311 Scripts present");
        assert!(idx_312 < idx_311, "newest Python must come first: {dirs:?}");
    }

    #[test]
    fn windows_shim_dirs_pick_highest_nvm_windows_version() {
        let home = tempfile::tempdir().unwrap();
        let nvm = home.path().join("AppData/Roaming/nvm");
        for v in ["v18.0.0", "v9.0.0", "v20.11.0"] {
            std::fs::create_dir_all(nvm.join(v)).unwrap();
        }
        let env = sample_windows_env(home.path());
        let dirs = windows_shim_dirs(&env);
        assert!(
            dirs.contains(&nvm.join("v20.11.0")),
            "numeric-aware nvm-windows selection: {dirs:?}"
        );
        assert!(!dirs.contains(&nvm.join("v9.0.0")));
    }

    #[test]
    fn fallback_path_dirs_join_and_split_roundtrip() {
        let dirs = fallback_path_dirs();
        assert!(!dirs.is_empty(), "fallback dirs must never be empty");
        let joined = std::env::join_paths(&dirs).expect("joinable");
        let back: Vec<_> = std::env::split_paths(&joined).collect();
        assert_eq!(back, dirs);
    }
}
