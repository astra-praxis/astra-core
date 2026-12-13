//! Integration tests for `GitWorkspaceCheckpointProvider`. Every scenario runs against real temp git repos.

use std::path::Path;
use std::process::Command;

use astra_error::Error;
use astra_runtime::checkpoint::{WorkspaceCheckpoint, WorkspaceSnapshot};
use astra_workspace::GitWorkspaceCheckpointProvider;
use tempfile::TempDir;

const BASELINE: &str = "baseline\n";

fn git(dir: &Path, args: &[&str]) -> String {
    let out = Command::new("git")
        .arg("-C")
        .arg(dir)
        .args(["-c", "user.name=Test", "-c", "user.email=test@example.com"])
        .args(args)
        .output()
        .expect("git runs");
    assert!(
        out.status.success(),
        "git {args:?} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).unwrap()
}

fn git_ok(dir: &Path, args: &[&str]) -> bool {
    Command::new("git")
        .arg("-C")
        .arg(dir)
        .args(args)
        .output()
        .expect("git runs")
        .status
        .success()
}

fn write(dir: &Path, rel: &str, contents: impl AsRef<[u8]>) {
    let path = dir.join(rel);
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).unwrap();
    }
    std::fs::write(path, contents).unwrap();
}

fn init_repo() -> TempDir {
    let dir = TempDir::new().unwrap();
    git(dir.path(), &["init"]);
    // 固定 EOL：全局 core.autocrlf=true 会让 restore/checkout 把 LF 转成
    // CRLF，内容断言就带上 \r 了。仓库级配置对所有 git 调用生效。
    git(dir.path(), &["config", "core.autocrlf", "false"]);
    write(dir.path(), "tracked.txt", BASELINE);
    git(dir.path(), &["add", "."]);
    git(dir.path(), &["commit", "-m", "baseline"]);
    dir
}

fn snapshot_commit(snapshot: &WorkspaceSnapshot) -> &str {
    let WorkspaceSnapshot::Git { commit, .. } = snapshot;
    commit
}

fn tree_contains(dir: &TempDir, commit: &str, path: &str) -> bool {
    git_ok(dir.path(), &["cat-file", "-e", &format!("{commit}:{path}")])
}

#[tokio::test]
async fn capture_does_not_touch_user_index_or_branch() {
    let provider = GitWorkspaceCheckpointProvider::new();
    let dir = init_repo();
    let head_before = git(dir.path(), &["rev-parse", "HEAD"]);
    let branch_before = git(dir.path(), &["rev-parse", "--abbrev-ref", "HEAD"]);

    write(dir.path(), "tracked.txt", "modified\n");
    let snap = provider.capture(dir.path()).await.unwrap();

    let WorkspaceSnapshot::Git {
        version, commit, ..
    } = &snap;
    assert_eq!(*version, 1);
    assert!(!commit.is_empty());
    // The capture commit exists as an object but HEAD never moved onto it.
    assert!(git_ok(dir.path(), &["cat-file", "-e", commit]));
    assert_eq!(git(dir.path(), &["rev-parse", "HEAD"]), head_before);
    assert_eq!(
        git(dir.path(), &["rev-parse", "--abbrev-ref", "HEAD"]),
        branch_before
    );
    // User index/worktree state untouched: the modification is still
    // unstaged (porcelain column 1 = index state, column 2 = worktree).
    let status = git(dir.path(), &["status", "--porcelain"]);
    assert_eq!(status, " M tracked.txt\n");
}

#[tokio::test]
async fn restore_reverts_tracked_changes() {
    let provider = GitWorkspaceCheckpointProvider::new();
    let dir = init_repo();

    let baseline = provider.capture(dir.path()).await.unwrap();
    write(dir.path(), "tracked.txt", "agent overwrote this\n");
    provider.restore(dir.path(), &baseline).await.unwrap();

    assert_eq!(
        std::fs::read_to_string(dir.path().join("tracked.txt")).unwrap(),
        BASELINE
    );
}

#[tokio::test]
async fn capture_includes_selected_untracked() {
    let provider = GitWorkspaceCheckpointProvider::new();
    let dir = init_repo();

    write(dir.path(), "notes.txt", "scratch notes\n");
    let snap = provider.capture(dir.path()).await.unwrap();
    let commit = snapshot_commit(&snap);

    // The untracked text file made it into the captured tree.
    assert!(tree_contains(&dir, commit, "notes.txt"));

    // From a second angle: clobber the untracked file, then a restore of
    // the snapshot brings the captured content back.
    write(dir.path(), "notes.txt", "clobbered\n");
    provider.restore(dir.path(), &snap).await.unwrap();
    assert_eq!(
        std::fs::read_to_string(dir.path().join("notes.txt")).unwrap(),
        "scratch notes\n"
    );
}

#[tokio::test]
async fn capture_skips_large_and_excluded_untracked() {
    let provider = GitWorkspaceCheckpointProvider::new();
    let dir = init_repo();

    write(dir.path(), "big.bin", vec![0u8; 3 * 1024 * 1024]);
    write(dir.path(), "logo.png", b"\x89PNG fake bytes");
    write(
        dir.path(),
        "node_modules/pkg/index.js",
        "module.exports = 1;",
    );
    write(dir.path(), "keep.txt", "small text stays\n");

    let snap = provider.capture(dir.path()).await.unwrap();
    let commit = snapshot_commit(&snap);

    assert!(!tree_contains(&dir, commit, "big.bin"));
    assert!(!tree_contains(&dir, commit, "logo.png"));
    assert!(!tree_contains(&dir, commit, "node_modules/pkg/index.js"));
    // Sanity: capture itself still worked and included the small file.
    assert!(tree_contains(&dir, commit, "keep.txt"));
}

#[tokio::test]
async fn capture_on_non_git_dir_errors() {
    let provider = GitWorkspaceCheckpointProvider::new();
    let dir = TempDir::new().unwrap();

    let err = provider.capture(dir.path()).await.unwrap_err();
    match &err {
        Error::Other(msg) => assert!(
            msg.contains("not a git repository"),
            "unexpected message: {msg}"
        ),
        other => panic!("expected Error::Other, got: {other:?}"),
    }
}

#[tokio::test]
async fn restore_is_idempotent() {
    let provider = GitWorkspaceCheckpointProvider::new();
    let dir = init_repo();

    let baseline = provider.capture(dir.path()).await.unwrap();
    write(dir.path(), "tracked.txt", "changed\n");
    provider.restore(dir.path(), &baseline).await.unwrap();
    // Restoring twice to the same sha is safe.
    provider.restore(dir.path(), &baseline).await.unwrap();

    assert_eq!(
        std::fs::read_to_string(dir.path().join("tracked.txt")).unwrap(),
        BASELINE
    );
}

#[tokio::test]
async fn restore_rejects_unknown_snapshot_version() {
    let provider = GitWorkspaceCheckpointProvider::new();
    let dir = init_repo();

    let snapshot = WorkspaceSnapshot::Git {
        version: 2,
        commit: "deadbeef".into(),
        root: dir.path().to_string_lossy().into_owned(),
    };
    let err = provider.restore(dir.path(), &snapshot).await.unwrap_err();
    assert!(
        matches!(&err, Error::Other(msg) if msg.contains("unsupported workspace snapshot version")),
        "unexpected error: {err:?}"
    );
}

#[tokio::test]
async fn diff_summary_is_unsupported_in_v1() {
    let provider = GitWorkspaceCheckpointProvider::new();
    let dir = init_repo();
    let snap = provider.capture(dir.path()).await.unwrap();

    let err = provider
        .diff_summary(dir.path(), &snap, &snap)
        .await
        .unwrap_err();
    assert!(
        matches!(&err, Error::Other(msg) if msg.contains("diff unsupported")),
        "unexpected error: {err:?}"
    );
}
