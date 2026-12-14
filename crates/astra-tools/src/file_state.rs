//! Read-version registry shared by the filesystem tools.
//!
//! `ReadFile` records a content-hash baseline for every file it returns;
//! `EditFile` / `WriteFile` validate the disk content against that baseline
//! before mutating, and refresh it after successful writes. This protects the
//! read → edit/write workflow from clobbering external changes (format-on-save
//! in an open editor, another process, a concurrent tool call).
//!
//! Content hash is the source of truth for the version check. mtime is
//! deliberately not used: timestamp granularity varies across filesystems and
//! timestamps can be restored after a content change.
//!
//! Scope: process-local, keyed by the joined path the tools already use.
//! Known limitations (accepted for now, documented rather than hidden):
//! - The per-path lock serializes tool calls inside this process only; another
//!   process can still modify a file between validation and the atomic rename.
//! - The hash identifies a content version, not file identity. A file that is
//!   deleted and recreated with identical content is indistinguishable from
//!   the original; path/symlink identity remains the job of
//!   `ensure_within_root`, not of this cache.

use std::collections::hash_map::DefaultHasher;
use std::collections::HashMap;
use std::hash::Hasher;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock, Weak};
use tokio::sync::Mutex as AsyncMutex;

use crate::change_tracking::{ChangeKind, ChangeTracker};

/// Outcome of comparing current disk content against the registered version.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StateCheck {
    /// No baseline recorded for this path yet.
    Unregistered,
    /// Current content matches the registered version.
    Consistent,
    /// The file changed on disk after it was read (content hash mismatch).
    Drift,
}

/// Shared text-file ceiling for tool I/O (16 MB): reads/edits/change
/// verification refuse to buffer anything larger whole (streamed ranged
/// reads remain available via `read_file` offset/limit).
pub(crate) const MAX_TEXT_FILE_BYTES: u64 = 16 * 1024 * 1024;

#[derive(Clone, Copy, Debug)]
struct FileVersion {
    content_hash: u64,
}

/// Shared registry: one instance is created by the host assembly layer and
/// injected into every filesystem tool that reads or writes file content.
#[derive(Default)]
pub struct FileStateCache {
    versions: RwLock<HashMap<PathBuf, FileVersion>>,
    /// One async mutex per path, created on demand; covers the whole
    /// validate → mutate → write critical section of a tool call. Stored as
    /// `Weak` so entries die with their last guard instead of leaking one
    /// `PathBuf` + `Arc` per file ever touched in a long-running daemon.
    locks: RwLock<HashMap<PathBuf, Weak<AsyncMutex<()>>>>,
    /// Optional run-level change tracker: when set, mutating tools report
    /// successful writes here (the ChangeSet behind the FileChanges card).
    tracker: RwLock<Option<Arc<ChangeTracker>>>,
}

impl FileStateCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record (or refresh) the baseline version after a successful read/write.
    /// Must only be called after the operation actually succeeded, so a failed
    /// or rejected write never advances the known version.
    pub fn record(&self, path: &Path, content: &[u8]) {
        let version = FileVersion {
            content_hash: hash_bytes(content),
        };
        self.versions
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(path.to_path_buf(), version);
    }

    pub fn is_registered(&self, path: &Path) -> bool {
        self.versions
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .contains_key(path)
    }

    pub fn check(&self, path: &Path, current_content: &[u8]) -> StateCheck {
        let versions = self
            .versions
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        match versions.get(path) {
            None => StateCheck::Unregistered,
            Some(v) if v.content_hash == hash_bytes(current_content) => StateCheck::Consistent,
            Some(_) => StateCheck::Drift,
        }
    }

    /// Attach the run-level change tracker (host assembly step; tools call
    /// [`track_change`](Self::track_change) only when one is attached).
    pub fn set_change_tracker(&self, tracker: Arc<ChangeTracker>) {
        *self
            .tracker
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(tracker);
    }

    pub(crate) fn change_tracker(&self) -> Option<Arc<ChangeTracker>> {
        self.tracker
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    /// Record a successful file mutation into the change tracker (no-op
    /// without a tracker or without a Run context). Call ONLY after the
    /// write actually succeeded, mirroring the baseline discipline: a
    /// failed or rejected call must not produce a change record.
    /// `before: None` = path did not exist; `after: None` = path deleted.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn track_change(
        &self,
        run_id: Option<&str>,
        rel_path: &str,
        kind: ChangeKind,
        tool: &str,
        before: Option<&str>,
        after: Option<&str>,
        from: Option<&str>,
    ) {
        if let Some(tracker) = self.change_tracker() {
            tracker.record(
                run_id.unwrap_or_default(),
                rel_path,
                kind,
                tool,
                before,
                after,
                from,
            );
        }
    }

    /// Drop the baseline (e.g. the file was moved or deleted).
    pub fn remove(&self, path: &Path) {
        self.versions
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .remove(path);
    }

    /// Acquire the per-path operation lock. Hold the guard across validation
    /// and writing so concurrent tool calls on the same path cannot interleave
    /// their read-modify-write cycles. The guard is owned ('static), so it can
    /// be held across the whole tool call without borrowing from the cache.
    pub async fn lock_path(&self, path: &Path) -> tokio::sync::OwnedMutexGuard<()> {
        let entry = {
            let mut locks = self
                .locks
                .write()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            // Opportunistic prune bounds the table: stale weak entries are
            // dropped once the map grows past a threshold, live entries stay.
            if locks.len() > 512 {
                locks.retain(|_, weak| weak.strong_count() > 0);
            }
            match locks.get(path).and_then(Weak::upgrade) {
                Some(entry) => entry,
                None => {
                    let entry = Arc::new(AsyncMutex::new(()));
                    locks.insert(path.to_path_buf(), Arc::downgrade(&entry));
                    entry
                }
            }
        };
        // `entry` is kept alive by the returned OwnedMutexGuard; the map only
        // holds a weak reference (two callers racing on the same path still
        // upgrade to the *same* Arc because map access is under one lock).
        entry.lock_owned().await
    }
}

/// Resolve the filesystem identity of a path for use as a cache key.
///
/// Different spellings of the same file (absolute paths containing `..`,
/// symlinked directory aliases, case differences on case-insensitive
/// filesystems) must map to one lock/baseline entry, otherwise the drift
/// check silently degrades: an edit through an alias path would see
/// `Unregistered` and run with only `old_text` matching as protection.
///
/// For an existing file the key is its canonical path. For a missing target
/// (e.g. a file about to be created) the key is the canonical nearest
/// existing ancestor joined with the remaining plain-name suffix. A missing
/// suffix containing `..` or `.` is rejected: the boundary check in
/// `ensure_within_root` already rejects those shapes, so this fails closed.
///
/// The key is for identity only: tools keep using the original target path
/// for I/O, so symlink through-write semantics are unchanged.
/// `..` 只允许跨越真实存在的组件（`.` 不改变路径，忽略）。Windows 的
/// canonicalize 会穿透不存在的中间组件（`missing\..` 探测成功），unix 上
/// 则报 ENOENT 走到回退循环的 `ParentDir` 分支 fail closed——这里把该
/// 保证显式化，两平台语义一致。
fn parent_dirs_span_existing(path: &Path) -> bool {
    let mut acc = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::Prefix(_) | Component::RootDir => acc.push(comp.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                // acc 此刻正是 `..` 跨越的那个组件的完整路径，必须真实存在
                if !acc.exists() {
                    return false;
                }
                // acc 只剩盘符/根时 pop 失败：`..` 越出根，fail closed
                if !acc.pop() {
                    return false;
                }
            }
            Component::Normal(name) => acc.push(name),
        }
    }
    true
}

pub async fn identity_key(path: &Path) -> std::io::Result<PathBuf> {
    match tokio::fs::canonicalize(path).await {
        Ok(p) => Ok(p),
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            if !parent_dirs_span_existing(path) {
                return Err(e);
            }
            let mut suffix: Vec<std::ffi::OsString> = Vec::new();
            let mut probe = path.to_path_buf();
            let base = loop {
                match tokio::fs::canonicalize(&probe).await {
                    Ok(p) => break p,
                    Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                        match probe.components().next_back() {
                            Some(Component::Normal(name)) => suffix.push(name.to_os_string()),
                            _ => return Err(err),
                        }
                        if !probe.pop() {
                            return Err(err);
                        }
                    }
                    Err(err) => return Err(err),
                }
            };
            let mut key = base;
            for part in suffix.into_iter().rev() {
                key.push(part);
            }
            Ok(key)
        }
        Err(e) => Err(e),
    }
}

fn hash_bytes(bytes: &[u8]) -> u64 {
    let mut hasher = DefaultHasher::new();
    hasher.write(bytes);
    hasher.finish()
}

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Write `content` to `target` through a temp file + rename so an interrupted
/// write cannot leave a half-written target. Existing file permissions are
/// preserved; for symlinks the write goes through the link (the link itself is
/// not replaced by a regular file).
///
/// Atomic rename guarantees write integrity, not concurrency safety — pair it
/// with [`FileStateCache::lock_path`] and the version check.
pub async fn atomic_write(target: &Path, content: &[u8]) -> std::io::Result<()> {
    let perms = tokio::fs::metadata(target)
        .await
        .ok()
        .map(|m| m.permissions());
    let is_symlink = tokio::fs::symlink_metadata(target)
        .await
        .map(|m| m.file_type().is_symlink())
        .unwrap_or(false);
    if is_symlink {
        return tokio::fs::write(target, content).await;
    }

    let name = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("file");
    let tmp = target.with_file_name(format!(
        ".{name}.tmp-{}-{}",
        std::process::id(),
        TMP_SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    tokio::fs::write(&tmp, content).await?;
    if let Some(p) = perms {
        if let Err(e) = tokio::fs::set_permissions(&tmp, p).await {
            let _ = tokio::fs::remove_file(&tmp).await;
            return Err(e);
        }
    }
    match tokio::fs::rename(&tmp, target).await {
        Ok(()) => Ok(()),
        Err(e) => {
            let _ = tokio::fs::remove_file(&tmp).await;
            Err(e)
        }
    }
}

/// Synchronous counterpart of [`atomic_write`] for synchronous callers
/// (`ChangeTracker::restore`). Same semantics: temp file + rename, existing
/// permissions preserved, symlinks written through.
///
/// Exists so restore never has to enter a Tokio runtime from a synchronous
/// function (`Handle::block_on` blocks a worker thread and panics when nested
/// inside an async context). Callers on a runtime should still prefer
/// `spawn_blocking` because the file I/O blocks the current thread.
pub(crate) fn atomic_write_sync(target: &Path, content: &[u8]) -> std::io::Result<()> {
    let perms = std::fs::metadata(target).ok().map(|m| m.permissions());
    let is_symlink = std::fs::symlink_metadata(target)
        .map(|m| m.file_type().is_symlink())
        .unwrap_or(false);
    if is_symlink {
        return std::fs::write(target, content);
    }
    let name = target
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("file");
    let tmp = target.with_file_name(format!(
        ".{name}.tmp-{}-{}",
        std::process::id(),
        TMP_SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::write(&tmp, content)?;
    if let Some(p) = perms {
        if let Err(e) = std::fs::set_permissions(&tmp, p) {
            let _ = std::fs::remove_file(&tmp);
            return Err(e);
        }
    }
    match std::fs::rename(&tmp, target) {
        Ok(()) => Ok(()),
        Err(e) => {
            let _ = std::fs::remove_file(&tmp);
            Err(e)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(name: &str) -> PathBuf {
        PathBuf::from(format!("/tmp/astra-file-state-test/{name}"))
    }

    #[test]
    fn unregistered_paths_report_unregistered() {
        let cache = FileStateCache::new();
        assert_eq!(cache.check(&key("a.txt"), b"hi"), StateCheck::Unregistered);
        assert!(!cache.is_registered(&key("a.txt")));
    }

    #[test]
    fn record_then_check_is_consistent_until_content_changes() {
        let cache = FileStateCache::new();
        let path = key("b.txt");
        cache.record(&path, b"v1");
        assert_eq!(cache.check(&path, b"v1"), StateCheck::Consistent);
        assert_eq!(cache.check(&path, b"v2"), StateCheck::Drift);
        cache.record(&path, b"v2");
        assert_eq!(cache.check(&path, b"v2"), StateCheck::Consistent);
    }

    #[test]
    fn remove_drops_the_baseline() {
        let cache = FileStateCache::new();
        let path = key("c.txt");
        cache.record(&path, b"v1");
        cache.remove(&path);
        assert_eq!(cache.check(&path, b"v1"), StateCheck::Unregistered);
    }

    #[test]
    fn hash_distinguishes_content_even_at_same_length() {
        let cache = FileStateCache::new();
        let path = key("d.txt");
        cache.record(&path, b"aaaa");
        assert_eq!(cache.check(&path, b"bbbb"), StateCheck::Drift);
    }

    #[tokio::test]
    async fn lock_path_serializes_same_path_but_not_others() {
        let cache = Arc::new(FileStateCache::new());
        let a = key("lock-a");
        let b = key("lock-b");

        let guard = cache.lock_path(&a).await;
        let t1 = {
            let cache = cache.clone();
            tokio::spawn(async move {
                let _g = cache.lock_path(&a).await;
                1
            })
        };
        // A different path must not block on a's lock
        let t2 = {
            let cache = cache.clone();
            tokio::spawn(async move {
                let _g = cache.lock_path(&b).await;
                2
            })
        };
        tokio::task::yield_now().await;
        drop(guard);
        assert_eq!(t1.await.unwrap(), 1);
        assert_eq!(t2.await.unwrap(), 2);
    }

    #[tokio::test]
    async fn lock_table_does_not_grow_without_bound() {
        // Regression: the locks map kept one Arc per path ever touched, so a
        // 7x24 daemon editing thousands of files leaked forever.
        let cache = FileStateCache::new();
        for i in 0..600 {
            let guard = cache.lock_path(&key(&format!("many-{i}.txt"))).await;
            drop(guard);
        }
        let len = cache
            .locks
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .len();
        assert!(len <= 513, "stale lock entries must be pruned, got {len}");
        // A held lock must never be pruned out from under its holder.
        let held = cache.lock_path(&key("held.txt")).await;
        for i in 0..600 {
            let guard = cache.lock_path(&key(&format!("more-{i}.txt"))).await;
            drop(guard);
        }
        assert!(cache
            .locks
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .contains_key(&key("held.txt")));
        drop(held);
    }

    #[tokio::test]
    async fn atomic_write_replaces_content_and_cleans_up() {
        let dir =
            std::env::temp_dir().join(format!("astra-file-state-atomic-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let target = dir.join("f.txt");
        std::fs::write(&target, "old").unwrap();

        atomic_write(&target, b"new-longer-content").await.unwrap();
        assert_eq!(std::fs::read(&target).unwrap(), b"new-longer-content");

        let leftovers: Vec<_> = std::fs::read_dir(&dir)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().contains(".tmp-"))
            .collect();
        assert!(leftovers.is_empty(), "temp files must be cleaned up");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn atomic_write_preserves_permissions() {
        use std::os::unix::fs::PermissionsExt;
        let dir =
            std::env::temp_dir().join(format!("astra-file-state-perm-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let target = dir.join("f.txt");
        std::fs::write(&target, "old").unwrap();
        std::fs::set_permissions(&target, std::fs::Permissions::from_mode(0o600)).unwrap();

        atomic_write(&target, b"new").await.unwrap();
        let mode = std::fs::metadata(&target).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[tokio::test]
    async fn identity_key_canonicalizes_existing_files() {
        let dir =
            std::env::temp_dir().join(format!("astra-identity-existing-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let target = dir.join("f.txt");
        std::fs::write(&target, "x").unwrap();
        // The intermediate directory must exist so `..` resolution succeeds
        std::fs::create_dir_all(dir.join("g")).unwrap();

        // Absolute path containing `..` must resolve to the same identity
        let dotted = dir.join("g").join("..").join("f.txt");
        let via_dotted = identity_key(&dotted).await.unwrap();
        assert_eq!(via_dotted, target.canonicalize().unwrap());
        assert_eq!(identity_key(&target).await.unwrap(), via_dotted);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn identity_key_resolves_symlinked_directory_aliases() {
        let dir =
            std::env::temp_dir().join(format!("astra-identity-symlink-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("real")).unwrap();
        let target = dir.join("real/f.txt");
        std::fs::write(&target, "x").unwrap();
        std::os::unix::fs::symlink(dir.join("real"), dir.join("alias")).unwrap();

        let via_alias = identity_key(&dir.join("alias/f.txt")).await.unwrap();
        assert_eq!(via_alias, target.canonicalize().unwrap());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[tokio::test]
    async fn identity_key_for_missing_target_uses_canonical_ancestor() {
        let dir =
            std::env::temp_dir().join(format!("astra-identity-missing-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join("sub")).unwrap();

        // Missing file: canonical parent + plain-name suffix
        let missing = dir.join("sub/new.txt");
        assert_eq!(
            identity_key(&missing).await.unwrap(),
            dir.join("sub").canonicalize().unwrap().join("new.txt")
        );
        // Missing suffix with `..` resolves lexically-sound ancestors only
        let dotted = dir.join("sub").join("..").join("other.txt");
        assert_eq!(
            identity_key(&dotted).await.unwrap(),
            dir.canonicalize().unwrap().join("other.txt")
        );
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[tokio::test]
    async fn identity_key_rejects_parent_dir_in_missing_suffix() {
        // `/missing/../f.txt` where `missing` does not exist: a lexical rejoin
        // would be unsound, so this must fail closed.
        let dir =
            std::env::temp_dir().join(format!("astra-identity-parentdir-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("missing").join("..").join("f.txt");
        assert!(identity_key(&path).await.is_err());
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
