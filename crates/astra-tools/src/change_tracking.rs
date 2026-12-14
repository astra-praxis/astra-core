//! Run-level file change tracking (the ChangeSet behind the FileChanges card).
//!
//! Tools call [`ChangeTracker::record`] through the shared [`FileStateCache`]
//! hook right after a successful mutation, so a failed or permission-rejected
//! call never produces a record. The tracker groups records per Run, stores
//! the **before** content as content-addressed snapshot files, and answers
//! three host queries: change-set summaries, per-file diffs, and restore.
//!
//! Boundary (v1):
//! - Not a version-control system: bounded entries per Run, before-content
//!   only; the after state lives on disk and is identified by a content hash
//!   (FNV-1a, stable across processes) for conflict detection.
//! - Restore is guarded: a file whose current content no longer matches the
//!   recorded after-hash is refused unless `force` — a silent overwrite of
//!   external modifications is never acceptable.
//! - Only the five filesystem tools (write_file / edit_file / undo_edit /
//!   copy_path / move_path) report here; shell-executed mutations are out of
//!   scope and simply don't appear on the card.
//! - Storage failures degrade to warn logs (in-memory index still serves the
//!   live session); they never break a tool call or a Run.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use serde::{Deserialize, Serialize};

use crate::file_state::{atomic_write_sync, MAX_TEXT_FILE_BYTES};

/// Safety ceiling per Run: beyond this the record is dropped (with a warn)
/// instead of growing without bound. The card shows a partial summary.
pub const MAX_ENTRIES_PER_RUN: usize = 500;
/// Files larger than this are not snapshotted (restore unavailable for them).
const MAX_SNAPSHOT_BYTES: usize = 8 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChangeKind {
    Created,
    Modified,
    Deleted,
}

impl ChangeKind {
    pub fn as_str(self) -> &'static str {
        match self {
            ChangeKind::Created => "created",
            ChangeKind::Modified => "modified",
            ChangeKind::Deleted => "deleted",
        }
    }
}

/// One recorded file mutation (a tool call's effect on one path).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChangeRecord {
    pub run_id: String,
    /// Global monotonic sequence, defines record order across Runs.
    pub seq: u64,
    /// Path relative to the project root, POSIX separators (tool output form).
    pub rel_path: String,
    pub kind: ChangeKind,
    pub tool: String,
    /// Snapshot file name under `snaps/` (content-addressed), when the
    /// before-content was captured. `None` = no snapshot (file did not exist,
    /// oversized, or a directory).
    pub before_ref: Option<String>,
    /// Hash of the content after the change (`None` for deletions). The
    /// conflict guard for restore.
    pub after_hash: Option<String>,
    pub insertions: u32,
    pub deletions: u32,
    /// move_path source path (kind=Created records produced by a move).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub from: Option<String>,
    pub created_at: u64,
}

/// Merged per-path summary for the card (a path edited twice in one Run
/// collapses into one row: kind from the last record, stats summed).
#[derive(Debug, Clone, Serialize)]
pub struct FileChangeSummary {
    pub path: String,
    pub kind: ChangeKind,
    pub tool: String,
    pub insertions: u32,
    pub deletions: u32,
    pub from: Option<String>,
    /// Whether restore has the data it needs (before snapshot or after hash).
    pub restorable: bool,
    pub updated_at: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ChangeSetSummary {
    pub run_id: String,
    pub started_at: u64,
    pub ended_at: u64,
    pub files: Vec<FileChangeSummary>,
}

#[derive(Debug, Clone, Serialize)]
pub struct FileDiff {
    pub path: String,
    pub diff: String,
    pub insertions: u32,
    pub deletions: u32,
}

#[derive(Debug, Clone, Serialize)]
pub struct RestoredFile {
    pub path: String,
    /// restored (content written back) | deleted (created file removed) | recreated
    pub action: &'static str,
}

#[derive(Debug, Clone, Serialize)]
pub struct RestoreConflict {
    pub path: String,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct RestoreOutcome {
    pub restored: Vec<RestoredFile>,
    pub conflicts: Vec<RestoreConflict>,
}

/// FNV-1a 64-bit: stable across processes and releases (std's DefaultHasher
/// makes no cross-release guarantees, which would break persisted hashes).
pub(crate) fn stable_hash(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for b in bytes {
        hash ^= u64::from(*b);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

pub(crate) fn hash_hex(bytes: &[u8]) -> String {
    format!("{:016x}", stable_hash(bytes))
}

#[derive(Default)]
struct TrackerInner {
    records: Vec<ChangeRecord>,
    next_seq: u64,
}

/// Shared per-session tracker. The host creates it (one per session), hands
/// clones to the filesystem tools via [`FileStateCache::set_change_tracker`],
/// and keeps a clone for the Tauri query commands.
pub struct ChangeTracker {
    dir: PathBuf,
    inner: Mutex<TrackerInner>,
}

impl ChangeTracker {
    /// Open (or create) the tracker rooted at `dir`, loading a previously
    /// persisted index so restore keeps working across app restarts.
    pub fn open(dir: PathBuf) -> Self {
        let records = load_index(&dir).unwrap_or_else(|e| {
            tracing::warn!(dir = %dir.display(), error = %e, "change index load failed");
            Vec::new()
        });
        let next_seq = records
            .iter()
            .map(|r| r.seq)
            .max()
            .unwrap_or(0)
            .wrapping_add(1);
        tracing::info!(
            dir = %dir.display(),
            records = records.len(),
            "change tracker opened"
        );
        Self {
            dir,
            inner: Mutex::new(TrackerInner { records, next_seq }),
        }
    }

    /// Directory holding index.jsonl and snaps/.
    pub fn dir(&self) -> &Path {
        &self.dir
    }

    /// Record a successful mutation. `before: None` = the path did not exist
    /// before (creation); `after: None` = the path is gone (deletion). Both
    /// `None` (a directory entry) records provenance only and is not
    /// restorable. Empty `run_id` (no Run context) skips recording.
    #[allow(clippy::too_many_arguments)]
    pub fn record(
        &self,
        run_id: &str,
        rel_path: &str,
        kind: ChangeKind,
        tool: &str,
        before: Option<&str>,
        after: Option<&str>,
        from: Option<&str>,
    ) {
        if run_id.is_empty() {
            return;
        }
        let (b, a) = (before, after);
        // Count from the untruncated change regions (the rendered diff is
        // capped at DIFF_MAX_LINES; recounting it distorted large edits).
        let (insertions, deletions) =
            match crate::diff::unified_diff_with_stats(b.unwrap_or(""), a.unwrap_or(""), 0) {
                Some(d) => (d.insertions as u32, d.deletions as u32),
                None => (0, 0),
            };
        let before_ref = before.and_then(|content| self.store_snapshot(content));
        let after_hash = after.map(|content| hash_hex(content.as_bytes()));
        let mut inner = match self.inner.lock() {
            Ok(g) => g,
            Err(e) => e.into_inner(),
        };
        let run_records = inner.records.iter().filter(|r| r.run_id == run_id).count();
        if run_records >= MAX_ENTRIES_PER_RUN {
            tracing::warn!(run = %run_id, "change entries per run exceeded; record dropped");
            return;
        }
        let record = ChangeRecord {
            run_id: run_id.to_owned(),
            seq: inner.next_seq,
            rel_path: rel_path.to_owned(),
            kind,
            tool: tool.to_owned(),
            before_ref,
            after_hash,
            insertions,
            deletions,
            from: from.map(str::to_owned),
            created_at: unix_millis(),
        };
        inner.next_seq += 1;
        inner.records.push(record.clone());
        drop(inner);
        self.append_index(&record);
    }

    /// Content-addressed snapshot; returns the file name or None when the
    /// content is not capturable (oversized or write failure).
    fn store_snapshot(&self, content: &str) -> Option<String> {
        if content.len() > MAX_SNAPSHOT_BYTES {
            return None;
        }
        let name = format!("{}-{}.snap", content.len(), hash_hex(content.as_bytes()));
        let path = self.snaps_dir().join(&name);
        if !path.exists() {
            if let Err(e) = std::fs::create_dir_all(self.snaps_dir())
                .and_then(|()| std::fs::write(&path, content))
            {
                tracing::warn!(error = %e, "change snapshot write failed");
                return None;
            }
        }
        Some(name)
    }

    fn read_snapshot(&self, name: &str) -> Option<String> {
        // Name comes from the index; reject path separators outright.
        if name.contains('/') || name.contains('\\') || name.contains("..") {
            return None;
        }
        std::fs::read_to_string(self.snaps_dir().join(name)).ok()
    }

    fn snaps_dir(&self) -> PathBuf {
        self.dir.join("snaps")
    }

    fn index_path(&self) -> PathBuf {
        self.dir.join("index.jsonl")
    }

    fn append_index(&self, record: &ChangeRecord) {
        let dir = self.dir.clone();
        if let Err(e) = std::fs::create_dir_all(&dir) {
            tracing::warn!(error = %e, "change dir create failed");
            return;
        }
        let Ok(json) = serde_json::to_string(record) else {
            return;
        };
        if let Err(e) = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(self.index_path())
            .and_then(|mut f| {
                use std::io::Write;
                writeln!(f, "{json}")
            })
        {
            tracing::warn!(error = %e, "change index append failed");
        }
    }

    /// All change sets, ordered by start time.
    pub fn change_sets(&self) -> Vec<ChangeSetSummary> {
        let inner = match self.inner.lock() {
            Ok(g) => g,
            Err(e) => e.into_inner(),
        };
        let mut runs: Vec<String> = Vec::new();
        for r in &inner.records {
            if !runs.iter().any(|id| id == &r.run_id) {
                runs.push(r.run_id.clone());
            }
        }
        runs.into_iter()
            .filter_map(|run_id| self.summarize(&inner.records, &run_id))
            .collect()
    }

    fn summarize(&self, records: &[ChangeRecord], run_id: &str) -> Option<ChangeSetSummary> {
        let run: Vec<&ChangeRecord> = records.iter().filter(|r| r.run_id == run_id).collect();
        if run.is_empty() {
            return None;
        }
        // Merge per path, preserving first-seen order; last record wins.
        let mut order: Vec<String> = Vec::new();
        let mut merged: HashMap<String, FileChangeSummary> = HashMap::new();
        for r in &run {
            let entry = merged.entry(r.rel_path.clone()).or_insert_with(|| {
                order.push(r.rel_path.clone());
                FileChangeSummary {
                    path: r.rel_path.clone(),
                    kind: r.kind,
                    tool: r.tool.clone(),
                    insertions: 0,
                    deletions: 0,
                    from: None,
                    restorable: false,
                    updated_at: r.created_at,
                }
            });
            entry.kind = r.kind;
            entry.tool = r.tool.clone();
            entry.insertions += r.insertions;
            entry.deletions += r.deletions;
            entry.updated_at = entry.updated_at.max(r.created_at);
            if let Some(from) = &r.from {
                entry.from = Some(from.clone());
            }
            entry.restorable = match r.kind {
                ChangeKind::Created => r.after_hash.is_some(),
                ChangeKind::Modified | ChangeKind::Deleted => r.before_ref.is_some(),
            };
        }
        Some(ChangeSetSummary {
            run_id: run_id.to_owned(),
            started_at: run.first().map(|r| r.created_at).unwrap_or(0),
            ended_at: run.last().map(|r| r.created_at).unwrap_or(0),
            files: order
                .into_iter()
                .filter_map(|p| merged.remove(&p))
                .collect(),
        })
    }

    /// Diff of one path within a Run: recorded before-content vs the file's
    /// current on-disk content. Missing snapshot or unreadable file → Err.
    pub fn diff_for(&self, root: &Path, run_id: &str, rel_path: &str) -> Result<FileDiff, String> {
        let inner = match self.inner.lock() {
            Ok(g) => g,
            Err(e) => e.into_inner(),
        };
        let record = inner
            .records
            .iter()
            .rev()
            .find(|r| r.run_id == run_id && r.rel_path == rel_path)
            .ok_or_else(|| format!("未找到 {rel_path} 在本次任务中的变更记录"))?;
        let before = match &record.before_ref {
            Some(name) => self
                .read_snapshot(name)
                .ok_or_else(|| "修改前快照不可用（可能已过期清理）".to_owned())?,
            // Creation without a snapshot: diff from empty
            None => String::new(),
        };
        let current_path = root.join(rel_path);
        // Refuse to buffer a huge file whole just to build the diff.
        if let Ok(meta) = std::fs::metadata(&current_path) {
            if meta.len() > MAX_TEXT_FILE_BYTES {
                return Err(format!(
                    "file too large to diff ({} MB > {} MB limit)",
                    meta.len() / 1024 / 1024,
                    MAX_TEXT_FILE_BYTES / 1024 / 1024
                ));
            }
        }
        let current = match std::fs::read(&current_path) {
            Ok(bytes) => String::from_utf8_lossy(&bytes).into_owned(),
            Err(_) => String::new(),
        };
        let (diff, insertions, deletions) =
            match crate::diff::unified_diff_with_stats(&before, &current, 3) {
                Some(d) => (d.text, d.insertions as u32, d.deletions as u32),
                None => (String::new(), 0, 0),
            };
        Ok(FileDiff {
            path: rel_path.to_owned(),
            diff,
            insertions,
            deletions,
        })
    }

    /// Restore files of a Run to their recorded before-state.
    /// Guard: current content must match the recorded after-hash, otherwise
    /// the file was touched after the change and restore is refused unless
    /// `force`. Relative paths are re-validated against the project root.
    ///
    /// Synchronous (blocking filesystem I/O). It deliberately never enters a
    /// Tokio runtime: the old `Handle::block_on(atomic_write(..))` branch
    /// blocked a runtime worker thread and panicked when called from an async
    /// context. Callers running on a runtime should wrap this in
    /// `spawn_blocking` (the Tauri host does).
    pub fn restore(
        &self,
        root: &Path,
        run_id: &str,
        paths: &[String],
        force: bool,
    ) -> Result<RestoreOutcome, String> {
        use astra_permission::ensure_within_root;
        let inner = match self.inner.lock() {
            Ok(g) => g,
            Err(e) => e.into_inner(),
        };
        let mut outcome = RestoreOutcome::default();
        for path in paths {
            // Validation only: ensure_within_root returns the joined absolute
            // path; the record keys are the tools' relative path strings.
            if let Err(e) = ensure_within_root(root, Path::new(path)) {
                outcome.conflicts.push(RestoreConflict {
                    path: path.clone(),
                    reason: format!("路径不在项目内：{e}"),
                });
                continue;
            }
            let rel = path.clone();
            let record = match inner
                .records
                .iter()
                .rev()
                .find(|r| r.run_id == run_id && r.rel_path == rel)
            {
                Some(r) => r.clone(),
                None => {
                    outcome.conflicts.push(RestoreConflict {
                        path: rel,
                        reason: "没有该路径的变更记录".into(),
                    });
                    continue;
                }
            };
            let target = root.join(&rel);
            match record.kind {
                ChangeKind::Modified => {
                    let Some(name) = &record.before_ref else {
                        outcome.conflicts.push(RestoreConflict {
                            path: rel,
                            reason: "没有修改前快照，无法恢复".into(),
                        });
                        continue;
                    };
                    let Some(before) = self.read_snapshot(name) else {
                        outcome.conflicts.push(RestoreConflict {
                            path: rel,
                            reason: "修改前快照文件缺失".into(),
                        });
                        continue;
                    };
                    if let Ok(meta) = std::fs::metadata(&target) {
                        if meta.len() > MAX_TEXT_FILE_BYTES {
                            outcome.conflicts.push(RestoreConflict {
                                path: rel,
                                reason: format!(
                                    "文件过大（{} MB），无法校验恢复",
                                    meta.len() / 1024 / 1024
                                ),
                            });
                            continue;
                        }
                    }
                    let current = std::fs::read(&target).unwrap_or_default();
                    if let Some(hash) = &record.after_hash {
                        if hash_hex(&current) != *hash && !force {
                            outcome.conflicts.push(RestoreConflict {
                                path: rel,
                                reason: "文件在修改后被再次改动，拒绝静默覆盖".into(),
                            });
                            continue;
                        }
                    }
                    if let Some(parent) = target.parent() {
                        let _ = std::fs::create_dir_all(parent);
                    }
                    atomic_write_sync(&target, before.as_bytes()).map_err(|e| e.to_string())?;
                    outcome.restored.push(RestoredFile {
                        path: rel,
                        action: "restored",
                    });
                }
                ChangeKind::Created => {
                    if !target.exists() {
                        outcome.restored.push(RestoredFile {
                            path: rel,
                            action: "restored",
                        });
                        continue;
                    }
                    if let Ok(meta) = std::fs::metadata(&target) {
                        if meta.len() > MAX_TEXT_FILE_BYTES {
                            outcome.conflicts.push(RestoreConflict {
                                path: rel,
                                reason: format!(
                                    "文件过大（{} MB），无法校验恢复",
                                    meta.len() / 1024 / 1024
                                ),
                            });
                            continue;
                        }
                    }
                    let current = std::fs::read(&target).unwrap_or_default();
                    if let Some(hash) = &record.after_hash {
                        if hash_hex(&current) != *hash && !force {
                            outcome.conflicts.push(RestoreConflict {
                                path: rel,
                                reason: "新增文件后来又被改动，拒绝静默删除".into(),
                            });
                            continue;
                        }
                    }
                    match std::fs::remove_file(&target) {
                        Ok(()) => outcome.restored.push(RestoredFile {
                            path: rel,
                            action: "deleted",
                        }),
                        Err(e) => outcome.conflicts.push(RestoreConflict {
                            path: rel,
                            reason: format!("删除失败：{e}"),
                        }),
                    }
                }
                ChangeKind::Deleted => {
                    let Some(name) = &record.before_ref else {
                        outcome.conflicts.push(RestoreConflict {
                            path: rel,
                            reason: "删除前内容未快照，无法恢复".into(),
                        });
                        continue;
                    };
                    if target.exists() && !force {
                        outcome.conflicts.push(RestoreConflict {
                            path: rel,
                            reason: "路径已存在新的内容，拒绝覆盖".into(),
                        });
                        continue;
                    }
                    let Some(before) = self.read_snapshot(name) else {
                        outcome.conflicts.push(RestoreConflict {
                            path: rel,
                            reason: "删除前快照文件缺失".into(),
                        });
                        continue;
                    };
                    if let Some(parent) = target.parent() {
                        let _ = std::fs::create_dir_all(parent);
                    }
                    atomic_write_sync(&target, before.as_bytes()).map_err(|e| e.to_string())?;
                    outcome.restored.push(RestoredFile {
                        path: rel,
                        action: "recreated",
                    });
                }
            }
        }
        Ok(outcome)
    }
}

fn unix_millis() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn load_index(dir: &Path) -> std::io::Result<Vec<ChangeRecord>> {
    let content = match std::fs::read_to_string(dir.join("index.jsonl")) {
        Ok(c) => c,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(e) => return Err(e),
    };
    Ok(content
        .lines()
        .filter(|l| !l.trim().is_empty())
        .filter_map(|l| serde_json::from_str(l).ok())
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tracker(name: &str) -> (ChangeTracker, PathBuf) {
        let dir = std::env::temp_dir().join(format!(
            "astra-change-tracking-{name}-{}-{}",
            std::process::id(),
            stable_hash(name.as_bytes())
        ));
        let _ = std::fs::remove_dir_all(&dir);
        (ChangeTracker::open(dir.clone()), dir)
    }

    fn root(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "astra-change-root-{name}-{}",
            stable_hash(name.as_bytes())
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn stable_hash_is_deterministic() {
        assert_eq!(stable_hash(b"hello"), stable_hash(b"hello"));
        assert_ne!(stable_hash(b"hello"), stable_hash(b"hellp"));
    }

    #[test]
    fn empty_run_id_is_skipped() {
        let (t, dir) = tracker("skip-empty");
        t.record(
            "",
            "a.txt",
            ChangeKind::Modified,
            "edit_file",
            Some("x"),
            Some("y"),
            None,
        );
        assert!(t.change_sets().is_empty());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn records_group_by_run_and_merge_per_path() {
        let (t, dir) = tracker("merge");
        t.record(
            "r1",
            "a.txt",
            ChangeKind::Modified,
            "edit_file",
            Some("1\n2\n"),
            Some("1\n2\n3\n"),
            None,
        );
        t.record(
            "r1",
            "a.txt",
            ChangeKind::Modified,
            "edit_file",
            Some("1\n2\n3\n"),
            Some("0\n2\n3\n"),
            None,
        );
        t.record(
            "r1",
            "b.txt",
            ChangeKind::Created,
            "write_file",
            None,
            Some("new\n"),
            None,
        );
        t.record(
            "r2",
            "a.txt",
            ChangeKind::Modified,
            "edit_file",
            Some("1"),
            Some("2"),
            None,
        );
        let sets = t.change_sets();
        assert_eq!(sets.len(), 2);
        let r1 = sets.iter().find(|s| s.run_id == "r1").unwrap();
        assert_eq!(r1.files.len(), 2);
        let a = r1.files.iter().find(|f| f.path == "a.txt").unwrap();
        assert_eq!(a.kind, ChangeKind::Modified);
        assert!(a.insertions >= 2);
        assert!(a.restorable);
        let b = r1.files.iter().find(|f| f.path == "b.txt").unwrap();
        assert_eq!(b.kind, ChangeKind::Created);
        assert!(b.restorable);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn index_persists_across_reopen() {
        let (t, dir) = tracker("persist");
        t.record(
            "r1",
            "a.txt",
            ChangeKind::Modified,
            "edit_file",
            Some("old"),
            Some("new"),
            None,
        );
        let reopened = ChangeTracker::open(dir.clone());
        let sets = reopened.change_sets();
        assert_eq!(sets.len(), 1);
        assert!(sets[0].files[0].restorable);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn restore_modified_checks_drift_and_writes_back() {
        let (t, _dir) = tracker("restore-mod");
        let root = root("restore-mod");
        t.record(
            "r1",
            "a.txt",
            ChangeKind::Modified,
            "edit_file",
            Some("before"),
            Some("after"),
            None,
        );
        std::fs::write(root.join("a.txt"), "after").unwrap();

        // Content matches: restore succeeds
        let out = t.restore(&root, "r1", &["a.txt".into()], false).unwrap();
        assert!(out.conflicts.is_empty());
        assert_eq!(
            std::fs::read_to_string(root.join("a.txt")).unwrap(),
            "before"
        );

        // Content drifted after another modification: refused without force
        std::fs::write(root.join("a.txt"), "user edited").unwrap();
        let out = t.restore(&root, "r1", &["a.txt".into()], false).unwrap();
        assert_eq!(out.conflicts.len(), 1);
        assert!(out.restored.is_empty());
        // force overrides
        let out = t.restore(&root, "r1", &["a.txt".into()], true).unwrap();
        assert!(out.conflicts.is_empty());
        assert_eq!(
            std::fs::read_to_string(root.join("a.txt")).unwrap(),
            "before"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn restore_created_removes_file_when_unchanged() {
        let (t, _dir) = tracker("restore-new");
        let root = root("restore-new");
        t.record(
            "r1",
            "new.txt",
            ChangeKind::Created,
            "write_file",
            None,
            Some("created"),
            None,
        );
        std::fs::write(root.join("new.txt"), "created").unwrap();
        let out = t.restore(&root, "r1", &["new.txt".into()], false).unwrap();
        assert!(out.conflicts.is_empty());
        assert_eq!(out.restored[0].action, "deleted");
        assert!(!root.join("new.txt").exists());

        // Recreated with different content: refused
        std::fs::write(root.join("new.txt"), "changed").unwrap();
        let out = t.restore(&root, "r1", &["new.txt".into()], false).unwrap();
        assert_eq!(out.conflicts.len(), 1);
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn restore_deleted_recreates_file() {
        let (t, _dir) = tracker("restore-del");
        let root = root("restore-del");
        t.record(
            "r1",
            "gone.txt",
            ChangeKind::Deleted,
            "move_path",
            Some("was here"),
            None,
            None,
        );
        let out = t.restore(&root, "r1", &["gone.txt".into()], false).unwrap();
        assert!(out.conflicts.is_empty());
        assert_eq!(out.restored[0].action, "recreated");
        assert_eq!(
            std::fs::read_to_string(root.join("gone.txt")).unwrap(),
            "was here"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn restore_rejects_path_escape() {
        let (t, _dir) = tracker("restore-escape");
        let root = root("restore-escape");
        t.record(
            "r1",
            "a.txt",
            ChangeKind::Modified,
            "edit_file",
            Some("x"),
            Some("y"),
            None,
        );
        let out = t
            .restore(&root, "r1", &["../../etc/passwd".to_string()], false)
            .unwrap();
        assert_eq!(out.conflicts.len(), 1);
        assert!(out.conflicts[0].reason.contains("路径不在项目内"));
        let _ = std::fs::remove_dir_all(&root);
    }

    /// Regression: restore must not nest `Handle::block_on` when a Tokio
    /// runtime is current — that blocked a worker thread and panicked with
    /// "Cannot start a runtime from within a runtime" inside async callers.
    #[tokio::test]
    async fn restore_succeeds_inside_tokio_runtime() {
        let (t, _dir) = tracker("restore-runtime");
        let root = root("restore-runtime");
        t.record(
            "r1",
            "a.txt",
            ChangeKind::Modified,
            "edit_file",
            Some("before"),
            Some("after"),
            None,
        );
        std::fs::write(root.join("a.txt"), "after").unwrap();
        // Direct call from an async test: previously hit the block_on branch.
        let out = t.restore(&root, "r1", &["a.txt".into()], false).unwrap();
        assert!(out.conflicts.is_empty());
        assert_eq!(
            std::fs::read_to_string(root.join("a.txt")).unwrap(),
            "before"
        );
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn diff_for_computes_before_vs_current() {
        let (t, _dir) = tracker("diff");
        let root = root("diff");
        t.record(
            "r1",
            "a.txt",
            ChangeKind::Modified,
            "edit_file",
            Some("one\ntwo\n"),
            Some("one\nTWO\n"),
            None,
        );
        std::fs::write(root.join("a.txt"), "one\nTWO\n").unwrap();
        let d = t.diff_for(&root, "r1", "a.txt").unwrap();
        assert!(d.diff.contains("-two") || d.diff.contains("- two") || d.diff.contains("two"));
        assert!(d.diff.contains("TWO"));
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn oversized_content_skips_snapshot_but_keeps_record() {
        let (t, _dir) = tracker("oversize");
        let big = "x".repeat(MAX_SNAPSHOT_BYTES + 1);
        t.record(
            "r1",
            "big.txt",
            ChangeKind::Modified,
            "edit_file",
            Some(&big),
            Some("y"),
            None,
        );
        let sets = t.change_sets();
        assert_eq!(sets[0].files.len(), 1);
        assert!(!sets[0].files[0].restorable);
    }

    #[test]
    fn per_run_entry_cap_drops_excess() {
        let (t, _dir) = tracker("cap");
        for i in 0..(MAX_ENTRIES_PER_RUN + 10) {
            t.record(
                "r1",
                &format!("f{i}.txt"),
                ChangeKind::Created,
                "write_file",
                None,
                Some("x"),
                None,
            );
        }
        let sets = t.change_sets();
        assert_eq!(sets[0].files.len(), MAX_ENTRIES_PER_RUN);
    }

    // ===== tool → tracker integration =====

    fn tool_ctx(run_id: Option<&str>) -> crate::tool::ToolContext {
        crate::tool::ToolContext {
            project_root: None,
            bridge: std::sync::Arc::new(astra_permission::AutoBridge(
                astra_permission::Decision::Allow,
            )),
            cancelled: tokio_util::sync::CancellationToken::new(),
            deadline: None,
            run_id: run_id.map(str::to_owned),
            tool_call_id: None,
        }
    }

    #[tokio::test]
    async fn write_file_records_into_attached_tracker() {
        use crate::tool::AgentTool as _;
        use std::sync::Arc;
        let work = root("track-write");
        let snaps = work.join("snaps-home");
        let t = Arc::new(ChangeTracker::open(snaps.clone()));
        let cache = Arc::new(crate::file_state::FileStateCache::default());
        cache.set_change_tracker(t.clone());
        let tool = crate::fs_basic::WriteFile {
            root: work.clone(),
            cache,
            texts: std::sync::Arc::new(astra_permission::TextPack::default()),
        };
        let args = serde_json::json!({"path": "a.txt", "content": "one\n"});
        tool.call(args.clone(), &tool_ctx(Some("r1")))
            .await
            .unwrap();
        // No Run context: nothing recorded
        tool.call(args, &tool_ctx(None)).await.unwrap();

        let sets = t.change_sets();
        assert_eq!(sets.len(), 1);
        assert_eq!(sets[0].run_id, "r1");
        assert_eq!(sets[0].files[0].path, "a.txt");
        assert_eq!(sets[0].files[0].kind, ChangeKind::Created);
        assert!(sets[0].files[0].restorable);
        let _ = std::fs::remove_dir_all(&work);
    }
}
