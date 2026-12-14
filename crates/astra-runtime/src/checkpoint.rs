//! Checkpoint Runtime primitives.
//!
//! A checkpoint is a **recovery boundary**: a history anchor (the persisted
//! message cursor) plus a set of reversible resource references (workspace
//! snapshot, artifact provenance) plus a restore protocol. It never stores
//! running state (Run/Tool/Permission/Skill/ModelConfig/Memory) — see spec
//! for the frozen non-goals.
//!
//! Boundary invariants:
//! - `CheckpointStore` is a separate trait from `ThreadStore` (repository vs
//!   commit). It carries `ChatMessage`-free metadata only.
//! - Artifact references are provenance-only: the registry has no rollback
//!   facility, so restore never rewrites artifact files.
//! - The workspace snapshot is the single content authority for paths inside
//!   the project root.

use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Mutex;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use astra_error::{Error, Result};

use crate::thread_store::{unix_millis_now, ThreadId, UnixMillis};

pub type CheckpointId = String;

/// When a checkpoint was taken. Only the wired v1 kinds are
/// enumerated; future triggers are serde-additive variants.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckpointKind {
    /// Host/user initiated (CLI `/checkpoint`, explicit API call).
    Manual,
    /// Before a user turn is admitted (host calls this explicitly; the core
    /// never auto-creates checkpoints — admission path stays unchanged).
    BeforeTurn,
    /// Long-task stage node, host-driven (e.g. bid: analysis → outline →
    /// body → attachments).
    Stage,
}

/// Restore state machine. The store does NOT validate transitions —
/// the restore coordinator enforces them (metadata-verbatim philosophy).
/// `state` answers "what happened at the last restore attempt of this
/// checkpoint": repeated restores stay `Restored`; `Failed → Restoring`
/// retries are legal.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CheckpointState {
    #[default]
    Created,
    Restoring,
    Restored,
    Failed,
}

/// Workspace snapshot handle. `version` is the provider-side schema anchor
/// (v1 = 1) so provider formats can evolve without breaking stored rows.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "provider", rename_all = "snake_case")]
pub enum WorkspaceSnapshot {
    Git {
        version: u32,
        commit: String,
        root: String,
    },
}

/// Provenance-only artifact reference captured at checkpoint time.
/// NOT a restore point: restore produces a reconcile report, never file
/// writes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CheckpointArtifactRef {
    /// `ArtifactRecord.id` — the stable anchor (v1 `artifact_key` defaults to
    /// the location, so the record id is the meaningful identity).
    pub record_id: String,
    pub artifact_key: String,
    pub version: u32,
    pub location: String,
    /// Whether `location` falls inside the project root.
    pub in_workspace: bool,
}

/// Persisted checkpoint record.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CheckpointRecord {
    pub id: CheckpointId,
    pub thread_id: ThreadId,
    pub kind: CheckpointKind,
    #[serde(default)]
    pub state: CheckpointState,
    /// Cursor: the seq of the last **persisted** message at checkpoint time
    /// (read from the store, never from the in-memory buffer). 0 = empty
    /// thread.
    pub thread_seq: u64,
    /// `None` = chat-only thread or capture failure.
    pub workspace: Option<WorkspaceSnapshot>,
    pub artifacts: Vec<CheckpointArtifactRef>,
    /// Parent edge in the per-thread DAG. Restore to an earlier node makes
    /// later checkpoints unreachable (cursor rows gone) — contract 2.
    pub parent_id: Option<CheckpointId>,
    /// Diagnostics only (prompt/skill-resolution hash) — never restore input.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub prompt_hash: Option<String>,
    pub created_at: UnixMillis,
    /// Soft-delete marker.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deleted_at: Option<UnixMillis>,
}

static CHECKPOINT_ID_COUNTER: AtomicU64 = AtomicU64::new(1);

/// Generate a checkpoint id in the canonical house format
/// (`ckpt_{ms}_{counter}`), matching `thr_`/`msg_`/`evt_`/`art_` precedents.
pub fn generate_checkpoint_id() -> CheckpointId {
    let ms = unix_millis_now();
    let n = CHECKPOINT_ID_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("ckpt_{ms}_{n:08x}")
}

/// Persistence contract for checkpoints. Separate from
/// `ThreadStore` by design — a checkpoint references a thread, it does not
/// live inside it.
#[async_trait]
pub trait CheckpointStore: Send + Sync {
    /// Create a checkpoint. An empty `record.id` is generated; duplicates are
    /// rejected (never silently overwritten — aligns with ThreadStore).
    /// `created_at` is set by the store; `state` is forced to `Created`.
    async fn create(&self, record: CheckpointRecord) -> Result<CheckpointRecord>;

    /// Fetch by id. Soft-deleted records are still returned — callers (the
    /// restore coordinator) check `deleted_at` themselves.
    async fn get(&self, id: &CheckpointId) -> Result<Option<CheckpointRecord>>;

    /// State transition write (Created→Restoring→Restored/Failed;
    /// Failed→Restoring retry). Missing id → `Error::NotFound`.
    async fn set_state(&self, id: &CheckpointId, state: CheckpointState) -> Result<()>;

    /// All visible (non-soft-deleted) checkpoints of a thread,
    /// `created_at` ascending with id as the stable tie-break.
    async fn list(&self, thread_id: &ThreadId) -> Result<Vec<CheckpointRecord>>;

    /// Soft-delete: stamps `deleted_at`. Idempotent — a missing or already
    /// deleted id is `Ok` (aligns with `ThreadStore::delete` tolerance).
    async fn delete(&self, id: &CheckpointId) -> Result<()>;

    /// Soft-delete every checkpoint of a thread. Idempotent (missing thread
    /// is Ok) — called by the Thread teardown flow, never cascaded from
    /// `ThreadStore::delete`.
    async fn delete_thread(&self, thread_id: &ThreadId) -> Result<()>;
}

/// Workspace snapshot provider. The trait lives in core; concrete
/// providers (git today, S3/local/container later) live in `astra-workspace`.
/// Implementations must never touch user-owned state (index, branch, HEAD).
#[async_trait]
pub trait WorkspaceCheckpoint: Send + Sync {
    /// Capture `root`'s current state. Returns the provider-tagged snapshot
    /// handle (contents stay in the provider's storage, e.g. git objects).
    async fn capture(&self, root: &Path) -> Result<WorkspaceSnapshot>;

    /// Restore `root` to the captured state. Idempotent toward the snapshot
    /// state.
    async fn restore(&self, root: &Path, snapshot: &WorkspaceSnapshot) -> Result<()>;

    /// Human-readable diff summary for diagnostics / future "only show the
    /// restore button when something changed" UX (Zed behavior study).
    /// v1 default: unsupported.
    async fn diff_summary(
        &self,
        root: &Path,
        a: &WorkspaceSnapshot,
        b: &WorkspaceSnapshot,
    ) -> Result<String> {
        let _ = (root, a, b);
        Err(Error::Other("workspace diff unsupported".into()))
    }
}

#[derive(Debug, Default)]
struct InMemoryCheckpoints {
    records: Vec<CheckpointRecord>,
}

/// In-memory `CheckpointStore` (contract baseline; the sqlite implementation
/// must satisfy the same suite — `checkpoint_store_suite`).
#[derive(Debug, Default)]
pub struct InMemoryCheckpointStore {
    records: Mutex<InMemoryCheckpoints>,
}

impl InMemoryCheckpointStore {
    pub fn new() -> Self {
        Self::default()
    }
}

#[async_trait]
impl CheckpointStore for InMemoryCheckpointStore {
    async fn create(&self, mut record: CheckpointRecord) -> Result<CheckpointRecord> {
        if record.id.is_empty() {
            record.id = generate_checkpoint_id();
        }
        let mut guard = self
            .records
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let records = &mut guard.records;
        if records.iter().any(|r| r.id == record.id) {
            return Err(Error::Other(format!(
                "checkpoint already exists: {}",
                record.id
            )));
        }
        record.created_at = unix_millis_now();
        record.state = CheckpointState::Created;
        record.deleted_at = None;
        records.push(record.clone());
        Ok(record)
    }

    async fn get(&self, id: &CheckpointId) -> Result<Option<CheckpointRecord>> {
        let guard = self
            .records
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let records = &guard.records;
        Ok(records.iter().find(|r| &r.id == id).cloned())
    }

    async fn set_state(&self, id: &CheckpointId, state: CheckpointState) -> Result<()> {
        let mut guard = self
            .records
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let records = &mut guard.records;
        let record = records
            .iter_mut()
            .find(|r| &r.id == id)
            .ok_or_else(|| Error::NotFound(format!("checkpoint: {id}")))?;
        record.state = state;
        Ok(())
    }

    async fn list(&self, thread_id: &ThreadId) -> Result<Vec<CheckpointRecord>> {
        let guard = self
            .records
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let records = &guard.records;
        let mut listed: Vec<CheckpointRecord> = records
            .iter()
            .filter(|r| &r.thread_id == thread_id && r.deleted_at.is_none())
            .cloned()
            .collect();
        listed.sort_by(|a, b| a.created_at.cmp(&b.created_at).then(a.id.cmp(&b.id)));
        Ok(listed)
    }

    async fn delete(&self, id: &CheckpointId) -> Result<()> {
        let mut guard = self
            .records
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let records = &mut guard.records;
        if let Some(record) = records.iter_mut().find(|r| &r.id == id) {
            if record.deleted_at.is_none() {
                record.deleted_at = Some(unix_millis_now());
            }
        }
        Ok(())
    }

    async fn delete_thread(&self, thread_id: &ThreadId) -> Result<()> {
        let mut guard = self
            .records
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let records = &mut guard.records;
        let now = unix_millis_now();
        for record in records.iter_mut() {
            if &record.thread_id == thread_id && record.deleted_at.is_none() {
                record.deleted_at = Some(now);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::checkpoint_store_suite as suite;

    fn record(thread_id: &str) -> CheckpointRecord {
        CheckpointRecord {
            id: String::new(),
            thread_id: thread_id.to_owned(),
            kind: CheckpointKind::Manual,
            state: CheckpointState::Created,
            thread_seq: 0,
            workspace: None,
            artifacts: Vec::new(),
            parent_id: None,
            prompt_hash: None,
            created_at: 0,
            deleted_at: None,
        }
    }

    #[tokio::test]
    async fn create_forces_defaults_and_generates_id() {
        let store = InMemoryCheckpointStore::new();
        let mut rec = record("t1");
        rec.state = CheckpointState::Failed; // must be forced back
        rec.created_at = 1; // must be overwritten
        let created = store.create(rec).await.unwrap();
        assert!(created.id.starts_with("ckpt_"));
        assert_eq!(created.state, CheckpointState::Created);
        assert!(created.created_at > 0);
    }

    #[test]
    fn workspace_snapshot_json_roundtrip() {
        let snap = WorkspaceSnapshot::Git {
            version: 1,
            commit: "abc123".into(),
            root: "/tmp/proj".into(),
        };
        let json = serde_json::to_string(&snap).unwrap();
        assert!(json.contains("\"provider\":\"git\""));
        assert!(json.contains("\"version\":1"));
        let back: WorkspaceSnapshot = serde_json::from_str(&json).unwrap();
        assert_eq!(back, snap);
    }

    #[test]
    fn kind_and_state_serialize_snake_case() {
        assert_eq!(
            serde_json::to_value(CheckpointKind::BeforeTurn).unwrap(),
            serde_json::Value::String("before_turn".into())
        );
        assert_eq!(
            serde_json::to_value(CheckpointState::Restoring).unwrap(),
            serde_json::Value::String("restoring".into())
        );
    }

    // MemoryStore is the contract baseline: every test is a one-line wrapper
    // around the shared suite scenario (sqlite runs the same scenarios —
    // see astra-store-sqlite). Scenario bodies live in checkpoint_store_suite.
    fn fresh() -> std::sync::Arc<dyn CheckpointStore> {
        std::sync::Arc::new(InMemoryCheckpointStore::new())
    }

    #[tokio::test]
    async fn suite_create_generates_id_and_timestamps() {
        suite::create_generates_id_and_timestamps(fresh()).await;
    }

    #[tokio::test]
    async fn suite_create_with_custom_id_and_duplicate_rejected() {
        suite::create_with_custom_id_and_duplicate_rejected(fresh()).await;
    }

    #[tokio::test]
    async fn suite_get_missing_returns_none() {
        suite::get_missing_returns_none(fresh()).await;
    }

    #[tokio::test]
    async fn suite_get_returns_soft_deleted() {
        suite::get_returns_soft_deleted(fresh()).await;
    }

    #[tokio::test]
    async fn suite_set_state_transitions_and_missing_not_found() {
        suite::set_state_transitions_and_missing_not_found(fresh()).await;
    }

    #[tokio::test]
    async fn suite_list_orders_and_excludes_deleted() {
        suite::list_orders_and_excludes_deleted(fresh()).await;
    }

    #[tokio::test]
    async fn suite_delete_is_soft_and_idempotent() {
        suite::delete_is_soft_and_idempotent(fresh()).await;
    }

    #[tokio::test]
    async fn suite_delete_thread_isolates_and_idempotent() {
        suite::delete_thread_isolates_and_idempotent(fresh()).await;
    }
}
