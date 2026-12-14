//! Artifact Registry.
//!
//! Makes tool-produced artifacts first-class citizens: a queryable, traceable
//! metadata registry. Artifacts stay location-based — the registry records
//! *that* something was produced, *where* it lives, and *which version* it
//! is; file contents never enter the registry.
//!
//! Boundary:
//! - zero event-contract change (hosts already receive artifacts via
//!   `ToolCallCompleted`)
//! - zero persisted-message-format change (artifacts never enter ChatMessage)
//! - recording failures degrade to warn and never break a Run
//!
//! Content-validity boundary: this registry is metadata-only provenance. A
//! record proves an artifact was produced at `location` at `created_at`; it
//! says nothing about what sits at that path now. There is no content
//! snapshot, no checksum verification, and no rollback facility — hosts must not treat
//! records or version chains as restorable content.

use std::sync::Mutex;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use astra_error::{Error, Result};
use astra_events::{Artifact, ArtifactKind};

use crate::thread_store::{unix_millis_now, ThreadId, UnixMillis};

/// Lifecycle state of an artifact.
/// v1 only records successful tool output, so records are born `Ready`;
/// `Creating`/`Failed` are consumed by the future extraction pipeline
/// (4.2+), `Deleted` by soft-delete (v2) — the field exists so the
/// persistence schema (4.2) never needs a migration for lifecycle support.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArtifactStatus {
    Creating,
    #[default]
    Ready,
    Failed,
    Deleted,
}

/// Persisted artifact metadata. Not the runtime `Artifact` itself — one
/// record per write occurrence, chained per artifact within a thread.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ArtifactRecord {
    /// Reuses the process-unique id minted by `Artifact::new`
    /// (`art_{millis}_{seq}`); hosts reference artifacts by this id.
    pub id: String,
    pub thread_id: ThreadId,
    /// Logical identity of the artifact within the thread (e.g.
    /// "proposal-main") — the version chain anchors here, NOT on location.
    /// v1 default: equals the location (tools don't declare logical keys
    /// yet); explicit key binding lands with the extraction pipeline (4.2+)
    /// without a schema change.
    pub artifact_key: String,
    /// astra-events shape embedded as-is (single source of truth for the
    /// artifact data shape lives in the event protocol crate).
    pub kind: ArtifactKind,
    /// Physical location as recorded at write time: path relative to the
    /// project root. Storage, not identity: later revisions of the same logical
    /// artifact may live at different paths. NOT a liveness claim — the
    /// file at this path may have been overwritten or removed since the
    /// record was written; the registry never tracks current content.
    pub location: String,
    #[serde(default, skip_serializing_if = "Value::is_null")]
    pub metadata: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preview: Option<String>,
    /// 1-based write counter for this artifact_key within the thread. NOT a content snapshot:
    /// records carry no recoverable content and are not rollback points.
    pub version: u32,
    /// Id of the previous record for the same thread + artifact_key, if any.
    pub previous_id: Option<String>,
    pub created_at: UnixMillis,
    /// Reserved: v1 never populates it — no integrity verification
    /// exists yet, so records make no content-validity claim whatsoever.
    /// Scheduled for Phase 4.2+ alongside persistence if content dedup
    /// lands.
    pub checksum: Option<String>,
    /// Recording outcome, not content validity: `Ready` means the tool
    /// output was successfully recorded at write time. It is never updated
    /// afterwards (no update path — append-only), so it carries no statement
    /// about the current state of the file at `location`.
    #[serde(default)]
    pub status: ArtifactStatus,
}

#[async_trait]
pub trait ArtifactRegistry: Send + Sync {
    /// Record one artifact occurrence; the registry maintains the version
    /// chain (latest record for the same thread + artifact_key). Duplicate
    /// ids are rejected (never silently overwritten — aligns with
    /// ThreadStore::create semantics).
    async fn record(&self, thread_id: &ThreadId, artifact: Artifact) -> Result<ArtifactRecord>;

    /// All records of a thread, `created_at` ascending (stable insertion
    /// order on ties). Hosts derive latest-per-key themselves; no
    /// filtering/pagination until a real need. Metadata only — the
    /// content at each `location` is not tracked and may have changed since
    /// recording.
    async fn list(&self, thread_id: &ThreadId) -> Result<Vec<ArtifactRecord>>;

    /// Version chain of one artifact_key, ascending. The chain is a write
    /// counter, not a set of restore points: no record carries content.
    async fn history(&self, thread_id: &ThreadId, key: &str) -> Result<Vec<ArtifactRecord>>;

    async fn get(&self, id: &str) -> Result<Option<ArtifactRecord>>;

    /// Remove every record of a thread. Idempotent (missing thread is Ok).
    async fn delete_thread(&self, thread_id: &ThreadId) -> Result<()>;
}

/// In-memory implementation (Phase 4.1). Persistence lands in 4.2 as a
/// `SqliteArtifactRegistry` inside astra-store-sqlite.
#[derive(Default)]
pub struct InMemoryArtifactRegistry {
    records: Mutex<Vec<ArtifactRecord>>,
}

impl InMemoryArtifactRegistry {
    pub fn new() -> Self {
        Self::default()
    }
}

#[async_trait]
impl ArtifactRegistry for InMemoryArtifactRegistry {
    async fn record(&self, thread_id: &ThreadId, artifact: Artifact) -> Result<ArtifactRecord> {
        let mut records = self
            .records
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if records.iter().any(|r| r.id == artifact.id) {
            return Err(Error::Other(format!(
                "duplicate artifact id: {}",
                artifact.id
            )));
        }
        // Version chain: latest record with the same thread + artifact_key.
        // v1 identity = location; the split keeps chains
        // anchored on the logical object once tools declare keys.
        let artifact_key = artifact.location.clone();
        let (version, previous_id) = records
            .iter()
            .rev()
            .find(|r| r.thread_id == *thread_id && r.artifact_key == artifact_key)
            .map(|prev| (prev.version + 1, Some(prev.id.clone())))
            .unwrap_or((1, None));
        let record = ArtifactRecord {
            id: artifact.id,
            thread_id: thread_id.clone(),
            artifact_key,
            kind: artifact.kind,
            location: artifact.location,
            metadata: artifact.metadata,
            preview: artifact.preview,
            version,
            previous_id,
            created_at: unix_millis_now(),
            checksum: None,
            status: ArtifactStatus::Ready,
        };
        records.push(record.clone());
        Ok(record)
    }

    async fn list(&self, thread_id: &ThreadId) -> Result<Vec<ArtifactRecord>> {
        let mut records: Vec<ArtifactRecord> = self
            .records
            .lock()
            .unwrap()
            .iter()
            .filter(|r| r.thread_id == *thread_id)
            .cloned()
            .collect();
        // Stable sort keeps insertion order for equal timestamps.
        records.sort_by_key(|r| r.created_at);
        Ok(records)
    }

    async fn history(&self, thread_id: &ThreadId, key: &str) -> Result<Vec<ArtifactRecord>> {
        let mut records: Vec<ArtifactRecord> = self
            .records
            .lock()
            .unwrap()
            .iter()
            .filter(|r| r.thread_id == *thread_id && r.artifact_key == key)
            .cloned()
            .collect();
        records.sort_by_key(|r| r.created_at);
        Ok(records)
    }

    async fn get(&self, id: &str) -> Result<Option<ArtifactRecord>> {
        Ok(self
            .records
            .lock()
            .unwrap()
            .iter()
            .find(|r| r.id == id)
            .cloned())
    }

    async fn delete_thread(&self, thread_id: &ThreadId) -> Result<()> {
        self.records
            .lock()
            .unwrap()
            .retain(|r| r.thread_id != *thread_id);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::artifact_registry_suite as suite;
    use std::sync::Arc;

    fn memory() -> Arc<dyn ArtifactRegistry> {
        Arc::new(InMemoryArtifactRegistry::new())
    }

    #[tokio::test]
    async fn record_builds_version_chain_per_key() {
        suite::record_builds_version_chain_per_key(memory()).await;
    }

    #[tokio::test]
    async fn threads_are_isolated() {
        suite::threads_are_isolated(memory()).await;
    }

    #[tokio::test]
    async fn list_returns_all_records_in_stable_ascending_order() {
        suite::list_returns_all_records_in_stable_ascending_order(memory()).await;
    }

    #[tokio::test]
    async fn duplicate_record_id_is_rejected() {
        suite::duplicate_record_id_is_rejected(memory()).await;
    }

    #[tokio::test]
    async fn get_finds_existing_and_returns_none_for_missing() {
        suite::get_finds_existing_and_returns_none_for_missing(memory()).await;
    }

    #[tokio::test]
    async fn delete_thread_removes_only_target_and_is_idempotent() {
        suite::delete_thread_removes_only_target_and_is_idempotent(memory()).await;
    }
}
