//! Checkpoint orchestration.
//!
//! The restore protocol is a **Recovery Boundary** implementation, not a
//! snapshot machine: it rewinds a durable history anchor and reconciles
//! reversible resources. It never stores or restores running state.
//!
//! These are module functions over `&Thread` (not a standalone Coordinator
//! object): cancel token, execution lock, admission gate and generation fence
//! are Thread-private state, and the frozen promotion trigger is the
//! appearance of a second recovery target (Workflow/Task) — then this module
//! is mechanically lifted into a `CheckpointCoordinator` with a generalized
//! `owner_id`.
//!
//! Restore protocol order is FROZEN; every step is idempotent
//! toward the target state, so retrying a failed restore to the same
//! checkpoint is safe:
//!
//! ```text
//! Step 0    fetch record (missing / soft-deleted / thread mismatch → NotFound)
//! Step 0.5  CheckpointStore::set_state(Restoring)
//! Step 1    CancellationToken.cancel      — the active Run starts converging
//! Step 2    restoring flag                  — admission gate: no new send
//! Step 3    await execution lock            — Run truly finished (write-through included)
//! Step 4    run_generation += 1 + Idle      — deep defense: bypassing write paths rejected
//! Step 5    rewind_messages_to + memory rebuild from the store
//! Step 6    workspace restore (None → skip; snapshot without provider → error)
//! Step 7    artifact reconcile report (read-only, never rewrites files)
//! Step 8    set_state(Restored) + CheckpointRestored event
//! ```
//!
//! The three-layer guard (flag + lock + generation fence) is what makes the
//! "old Run's late write-through resurrects rewound messages" disaster
//! impossible: write-through runs inside the execution lock, so it lands
//! strictly before the rewind and is then deleted by it; anything queued
//! behind the restore starts from the rebuilt memory and the reset watermark.

use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::Ordering;
use std::sync::Arc;

use serde::Serialize;
use tokio::sync::mpsc;

use astra_events::{Envelope, RunEvent};

use astra_error::{Error, Result};

use crate::artifact_registry::ArtifactRecord;
#[cfg(test)]
use crate::checkpoint::WorkspaceSnapshot;
use crate::checkpoint::{
    generate_checkpoint_id, CheckpointArtifactRef, CheckpointId, CheckpointKind, CheckpointRecord,
    CheckpointState, CheckpointStore, WorkspaceCheckpoint,
};
use crate::thread::Thread;

/// Why a snapshot artifact reference ended up where it did after restore.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ArtifactReconcileStatus {
    /// `in_workspace = true`: the path's content is restored by the workspace
    /// snapshot (git) — the single content authority inside the project root.
    /// Version drift on the record does not matter for content.
    CoveredByWorkspace,
    /// Outside the workspace and still the latest record: v1 cannot restore
    /// the content (registry is provenance-only) — manual attention required.
    ManualAttention,
    /// A newer record version exists for the same artifact key — the content
    /// was very likely overwritten after the checkpoint.
    OverwrittenAfterCheckpoint,
    /// The record itself is gone (thread artifacts wiped via `delete_thread`).
    RecordMissing,
}

/// One audit entry per snapshot artifact reference.
#[derive(Debug, Clone, Serialize)]
pub struct ArtifactReconcileEntry {
    pub record_id: String,
    pub artifact_key: String,
    pub snapshot_version: u32,
    pub status: ArtifactReconcileStatus,
}

/// Result of a successful restore.
#[derive(Debug, Clone, Serialize)]
pub struct RestoreReport {
    pub checkpoint_id: CheckpointId,
    /// The anchor the conversation was rewound to (0 = empty thread).
    pub thread_seq: u64,
    /// Whether the workspace snapshot was actually restored (false = skipped).
    pub workspace_restored: bool,
    pub artifact_report: Vec<ArtifactReconcileEntry>,
}

/// Whether `location` falls inside the project root. Artifact locations are recorded relative to the project root
///  — a relative location is in-workspace by construction;
/// absolute locations are containment-checked.
fn location_in_workspace(location: &str, root: Option<&Path>) -> bool {
    let Some(root) = root else {
        return false;
    };
    let path = Path::new(location);
    // "/etc/hosts" 这类 POSIX 根锚定路径在 Windows 上 is_absolute==false
    // （缺盘符），但语义上绝不在项目内，同样要走容器校验
    if path.is_absolute() || path.has_root() {
        crate::permissions::ensure_within_root(root, path).is_ok()
    } else {
        true
    }
}

/// Latest record per artifact_key (list is created_at ascending; last wins).
fn latest_per_key(records: &[ArtifactRecord]) -> HashMap<&str, &ArtifactRecord> {
    let mut latest = HashMap::new();
    for record in records {
        latest.insert(record.artifact_key.as_str(), record);
    }
    latest
}

/// Snapshot the thread's current artifact state as provenance-only refs.
/// Registry failure must not block node marking — same isolation
/// philosophy as workspace capture: warn and continue without refs.
async fn collect_artifact_refs(thread: &Thread, tid: &str) -> Vec<CheckpointArtifactRef> {
    let Some(registry) = &thread.config.artifact_registry else {
        return Vec::new();
    };
    match registry.list(&tid.to_owned()).await {
        Ok(records) => {
            let root = thread.config.project_root.as_deref();
            let latest = latest_per_key(&records);
            // Deterministic order: first occurrence of each key in the
            // ascending list (insertion order of the registry).
            let mut seen = Vec::new();
            for record in &records {
                if !seen.contains(&record.artifact_key) {
                    seen.push(record.artifact_key.clone());
                }
            }
            seen.iter()
                .filter_map(|key| {
                    let record = latest.get(key.as_str())?;
                    Some(CheckpointArtifactRef {
                        record_id: record.id.clone(),
                        artifact_key: record.artifact_key.clone(),
                        version: record.version,
                        location: record.location.clone(),
                        in_workspace: location_in_workspace(&record.location, root),
                    })
                })
                .collect()
        }
        Err(error) => {
            tracing::warn!(
                thread_id = %tid,
                error = %error,
                "artifact snapshot unavailable; checkpoint records cursor only"
            );
            Vec::new()
        }
    }
}

async fn emit(
    events: &Option<mpsc::Sender<Envelope>>,
    thread: &Thread,
    event: RunEvent,
    run_id: &str,
) {
    let Some(tx) = events else { return };
    let envelope = event.with_meta(&thread.config.session_id, run_id, 1);
    if let Err(error) = tx.send(envelope).await {
        tracing::warn!(
            run_id = %run_id,
            error = %error,
            "checkpoint event receiver gone; event dropped"
        );
    }
}

fn kind_as_tag(kind: CheckpointKind) -> String {
    match serde_json::to_value(kind) {
        Ok(serde_json::Value::String(tag)) => tag,
        _ => unreachable!("CheckpointKind is a string-only serde enum"),
    }
}

/// Create a checkpoint: anchor the last **persisted**
/// message seq, capture the workspace best-effort, snapshot artifact
/// provenance, persist the record, emit `CheckpointCreated`.
pub(crate) async fn create_checkpoint(
    thread: &Thread,
    checkpoints: Arc<dyn CheckpointStore>,
    workspace: Option<Arc<dyn WorkspaceCheckpoint>>,
    kind: CheckpointKind,
    parent_id: Option<CheckpointId>,
    events: Option<mpsc::Sender<Envelope>>,
) -> Result<CheckpointRecord> {
    let Some(tid) = thread.thread_id.clone() else {
        return Err(Error::Other(
            "store-less thread has no cursor to anchor; checkpoints require persistence".into(),
        ));
    };
    if thread.deleted.load(Ordering::SeqCst) {
        return Err(Error::NotFound(format!(
            "thread deleted: {}",
            thread.config.session_id
        )));
    }

    // Serialize with runs: the cursor must be the last PERSISTED seq read
    // from the store — never the in-memory length (a mid-Run snapshot would
    // anchor above the durable history and strand the un-persisted suffix
    // above the recovery boundary).
    let cursor = {
        let _execution = thread.execution.lock().await;
        let store = thread
            .store
            .as_ref()
            .ok_or_else(|| Error::Other("thread store closed".into()))?;
        let records = store.messages(&tid).await?;
        records.last().map(|m| m.seq).unwrap_or(0)
    };

    // Workspace capture is best-effort: failure must not block
    // node marking — the cursor alone is already a valid recovery anchor.
    let workspace_snapshot = match (workspace, &thread.config.project_root) {
        (Some(provider), Some(root)) => match provider.capture(root).await {
            Ok(snapshot) => Some(snapshot),
            Err(error) => {
                tracing::warn!(
                    thread_id = %tid,
                    error = %error,
                    "workspace capture failed; checkpoint records cursor only"
                );
                None
            }
        },
        _ => None,
    };

    let artifacts = collect_artifact_refs(thread, &tid).await;

    let record = checkpoints
        .create(CheckpointRecord {
            id: generate_checkpoint_id(),
            thread_id: tid.clone(),
            kind,
            state: CheckpointState::Created,
            thread_seq: cursor,
            workspace: workspace_snapshot,
            artifacts,
            parent_id,
            prompt_hash: None,
            created_at: 0,
            deleted_at: None,
        })
        .await?;

    emit(
        &events,
        thread,
        RunEvent::CheckpointCreated {
            checkpoint_id: record.id.clone(),
            thread_id: tid,
            kind: kind_as_tag(kind),
            thread_seq: record.thread_seq,
        },
        &record.id,
    )
    .await;
    Ok(record)
}

/// Restore to a checkpoint. See module docs.
pub(crate) async fn restore_checkpoint(
    thread: &Thread,
    checkpoints: Arc<dyn CheckpointStore>,
    checkpoint_id: &CheckpointId,
    workspace: Option<Arc<dyn WorkspaceCheckpoint>>,
    events: Option<mpsc::Sender<Envelope>>,
) -> Result<RestoreReport> {
    // Step 0 — the record must be visible, not soft-deleted, and belong to
    // this thread. Deleted threads have no recoverable future.
    if thread.deleted.load(Ordering::SeqCst) {
        return Err(Error::NotFound(format!(
            "thread deleted: {}",
            thread.config.session_id
        )));
    }
    let Some(tid) = thread.thread_id.clone() else {
        return Err(Error::Other("store-less thread has no checkpoints".into()));
    };
    let record = checkpoints
        .get(checkpoint_id)
        .await?
        .ok_or_else(|| Error::NotFound(format!("checkpoint: {checkpoint_id}")))?;
    if record.deleted_at.is_some() || record.thread_id != tid {
        return Err(Error::NotFound(format!("checkpoint: {checkpoint_id}")));
    }

    // Step 0.5 — audit state before any side effect (Failed → Restoring
    // retries are legal; repeated restores stay Restored at the end).
    checkpoints
        .set_state(checkpoint_id, CheckpointState::Restoring)
        .await?;

    // Step 2 first (before cancel): the admission gate must be shut before
    // the active Run even starts converging, so no send can slip in between.
    thread.restoring.store(true, Ordering::SeqCst);

    let result = restore_inner(thread, &checkpoints, &record, workspace.as_ref()).await;

    thread.restoring.store(false, Ordering::SeqCst);

    match result {
        Ok(report) => {
            // Step 8 — terminal audit state + host event.
            checkpoints
                .set_state(checkpoint_id, CheckpointState::Restored)
                .await?;
            emit(
                &events,
                thread,
                RunEvent::CheckpointRestored {
                    checkpoint_id: checkpoint_id.clone(),
                    thread_id: tid,
                },
                checkpoint_id,
            )
            .await;
            Ok(report)
        }
        Err(error) => {
            // State answers "why did the workspace not restore" without log
            // archaeology.
            let _ = checkpoints
                .set_state(checkpoint_id, CheckpointState::Failed)
                .await;
            Err(error)
        }
    }
}

/// Steps 1–7. Split from `restore_checkpoint` so the flag cleanup around it
/// stays unconditional (any error path must release the admission gate).
async fn restore_inner(
    thread: &Thread,
    checkpoints: &Arc<dyn CheckpointStore>,
    record: &CheckpointRecord,
    workspace: Option<&Arc<dyn WorkspaceCheckpoint>>,
) -> Result<RestoreReport> {
    // Steps 1–5 — cancel the active Run, wait for it to converge, fence the
    // generation, then rewind the conversation to the anchor and rebuild the
    // in-memory source of truth from the store (shared with the host rewind
    // flow via `Thread::rewind_to`).
    thread.rewind_to(record.thread_seq).await?;

    // Step 6 — workspace restore (idempotent). `None` snapshot = chat-only
    // thread or capture failed at create time: skip. A snapshot
    // WITHOUT a provider is a hard error — refuse to silently ignore a
    // declared recovery resource.
    let mut workspace_restored = false;
    if let Some(snapshot) = &record.workspace {
        let provider = workspace.ok_or_else(|| {
            Error::Other(
                "checkpoint carries a workspace snapshot but no workspace provider is configured"
                    .into(),
            )
        })?;
        let root = thread.config.project_root.as_ref().ok_or_else(|| {
            Error::Other(
                "checkpoint carries a workspace snapshot but the thread has no project root".into(),
            )
        })?;
        provider.restore(root, snapshot).await?;
        workspace_restored = true;
    }

    // Step 7 — artifact reconcile report (read-only, never rewrites files).
    let artifact_report = reconcile_artifacts(thread, record).await;

    let _ = checkpoints;
    Ok(RestoreReport {
        checkpoint_id: record.id.clone(),
        thread_seq: record.thread_seq,
        workspace_restored,
        artifact_report,
    })
}

/// Reconcile the snapshot's artifact references against the current registry.
/// The registry is provenance-only and append-only — restore never
/// calls back into it for writes; the report only annotates.
async fn reconcile_artifacts(
    thread: &Thread,
    record: &CheckpointRecord,
) -> Vec<ArtifactReconcileEntry> {
    if record.artifacts.is_empty() {
        return Vec::new();
    }
    let Some(registry) = &thread.config.artifact_registry else {
        // Snapshot references exist but nothing to compare against — report
        // them as manual attention rather than silently dropping the audit.
        return record
            .artifacts
            .iter()
            .map(|r| ArtifactReconcileEntry {
                record_id: r.record_id.clone(),
                artifact_key: r.artifact_key.clone(),
                snapshot_version: r.version,
                status: ArtifactReconcileStatus::ManualAttention,
            })
            .collect();
    };
    let current = match registry.list(&record.thread_id).await {
        Ok(records) => records,
        Err(error) => {
            tracing::warn!(
                thread_id = %record.thread_id,
                error = %error,
                "artifact reconcile unavailable; reporting manual attention"
            );
            return record
                .artifacts
                .iter()
                .map(|r| ArtifactReconcileEntry {
                    record_id: r.record_id.clone(),
                    artifact_key: r.artifact_key.clone(),
                    snapshot_version: r.version,
                    status: ArtifactReconcileStatus::ManualAttention,
                })
                .collect();
        }
    };
    let live_ids: std::collections::HashSet<&str> = current.iter().map(|r| r.id.as_str()).collect();
    let latest = latest_per_key(&current);
    record
        .artifacts
        .iter()
        .map(|r| {
            let status = if !live_ids.contains(r.record_id.as_str()) {
                ArtifactReconcileStatus::RecordMissing
            } else if r.in_workspace {
                // Content authority is the workspace git restore regardless
                // of version drift.
                ArtifactReconcileStatus::CoveredByWorkspace
            } else if latest
                .get(r.artifact_key.as_str())
                .is_some_and(|rec| rec.version > r.version)
            {
                ArtifactReconcileStatus::OverwrittenAfterCheckpoint
            } else {
                ArtifactReconcileStatus::ManualAttention
            };
            ArtifactReconcileEntry {
                record_id: r.record_id.clone(),
                artifact_key: r.artifact_key.clone(),
                snapshot_version: r.version,
                status,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::artifact_registry::ArtifactRegistry;
    use crate::checkpoint::InMemoryCheckpointStore;
    use crate::test_support::{text_turn, wait_until, MockBackend};
    use crate::thread::{ThreadConfig, ThreadState};
    use crate::thread_store::{InMemoryThreadStore, ThreadStore};
    use astra_model::{Delta, ModelBackend};
    use astra_permission::{AutoBridge, Decision, ToolPolicy};
    use astra_tools::tool::ToolRegistry;
    use async_trait::async_trait;
    use std::sync::atomic::AtomicUsize;
    use std::time::Duration;

    fn deny_policy() -> ToolPolicy {
        ToolPolicy {
            allowed_readonly: vec![],
            confirm_tools: vec![],
        }
    }

    /// Persisted thread with `turns` prepared on the backend.
    async fn make_thread(
        turns: Vec<Vec<Delta>>,
        project_root: Option<std::path::PathBuf>,
    ) -> Thread {
        let backend: Arc<dyn ModelBackend> = Arc::new(MockBackend::new(turns));
        let mut config = ThreadConfig::new("t1", "系统提示");
        config.policy = deny_policy();
        config.project_root = project_root;
        Thread::create(
            Arc::new(InMemoryThreadStore::new()),
            config,
            backend,
            ToolRegistry::new(),
            Arc::new(AutoBridge(Decision::Allow)),
        )
        .await
        .unwrap()
    }

    async fn send_and_settle(thread: &Thread, text: &str) {
        let (tx, mut rx) = mpsc::channel(4096);
        let _handle = thread.send(text, tx);
        while rx.recv().await.is_some() {}
        wait_until(|| thread.history_len().is_multiple_of(2), "Run settled").await;
    }

    fn manual() -> Arc<dyn WorkspaceCheckpoint> {
        Arc::new(FailingWorkspace)
    }

    /// Workspace provider that always fails.
    struct FailingWorkspace;
    #[async_trait]
    impl WorkspaceCheckpoint for FailingWorkspace {
        async fn capture(&self, _root: &Path) -> Result<WorkspaceSnapshot> {
            Err(Error::Other("not a git repository".into()))
        }
        async fn restore(&self, _root: &Path, _snapshot: &WorkspaceSnapshot) -> Result<()> {
            Err(Error::Other("not a git repository".into()))
        }
    }

    /// Workspace provider whose restore flips a flag (restore-path testable
    /// without git). Capture fails like a non-git directory.
    struct RestoreOnlyWorkspace {
        restored: AtomicUsize,
    }
    #[async_trait]
    impl WorkspaceCheckpoint for RestoreOnlyWorkspace {
        async fn capture(&self, _root: &Path) -> Result<WorkspaceSnapshot> {
            Err(Error::Other("capture disabled".into()))
        }
        async fn restore(&self, _root: &Path, snapshot: &WorkspaceSnapshot) -> Result<()> {
            assert!(matches!(snapshot, WorkspaceSnapshot::Git { .. }));
            self.restored.fetch_add(1, Ordering::SeqCst);
            Ok(())
        }
    }

    #[tokio::test]
    async fn create_checkpoint_anchors_persisted_cursor_and_emits_event() {
        let thread = make_thread(vec![text_turn("答一"), text_turn("答二")], None).await;
        let checkpoints = Arc::new(InMemoryCheckpointStore::new());
        let (event_tx, mut event_rx) = mpsc::channel(16);

        // Empty thread: cursor 0.
        let cp0 = thread
            .create_checkpoint(
                checkpoints.clone(),
                None,
                CheckpointKind::Manual,
                None,
                Some(event_tx.clone()),
            )
            .await
            .unwrap();
        assert_eq!(cp0.thread_seq, 0);
        assert_eq!(cp0.state, CheckpointState::Created);

        send_and_settle(&thread, "问一").await;
        let cp1 = thread
            .create_checkpoint(
                checkpoints.clone(),
                None,
                CheckpointKind::BeforeTurn,
                Some(cp0.id.clone()),
                Some(event_tx),
            )
            .await
            .unwrap();
        assert_eq!(cp1.thread_seq, 2, "cursor = last persisted seq");
        assert_eq!(cp1.parent_id.as_deref(), Some(cp0.id.as_str()));

        let mut kinds = Vec::new();
        while let Ok(env) = event_rx.try_recv() {
            kinds.push((env.run_id, env.sequence));
        }
        assert_eq!(kinds.len(), 2, "one CheckpointCreated per create");
        assert!(kinds
            .iter()
            .all(|(run_id, seq)| seq == &1 && run_id.starts_with("ckpt_")));
    }

    #[tokio::test]
    async fn restore_rewinds_thread_and_rebuilds_memory_from_store() {
        let thread = make_thread(vec![text_turn("答一"), text_turn("答二")], None).await;
        let checkpoints = Arc::new(InMemoryCheckpointStore::new());

        send_and_settle(&thread, "问一").await;
        let cp = thread
            .create_checkpoint(
                checkpoints.clone(),
                None,
                CheckpointKind::Manual,
                None,
                None,
            )
            .await
            .unwrap();
        send_and_settle(&thread, "问二").await;
        assert_eq!(thread.history_len(), 4);

        let (event_tx, mut event_rx) = mpsc::channel(16);
        let report = thread
            .restore_checkpoint(checkpoints.clone(), &cp.id, None, Some(event_tx))
            .await
            .unwrap();
        assert_eq!(report.thread_seq, 2);
        assert!(!report.workspace_restored);
        assert_eq!(thread.history_len(), 2, "conversation back to the anchor");
        let memory = thread.messages();
        assert_eq!(memory.len(), 2);
        // Rewound to seq 2 = [user 问一, assistant 答一]: the anchor kept the
        // full turn, the second turn is gone.
        assert!(matches!(
            memory.last().unwrap().role,
            astra_model::Role::Assistant
        ));

        // Lifecycle state settled to Idle by the restore (Step 4).
        assert!(thread.state() == ThreadState::Idle);

        // New sends continue from the rewound conversation.
        send_and_settle(&thread, "问三").await;
        assert_eq!(thread.history_len(), 4);

        let created = checkpoints.get(&cp.id).await.unwrap().unwrap();
        assert_eq!(created.state, CheckpointState::Restored);

        let mut events = Vec::new();
        while let Ok(env) = event_rx.try_recv() {
            events.push(env.event);
        }
        assert!(matches!(
            events.as_slice(),
            [RunEvent::CheckpointRestored { .. }]
        ));
    }

    #[tokio::test]
    async fn restore_twice_safe() {
        let thread = make_thread(vec![text_turn("答一"), text_turn("答二")], None).await;
        let checkpoints = Arc::new(InMemoryCheckpointStore::new());
        send_and_settle(&thread, "问一").await;
        let cp = thread
            .create_checkpoint(
                checkpoints.clone(),
                None,
                CheckpointKind::Manual,
                None,
                None,
            )
            .await
            .unwrap();
        send_and_settle(&thread, "问二").await;

        thread
            .restore_checkpoint(checkpoints.clone(), &cp.id, None, None)
            .await
            .unwrap();
        thread
            .restore_checkpoint(checkpoints.clone(), &cp.id, None, None)
            .await
            .unwrap();
        assert_eq!(thread.history_len(), 2);
        assert_eq!(
            checkpoints.get(&cp.id).await.unwrap().unwrap().state,
            CheckpointState::Restored
        );
    }

    #[tokio::test]
    async fn restore_on_deleted_thread_rejected() {
        let thread = make_thread(vec![text_turn("答")], None).await;
        let checkpoints = Arc::new(InMemoryCheckpointStore::new());
        let cp = thread
            .create_checkpoint(
                checkpoints.clone(),
                None,
                CheckpointKind::Manual,
                None,
                None,
            )
            .await
            .unwrap();
        thread.delete().await.unwrap();

        match thread
            .restore_checkpoint(checkpoints.clone(), &cp.id, None, None)
            .await
        {
            Err(Error::NotFound(_)) => {}
            other => panic!("expected NotFound, got {other:?}"),
        }
        match thread
            .create_checkpoint(
                checkpoints.clone(),
                None,
                CheckpointKind::Manual,
                None,
                None,
            )
            .await
        {
            Err(Error::NotFound(_)) => {}
            other => panic!("expected NotFound, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn checkpoint_unreachable_after_rewind_rejected() {
        let thread = make_thread(vec![text_turn("答一"), text_turn("答二")], None).await;
        let checkpoints = Arc::new(InMemoryCheckpointStore::new());
        send_and_settle(&thread, "问一").await;
        let cp1 = thread
            .create_checkpoint(
                checkpoints.clone(),
                None,
                CheckpointKind::Manual,
                None,
                None,
            )
            .await
            .unwrap();
        send_and_settle(&thread, "问二").await;
        let cp2 = thread
            .create_checkpoint(
                checkpoints.clone(),
                None,
                CheckpointKind::Manual,
                None,
                None,
            )
            .await
            .unwrap();
        assert_eq!(cp2.thread_seq, 4);

        // Rewind to the earlier anchor: later cursor rows are gone.
        thread
            .restore_checkpoint(checkpoints.clone(), &cp1.id, None, None)
            .await
            .unwrap();
        match thread
            .restore_checkpoint(checkpoints.clone(), &cp2.id, None, None)
            .await
        {
            Err(Error::NotFound(_)) => {}
            other => panic!("stale anchor must be unreachable, got {other:?}"),
        }
        assert_eq!(
            checkpoints.get(&cp2.id).await.unwrap().unwrap().state,
            CheckpointState::Failed,
            "failed restore is auditable"
        );
    }

    #[tokio::test]
    async fn checkpoint_on_capture_failure_still_records_cursor() {
        let thread = make_thread(vec![text_turn("答")], Some(std::env::temp_dir())).await;
        let checkpoints = Arc::new(InMemoryCheckpointStore::new());
        send_and_settle(&thread, "问").await;

        let cp = thread
            .create_checkpoint(
                checkpoints.clone(),
                Some(manual()),
                CheckpointKind::Stage,
                None,
                None,
            )
            .await
            .unwrap();
        assert_eq!(cp.thread_seq, 2, "cursor recorded despite capture failure");
        assert!(cp.workspace.is_none(), "capture failure isolated");

        // Restore with a failed-provider snapshot: skip step, still succeeds.
        let report = thread
            .restore_checkpoint(checkpoints.clone(), &cp.id, Some(manual()), None)
            .await
            .unwrap();
        assert!(!report.workspace_restored);
        assert_eq!(thread.history_len(), 2);
    }

    #[tokio::test]
    async fn restore_with_snapshot_but_no_provider_is_error() {
        let thread = make_thread(vec![text_turn("答")], Some(std::env::temp_dir())).await;
        let checkpoints = Arc::new(InMemoryCheckpointStore::new());
        send_and_settle(&thread, "问").await;
        // Capture fails → workspace None → restore needs no provider.
        // For the hard-error path we need a snapshot: craft one directly.
        let mut rec = CheckpointRecord {
            id: generate_checkpoint_id(),
            thread_id: thread.thread_id().unwrap().clone(),
            kind: CheckpointKind::Manual,
            state: CheckpointState::Created,
            thread_seq: 2,
            workspace: Some(WorkspaceSnapshot::Git {
                version: 1,
                commit: "deadbeef".into(),
                root: std::env::temp_dir().to_string_lossy().into_owned(),
            }),
            artifacts: Vec::new(),
            parent_id: None,
            prompt_hash: None,
            created_at: 0,
            deleted_at: None,
        };
        rec = checkpoints.create(rec).await.unwrap();

        match thread
            .restore_checkpoint(checkpoints.clone(), &rec.id, None, None)
            .await
        {
            Err(Error::Other(msg)) => {
                assert!(msg.contains("no workspace provider"));
            }
            other => panic!("expected hard error, got {other:?}"),
        }
        assert_eq!(
            checkpoints.get(&rec.id).await.unwrap().unwrap().state,
            CheckpointState::Failed
        );
        // Memory untouched — the rewind happens before the workspace step and
        // the failure surfaced after it; the anchor state is still consistent.
        assert_eq!(thread.history_len(), 2);
    }

    #[tokio::test]
    async fn restore_restores_workspace_when_provider_configured() {
        let thread = make_thread(vec![text_turn("答")], Some(std::env::temp_dir())).await;
        let checkpoints = Arc::new(InMemoryCheckpointStore::new());
        send_and_settle(&thread, "问").await;
        let mut rec = CheckpointRecord {
            id: generate_checkpoint_id(),
            thread_id: thread.thread_id().unwrap().clone(),
            kind: CheckpointKind::Manual,
            state: CheckpointState::Created,
            thread_seq: 2,
            workspace: Some(WorkspaceSnapshot::Git {
                version: 1,
                commit: "deadbeef".into(),
                root: std::env::temp_dir().to_string_lossy().into_owned(),
            }),
            artifacts: Vec::new(),
            parent_id: None,
            prompt_hash: None,
            created_at: 0,
            deleted_at: None,
        };
        rec = checkpoints.create(rec).await.unwrap();

        let provider = Arc::new(RestoreOnlyWorkspace {
            restored: AtomicUsize::new(0),
        });
        let report = thread
            .restore_checkpoint(
                checkpoints.clone(),
                &rec.id,
                Some(provider.clone() as Arc<dyn WorkspaceCheckpoint>),
                None,
            )
            .await
            .unwrap();
        assert!(report.workspace_restored);
        assert_eq!(provider.restored.load(Ordering::SeqCst), 1);
        assert_eq!(
            checkpoints.get(&rec.id).await.unwrap().unwrap().state,
            CheckpointState::Restored
        );
    }

    /// The core race: a stale Run's late write-through must never
    /// resurrect rewound messages. The write-through is forced to happen
    /// while restore is already queued behind the execution lock; the rewind
    /// then deletes everything the stale Run persisted, and the rebuilt
    /// watermark guarantees the stale task's tail cannot re-append.
    #[tokio::test]
    async fn stale_write_through_after_restore_never_resurrects_messages() {
        /// Append-gated store: the write-through tail blocks on the gate
        /// (inside the Run task's execution-locked section).
        struct GatedStore {
            inner: InMemoryThreadStore,
            gate: Arc<tokio::sync::Mutex<()>>,
        }
        #[async_trait]
        impl ThreadStore for GatedStore {
            async fn create(
                &self,
                record: crate::thread_store::ThreadRecord,
            ) -> astra_error::Result<crate::thread_store::ThreadRecord> {
                self.inner.create(record).await
            }
            async fn get(
                &self,
                id: &String,
            ) -> astra_error::Result<Option<crate::thread_store::ThreadRecord>> {
                self.inner.get(id).await
            }
            async fn update(
                &self,
                record: crate::thread_store::ThreadRecord,
            ) -> astra_error::Result<()> {
                self.inner.update(record).await
            }
            async fn append_message(
                &self,
                thread_id: &String,
                message: astra_model::ChatMessage,
            ) -> astra_error::Result<crate::thread_store::MessageRecord> {
                let _guard = self.gate.lock().await;
                self.inner.append_message(thread_id, message).await
            }
            async fn messages(
                &self,
                thread_id: &String,
            ) -> astra_error::Result<Vec<crate::thread_store::MessageRecord>> {
                self.inner.messages(thread_id).await
            }
            async fn rewind_messages_to(
                &self,
                thread_id: &String,
                seq: u64,
            ) -> astra_error::Result<()> {
                self.inner.rewind_messages_to(thread_id, seq).await
            }
            async fn delete(&self, id: &String) -> astra_error::Result<()> {
                self.inner.delete(id).await
            }
            async fn list(
                &self,
                query: crate::thread_store::ThreadQuery,
            ) -> astra_error::Result<Vec<crate::thread_store::ThreadRecord>> {
                self.inner.list(query).await
            }
        }

        let gate = Arc::new(tokio::sync::Mutex::new(()));
        let backend: Arc<dyn ModelBackend> = Arc::new(MockBackend::new(vec![
            text_turn("答一"),
            text_turn("迟到的回答"),
        ]));
        let mut config = ThreadConfig::new("t1", "系统提示");
        config.policy = deny_policy();
        let thread = Arc::new(
            Thread::create(
                Arc::new(GatedStore {
                    inner: InMemoryThreadStore::new(),
                    gate: Arc::clone(&gate),
                }),
                config,
                backend,
                ToolRegistry::new(),
                Arc::new(AutoBridge(Decision::Allow)),
            )
            .await
            .unwrap(),
        );
        let tid = thread.thread_id().unwrap().clone();
        let checkpoints = Arc::new(InMemoryCheckpointStore::new());

        // Turn 1 completes and flushes (gate free); anchor at seq 2.
        send_and_settle(&thread, "问一").await;
        let cp = thread
            .create_checkpoint(
                checkpoints.clone(),
                None,
                CheckpointKind::Manual,
                None,
                None,
            )
            .await
            .unwrap();
        assert_eq!(cp.thread_seq, 2);

        // Freeze write-through appends, then admit Run2: memory commits, the
        // store does NOT (the tail is blocked on the gate).
        let guard = gate.lock().await;
        let (tx2, mut rx2) = mpsc::channel(4096);
        let _h2 = thread.send("问二", tx2);
        wait_until(|| thread.history_len() == 4, "Run2 memory commit").await;
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert_eq!(
            thread
                .store
                .as_ref()
                .unwrap()
                .messages(&tid)
                .await
                .unwrap()
                .len(),
            2,
            "gated append: nothing persisted yet"
        );

        // Restore starts: cancels Run2's (already-finished) model phase, then
        // queues behind Run2's execution lock — which the blocked write-through
        // tail still holds.
        let checkpoints_for_restore = Arc::clone(&checkpoints);
        let cp_id = cp.id.clone();
        let restore_task = tokio::spawn({
            let thread = Arc::clone(&thread);
            async move {
                thread
                    .restore_checkpoint(checkpoints_for_restore, &cp_id, None, None)
                    .await
            }
        });
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(
            !restore_task.is_finished(),
            "restore waits for the stale tail"
        );

        // Admission gate: a send during restore is rejected (Step 2 flag).
        let (tx3, _rx3) = mpsc::channel(4096);
        assert!(thread.try_send("太迟了", tx3).is_err());

        // Release the gate: Run2's stale write-through lands (seq 3, 4), the
        // execution lock is released, restore rewinds those messages away.
        drop(guard);
        while rx2.recv().await.is_some() {}
        let report = restore_task.await.unwrap().unwrap();
        assert_eq!(report.thread_seq, 2);
        assert_eq!(thread.history_len(), 2, "memory rebuilt from the store");

        let stored = thread.store.as_ref().unwrap().messages(&tid).await.unwrap();
        assert_eq!(
            stored.len(),
            2,
            "stale write-through was rewound, not resurrected"
        );
        assert_eq!(stored.last().unwrap().seq, 2);

        // A fresh send works after restore and persists normally; seq never
        // reuses the rewound numbers.
        send_and_settle(&thread, "问三").await;
        let stored = thread.store.as_ref().unwrap().messages(&tid).await.unwrap();
        assert_eq!(stored.len(), 4);
        // seq high-water survived the rewind: the fresh turn got 5, 6 —
        // the rewound numbers (3, 4) are never reused.
        assert_eq!(stored.last().unwrap().seq, 6, "seq never reused");
    }

    #[tokio::test]
    async fn artifact_reconcile_reports_coverage_classes() {
        // Registry injected via config so create_checkpoint captures refs.
        let registry = Arc::new(crate::artifact_registry::InMemoryArtifactRegistry::new());
        let backend: Arc<dyn ModelBackend> = Arc::new(MockBackend::new(vec![text_turn("答")]));
        let mut config = ThreadConfig::new("t1", "系统提示");
        config.policy = deny_policy();
        config.project_root = Some(std::env::temp_dir());
        config.artifact_registry =
            Some(registry.clone() as Arc<dyn crate::artifact_registry::ArtifactRegistry>);
        let thread = Thread::create(
            Arc::new(InMemoryThreadStore::new()),
            config,
            backend,
            ToolRegistry::new(),
            Arc::new(AutoBridge(Decision::Allow)),
        )
        .await
        .unwrap();
        send_and_settle(&thread, "问").await;
        let tid = thread.thread_id().unwrap().clone();
        let checkpoints = Arc::new(InMemoryCheckpointStore::new());

        let record_artifact = |id: &str, location: String| astra_events::Artifact {
            id: id.into(),
            kind: astra_events::ArtifactKind::Document,
            location,
            metadata: serde_json::json!({}),
            preview: None,
        };

        // Same key twice → latest wins; relative location → in workspace.
        registry
            .record(&tid, record_artifact("art_1", "out/report.docx".into()))
            .await
            .unwrap();
        registry
            .record(&tid, record_artifact("art_2", "out/report.docx".into()))
            .await
            .unwrap();
        // Absolute location outside the root → NOT covered by the workspace.
        registry
            .record(&tid, record_artifact("art_3", "/etc/hosts".into()))
            .await
            .unwrap();

        let cp = thread
            .create_checkpoint(
                checkpoints.clone(),
                None,
                CheckpointKind::Manual,
                None,
                None,
            )
            .await
            .unwrap();
        assert_eq!(cp.artifacts.len(), 2, "latest per key");
        let refs: Vec<(&str, bool, u32)> = cp
            .artifacts
            .iter()
            .map(|r| (r.record_id.as_str(), r.in_workspace, r.version))
            .collect();
        assert!(refs.contains(&("art_2", true, 2)));
        assert!(refs.contains(&("art_3", false, 1)));

        // Drift AFTER the checkpoint: art_3 gets a newer version.
        registry
            .record(&tid, record_artifact("art_4", "/etc/hosts".into()))
            .await
            .unwrap();

        let report = thread
            .restore_checkpoint(checkpoints.clone(), &cp.id, None, None)
            .await
            .unwrap();
        assert_eq!(report.artifact_report.len(), 2);
        let by_id: HashMap<&str, ArtifactReconcileStatus> = report
            .artifact_report
            .iter()
            .map(|e| (e.record_id.as_str(), e.status))
            .collect();
        // Workspace is the single content authority inside the root — version
        // drift on the record does not matter for content.
        assert_eq!(by_id["art_2"], ArtifactReconcileStatus::CoveredByWorkspace);
        // Outside root + newer version exists → overwritten after checkpoint.
        assert_eq!(
            by_id["art_3"],
            ArtifactReconcileStatus::OverwrittenAfterCheckpoint
        );
        assert_eq!(thread.history_len(), 2);
    }
}
