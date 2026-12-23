//! TaskManager tests: full lifecycle, state-machine
//! enforcement, boundedness, cancel semantics, concurrency.

use crate::backend::TaskBackend;
use crate::local_backend::LocalBackend;
use crate::manager::{StartRequest, TaskManager, TaskRecord, DEFAULT_MAX_TASKS};
use crate::store::TaskStore;
use crate::task::{Task, TaskHandle, TaskId, TaskResult, TaskSource, TaskStatus};
use astra_error::{Error, Result};
use astra_events::RunEvent;
use async_trait::async_trait;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::mpsc;

/// In-memory TaskStore for restore tests (the real one lives in
/// astra-store-sqlite; persistence is D5 write-through).
#[derive(Default)]
pub(crate) struct MemStore {
    records: tokio::sync::Mutex<Vec<TaskRecord>>,
}

#[async_trait]
impl TaskStore for MemStore {
    async fn save(&self, record: &TaskRecord) -> Result<()> {
        let mut records = self.records.lock().await;
        match records.iter_mut().find(|r| r.task.id == record.task.id) {
            Some(existing) => *existing = record.clone(),
            None => records.push(record.clone()),
        }
        Ok(())
    }

    async fn get(&self, id: &TaskId) -> Result<Option<TaskRecord>> {
        let records = self.records.lock().await;
        Ok(records.iter().find(|r| &r.task.id == id).cloned())
    }

    async fn load_all(&self) -> Result<Vec<TaskRecord>> {
        Ok(self.records.lock().await.clone())
    }
}

fn internal_req(spec: &str) -> StartRequest {
    StartRequest {
        run_id: "run_test".into(),
        source: TaskSource::Internal { name: spec.into() },
    }
}

async fn wait_terminal(mgr: &TaskManager, id: &TaskId, timeout_ms: u64) -> TaskStatus {
    let deadline = tokio::time::Instant::now() + Duration::from_millis(timeout_ms);
    loop {
        let st = mgr.refresh(id).await.expect("refresh");
        if st.is_terminal() {
            return st;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "task did not reach terminal state in time"
        );
        tokio::time::sleep(Duration::from_millis(5)).await;
    }
}

#[tokio::test]
async fn full_lifecycle_start_run_poll_completed_result() {
    let mgr =
        TaskManager::new(DEFAULT_MAX_TASKS, None).with_backend(Arc::new(LocalBackend::default()));
    let view = mgr
        .start(internal_req("sleep_20:done-text"))
        .await
        .expect("start");
    assert_eq!(view.status, TaskStatus::Running);

    let final_status = wait_terminal(&mgr, &view.id, 2000).await;
    assert_eq!(final_status, TaskStatus::Completed);

    let r = mgr.result(&view.id).await.expect("result");
    assert!(r.ok);
    assert_eq!(r.text, "done-text");
    assert!(!r.truncated);
}

#[tokio::test]
async fn backend_start_failure_lands_failed_and_keeps_record() {
    struct BoomBackend;
    #[async_trait]
    impl TaskBackend for BoomBackend {
        fn kind(&self) -> &'static str {
            "internal"
        }
        async fn start(&self, _task: &Task) -> Result<TaskHandle> {
            Err(Error::Other("boom".into()))
        }
        async fn status(&self, _h: &TaskHandle) -> Result<TaskStatus> {
            unreachable!()
        }
        async fn result(&self, _h: &TaskHandle) -> Result<TaskResult> {
            unreachable!()
        }
        async fn cancel(&self, _h: &TaskHandle) -> Result<()> {
            unreachable!()
        }
    }

    let mgr = TaskManager::new(DEFAULT_MAX_TASKS, None).with_backend(Arc::new(BoomBackend));
    let err = mgr
        .start(internal_req("sleep_1:x"))
        .await
        .expect_err("must fail");
    assert!(err.to_string().contains("boom"));

    // Record kept for observability, status Failed, failure reason cached.
    let list = mgr.list().await;
    assert_eq!(list.len(), 1);
    assert_eq!(list[0].status, TaskStatus::Failed);
    let id = list[0].id.clone();
    let r = mgr.result(&id).await.expect("cached failure reason");
    assert!(!r.ok);
    assert!(r.text.contains("boom"));
}

#[tokio::test]
async fn injected_failure_reaches_failed_with_reason() {
    let mgr =
        TaskManager::new(DEFAULT_MAX_TASKS, None).with_backend(Arc::new(LocalBackend::default()));
    let view = mgr
        .start(internal_req("sleep_10:fail:exploded"))
        .await
        .expect("start");
    let final_status = wait_terminal(&mgr, &view.id, 2000).await;
    assert_eq!(final_status, TaskStatus::Failed);
    let r = mgr.result(&view.id).await.expect("result");
    assert!(!r.ok);
    assert_eq!(r.text, "exploded");
}

#[tokio::test]
async fn cancel_running_then_terminal_rejects() {
    let mgr =
        TaskManager::new(DEFAULT_MAX_TASKS, None).with_backend(Arc::new(LocalBackend::default()));
    let view = mgr
        .start(internal_req("sleep_10000:x"))
        .await
        .expect("start");
    mgr.cancel(&view.id).await.expect("cancel");

    // Terminal now: refresh is a no-op (no backend round trip), cancel rejects.
    assert_eq!(
        mgr.status(&view.id).await.expect("status"),
        TaskStatus::Cancelled
    );
    let err = mgr
        .cancel(&view.id)
        .await
        .expect_err("second cancel must fail");
    assert!(err.to_string().contains("is terminal"));
}

#[tokio::test]
async fn cancel_wins_race_over_worker_completion() {
    let mgr =
        TaskManager::new(DEFAULT_MAX_TASKS, None).with_backend(Arc::new(LocalBackend::default()));
    let view = mgr
        .start(internal_req("sleep_10000:late"))
        .await
        .expect("start");
    mgr.cancel(&view.id).await.expect("cancel");
    // Worker wakes later and must NOT overwrite Cancelled.
    tokio::time::sleep(Duration::from_millis(50)).await;
    assert_eq!(
        mgr.refresh(&view.id).await.expect("refresh"),
        TaskStatus::Cancelled
    );
    let err = mgr
        .result(&view.id)
        .await
        .expect_err("no result for cancelled");
    assert!(err.to_string().contains("not terminal") || err.to_string().contains("result"));
}

#[tokio::test]
async fn result_before_terminal_is_rejected() {
    let mgr =
        TaskManager::new(DEFAULT_MAX_TASKS, None).with_backend(Arc::new(LocalBackend::default()));
    let view = mgr
        .start(internal_req("sleep_10000:x"))
        .await
        .expect("start");
    let err = mgr.result(&view.id).await.expect_err("non-terminal");
    assert!(err.to_string().contains("not terminal"));
}

#[tokio::test]
async fn max_tasks_bounds_creation_without_orphans() {
    let mgr = TaskManager::new(2, None).with_backend(Arc::new(LocalBackend::default()));
    mgr.start(internal_req("sleep_10000:a")).await.expect("a");
    mgr.start(internal_req("sleep_10000:b")).await.expect("b");
    let err = mgr
        .start(internal_req("sleep_10000:c"))
        .await
        .expect_err("bounded");
    assert!(err.to_string().contains("limit"));
    assert_eq!(mgr.list().await.len(), 2);
}

#[tokio::test]
async fn missing_backend_rejects_before_minting() {
    let mgr = TaskManager::new(DEFAULT_MAX_TASKS, None); // no backends at all
    let err = mgr
        .start(internal_req("sleep_1:x"))
        .await
        .expect_err("no backend");
    assert!(err.to_string().contains("no backend"));
    assert!(mgr.list().await.is_empty(), "no record minted");
}

#[tokio::test]
async fn unknown_task_id_is_not_found() {
    let mgr =
        TaskManager::new(DEFAULT_MAX_TASKS, None).with_backend(Arc::new(LocalBackend::default()));
    let err = mgr
        .status(&TaskId("task_999".into()))
        .await
        .expect_err("unknown id");
    assert!(matches!(err, Error::NotFound(_)));
}

#[tokio::test]
async fn concurrent_starts_and_status_are_safe() {
    let mgr = Arc::new(TaskManager::new(64, None).with_backend(Arc::new(LocalBackend::default())));
    let mut handles = Vec::new();
    for i in 0..16 {
        let mgr = Arc::clone(&mgr);
        handles.push(tokio::spawn(async move {
            let v = mgr
                .start(internal_req(&format!("sleep_20:t{i}")))
                .await
                .expect("start");
            mgr.status(&v.id).await.expect("status")
        }));
    }
    for h in handles {
        assert_eq!(h.await.expect("join"), TaskStatus::Running);
    }
    assert_eq!(mgr.list().await.len(), 16);
}

// ===== D2: event aggregation =====

#[tokio::test]
async fn lifecycle_emits_created_then_status_changed_events() {
    let (tx, mut rx) = mpsc::unbounded_channel();
    let mgr = TaskManager::new(DEFAULT_MAX_TASKS, Some(tx))
        .with_backend(Arc::new(LocalBackend::default()));

    let view = mgr
        .start(internal_req("sleep_10:lifecycle"))
        .await
        .expect("start");

    // After start: Created→Running transition + task_created (two events)
    let first = rx.recv().await.expect("first event");
    let second = rx.recv().await.expect("second event");
    let (created, created_ev) = match (&first, &second) {
        (RunEvent::TaskStatusChanged { status, .. }, RunEvent::TaskCreated { .. }) => {
            (status.as_str(), true)
        }
        _ => panic!("unexpected event order: {first:?} then {second:?}"),
    };
    assert_eq!(created, "running");
    assert!(
        created_ev,
        "task_created must be emitted after a successful start"
    );

    // Poll to terminal: task_status_changed(completed, done=true)
    let final_status = wait_terminal(&mgr, &view.id, 2000).await;
    assert_eq!(final_status, TaskStatus::Completed);
    let mut got_completed = false;
    while let Ok(ev) = rx.try_recv() {
        if let RunEvent::TaskStatusChanged {
            status,
            done,
            error,
            ..
        } = ev
        {
            if status == "completed" {
                assert!(done);
                assert!(error.is_none());
                got_completed = true;
            }
        }
    }
    assert!(
        got_completed,
        "terminal transitions must emit task_status_changed"
    );
}

#[tokio::test]
async fn failed_transition_carries_error_reason() {
    let (tx, mut rx) = mpsc::unbounded_channel();
    let mgr = TaskManager::new(DEFAULT_MAX_TASKS, Some(tx))
        .with_backend(Arc::new(LocalBackend::default()));

    let view = mgr
        .start(internal_req("sleep_10:fail:exploded"))
        .await
        .expect("start");
    drain_startup(&mut rx);
    wait_terminal(&mgr, &view.id, 2000).await;

    let mut got_failed = None;
    while let Ok(ev) = rx.try_recv() {
        if let RunEvent::TaskStatusChanged {
            status,
            done,
            error,
            ..
        } = ev
        {
            if status == "failed" {
                assert!(done);
                got_failed = error;
            }
        }
    }
    assert_eq!(got_failed.as_deref(), Some("exploded"));
}

#[tokio::test]
async fn cancel_emits_cancelled_status() {
    let (tx, mut rx) = mpsc::unbounded_channel();
    let mgr = TaskManager::new(DEFAULT_MAX_TASKS, Some(tx))
        .with_backend(Arc::new(LocalBackend::default()));

    let view = mgr
        .start(internal_req("sleep_10000:x"))
        .await
        .expect("start");
    drain_startup(&mut rx);
    mgr.cancel(&view.id).await.expect("cancel");

    let mut got_cancelled = false;
    while let Ok(ev) = rx.try_recv() {
        if let RunEvent::TaskStatusChanged { status, done, .. } = ev {
            if status == "cancelled" {
                assert!(done);
                got_cancelled = true;
            }
        }
    }
    assert!(got_cancelled);
}

/// Drain the fixed start-phase events (running transition + task_created) so
/// assertions can focus on later phases.
fn drain_startup(rx: &mut mpsc::UnboundedReceiver<RunEvent>) {
    for _ in 0..2 {
        let _ = rx.try_recv();
    }
}

// ===== D5 / v1.1: restart restore =====

pub(crate) async fn flush_store() {
    // The write-through store writer is a detached task; give it a moment.
    tokio::time::sleep(Duration::from_millis(50)).await;
}

#[tokio::test]
async fn restore_keeps_terminal_results_retrievable() {
    let store = Arc::new(crate::manager::tests::MemStore::default());
    let mgr = TaskManager::new(DEFAULT_MAX_TASKS, None)
        .with_store(store.clone())
        .with_backend(Arc::new(LocalBackend::default()));
    let view = mgr
        .start(internal_req("sleep_5:restored"))
        .await
        .expect("start");
    wait_terminal(&mgr, &view.id, 2000).await;
    flush_store().await;

    let restored = TaskManager::restore(DEFAULT_MAX_TASKS, None, store.clone())
        .await
        .expect("restore");
    assert_eq!(
        restored.status(&view.id).await.expect("status"),
        TaskStatus::Completed
    );
    let r = restored.result(&view.id).await.expect("result");
    assert_eq!(r.text, "restored");
}

#[tokio::test]
async fn restore_marks_live_tasks_failed() {
    let store = Arc::new(crate::manager::tests::MemStore::default());
    let mgr = TaskManager::new(DEFAULT_MAX_TASKS, None)
        .with_store(store.clone())
        .with_backend(Arc::new(LocalBackend::default()));
    let view = mgr
        .start(internal_req("sleep_10000:never-finishes"))
        .await
        .expect("start");
    flush_store().await;

    let restored = TaskManager::restore(DEFAULT_MAX_TASKS, None, store.clone())
        .await
        .expect("restore");
    assert_eq!(
        restored.status(&view.id).await.expect("status"),
        TaskStatus::Failed
    );
    let r = restored.result(&view.id).await.expect("failure reason");
    assert!(r.text.contains("runtime restarted"));
}

// ===== adopt =====

#[tokio::test]
async fn adopt_tracks_an_already_started_handle() {
    // Accepts any handle: adopted handles are backend-opaque, the unit test
    // only exercises the manager side (full shell chain lives in astra-tools).
    struct MemoryBackend;
    #[async_trait]
    impl TaskBackend for MemoryBackend {
        fn kind(&self) -> &'static str {
            "internal"
        }
        async fn start(&self, _t: &Task) -> Result<TaskHandle> {
            Ok(TaskHandle {
                kind: "internal".into(),
                external_id: "mem".into(),
            })
        }
        async fn status(&self, _h: &TaskHandle) -> Result<TaskStatus> {
            Ok(TaskStatus::Running)
        }
        async fn result(&self, _h: &TaskHandle) -> Result<TaskResult> {
            Ok(TaskResult::ok("mem"))
        }
        async fn cancel(&self, _h: &TaskHandle) -> Result<()> {
            Ok(())
        }
    }

    let mgr = TaskManager::new(DEFAULT_MAX_TASKS, None).with_backend(Arc::new(MemoryBackend));
    // Simulate a tool that already spawned work: adopt the live handle.
    let view = mgr
        .adopt(
            "run_1".into(),
            TaskSource::Internal {
                name: "adopted".into(),
            },
            TaskHandle {
                kind: "internal".into(),
                external_id: "mem".into(),
            },
        )
        .await
        .expect("adopt");
    assert_eq!(view.status, TaskStatus::Running);

    // Adopted tasks behave like started ones: refresh/cancel work.
    assert_eq!(
        mgr.refresh(&view.id).await.expect("refresh"),
        TaskStatus::Running
    );
    mgr.cancel(&view.id).await.expect("cancel");
    assert_eq!(
        mgr.status(&view.id).await.expect("status"),
        TaskStatus::Cancelled
    );
}

#[tokio::test]
async fn adopt_respects_max_tasks_bound_and_emits_events() {
    let (tx, mut rx) = mpsc::unbounded_channel();
    let mgr = TaskManager::new(1, Some(tx)).with_backend(Arc::new(LocalBackend::default()));
    let view = mgr
        .adopt(
            "run_1".into(),
            TaskSource::Internal {
                name: "adopted".into(),
            },
            TaskHandle {
                kind: "internal".into(),
                external_id: "1".into(),
            },
        )
        .await
        .expect("adopt");
    // task_created emitted for the adopted task (D2, same as start).
    let ev = rx.try_recv().expect("status event first");
    assert!(matches!(ev, RunEvent::TaskStatusChanged { .. }));
    let ev = rx.try_recv().expect("created event");
    assert!(matches!(ev, RunEvent::TaskCreated { .. }));

    let err = mgr
        .adopt(
            "run_1".into(),
            TaskSource::Internal {
                name: "second".into(),
            },
            TaskHandle {
                kind: "internal".into(),
                external_id: "2".into(),
            },
        )
        .await
        .expect_err("bounded");
    assert!(err.to_string().contains("limit"));
    assert_eq!(mgr.list().await.len(), 1);
    assert_eq!(view.status, TaskStatus::Running);
}

// ===== scope isolation (host-defined ownership: stamp at creation, verify
// before every access; mismatched tasks behave as not-found) =====

#[tokio::test]
async fn scoped_tasks_are_invisible_to_other_scope() {
    struct MemoryBackend;
    #[async_trait::async_trait]
    impl TaskBackend for MemoryBackend {
        fn kind(&self) -> &'static str {
            "internal"
        }
        async fn start(&self, _t: &Task) -> Result<TaskHandle> {
            Ok(TaskHandle {
                kind: "internal".into(),
                external_id: "mem".into(),
            })
        }
        async fn status(&self, _h: &TaskHandle) -> Result<TaskStatus> {
            Ok(TaskStatus::Running)
        }
        async fn result(&self, _h: &TaskHandle) -> Result<TaskResult> {
            Ok(TaskResult::ok("mem"))
        }
        async fn cancel(&self, _h: &TaskHandle) -> Result<()> {
            Ok(())
        }
    }

    let scope = crate::task::ScopeHandle::new();
    scope.set(Some("account-a".into()));
    let mgr = TaskManager::new(16, None)
        .with_scope(scope.clone())
        .with_backend(Arc::new(MemoryBackend));

    let view = mgr
        .adopt(
            "run_1".into(),
            TaskSource::Internal {
                name: "work".into(),
            },
            TaskHandle {
                kind: "internal".into(),
                external_id: "mem".into(),
            },
        )
        .await
        .expect("adopt");
    let id = view.id.clone();

    // Same scope: full access.
    assert!(mgr.status(&id).await.is_ok());
    assert_eq!(mgr.list().await.len(), 1);

    // Another scope: every access reports NotFound (no existence leak).
    scope.set(Some("account-b".into()));
    assert!(matches!(mgr.status(&id).await, Err(Error::NotFound(_))));
    assert!(matches!(mgr.refresh(&id).await, Err(Error::NotFound(_))));
    assert!(matches!(mgr.result(&id).await, Err(Error::NotFound(_))));
    assert!(matches!(mgr.cancel(&id).await, Err(Error::NotFound(_))));
    assert!(mgr.list().await.is_empty());

    // Back to the owner scope: visible and controllable again.
    scope.set(Some("account-a".into()));
    assert!(mgr.status(&id).await.is_ok());
    assert_eq!(mgr.list().await.len(), 1);
    assert!(mgr.cancel(&id).await.is_ok());
}

#[tokio::test]
async fn detached_scope_sees_only_detached_tasks() {
    let scope = crate::task::ScopeHandle::new();
    let mgr = TaskManager::new(16, None).with_scope(scope.clone());
    let view = mgr
        .adopt(
            String::new(),
            TaskSource::Internal { name: "x".into() },
            TaskHandle {
                kind: "internal".into(),
                external_id: "e".into(),
            },
        )
        .await
        .expect("adopt");

    assert_eq!(mgr.list().await.len(), 1);

    // A bound scope cannot see detached (scope-less) tasks.
    scope.set(Some("account-a".into()));
    assert!(mgr.list().await.is_empty());
    assert!(matches!(
        mgr.status(&view.id).await,
        Err(Error::NotFound(_))
    ));

    // Detaching again restores visibility.
    scope.set(None);
    assert_eq!(mgr.list().await.len(), 1);
}

#[test]
fn scoped_task_without_scope_field_round_trips() {
    // Pre-scope persisted record (no `scope` key) deserializes to None.
    let json = r#"{"id":"task_1","run_id":"","source":{"kind":"internal","name":"x"},"status":"created","created_at_ms":0,"updated_at_ms":0}"#;
    let task: Task = serde_json::from_str(json).expect("deserialize legacy record");
    assert_eq!(task.scope, None);
}

// ===== Phase 1 Batch 4：容量分离、终态缓存淘汰与 Store 回读 =====

#[tokio::test]
async fn completed_tasks_do_not_exhaust_active_capacity() {
    let store = Arc::new(MemStore::default());
    // Active capacity = 2, terminal cache = 2.
    let mgr = TaskManager::new(2, None)
        .with_max_terminal_cache(2)
        .with_store(store.clone())
        .with_backend(Arc::new(LocalBackend::default()));

    // Run 5 sequential tasks (> active cap 2 and > terminal cache cap 2).
    let mut ids = Vec::new();
    for i in 0..5 {
        let v = mgr
            .start(internal_req(&format!("sleep_5:res-{i}")))
            .await
            .expect("completed tasks must free active capacity");
        assert_eq!(
            wait_terminal(&mgr, &v.id, 2000).await,
            TaskStatus::Completed
        );
        ids.push(v.id);
    }
    assert_eq!(mgr.active_len().await, 0);
    assert_eq!(mgr.terminal_cache_len().await, 2);

    // Evicted earliest task (ids[0]) is still persisted and readable via
    // store read-through (status / refresh / result / cancel).
    assert_eq!(mgr.status(&ids[0]).await.unwrap(), TaskStatus::Completed);
    assert_eq!(mgr.refresh(&ids[0]).await.unwrap(), TaskStatus::Completed);
    let res0 = mgr.result(&ids[0]).await.unwrap();
    assert!(res0.ok);
    assert_eq!(res0.text, "res-0");
    let cancel_err = mgr.cancel(&ids[0]).await.unwrap_err();
    assert!(cancel_err.to_string().contains("is terminal"));

    // Store still holds all 5 records: eviction never deletes persistence.
    flush_store().await;
    assert_eq!(store.load_all().await.unwrap().len(), 5);
    // Terminal cache stays bounded even after read-through backfill.
    assert!(mgr.terminal_cache_len().await <= 2);
}

#[tokio::test]
async fn store_error_is_distinct_from_not_found_on_cache_miss() {
    struct BrokenReadStore;
    #[async_trait]
    impl TaskStore for BrokenReadStore {
        async fn save(&self, _record: &TaskRecord) -> Result<()> {
            Ok(())
        }
        async fn get(&self, _id: &TaskId) -> Result<Option<TaskRecord>> {
            Err(Error::Storage("disk I/O error".into()))
        }
        async fn load_all(&self) -> Result<Vec<TaskRecord>> {
            Ok(Vec::new())
        }
    }

    let mgr = TaskManager::new(4, None).with_store(Arc::new(BrokenReadStore));
    let err = mgr
        .status(&TaskId("task_404".into()))
        .await
        .expect_err("storage failure must propagate");
    assert!(
        matches!(&err, Error::Storage(msg) if msg.contains("disk I/O error")),
        "expected Error::Storage, got {err:?}"
    );

    // Compare with a healthy store where the id is genuinely absent -> NotFound.
    let ok_mgr = TaskManager::new(4, None).with_store(Arc::new(MemStore::default()));
    let not_found = ok_mgr
        .status(&TaskId("task_404".into()))
        .await
        .expect_err("missing id must be NotFound");
    assert!(
        matches!(not_found, Error::NotFound(_)),
        "expected Error::NotFound, got {not_found:?}"
    );
}

#[tokio::test]
async fn stale_store_read_through_never_overwrites_concurrent_live_update() {
    use tokio::sync::Notify;

    /// Store whose `get` pauses on a gate after returning a stale snapshot,
    /// letting a concurrent `adopt` insert a live `Running` record with the
    /// same TaskId (`task_1`) before read-through attempts to backfill.
    struct GatedStaleStore {
        entered: Arc<Notify>,
        release: Arc<Notify>,
        stale: TaskRecord,
    }

    #[async_trait]
    impl TaskStore for GatedStaleStore {
        async fn save(&self, _record: &TaskRecord) -> Result<()> {
            Ok(())
        }
        async fn get(&self, id: &TaskId) -> Result<Option<TaskRecord>> {
            if id == &self.stale.task.id {
                self.entered.notify_one();
                self.release.notified().await;
                return Ok(Some(self.stale.clone()));
            }
            Ok(None)
        }
        async fn load_all(&self) -> Result<Vec<TaskRecord>> {
            Ok(Vec::new())
        }
    }

    let entered = Arc::new(Notify::new());
    let release = Arc::new(Notify::new());
    let stale = TaskRecord {
        task: Task {
            id: TaskId("task_1".into()),
            run_id: "run_old".into(),
            source: TaskSource::Internal { name: "old".into() },
            status: TaskStatus::Failed,
            created_at_ms: 1,
            updated_at_ms: 2,
            scope: None,
        },
        handle: None,
        result: Some(TaskResult::failed("stale failure")),
    };
    let mgr = Arc::new(
        TaskManager::new(4, None).with_store(Arc::new(GatedStaleStore {
            entered: Arc::clone(&entered),
            release: Arc::clone(&release),
            stale,
        })),
    );

    // Start a read-through on `task_1` (cache miss -> enters GatedStaleStore::get).
    let reader = tokio::spawn({
        let mgr = Arc::clone(&mgr);
        async move { mgr.status(&TaskId("task_1".into())).await }
    });
    entered.notified().await;

    // Concurrently mint `task_1` as a live Running task.
    let live = mgr
        .adopt(
            "run_new".into(),
            TaskSource::Internal {
                name: "live".into(),
            },
            TaskHandle {
                kind: "internal".into(),
                external_id: "ext_1".into(),
            },
        )
        .await
        .expect("adopt");
    assert_eq!(live.id.0, "task_1");

    // Release the stale store read; backfill must NOT overwrite the live Running task.
    release.notify_one();
    let observed = reader.await.unwrap().unwrap();
    assert_eq!(
        observed,
        TaskStatus::Running,
        "live active record must win over stale store read-through"
    );
    assert_eq!(
        mgr.status(&TaskId("task_1".into())).await.unwrap(),
        TaskStatus::Running
    );
    assert_eq!(mgr.active_len().await, 1);
    assert_eq!(mgr.terminal_cache_len().await, 0);
}
