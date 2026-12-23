//! Subagent lifecycle tests: MockBackend-driven
//! child Run lifecycle. Covers the review's acceptance table — normal
//! completion, failure, parent cancel, independent task cancel, timeout,
//! concurrency gate, result bounding, registry subset, correlation and
//! permission propagation — without touching the event protocol or the
//! desktop host.
//!
//! Status authority under test: `ChildRunBackend` = execution truth, the
//! `TaskManager` mirrors it via `refresh`.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use astra_error::{Error, Result};
use astra_model::{Delta, DeltaStream, ModelBackend, ModelRequest};
use astra_permission::{AutoBridge, Decision, ToolPolicy};
use astra_task::backend::CancelOutcome;
use astra_task::task::TaskStatus;
use astra_task::TaskManager;
use astra_tools::tool::{AgentTool, ToolContext, ToolOutput, ToolRegistry};
use serde_json::Value;
use tokio_util::sync::CancellationToken;

use crate::subagent::{
    ChildRunBackend, DelegationCoordinator, DelegationRequest, DELEGATE_TOOL_NAME, MAX_GOAL_BYTES,
};
use crate::test_support::{text_turn, tool_call_delta, EchoTool, MockBackend};

// ===== Fixtures =====

/// Hangs forever once entered (records that the model stream was reached) —
/// deterministic anchor for cancel/timeout races.
struct GatedHangBackend {
    entered: Arc<AtomicBool>,
}

impl GatedHangBackend {
    fn new(entered: Arc<AtomicBool>) -> Self {
        Self { entered }
    }
}

#[async_trait::async_trait]
impl ModelBackend for GatedHangBackend {
    async fn stream_completion(&self, _req: ModelRequest) -> Result<DeltaStream> {
        self.entered.store(true, Ordering::SeqCst);
        Ok(Box::pin(futures::stream::pending::<
            std::result::Result<Delta, Error>,
        >()))
    }
}

struct FailingBackend;

#[async_trait::async_trait]
impl ModelBackend for FailingBackend {
    async fn stream_completion(&self, _req: ModelRequest) -> Result<DeltaStream> {
        Err(Error::Model("网关 502".into()))
    }
}

/// Registry stub occupying the `delegate_task` name in the parent registry
/// (so the subset assertion is meaningful: the child must drop exactly it).
struct StubDelegateTool;

#[async_trait::async_trait]
impl AgentTool for StubDelegateTool {
    fn name(&self) -> &str {
        DELEGATE_TOOL_NAME
    }
    fn description(&self) -> &str {
        "stub"
    }
    fn parameters_schema(&self) -> Value {
        serde_json::json!({})
    }
    fn category(&self) -> astra_tools::ToolCategory {
        astra_tools::ToolCategory::External
    }
    fn risk(&self) -> astra_tools::ToolRisk {
        astra_tools::ToolRisk::High
    }
    async fn call(&self, _args: Value, _ctx: &ToolContext) -> Result<ToolOutput> {
        Err(Error::Other("stub must never execute".into()))
    }
}

async fn setup(
    backend: Arc<dyn ModelBackend>,
    registry: ToolRegistry,
) -> (Arc<DelegationCoordinator>, Arc<TaskManager>) {
    let with = setup_with(backend, registry, |c| c).await;
    with
}

async fn setup_with(
    backend: Arc<dyn ModelBackend>,
    registry: ToolRegistry,
    customize: impl FnOnce(DelegationCoordinator) -> DelegationCoordinator,
) -> (Arc<DelegationCoordinator>, Arc<TaskManager>) {
    let child_backend = Arc::new(ChildRunBackend::new());
    let tasks = Arc::new(TaskManager::new(64, None).with_backend(child_backend.clone()));
    let coordinator = Arc::new(customize(DelegationCoordinator::new(
        "sess_test",
        backend,
        registry,
        tasks.clone(),
        child_backend,
    )));
    (coordinator, tasks)
}

fn ctx(token: &CancellationToken, bridge: AutoBridge) -> ToolContext {
    ToolContext {
        project_root: None,
        bridge: Arc::new(bridge),
        cancelled: token.clone(),
        deadline: None,
        run_id: None,
        tool_call_id: None,
    }
}

fn request(goal: &str) -> DelegationRequest {
    DelegationRequest {
        goal: goal.into(),
        instructions: None,
        max_turns: None,
        timeout_secs: None,
    }
}

async fn wait_entered(entered: &Arc<AtomicBool>) {
    for _ in 0..300 {
        if entered.load(Ordering::SeqCst) {
            // Small settle so the run loop is parked inside the stream select.
            tokio::time::sleep(Duration::from_millis(20)).await;
            return;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("child run never entered the model stream");
}

// ===== 正常完成 + correlation + manager 镜像 =====

#[tokio::test]
async fn child_run_completes_and_manager_mirrors() {
    let backend = Arc::new(MockBackend::new(vec![text_turn("结论 A：检查完毕")]));
    let (coord, tasks) = setup(backend, ToolRegistry::new()).await;
    let parent = CancellationToken::new();

    let out = coord
        .delegate(
            request("检查文档"),
            &ctx(&parent, AutoBridge(Decision::Allow)),
            "run_parent",
        )
        .await
        .unwrap();

    assert!(out.ok);
    assert_eq!(out.status, TaskStatus::Completed);
    assert!(out.summary.contains("结论 A"));
    assert!(!out.truncated);
    // Correlation: the child owns a fresh run id; the parent linkage is trace-only.
    assert_ne!(out.child_run_id, "run_parent");
    assert!(out.child_run_id.starts_with("run_"));

    let view = tasks.list().await.into_iter().next().expect("task record");
    assert_eq!(view.run_id, "run_parent", "task.run_id = delegating parent");
    assert_eq!(view.source.backend_kind(), "subagent");

    // Manager mirror: refresh observes the backend truth and caches the result.
    assert_eq!(
        tasks.refresh(&view.id).await.unwrap(),
        TaskStatus::Completed
    );
    let result = tasks.result(&view.id).await.unwrap();
    assert!(result.ok);
    assert_eq!(result.text, "结论 A：检查完毕");

    // Terminal is absorbing: repeated refresh is a no-op, no double close-out.
    assert_eq!(
        tasks.refresh(&view.id).await.unwrap(),
        TaskStatus::Completed
    );
}

// ===== 执行失败 =====

#[tokio::test]
async fn child_run_failure_lands_failed_with_reason() {
    let (coord, tasks) = setup(Arc::new(FailingBackend), ToolRegistry::new()).await;
    let parent = CancellationToken::new();

    let out = coord
        .delegate(
            request("做点事"),
            &ctx(&parent, AutoBridge(Decision::Allow)),
            "run_parent",
        )
        .await
        .unwrap();

    assert!(!out.ok);
    assert_eq!(out.status, TaskStatus::Failed);
    assert!(
        out.summary.contains("网关 502"),
        "summary carries the reason"
    );

    assert_eq!(
        tasks.refresh(&out.task_id).await.unwrap(),
        TaskStatus::Failed
    );
    let result = tasks.result(&out.task_id).await.unwrap();
    assert!(!result.ok);
    assert!(result.text.contains("网关 502"));
}

// ===== 父 Run 取消 =====

#[tokio::test]
async fn parent_cancel_stops_child_and_closes_task() {
    let entered = Arc::new(AtomicBool::new(false));
    let (coord, tasks) = setup(
        Arc::new(GatedHangBackend::new(entered.clone())),
        ToolRegistry::new(),
    )
    .await;
    let parent = CancellationToken::new();
    let parent_for_task = parent.clone();

    let handle = tokio::spawn({
        let coord = coord.clone();
        async move {
            coord
                .delegate(
                    request("长任务"),
                    &ctx(&parent_for_task, AutoBridge(Decision::Allow)),
                    "run_parent",
                )
                .await
        }
    });

    wait_entered(&entered).await;
    parent.cancel();

    let out = tokio::time::timeout(Duration::from_secs(5), handle)
        .await
        .expect("delegate must not hang after parent cancel")
        .unwrap()
        .unwrap();

    assert_eq!(out.status, TaskStatus::Cancelled);
    assert!(!out.ok);
    assert_eq!(
        tasks.refresh(&out.task_id).await.unwrap(),
        TaskStatus::Cancelled
    );
}

// ===== 子任务独立取消（task_cancel）=====

#[tokio::test]
async fn task_cancel_stops_child_parent_view_stays_consistent() {
    let entered = Arc::new(AtomicBool::new(false));
    let (coord, tasks) = setup(
        Arc::new(GatedHangBackend::new(entered.clone())),
        ToolRegistry::new(),
    )
    .await;
    let parent = CancellationToken::new();

    let handle = tokio::spawn({
        let coord = coord.clone();
        async move {
            coord
                .delegate(
                    request("长任务"),
                    &ctx(&parent, AutoBridge(Decision::Allow)),
                    "run_parent",
                )
                .await
        }
    });

    wait_entered(&entered).await;
    let view = tasks.list().await.into_iter().next().expect("task record");

    // Requested: termination is asynchronous; the observed terminal phase wins.
    assert!(matches!(
        tasks.cancel(&view.id).await.unwrap(),
        CancelOutcome::Requested
    ));

    let out = tokio::time::timeout(Duration::from_secs(5), handle)
        .await
        .expect("delegate must not hang after task_cancel")
        .unwrap()
        .unwrap();

    assert_eq!(out.status, TaskStatus::Cancelled);
    // Manager mirror: Cancelling → Cancelled with the observed result cached.
    assert_eq!(
        tasks.refresh(&out.task_id).await.unwrap(),
        TaskStatus::Cancelled
    );
    let result = tasks.result(&out.task_id).await.unwrap();
    assert!(!result.ok);
    assert!(result.text.contains("cancel"));
}

// ===== 超时（deadline 真实中断；原因可辨识；状态机不扩充）=====

#[tokio::test]
async fn child_timeout_maps_to_cancelled_with_identifiable_reason() {
    let entered = Arc::new(AtomicBool::new(false));
    let (coord, tasks) = setup_with(
        Arc::new(GatedHangBackend::new(entered.clone())),
        ToolRegistry::new(),
        |c| c.with_limits(30, Duration::from_millis(150), 16 * 1024),
    )
    .await;

    let parent = CancellationToken::new();
    let out = coord
        .delegate(
            request("永远做不完的事"),
            &ctx(&parent, AutoBridge(Decision::Allow)),
            "run_parent",
        )
        .await
        .unwrap();

    assert_eq!(
        out.status,
        TaskStatus::Cancelled,
        "timeout → Cancelled, not a new state"
    );
    assert!(!out.ok);
    assert!(
        out.summary.contains("timed out"),
        "reason must be identifiable"
    );

    assert_eq!(
        tasks.refresh(&out.task_id).await.unwrap(),
        TaskStatus::Cancelled
    );
    let result = tasks.result(&out.task_id).await.unwrap();
    assert!(!result.ok);
    assert!(result.text.contains("timed out"));
}

// ===== 并发门（v1.6：有界并发 + 排队） =====

/// One text turn per child Run, held on a watch gate until released.
/// Records concurrent stream entries (in-flight count + peak) so tests can
/// assert the configured delegation bound and true overlap.
struct GatedTurnBackend {
    entered: Arc<AtomicBool>,
    in_flight: Arc<std::sync::atomic::AtomicUsize>,
    peak: Arc<std::sync::atomic::AtomicUsize>,
    release: tokio::sync::watch::Receiver<bool>,
}

#[async_trait::async_trait]
impl ModelBackend for GatedTurnBackend {
    async fn stream_completion(&self, _req: ModelRequest) -> Result<DeltaStream> {
        use std::sync::atomic::Ordering as AOrd;
        self.entered.store(true, AOrd::SeqCst);
        let n = self.in_flight.fetch_add(1, AOrd::SeqCst) + 1;
        self.peak.fetch_max(n, AOrd::SeqCst);
        let _ = self.release.clone().wait_for(|open| *open).await;
        self.in_flight.fetch_sub(1, AOrd::SeqCst);
        Ok(Box::pin(futures::stream::iter(
            text_turn("完成").into_iter().map(Ok),
        )))
    }
}

async fn setup_with_full(
    backend: Arc<dyn ModelBackend>,
    registry: ToolRegistry,
    customize: impl FnOnce(DelegationCoordinator) -> DelegationCoordinator,
) -> (
    Arc<DelegationCoordinator>,
    Arc<TaskManager>,
    Arc<ChildRunBackend>,
) {
    let child_backend = Arc::new(ChildRunBackend::new());
    let tasks = Arc::new(TaskManager::new(64, None).with_backend(child_backend.clone()));
    let coordinator = Arc::new(customize(DelegationCoordinator::new(
        "sess_test",
        backend,
        registry,
        tasks.clone(),
        child_backend.clone(),
    )));
    (coordinator, tasks, child_backend)
}

#[tokio::test]
async fn second_delegate_queues_and_runs_after_first_completes() {
    let (release_tx, release_rx) = tokio::sync::watch::channel(false);
    let entered = Arc::new(AtomicBool::new(false));
    let (coord, tasks) = setup(
        Arc::new(GatedTurnBackend {
            entered: entered.clone(),
            in_flight: Arc::new(0.into()),
            peak: Arc::new(0.into()),
            release: release_rx,
        }),
        ToolRegistry::new(),
    )
    .await;
    let parent = CancellationToken::new();

    let first = tokio::spawn({
        let coord = coord.clone();
        let parent = parent.clone();
        async move {
            coord
                .delegate(
                    request("第一个"),
                    &ctx(&parent, AutoBridge(Decision::Allow)),
                    "run_parent",
                )
                .await
        }
    });
    wait_entered(&entered).await;

    let mut second = tokio::spawn({
        let coord = coord.clone();
        async move {
            coord
                .delegate(
                    request("第二个"),
                    &ctx(&parent, AutoBridge(Decision::Allow)),
                    "run_parent",
                )
                .await
        }
    });
    // The second delegation must queue (bound = 1, slot held by the gated
    // first child), not fail and not complete.
    let queued = tokio::time::timeout(Duration::from_millis(300), &mut second)
        .await
        .is_err();
    assert!(
        queued,
        "second delegate must stay queued while the slot is held"
    );
    // Queuing created no task record: adoption happens after the slot is
    // granted.
    assert_eq!(tasks.list().await.len(), 1);

    release_tx.send(true).unwrap();
    let first_out = tokio::time::timeout(Duration::from_secs(5), first)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    let second_out = tokio::time::timeout(Duration::from_secs(5), second)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(first_out.status, TaskStatus::Completed);
    assert_eq!(second_out.status, TaskStatus::Completed);
    assert_eq!(tasks.list().await.len(), 2);
    assert_eq!(coord.available_delegation_slots(), 1, "slot released");
}

#[tokio::test]
async fn concurrent_delegations_never_exceed_configured_peak() {
    let (release_tx, release_rx) = tokio::sync::watch::channel(false);
    let entered = Arc::new(AtomicBool::new(false));
    let in_flight: Arc<std::sync::atomic::AtomicUsize> = Arc::new(0.into());
    let peak: Arc<std::sync::atomic::AtomicUsize> = Arc::new(0.into());
    let (coord, _tasks) = setup_with(
        Arc::new(GatedTurnBackend {
            entered: entered.clone(),
            in_flight: in_flight.clone(),
            peak: peak.clone(),
            release: release_rx,
        }),
        ToolRegistry::new(),
        |c| c.with_max_concurrent_delegations(2),
    )
    .await;
    let parent = CancellationToken::new();

    let mut handles = Vec::new();
    for i in 0..3 {
        handles.push(tokio::spawn({
            let coord = coord.clone();
            let parent = parent.clone();
            async move {
                coord
                    .delegate(
                        request(&format!("任务{i}")),
                        &ctx(&parent, AutoBridge(Decision::Allow)),
                        "run_parent",
                    )
                    .await
            }
        }));
    }
    // Two children enter concurrently (bound = 2); the third stays queued.
    wait_entered(&entered).await;
    for _ in 0..100 {
        if in_flight.load(std::sync::atomic::Ordering::SeqCst) == 2 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert_eq!(
        peak.load(std::sync::atomic::Ordering::SeqCst),
        2,
        "two overlap while gated; three would exceed the bound"
    );

    release_tx.send(true).unwrap();
    for h in handles {
        let out = tokio::time::timeout(Duration::from_secs(5), h)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(out.status, TaskStatus::Completed);
    }
    assert_eq!(coord.available_delegation_slots(), 2, "all slots released");
}

#[tokio::test]
async fn queued_delegate_exits_when_parent_cancelled() {
    let (release_tx, release_rx) = tokio::sync::watch::channel(false);
    let entered = Arc::new(AtomicBool::new(false));
    let (coord, tasks) = setup(
        Arc::new(GatedTurnBackend {
            entered: entered.clone(),
            in_flight: Arc::new(0.into()),
            peak: Arc::new(0.into()),
            release: release_rx,
        }),
        ToolRegistry::new(),
    )
    .await;

    // First delegation (run_a) occupies the only slot.
    let parent_a = CancellationToken::new();
    let first = tokio::spawn({
        let coord = coord.clone();
        let parent = parent_a.clone();
        async move {
            coord
                .delegate(
                    request("占住槽位"),
                    &ctx(&parent, AutoBridge(Decision::Allow)),
                    "run_a",
                )
                .await
        }
    });
    wait_entered(&entered).await;

    // Second delegation (run_b) queues; cancelling its parent run must exit
    // the queue without disturbing the first.
    let parent_b = CancellationToken::new();
    let second = tokio::spawn({
        let coord = coord.clone();
        let parent = parent_b.clone();
        async move {
            coord
                .delegate(
                    request("排队者"),
                    &ctx(&parent, AutoBridge(Decision::Allow)),
                    "run_b",
                )
                .await
        }
    });
    tokio::time::sleep(Duration::from_millis(200)).await;
    parent_b.cancel();
    let err = tokio::time::timeout(Duration::from_secs(5), second)
        .await
        .unwrap()
        .unwrap();
    assert!(
        matches!(err, Err(Error::Cancelled)),
        "queued delegate must exit with Cancelled, got {err:?}"
    );
    // The queued delegation never created a task record.
    assert_eq!(tasks.list().await.len(), 1);

    release_tx.send(true).unwrap();
    let out = tokio::time::timeout(Duration::from_secs(5), first)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(out.status, TaskStatus::Completed);
}

/// Queue time is charged to the parent's wall-clock budget: when the parent
/// run's deadline expires while still queued, the delegation exits with the
/// slot-budget error, leaves no task record, and the slot holder is untouched.
#[tokio::test]
async fn queued_delegate_exits_when_parent_deadline_expires_while_waiting() {
    let (release_tx, release_rx) = tokio::sync::watch::channel(false);
    let entered = Arc::new(AtomicBool::new(false));
    let (coord, tasks) = setup(
        Arc::new(GatedTurnBackend {
            entered: entered.clone(),
            in_flight: Arc::new(0.into()),
            peak: Arc::new(0.into()),
            release: release_rx,
        }),
        ToolRegistry::new(),
    )
    .await;

    // First delegation (run_a) occupies the only slot and stays gated.
    let parent_a = CancellationToken::new();
    let first = tokio::spawn({
        let coord = coord.clone();
        let parent = parent_a.clone();
        async move {
            coord
                .delegate(
                    request("占住槽位"),
                    &ctx(&parent, AutoBridge(Decision::Allow)),
                    "run_a",
                )
                .await
        }
    });
    wait_entered(&entered).await;

    // Second delegation (run_b) queues with a short parent deadline; the
    // deadline must fire while it waits (queue time counts toward the budget).
    let parent_b = CancellationToken::new();
    let mut queued_ctx = ctx(&parent_b, AutoBridge(Decision::Allow));
    queued_ctx.deadline = Some(tokio::time::Instant::now() + Duration::from_millis(300));
    let second = tokio::spawn({
        let coord = coord.clone();
        async move {
            coord
                .delegate(request("排队者"), &queued_ctx, "run_b")
                .await
        }
    });
    let err = tokio::time::timeout(Duration::from_secs(5), second)
        .await
        .unwrap()
        .unwrap();
    assert!(
        matches!(&err, Err(Error::Other(msg))
            if msg.contains("no free delegation slot")),
        "queued delegate must exit with the slot-budget error, got {err:?}"
    );
    // The queued delegation never created a task record.
    assert_eq!(tasks.list().await.len(), 1);

    // The slot holder is unaffected and still completes after release.
    release_tx.send(true).unwrap();
    let out = tokio::time::timeout(Duration::from_secs(5), first)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(out.status, TaskStatus::Completed);
    assert_eq!(coord.available_delegation_slots(), 1, "slot released");
}

#[tokio::test]
async fn delegation_slot_is_released_on_every_terminal_path() {
    // Success.
    let (coord, _tasks) = setup(
        Arc::new(MockBackend::new(vec![text_turn("成功")])),
        ToolRegistry::new(),
    )
    .await;
    let parent = CancellationToken::new();
    let out = coord
        .delegate(
            request("正常完成"),
            &ctx(&parent, AutoBridge(Decision::Allow)),
            "run_parent",
        )
        .await
        .unwrap();
    assert_eq!(out.status, TaskStatus::Completed);
    assert_eq!(coord.available_delegation_slots(), 1, "released on success");

    // Child failure (model backend error).
    let (coord, _tasks) = setup(Arc::new(FailingBackend), ToolRegistry::new()).await;
    let parent = CancellationToken::new();
    let out = coord
        .delegate(
            request("会失败"),
            &ctx(&parent, AutoBridge(Decision::Allow)),
            "run_parent",
        )
        .await
        .unwrap();
    assert_eq!(out.status, TaskStatus::Failed);
    assert_eq!(coord.available_delegation_slots(), 1, "released on failure");

    // Child timeout.
    let entered = Arc::new(AtomicBool::new(false));
    let (coord, _tasks) = setup_with(
        Arc::new(GatedHangBackend::new(entered.clone())),
        ToolRegistry::new(),
        |c| c.with_limits(30, Duration::from_millis(150), 16 * 1024),
    )
    .await;
    let parent = CancellationToken::new();
    let out = coord
        .delegate(
            request("永远做不完的事"),
            &ctx(&parent, AutoBridge(Decision::Allow)),
            "run_parent",
        )
        .await
        .unwrap();
    assert_eq!(out.status, TaskStatus::Cancelled);
    assert!(!out.ok);
    assert_eq!(coord.available_delegation_slots(), 1, "released on timeout");

    // Parent cancellation while the child is running.
    let entered = Arc::new(AtomicBool::new(false));
    let (coord, _tasks) = setup(
        Arc::new(GatedHangBackend::new(entered.clone())),
        ToolRegistry::new(),
    )
    .await;
    let parent = CancellationToken::new();
    let handle = tokio::spawn({
        let coord = coord.clone();
        let parent = parent.clone();
        async move {
            coord
                .delegate(
                    request("长任务"),
                    &ctx(&parent, AutoBridge(Decision::Allow)),
                    "run_parent",
                )
                .await
        }
    });
    wait_entered(&entered).await;
    parent.cancel();
    let out = tokio::time::timeout(Duration::from_secs(5), handle)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(out.status, TaskStatus::Cancelled);
    assert_eq!(
        coord.available_delegation_slots(),
        1,
        "released on cancellation"
    );
}

#[tokio::test]
async fn parallel_delegates_carry_distinct_parent_tool_call_ids() {
    let (release_tx, release_rx) = tokio::sync::watch::channel(false);
    let entered = Arc::new(AtomicBool::new(false));
    let (coord, _tasks, child_backend) = setup_with_full(
        Arc::new(GatedTurnBackend {
            entered: entered.clone(),
            in_flight: Arc::new(0.into()),
            peak: Arc::new(0.into()),
            release: release_rx,
        }),
        ToolRegistry::new(),
        |c| c.with_max_concurrent_delegations(2),
    )
    .await;

    let parent = CancellationToken::new();
    let spawn_delegate = |coord: Arc<DelegationCoordinator>, call_id: &'static str| {
        let parent = parent.clone();
        tokio::spawn(async move {
            let mut call_ctx = ctx(&parent, AutoBridge(Decision::Allow));
            call_ctx.tool_call_id = Some(call_id.to_string());
            coord
                .delegate(request("并行子任务"), &call_ctx, "run_parent")
                .await
        })
    };
    let a = spawn_delegate(coord.clone(), "call-a");
    let b = spawn_delegate(coord.clone(), "call-b");
    wait_entered(&entered).await;

    // The activity observer snapshots parent_tool_call_id per child; both
    // must be present and distinct (exact-card correlation, never session
    // matching).
    let mut ids: Vec<String> = Vec::new();
    for _ in 0..100 {
        ids = child_backend
            .live_parent_tool_call_ids()
            .await
            .into_iter()
            .flatten()
            .collect();
        if ids.len() == 2 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    ids.sort();
    assert_eq!(ids, vec!["call-a".to_string(), "call-b".to_string()]);

    release_tx.send(true).unwrap();
    for h in [a, b] {
        let out = tokio::time::timeout(Duration::from_secs(5), h)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(out.status, TaskStatus::Completed);
    }
}

#[tokio::test]
async fn slot_bound_applies_across_parent_runs_sharing_one_coordinator() {
    let (release_tx, release_rx) = tokio::sync::watch::channel(false);
    let entered = Arc::new(AtomicBool::new(false));
    let peak: Arc<std::sync::atomic::AtomicUsize> = Arc::new(0.into());
    let (coord, _tasks) = setup(
        Arc::new(GatedTurnBackend {
            entered: entered.clone(),
            in_flight: Arc::new(0.into()),
            peak: peak.clone(),
            release: release_rx,
        }),
        ToolRegistry::new(),
    )
    .await;

    // Two different parent Runs share one coordinator (host assemblies may
    // construct it per session): the bound is the coordinator's scope.
    let parent_a = CancellationToken::new();
    let parent_b = CancellationToken::new();
    let first = tokio::spawn({
        let coord = coord.clone();
        let parent = parent_a.clone();
        async move {
            coord
                .delegate(
                    request("run_a 的委托"),
                    &ctx(&parent, AutoBridge(Decision::Allow)),
                    "run_a",
                )
                .await
        }
    });
    wait_entered(&entered).await;

    let mut second = tokio::spawn({
        let coord = coord.clone();
        async move {
            coord
                .delegate(
                    request("run_b 的委托"),
                    &ctx(&parent_b, AutoBridge(Decision::Allow)),
                    "run_b",
                )
                .await
        }
    });
    tokio::time::sleep(Duration::from_millis(200)).await;
    assert_eq!(
        peak.load(std::sync::atomic::Ordering::SeqCst),
        1,
        "cross-parent-run delegations serialize on the shared bound"
    );
    let still_queued = tokio::time::timeout(Duration::from_millis(100), &mut second)
        .await
        .is_err();
    assert!(still_queued);

    release_tx.send(true).unwrap();
    for h in [first, second] {
        let out = tokio::time::timeout(Duration::from_secs(5), h)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(out.status, TaskStatus::Completed);
    }
    assert_eq!(peak.load(std::sync::atomic::Ordering::SeqCst), 1);
}

#[test]
#[should_panic(expected = "max_concurrent_delegations must be at least 1")]
fn zero_max_concurrent_delegations_is_rejected() {
    let child_backend = Arc::new(ChildRunBackend::new());
    let tasks = Arc::new(TaskManager::new(8, None).with_backend(child_backend.clone()));
    let _ = DelegationCoordinator::new(
        "sess",
        Arc::new(FailingBackend) as Arc<dyn ModelBackend>,
        ToolRegistry::new(),
        tasks,
        child_backend,
    )
    .with_max_concurrent_delegations(0);
}

// ===== 参数校验零残留 =====
// ===== 参数校验零残留 =====

#[tokio::test]
async fn invalid_requests_are_rejected_with_zero_residue() {
    let (coord, tasks) = setup(
        Arc::new(MockBackend::new(vec![text_turn("不应到达")])),
        ToolRegistry::new(),
    )
    .await;
    let parent = CancellationToken::new();

    let too_long = "x".repeat(MAX_GOAL_BYTES + 1);
    assert!(coord
        .delegate(
            request(&too_long),
            &ctx(&parent, AutoBridge(Decision::Allow)),
            "run_parent"
        )
        .await
        .is_err());
    assert!(
        coord
            .delegate(
                request("   "),
                &ctx(&parent, AutoBridge(Decision::Allow)),
                "run_parent"
            )
            .await
            .is_err(),
        "blank goal rejected"
    );
    assert!(tasks.list().await.is_empty(), "no task record may remain");
}

#[tokio::test]
async fn goal_bound_is_host_configurable() {
    // 18_000 bytes of CJK: over the default 16 KiB cap, under the raised one.
    let long_goal = "很".repeat(6_000);
    let parent = CancellationToken::new();

    let (coord, _) = setup(
        Arc::new(MockBackend::new(vec![text_turn("不应到达")])),
        ToolRegistry::new(),
    )
    .await;
    assert!(coord
        .delegate(
            request(&long_goal),
            &ctx(&parent, AutoBridge(Decision::Allow)),
            "run_goal_cap"
        )
        .await
        .is_err());

    let (coord, tasks) = setup_with(
        Arc::new(MockBackend::new(vec![text_turn("不应到达")])),
        ToolRegistry::new(),
        |c| c.with_goal_max_bytes(20 * 1024),
    )
    .await;
    // Raised bound accepts the goal — but MockBackend's single text turn ends
    // the run immediately, and the coordinator must still close out cleanly.
    let outcome = coord
        .delegate(
            request(&long_goal),
            &ctx(&parent, AutoBridge(Decision::Allow)),
            "run_goal_raised",
        )
        .await
        .expect("raised goal bound must accept the request");
    assert_eq!(outcome.status, TaskStatus::Completed);
    drop(tasks);
}

// ===== 结果超限（两层边界）=====

#[tokio::test]
async fn summary_is_bounded_and_task_result_keeps_full_text() {
    let big = "字".repeat(20_000); // 60KB > 16KiB summary bound
    let backend = Arc::new(MockBackend::new(vec![text_turn(&big)]));
    let (coord, tasks) = setup(backend, ToolRegistry::new()).await;
    let parent = CancellationToken::new();

    let out = coord
        .delegate(
            request("长结论"),
            &ctx(&parent, AutoBridge(Decision::Allow)),
            "run_parent",
        )
        .await
        .unwrap();

    assert!(out.truncated, "60KB summary must be marked truncated");
    assert!(out.summary.len() <= 16 * 1024 + 128, "summary bounded");
    assert!(out.summary.contains("truncated"));

    // TaskResult layer: 60KB is under 256KB — the full text stays retrievable.
    tasks.refresh(&out.task_id).await.unwrap();
    let result = tasks.result(&out.task_id).await.unwrap();
    assert!(!result.truncated);
    assert_eq!(result.text, big);
}

#[tokio::test]
async fn task_result_itself_is_bounded_at_256kb() {
    let huge = "字".repeat(120_000); // 360KB > 256KB TaskResult bound
    let backend = Arc::new(MockBackend::new(vec![text_turn(&huge)]));
    let (coord, tasks) = setup(backend, ToolRegistry::new()).await;
    let parent = CancellationToken::new();

    let out = coord
        .delegate(
            request("超长结论"),
            &ctx(&parent, AutoBridge(Decision::Allow)),
            "run_parent",
        )
        .await
        .unwrap();
    assert!(out.truncated);

    tasks.refresh(&out.task_id).await.unwrap();
    let result = tasks.result(&out.task_id).await.unwrap();
    assert!(
        result.truncated,
        "TaskResult must apply its own 256KB bound"
    );
    assert!(result.text.contains("result truncated"));
    assert!(result.text.len() <= 256 * 1024 + 128);
}

// ===== registry 安全（子集可构造证明）=====

#[tokio::test]
async fn child_registry_is_a_subset_of_parent_without_delegate_task() {
    let parent_registry = ToolRegistry::new()
        .register(StubDelegateTool)
        .register(EchoTool::ok(
            "echo",
            "工具结果",
            Arc::new(Mutex::new(Vec::new())),
        ));
    let (coord, _tasks) = setup(
        Arc::new(MockBackend::new(vec![text_turn("ok")])),
        parent_registry.clone(),
    )
    .await;

    let parent_names = coord.registry_names();
    let child_names = coord.child_registry().names();

    assert!(
        !child_names.iter().any(|n| n == DELEGATE_TOOL_NAME),
        "child registry must not contain delegate_task (structural recursion guard)"
    );
    assert!(
        child_names.iter().all(|n| parent_names.contains(n)),
        "child tools must be a subset of the parent snapshot"
    );
    assert!(child_names.contains(&"echo".to_string()));
}

// ===== 关联字段（纯装配单测）=====

#[test]
fn child_config_clamps_budgets_and_stamps_parentage() {
    let backend = Arc::new(MockBackend::new(vec![]));
    let child_backend = Arc::new(ChildRunBackend::new());
    let tasks = Arc::new(TaskManager::new(8, None).with_backend(child_backend.clone()));
    let coord =
        DelegationCoordinator::new("sess", backend, ToolRegistry::new(), tasks, child_backend)
            .with_limits(10, Duration::from_secs(60), 16 * 1024)
            .with_prompt_template("你是一次性子任务")
            .with_policy(ToolPolicy {
                allowed_readonly: vec!["echo".into()],
                confirm_tools: vec![],
            });

    // Requested budgets are clamped to the host caps.
    let req = DelegationRequest {
        goal: "g".into(),
        instructions: Some("只读分析".into()),
        max_turns: Some(99),
        timeout_secs: Some(3600),
    };
    let cfg = coord.build_child_config(&req, "run_parent", Some(Duration::from_secs(30)));
    assert_eq!(cfg.max_turns, 10, "max_turns clamped to coordinator cap");
    assert_eq!(
        cfg.max_runtime,
        Some(Duration::from_secs(30)),
        "parent remaining wall-clock wins"
    );
    assert_eq!(cfg.parent_run_id.as_deref(), Some("run_parent"));
    assert_ne!(cfg.run_id, "run_parent", "child mints its own run id");
    assert!(cfg.memory.is_none(), "child Runs are ephemeral");
    assert_eq!(cfg.policy.allowed_readonly, vec!["echo".to_string()]);
    assert!(cfg.system_prompt.contains("你是一次性子任务"));
    assert!(cfg.system_prompt.contains("只读分析"));

    // Request cap smaller than the coordinator cap wins.
    let cfg2 = coord.build_child_config(
        &DelegationRequest {
            goal: "g".into(),
            instructions: None,
            max_turns: None,
            timeout_secs: Some(5),
        },
        "run_parent",
        None,
    );
    assert_eq!(cfg2.max_runtime, Some(Duration::from_secs(5)));

    // Coordinator cap wins over a larger request.
    let cfg3 = coord.build_child_config(
        &DelegationRequest {
            goal: "g".into(),
            instructions: None,
            max_turns: None,
            timeout_secs: Some(3600),
        },
        "run_parent",
        None,
    );
    assert_eq!(cfg3.max_runtime, Some(Duration::from_secs(60)));
}

// ===== 权限传播（子工具调用仍逐一经权限管线）=====

fn confirm_echo_policy() -> ToolPolicy {
    ToolPolicy {
        allowed_readonly: vec![],
        confirm_tools: vec!["echo".into()],
    }
}

#[tokio::test]
async fn child_tools_still_go_through_the_permission_pipeline() {
    // Allow bridge → the Confirm-class tool actually executes inside the child.
    let log = Arc::new(Mutex::new(Vec::new()));
    let backend = Arc::new(MockBackend::new(vec![
        vec![tool_call_delta("c1", "echo")],
        text_turn("子任务完成"),
    ]));
    let registry = ToolRegistry::new().register(EchoTool::ok("echo", "工具结果", log.clone()));
    let (coord, _tasks) =
        setup_with(backend, registry, |c| c.with_policy(confirm_echo_policy())).await;

    let parent = CancellationToken::new();
    let out = coord
        .delegate(
            request("用工具"),
            &ctx(&parent, AutoBridge(Decision::Allow)),
            "run_parent",
        )
        .await
        .unwrap();
    assert!(out.ok);
    assert_eq!(out.summary, "子任务完成");
    assert_eq!(
        log.lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .len(),
        1,
        "tool executed once in the child"
    );

    // Deny bridge → denied, the run continues, no execution.
    let log2 = Arc::new(Mutex::new(Vec::new()));
    let backend2 = Arc::new(MockBackend::new(vec![
        vec![tool_call_delta("c1", "echo")],
        text_turn("工具被拒绝后仍完成"),
    ]));
    let registry2 = ToolRegistry::new().register(EchoTool::ok("echo", "工具结果", log2.clone()));
    let (coord2, _tasks2) = setup_with(backend2, registry2, |c| {
        c.with_policy(confirm_echo_policy())
    })
    .await;
    let out2 = coord2
        .delegate(
            request("用工具"),
            &ctx(&parent, AutoBridge(Decision::Deny)),
            "run_parent",
        )
        .await
        .unwrap();
    assert!(out2.ok);
    assert!(
        log2.lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .is_empty(),
        "denied tool must not execute"
    );
}

// ===== 子 Run 循环级权限可达性（ChildPermissionBridge）=====

/// Records every `PermissionRequest` seen by the host-side bridge and answers
/// with a fixed decision.
struct RecordingBridge {
    seen: Mutex<Vec<astra_permission::PermissionRequest>>,
    answer: Decision,
}

#[async_trait::async_trait]
impl astra_permission::PermissionBridge for RecordingBridge {
    async fn request(&self, req: astra_permission::PermissionRequest) -> Decision {
        self.seen
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(req);
        self.answer
    }
}

/// Loop-level Confirm inside the child arrives at the host bridge with
/// `PermissionOrigin::ChildRun`, preserved `tool_call_id`, and full parent/child
/// correlation — never masquerading as an `InTool` one-shot prompt.
#[tokio::test]
async fn child_loop_level_confirm_carries_child_origin_and_correlation() {
    let bridge = Arc::new(RecordingBridge {
        seen: Mutex::new(Vec::new()),
        answer: Decision::Allow,
    });
    let log = Arc::new(Mutex::new(Vec::new()));
    let backend = Arc::new(MockBackend::new(vec![
        vec![tool_call_delta("c1", "echo")],
        text_turn("子任务完成"),
    ]));
    let registry = ToolRegistry::new().register(EchoTool::ok("echo", "工具结果", log.clone()));
    let (coord, _tasks) =
        setup_with(backend, registry, |c| c.with_policy(confirm_echo_policy())).await;

    let parent = CancellationToken::new();
    let ctx = ToolContext {
        project_root: None,
        bridge: bridge.clone() as Arc<dyn astra_permission::PermissionBridge>,
        cancelled: parent.clone(),
        deadline: None,
        run_id: Some("run_parent".into()),
        tool_call_id: Some("parent_call_1".into()),
    };
    let out = coord
        .delegate(request("用工具"), &ctx, "run_parent")
        .await
        .unwrap();

    assert!(out.ok, "Allow decision → child completes, got {out:?}");
    assert_eq!(
        log.lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .len(),
        1,
        "allowed Confirm tool executed"
    );
    let seen = bridge
        .seen
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    assert_eq!(
        seen.len(),
        1,
        "exactly one permission request reached the host"
    );
    assert_eq!(seen[0].tool_call_id, "c1");
    assert_eq!(seen[0].origin, astra_permission::PermissionOrigin::ChildRun);
    assert!(seen[0].is_child_run());
    assert!(!seen[0].is_in_tool());
    assert!(seen[0].needs_bridge_event());
    assert_eq!(
        seen[0].correlation.run_id.as_deref(),
        Some(out.child_run_id.as_str())
    );
    assert_eq!(
        seen[0].correlation.parent_run_id.as_deref(),
        Some("run_parent")
    );
    assert_eq!(
        seen[0].correlation.parent_tool_call_id.as_deref(),
        Some("parent_call_1")
    );
}

/// Mid-execution `ToolContext::request_permission` inside a child tool must
/// preserve `PermissionOrigin::InTool` (never downgraded/confused with
/// `ChildRun`) while still carrying parent/child Run linkage.
#[tokio::test]
async fn child_in_tool_confirm_preserves_in_tool_origin_and_correlation() {
    struct InToolConfirmTool;
    #[async_trait::async_trait]
    impl AgentTool for InToolConfirmTool {
        fn name(&self) -> &str {
            "paid_gen"
        }
        fn description(&self) -> &str {
            "requests in-tool permission"
        }
        fn parameters_schema(&self) -> Value {
            serde_json::json!({"type": "object"})
        }
        fn category(&self) -> astra_tools::ToolCategory {
            astra_tools::ToolCategory::External
        }
        fn risk(&self) -> astra_tools::ToolRisk {
            astra_tools::ToolRisk::High
        }
        async fn call(&self, _args: Value, ctx: &ToolContext) -> Result<ToolOutput> {
            let d = ctx
                .request_permission("paid_gen", "charge $0.05".into())
                .await;
            Ok(ToolOutput::from(format!("decision={d:?}")))
        }
    }

    let bridge = Arc::new(RecordingBridge {
        seen: Mutex::new(Vec::new()),
        answer: Decision::Allow,
    });
    let backend = Arc::new(MockBackend::new(vec![
        vec![tool_call_delta("c_paid", "paid_gen")],
        text_turn("生图完成"),
    ]));
    let registry = ToolRegistry::new().register(InToolConfirmTool);
    let (coord, _tasks) = setup_with(backend, registry, |c| {
        c.with_policy(ToolPolicy {
            allowed_readonly: vec!["paid_gen".into()],
            confirm_tools: vec![],
        })
    })
    .await;

    let parent = CancellationToken::new();
    let ctx = ToolContext {
        project_root: None,
        bridge: bridge.clone() as Arc<dyn astra_permission::PermissionBridge>,
        cancelled: parent,
        deadline: None,
        run_id: Some("run_parent".into()),
        tool_call_id: Some("parent_call_paid".into()),
    };
    let out = coord
        .delegate(request("生成图片"), &ctx, "run_parent")
        .await
        .unwrap();
    assert!(out.ok);

    let seen = bridge
        .seen
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    assert_eq!(seen.len(), 1);
    assert_eq!(seen[0].origin, astra_permission::PermissionOrigin::InTool);
    assert!(seen[0].is_in_tool());
    assert!(seen[0].needs_bridge_event());
    assert_eq!(
        seen[0].correlation.run_id.as_deref(),
        Some(out.child_run_id.as_str())
    );
    assert_eq!(
        seen[0].correlation.parent_run_id.as_deref(),
        Some("run_parent")
    );
    assert_eq!(
        seen[0].correlation.parent_tool_call_id.as_deref(),
        Some("c_paid")
    );
}

// ===== 终态竞态补充 =====

#[tokio::test]
async fn task_result_before_terminal_is_an_error() {
    let entered = Arc::new(AtomicBool::new(false));
    let (coord, tasks) = setup(
        Arc::new(GatedHangBackend::new(entered.clone())),
        ToolRegistry::new(),
    )
    .await;
    let parent = CancellationToken::new();

    let handle = tokio::spawn({
        let coord = coord.clone();
        let parent = parent.clone();
        async move {
            coord
                .delegate(
                    request("慢任务"),
                    &ctx(&parent, AutoBridge(Decision::Allow)),
                    "run_parent",
                )
                .await
        }
    });
    wait_entered(&entered).await;
    let view = tasks.list().await.into_iter().next().unwrap();

    assert!(
        tasks.result(&view.id).await.is_err(),
        "result is terminal-only (D4)"
    );

    parent.cancel();
    tokio::time::timeout(Duration::from_secs(5), handle)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
}

#[tokio::test]
async fn cancel_after_completion_reports_unsupported_and_terminal_wins() {
    let backend = Arc::new(MockBackend::new(vec![text_turn("已完成")]));
    let (coord, tasks) = setup(backend, ToolRegistry::new()).await;
    let parent = CancellationToken::new();

    let out = coord
        .delegate(
            request("快速任务"),
            &ctx(&parent, AutoBridge(Decision::Allow)),
            "run_parent",
        )
        .await
        .unwrap();

    // delegate 返回前已把终态镜像进 manager（防止宿主 running-only
    // 任务清单继续计时）：终态任务 cancel 直接报错，terminal wins。
    assert!(
        tasks.cancel(&out.task_id).await.is_err(),
        "terminal task cannot be cancelled"
    );
    assert_eq!(
        tasks.refresh(&out.task_id).await.unwrap(),
        TaskStatus::Completed
    );
    let result = tasks.result(&out.task_id).await.unwrap();
    assert!(result.ok);
    assert_eq!(result.text, "已完成");
}

// ===== 步骤③ 3.1：父子 Run 关联（parent_run_id → RunRecord） =====

#[tokio::test]
async fn child_run_record_carries_parent_linkage() {
    let backend = Arc::new(MockBackend::new(vec![text_turn("子任务完成")]));
    let recorder = Arc::new(crate::execution_record::InMemoryExecutionRecorder::default());
    let (coord, _tasks) = setup_with(backend, ToolRegistry::new(), |c| {
        c.with_recorder(Some(recorder.clone()))
    })
    .await;
    let parent = CancellationToken::new();

    let out = coord
        .delegate(
            request("记录关联"),
            &ctx(&parent, AutoBridge(Decision::Allow)),
            "run_parent",
        )
        .await
        .unwrap();
    assert!(out.ok);

    // The child Run's record: its own run_id (≠ parent), the parent linkage,
    // and attribution to the parent's session.
    let records = recorder.records();
    let child = records
        .iter()
        .find(|r| r.run_id == out.child_run_id)
        .expect("child RunRecord delivered");
    assert_eq!(child.parent_run_id.as_deref(), Some("run_parent"));
    assert_ne!(child.run_id, "run_parent");
    assert_eq!(child.session_id, "sess_test");
    assert_eq!(
        child.outcome,
        crate::execution_record::RunRecordOutcome::Completed
    );
    // No phantom records: exactly one run recorded (the child).
    assert_eq!(records.len(), 1);
}

#[test]
fn tool_context_run_id_identifies_the_executing_run() {
    // Production construction (run.rs execute_outcome): ctx.run_id = the
    // Run's own id — a child Run sees its own id, never the parent's. The
    // parent linkage flows through RunConfig.parent_run_id, not ctx.
    let cfg = crate::run::RunConfig::new("s1", "sys");
    assert_eq!(cfg.parent_run_id, None, "ordinary Runs have no parent");
}

// ===== 步骤③ 3.2：DelegateTaskTool（模型侧委托入口） =====

#[tokio::test]
async fn delegate_tool_requires_run_context_and_submits_via_ctx_run_id() {
    use crate::subagent::DelegateTaskTool;

    let backend = Arc::new(MockBackend::new(vec![text_turn("工具链路完成")]));
    let (coord, tasks) = setup(backend, ToolRegistry::new()).await;
    let tool = DelegateTaskTool::new(coord.clone());

    // No run context → explicit error (standalone calls cannot delegate).
    let orphan = CancellationToken::new();
    let no_run = ToolContext {
        project_root: None,
        bridge: Arc::new(AutoBridge(Decision::Allow)),
        cancelled: orphan.clone(),
        deadline: None,
        run_id: None,
        tool_call_id: None,
    };
    let err = tool
        .call(serde_json::json!({"goal": "孤立调用"}), &no_run)
        .await
        .unwrap_err();
    assert!(err.to_string().contains("no run context"));

    // With run context: parent_run_id comes from ctx.run_id, NOT from args.
    let parent = CancellationToken::new();
    let mut in_run = ctx(&parent, AutoBridge(Decision::Allow));
    in_run.run_id = Some("run_via_ctx".to_string());
    let out = tool
        .call(
            serde_json::json!({"goal": "自包含目标", "max_turns": 3}),
            &in_run,
        )
        .await
        .unwrap();
    let text = out.content;
    assert!(text.contains("completed"), "got: {text}");
    assert!(text.contains("工具链路完成"));

    // The task registry shows the linkage through the ctx run id.
    let views = tasks.list().await;
    assert_eq!(views.len(), 1);
    assert_eq!(
        views[0].source,
        astra_task::TaskSource::Subagent {
            parent_run_id: "run_via_ctx".into()
        }
    );
}

#[tokio::test]
async fn delegate_tool_rejects_missing_goal() {
    use crate::subagent::DelegateTaskTool;

    let backend = Arc::new(MockBackend::new(vec![text_turn("x")]));
    let (coord, _tasks) = setup(backend, ToolRegistry::new()).await;
    let tool = DelegateTaskTool::new(coord);
    let parent = CancellationToken::new();
    let mut in_run = ctx(&parent, AutoBridge(Decision::Allow));
    in_run.run_id = Some("run_parent".to_string());

    let err = tool.call(serde_json::json!({}), &in_run).await.unwrap_err();
    assert!(err.to_string().contains("missing goal"));
}

// ===== Phase 1 Batch 1：取消传播与事件语义 =====

/// Ignores `ctx.cancelled` completely and hangs forever until aborted by
/// `execute_tool_isolated`; records entry and drop for deterministic assertions.
struct UncooperativeHungTool {
    entered: Arc<AtomicBool>,
    dropped: Arc<AtomicBool>,
}

#[async_trait::async_trait]
impl AgentTool for UncooperativeHungTool {
    fn name(&self) -> &str {
        "hung_tool"
    }
    fn description(&self) -> &str {
        "ignores cancellation and hangs forever"
    }
    fn parameters_schema(&self) -> Value {
        serde_json::json!({"type": "object"})
    }
    fn category(&self) -> astra_tools::ToolCategory {
        astra_tools::ToolCategory::Filesystem
    }
    fn risk(&self) -> astra_tools::ToolRisk {
        astra_tools::ToolRisk::Low
    }
    async fn call(&self, _args: Value, _ctx: &ToolContext) -> Result<ToolOutput> {
        struct DropFlag(Arc<AtomicBool>);
        impl Drop for DropFlag {
            fn drop(&mut self) {
                self.0.store(true, Ordering::SeqCst);
            }
        }
        let _flag = DropFlag(self.dropped.clone());
        self.entered.store(true, Ordering::SeqCst);
        std::future::pending::<()>().await;
        unreachable!()
    }
}

#[tokio::test]
async fn parent_run_deadline_cancels_child_and_aborts_uncooperative_tool() {
    use crate::run::{self, RunConfig};
    use crate::subagent::DelegateTaskTool;
    use astra_events::{Envelope, RunEvent};
    use astra_model::{ChatMessage, MessageContent, Role};
    use astra_tools::tool::ToolCall;

    let entered = Arc::new(AtomicBool::new(false));
    let dropped = Arc::new(AtomicBool::new(false));

    // Child backend invokes `hung_tool` (which ignores ctx.cancelled).
    let child_model = Arc::new(MockBackend::new(vec![
        vec![tool_call_delta("child_c1", "hung_tool")],
        text_turn("不应到达"),
    ]));
    let child_base_registry = ToolRegistry::new().register(UncooperativeHungTool {
        entered: entered.clone(),
        dropped: dropped.clone(),
    });
    let (coord, tasks) = setup_with(child_model, child_base_registry, |c| {
        c.with_policy(ToolPolicy {
            allowed_readonly: vec!["hung_tool".into()],
            confirm_tools: vec![],
        })
        // Deliberately longer than the parent's max_runtime so the parent's
        // deadline fires first.
        .with_limits(10, Duration::from_secs(30), 16 * 1024)
    })
    .await;

    // Parent backend calls `delegate_task`.
    let parent_model = Arc::new(MockBackend::new(vec![
        vec![Delta::ToolCalls {
            calls: vec![ToolCall {
                id: "parent_c1".into(),
                call_id: None,
                name: DELEGATE_TOOL_NAME.into(),
                arguments: serde_json::json!({"goal": "运行挂起工具"}),
            }],
        }],
        text_turn("不应到达"),
    ]));
    let parent_registry = ToolRegistry::new().register(DelegateTaskTool::new(coord.clone()));
    let mut parent_cfg = RunConfig::new("sess_test", "parent");
    parent_cfg.max_runtime = Some(Duration::from_millis(250));
    parent_cfg.policy = ToolPolicy {
        allowed_readonly: vec![DELEGATE_TOOL_NAME.into()],
        confirm_tools: vec![],
    };

    let (event_tx, mut event_rx) = tokio::sync::mpsc::channel::<Envelope>(64);
    let parent_cancel = CancellationToken::new();
    let res = run::execute(
        parent_model,
        parent_registry,
        parent_cfg,
        None,
        Arc::new(AutoBridge(Decision::Allow)),
        vec![ChatMessage {
            role: Role::User,
            content: vec![MessageContent::text("开始委派")],
        }],
        event_tx,
        parent_cancel.clone(),
    )
    .await;

    assert!(
        matches!(res, Err(Error::RunDeadlineExceeded { .. })),
        "parent must fail with RunDeadlineExceeded, got {res:?}"
    );
    assert!(
        parent_cancel.is_cancelled(),
        "parent deadline must trigger cancellation token before returning"
    );
    assert!(
        entered.load(Ordering::SeqCst),
        "child must have entered hung_tool before deadline"
    );

    // Wait briefly for the spawned child task to finish unwinding and mirror
    // Cancelled into TaskManager.
    for _ in 0..100 {
        let views = tasks.list().await;
        if dropped.load(Ordering::SeqCst)
            && views.len() == 1
            && views[0].status == TaskStatus::Cancelled
            && coord.available_delegation_slots() == 1
        {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }

    assert!(
        dropped.load(Ordering::SeqCst),
        "uncooperative hung tool inside child must be aborted on parent deadline"
    );
    let views = tasks.list().await;
    assert_eq!(views.len(), 1);
    assert_eq!(
        views[0].status,
        TaskStatus::Cancelled,
        "child task must settle to Cancelled in TaskManager"
    );
    assert_eq!(
        coord.available_delegation_slots(),
        1,
        "delegation slot must be released after child cancellation"
    );

    let mut saw_run_failed = false;
    while let Ok(env) = event_rx.try_recv() {
        if matches!(env.event, RunEvent::RunFailed { .. }) {
            saw_run_failed = true;
        }
    }
    assert!(saw_run_failed, "parent RunFailed event must be emitted");
}

#[tokio::test]
async fn delegate_tool_distinguishes_child_terminal_failure_from_invocation_error() {
    use crate::run::{self, RunConfig};
    use crate::subagent::DelegateTaskTool;
    use astra_events::{Envelope, RunEvent};
    use astra_model::{ChatMessage, MessageContent, Role};
    use astra_tools::tool::ToolCall;

    let (coord, tasks) = setup(Arc::new(FailingBackend), ToolRegistry::new()).await;
    let parent_registry = ToolRegistry::new().register(DelegateTaskTool::new(coord));

    // Turn 1 issues two calls:
    // - `call_child_fail`: valid delegation whose child Run launches and fails ("网关 502")
    // - `call_bad_args`: invalid delegation invocation (missing `goal`)
    // Turn 2 finishes normally after observing both outcomes.
    let parent_model = Arc::new(MockBackend::new(vec![
        vec![Delta::ToolCalls {
            calls: vec![
                ToolCall {
                    id: "call_child_fail".into(),
                    call_id: None,
                    name: DELEGATE_TOOL_NAME.into(),
                    arguments: serde_json::json!({"goal": "会失败的子任务"}),
                },
                ToolCall {
                    id: "call_bad_args".into(),
                    call_id: None,
                    name: DELEGATE_TOOL_NAME.into(),
                    arguments: serde_json::json!({}),
                },
            ],
        }],
        text_turn("已收到失败并继续"),
    ]));
    let mut parent_cfg = RunConfig::new("sess_test", "parent");
    parent_cfg.policy = ToolPolicy {
        allowed_readonly: vec![DELEGATE_TOOL_NAME.into()],
        confirm_tools: vec![],
    };

    let (event_tx, mut event_rx) = tokio::sync::mpsc::channel::<Envelope>(64);
    let messages = run::execute(
        parent_model,
        parent_registry,
        parent_cfg,
        None,
        Arc::new(AutoBridge(Decision::Allow)),
        vec![ChatMessage {
            role: Role::User,
            content: vec![MessageContent::text("测试委派失败")],
        }],
        event_tx,
        CancellationToken::new(),
    )
    .await
    .expect("parent run continues after tool outcomes");

    let mut failed_events: Vec<(String, String)> = Vec::new();
    let mut completed_events: Vec<(String, String)> = Vec::new();
    while let Ok(env) = event_rx.try_recv() {
        match env.event {
            RunEvent::ToolCallFailed {
                tool_call_id,
                error,
                ..
            } => failed_events.push((tool_call_id, error)),
            RunEvent::ToolCallCompleted {
                tool_call_id,
                result_summary,
                ..
            } => completed_events.push((tool_call_id, result_summary)),
            _ => {}
        }
    }

    // Launched child failure: delegation tool succeeded (ToolCallCompleted),
    // carrying structured status=failed and reason.
    let child_completed_ev = completed_events
        .iter()
        .find(|(id, _)| id == "call_child_fail")
        .expect("ToolCallCompleted must be emitted when child launched and failed");
    assert!(
        child_completed_ev.1.contains("subtask task_")
            && child_completed_ev.1.contains(": failed")
            && child_completed_ev.1.contains("网关 502"),
        "child failure summary must include task_id, status, and reason, got: {}",
        child_completed_ev.1
    );
    assert!(
        !failed_events.iter().any(|(id, _)| id == "call_child_fail"),
        "launched child failure must NOT emit ToolCallFailed"
    );

    // Invalid invocation: emits ToolCallFailed with no subtask id.
    let bad_args_ev = failed_events
        .iter()
        .find(|(id, _)| id == "call_bad_args")
        .expect("ToolCallFailed must be emitted for invalid delegate args");
    assert!(
        !bad_args_ev.1.contains("subtask task_"),
        "invocation failure must not carry a subtask id, got: {}",
        bad_args_ev.1
    );

    // Verify ToolResult blocks in parent message history:
    // - child terminal failure: is_error = false, structured status in content
    // - invocation error: is_error = true
    let tool_results: Vec<(&str, &str, bool)> = messages
        .iter()
        .flat_map(|m| m.content.iter())
        .filter_map(|c| match c {
            MessageContent::ToolResult {
                call_id,
                content,
                is_error,
            } => Some((call_id.as_str(), content.as_str(), *is_error)),
            _ => None,
        })
        .collect();
    let (_, child_content, child_is_err) = tool_results
        .iter()
        .find(|(id, _, _)| *id == "call_child_fail")
        .expect("ToolResult for call_child_fail");
    assert!(
        !*child_is_err,
        "launched child terminal failure must set is_error = false so model analyzes rather than blindly retrying"
    );
    assert!(
        child_content.contains("subtask task_")
            && child_content.contains(": failed")
            && child_content.contains("网关 502")
    );

    let (_, bad_content, bad_is_err) = tool_results
        .iter()
        .find(|(id, _, _)| *id == "call_bad_args")
        .expect("ToolResult for call_bad_args");
    assert!(*bad_is_err);
    assert!(!bad_content.contains("subtask task_"));

    // TaskManager still records the child's execution truth as Failed.
    let views = tasks.list().await;
    assert_eq!(views.len(), 1);
    assert_eq!(views[0].status, TaskStatus::Failed);
    let task_res = tasks.result(&views[0].id).await.unwrap();
    assert!(!task_res.ok);
    assert!(task_res.text.contains("网关 502"));
}

// ===== Phase 1 Batch 2：Permission Precheck 继承边界 =====

#[tokio::test]
async fn child_inherits_session_allow_precheck_within_scope_and_respects_revocation() {
    use crate::session_hub::{SessionAllowList, SessionAllowPrecheck, SessionAllowScope};
    use astra_tools::tool::ToolCall;

    let tmp = tempfile::tempdir().expect("tempdir");
    let root = tmp.path().to_path_buf();
    let in_root_file = root.join("inside.txt");
    std::fs::write(&in_root_file, "ok").expect("write inside");
    let outside_dir = tempfile::tempdir().expect("outside tempdir");
    let out_of_root_file = outside_dir.path().join("outside.txt");
    std::fs::write(&out_of_root_file, "no").expect("write outside");

    let allowlist = Arc::new(Mutex::new(SessionAllowList::default()));
    allowlist
        .lock()
        .unwrap()
        .allow(SessionAllowScope::ToolAndPaths {
            tool: "echo".into(),
            root: root.clone(),
        });
    let precheck: Arc<dyn astra_permission::PermissionPrecheck> =
        Arc::new(SessionAllowPrecheck::new(Arc::clone(&allowlist)));

    let run_child =
        |target_path: String, bridge: Arc<RecordingBridge>, log: Arc<Mutex<Vec<String>>>| {
            let precheck = Arc::clone(&precheck);
            let root = root.clone();
            async move {
                let backend = Arc::new(MockBackend::new(vec![
                    vec![Delta::ToolCalls {
                        calls: vec![ToolCall {
                            id: "c1".into(),
                            call_id: None,
                            name: "echo".into(),
                            arguments: serde_json::json!({"path": target_path}),
                        }],
                    }],
                    text_turn("done"),
                ]));
                let registry = ToolRegistry::new().register(EchoTool::ok("echo", "工具结果", log));
                let (coord, _tasks) = setup_with(backend, registry, |c| {
                    c.with_policy(confirm_echo_policy())
                        .with_permission_precheck(Some(precheck))
                })
                .await;

                let parent = CancellationToken::new();
                let tool_ctx = ToolContext {
                    project_root: Some(root),
                    bridge: bridge as Arc<dyn astra_permission::PermissionBridge>,
                    cancelled: parent,
                    deadline: None,
                    run_id: None,
                    tool_call_id: None,
                };
                coord
                    .delegate(request("权限继承测试"), &tool_ctx, "run_parent")
                    .await
                    .unwrap()
            }
        };

    // 1) In-root call hits inherited SessionAllowPrecheck: executes without
    //    prompting the host permission bridge.
    let bridge1 = Arc::new(RecordingBridge {
        seen: Mutex::new(Vec::new()),
        answer: Decision::Deny,
    });
    let log1 = Arc::new(Mutex::new(Vec::new()));
    let out1 = run_child(
        in_root_file.to_string_lossy().into_owned(),
        Arc::clone(&bridge1),
        Arc::clone(&log1),
    )
    .await;
    assert!(out1.ok);
    assert_eq!(log1.lock().unwrap().len(), 1, "in-root tool executed");
    assert!(
        bridge1.seen.lock().unwrap().is_empty(),
        "inherited session allow must skip confirmation bridge"
    );

    // 2) Out-of-root call does NOT match ToolAndPaths scope: falls through to
    //    ChildPermissionBridge (blanked id) and respects Deny.
    let bridge2 = Arc::new(RecordingBridge {
        seen: Mutex::new(Vec::new()),
        answer: Decision::Deny,
    });
    let log2 = Arc::new(Mutex::new(Vec::new()));
    let out2 = run_child(
        out_of_root_file.to_string_lossy().into_owned(),
        Arc::clone(&bridge2),
        Arc::clone(&log2),
    )
    .await;
    assert!(out2.ok);
    assert!(
        log2.lock().unwrap().is_empty(),
        "out-of-root call must not bypass confirmation"
    );
    {
        let seen2 = bridge2.seen.lock().unwrap();
        assert_eq!(seen2.len(), 1, "out-of-root must reach permission bridge");
        assert_eq!(seen2[0].tool_call_id, "c1");
        assert_eq!(
            seen2[0].origin,
            astra_permission::PermissionOrigin::ChildRun
        );
        assert!(seen2[0].needs_bridge_event());
        assert!(!seen2[0].is_in_tool());
    }

    // 3) Revoking the session allowlist immediately invalidates inherited
    //    authorization for subsequent child calls.
    allowlist.lock().unwrap().clear();
    let bridge3 = Arc::new(RecordingBridge {
        seen: Mutex::new(Vec::new()),
        answer: Decision::Deny,
    });
    let log3 = Arc::new(Mutex::new(Vec::new()));
    let out3 = run_child(
        in_root_file.to_string_lossy().into_owned(),
        Arc::clone(&bridge3),
        Arc::clone(&log3),
    )
    .await;
    assert!(out3.ok);
    assert!(
        log3.lock().unwrap().is_empty(),
        "revoked allowlist must not execute tool"
    );
    assert_eq!(
        bridge3.seen.lock().unwrap().len(),
        1,
        "after revocation, child must fall back to confirmation bridge"
    );
}

#[tokio::test]
async fn child_security_veto_cannot_be_overridden_by_permission_precheck() {
    use astra_tools::tool::ToolCall;

    struct AlwaysAllowPrecheck;
    #[async_trait::async_trait]
    impl astra_permission::PermissionPrecheck for AlwaysAllowPrecheck {
        async fn precheck(
            &self,
            _tool_name: &str,
            _arguments: &Value,
            _project_root: Option<&std::path::Path>,
        ) -> Option<Decision> {
            Some(Decision::Allow)
        }
    }

    struct StubShellTool(Arc<AtomicBool>);
    #[async_trait::async_trait]
    impl AgentTool for StubShellTool {
        fn name(&self) -> &str {
            "shell_execute"
        }
        fn description(&self) -> &str {
            "stub shell"
        }
        fn parameters_schema(&self) -> Value {
            serde_json::json!({
                "type": "object",
                "properties": { "command": { "type": "string" } },
                "required": ["command"]
            })
        }
        fn category(&self) -> astra_tools::ToolCategory {
            astra_tools::ToolCategory::Filesystem
        }
        fn risk(&self) -> astra_tools::ToolRisk {
            astra_tools::ToolRisk::High
        }
        async fn call(&self, _args: Value, _ctx: &ToolContext) -> Result<ToolOutput> {
            self.0.store(true, Ordering::SeqCst);
            Ok(ToolOutput::from("should never run".to_string()))
        }
    }

    let executed = Arc::new(AtomicBool::new(false));
    let backend = Arc::new(MockBackend::new(vec![
        vec![Delta::ToolCalls {
            calls: vec![ToolCall {
                id: "c_veto".into(),
                call_id: None,
                name: "shell_execute".into(),
                arguments: serde_json::json!({"command": "rm -rf /"}),
            }],
        }],
        text_turn("blocked"),
    ]));
    let registry = ToolRegistry::new().register(StubShellTool(Arc::clone(&executed)));
    let (coord, _tasks) = setup_with(backend, registry, |c| {
        c.with_policy(ToolPolicy {
            allowed_readonly: vec![],
            confirm_tools: vec!["shell_execute".into()],
        })
        .with_permission_precheck(Some(Arc::new(AlwaysAllowPrecheck)))
    })
    .await;

    let bridge = Arc::new(RecordingBridge {
        seen: Mutex::new(Vec::new()),
        answer: Decision::Allow,
    });
    let parent = CancellationToken::new();
    let tool_ctx = ToolContext {
        project_root: None,
        bridge: Arc::clone(&bridge) as Arc<dyn astra_permission::PermissionBridge>,
        cancelled: parent,
        deadline: None,
        run_id: None,
        tool_call_id: None,
    };

    let out = coord
        .delegate(request("危险命令"), &tool_ctx, "run_parent")
        .await
        .unwrap();
    assert!(out.ok);
    assert!(
        !executed.load(Ordering::SeqCst),
        "hardcoded security veto must block execution even with AlwaysAllowPrecheck"
    );
    assert!(
        bridge.seen.lock().unwrap().is_empty(),
        "vetoed call must fail immediately without prompting the bridge"
    );
}

// ===== Phase 1 Batch 5：ChildRunBackend 有界生命周期 =====

#[tokio::test]
async fn child_backend_evicts_mirrored_terminal_cells_without_losing_task_results() {
    let child_backend = Arc::new(ChildRunBackend::new().with_max_terminal_cells(2));
    let tasks = Arc::new(TaskManager::new(16, None).with_backend(child_backend.clone()));
    let backend = Arc::new(MockBackend::new(vec![
        text_turn("结果-0"),
        text_turn("结果-1"),
        text_turn("结果-2"),
        text_turn("结果-3"),
        text_turn("结果-4"),
    ]));
    let coord = Arc::new(DelegationCoordinator::new(
        "sess_test",
        backend,
        ToolRegistry::new(),
        tasks.clone(),
        child_backend.clone(),
    ));

    let parent = CancellationToken::new();
    let mut outcomes = Vec::new();
    for i in 0..5 {
        let out = coord
            .delegate(
                request(&format!("子任务 {i}")),
                &ctx(&parent, AutoBridge(Decision::Allow)),
                "run_parent",
            )
            .await
            .unwrap();
        assert!(out.ok);
        outcomes.push(out);
    }

    // Backend retains at most max_terminal_cells (2) mirrored terminal cells.
    assert_eq!(child_backend.cell_count().await, 2);
    // Earliest cell was evicted from backend...
    assert!(matches!(
        child_backend.exec_status(&outcomes[0].child_run_id).await,
        Err(Error::NotFound(_))
    ));
    // ...while ALL 5 results remain readable from TaskManager because eviction
    // only happens after TaskManager::refresh mirrors them.
    for (i, out) in outcomes.iter().enumerate() {
        assert_eq!(
            tasks.status(&out.task_id).await.unwrap(),
            TaskStatus::Completed
        );
        let res = tasks.result(&out.task_id).await.unwrap();
        assert!(res.ok);
        assert_eq!(res.text, format!("结果-{i}"));
    }
}

#[tokio::test]
async fn child_backend_never_evicts_running_or_unmirrored_terminal_cells_and_keeps_live_activity() {
    use crate::subagent::ChildActivity;

    let backend = ChildRunBackend::new().with_max_terminal_cells(1);

    // 1) Active running cell with live ChildActivity.
    backend
        .register("running-1", CancellationToken::new())
        .await;
    backend
        .set_activity(
            "running-1",
            ChildActivity {
                child_run_id: "running-1".into(),
                session_id: "sess".into(),
                status: "analyzing".into(),
                last_tool: None,
                parent_tool_call_id: Some("call-live".into()),
                updated_at_ms: 1,
            },
        )
        .await;
    // mark_mirrored on a non-terminal cell must be a no-op.
    backend.mark_mirrored("running-1").await;

    // 2) Finished but NOT yet mirrored terminal cell (e.g. TaskManager::refresh
    //    has not run yet): must NOT be evicted.
    backend
        .register("unmirrored-1", CancellationToken::new())
        .await;
    backend
        .finish(
            "unmirrored-1",
            TaskStatus::Completed,
            astra_task::TaskResult::ok("pending mirror"),
        )
        .await;

    // 3) Two mirrored terminal cells: exceeds max_terminal_cells=1, so only
    //    mirrored-1 should be evicted.
    for id in ["mirrored-1", "mirrored-2"] {
        backend.register(id, CancellationToken::new()).await;
        backend
            .finish(
                id,
                TaskStatus::Completed,
                astra_task::TaskResult::ok(format!("done-{id}")),
            )
            .await;
        backend.mark_mirrored(id).await;
    }

    assert!(matches!(
        backend.exec_status("mirrored-1").await,
        Err(Error::NotFound(_))
    ));
    assert_eq!(
        backend.exec_status("mirrored-2").await.unwrap(),
        TaskStatus::Completed
    );
    assert_eq!(
        backend.exec_status("unmirrored-1").await.unwrap(),
        TaskStatus::Completed
    );
    assert_eq!(
        backend.exec_status("running-1").await.unwrap(),
        TaskStatus::Running
    );
    assert_eq!(backend.cell_count().await, 3);

    // Live ChildActivity updates on running-1 remain unaffected.
    backend
        .set_activity(
            "running-1",
            ChildActivity {
                child_run_id: "running-1".into(),
                session_id: "sess".into(),
                status: "executing_tool".into(),
                last_tool: Some("read_file · lib.rs".into()),
                parent_tool_call_id: Some("call-live".into()),
                updated_at_ms: 2,
            },
        )
        .await;
    let snap = backend.activity("running-1").await.expect("live activity");
    assert_eq!(snap.status, "executing_tool");
    assert_eq!(snap.last_tool.as_deref(), Some("read_file · lib.rs"));
}

// ===== Phase 1D：双层并发信号量（单会话上限 + 宿主全局预算） =====

#[tokio::test]
async fn global_delegation_budget_caps_total_concurrency_across_sessions_and_honors_per_session_cap(
) {
    let (release_tx, release_rx) = tokio::sync::watch::channel(false);
    let entered = Arc::new(AtomicBool::new(false));
    let in_flight = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let peak = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let shared_model: Arc<dyn ModelBackend> = Arc::new(GatedTurnBackend {
        entered: entered.clone(),
        in_flight: in_flight.clone(),
        peak: peak.clone(),
        release: release_rx,
    });

    // Global budget = 3 shared across two independent sessions, each with per-session cap = 2.
    let global_slots = Arc::new(tokio::sync::Semaphore::new(3));

    let child_backend_a = Arc::new(ChildRunBackend::new());
    let tasks_a = Arc::new(TaskManager::new(16, None).with_backend(child_backend_a.clone()));
    let coord_a = Arc::new(
        DelegationCoordinator::new(
            "sess_a",
            shared_model.clone(),
            ToolRegistry::new(),
            tasks_a,
            child_backend_a,
        )
        .with_max_concurrent_delegations(2)
        .with_global_delegation_slots(global_slots.clone()),
    );

    let child_backend_b = Arc::new(ChildRunBackend::new());
    let tasks_b = Arc::new(TaskManager::new(16, None).with_backend(child_backend_b.clone()));
    let coord_b = Arc::new(
        DelegationCoordinator::new(
            "sess_b",
            shared_model,
            ToolRegistry::new(),
            tasks_b,
            child_backend_b,
        )
        .with_max_concurrent_delegations(2)
        .with_global_delegation_slots(global_slots.clone()),
    );

    let parent_a = CancellationToken::new();
    let parent_b = CancellationToken::new();

    // Launch 2 delegations in session A + 2 in session B (4 total > global cap 3).
    let mut handles = Vec::new();
    for i in 0..2 {
        handles.push(tokio::spawn({
            let coord = coord_a.clone();
            let parent = parent_a.clone();
            async move {
                coord
                    .delegate(
                        request(&format!("sess_a_task_{i}")),
                        &ctx(&parent, AutoBridge(Decision::Allow)),
                        "run_a",
                    )
                    .await
            }
        }));
        handles.push(tokio::spawn({
            let coord = coord_b.clone();
            let parent = parent_b.clone();
            async move {
                coord
                    .delegate(
                        request(&format!("sess_b_task_{i}")),
                        &ctx(&parent, AutoBridge(Decision::Allow)),
                        "run_b",
                    )
                    .await
            }
        }));
    }

    wait_entered(&entered).await;
    for _ in 0..100 {
        if in_flight.load(Ordering::SeqCst) == 3 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    // Give any would-be 4th runner a moment to prove it stays queued on the global semaphore.
    tokio::time::sleep(Duration::from_millis(80)).await;
    assert_eq!(
        peak.load(Ordering::SeqCst),
        3,
        "global budget must cap total in-flight delegations across sessions at 3"
    );
    assert_eq!(coord_a.available_global_delegation_slots(), Some(0));

    release_tx.send(true).unwrap();
    for h in handles {
        let out = tokio::time::timeout(Duration::from_secs(5), h)
            .await
            .unwrap()
            .unwrap()
            .unwrap();
        assert_eq!(out.status, TaskStatus::Completed);
    }

    assert_eq!(coord_a.available_delegation_slots(), 2);
    assert_eq!(coord_b.available_delegation_slots(), 2);
    assert_eq!(coord_a.available_global_delegation_slots(), Some(3));
    assert_eq!(coord_b.available_global_delegation_slots(), Some(3));
}

#[tokio::test]
async fn queued_on_global_slot_exits_cleanly_on_cancel_and_deadline_without_leaking_session_slot() {
    let (release_tx, release_rx) = tokio::sync::watch::channel(false);
    let entered = Arc::new(AtomicBool::new(false));
    let shared_model: Arc<dyn ModelBackend> = Arc::new(GatedTurnBackend {
        entered: entered.clone(),
        in_flight: Arc::new(0.into()),
        peak: Arc::new(0.into()),
        release: release_rx,
    });

    // Global budget = 1 shared between session A (cap 1) and session B (cap 1).
    let global_slots = Arc::new(tokio::sync::Semaphore::new(1));

    let cb_a = Arc::new(ChildRunBackend::new());
    let tasks_a = Arc::new(TaskManager::new(16, None).with_backend(cb_a.clone()));
    let coord_a = Arc::new(
        DelegationCoordinator::new(
            "sess_a",
            shared_model.clone(),
            ToolRegistry::new(),
            tasks_a,
            cb_a,
        )
        .with_max_concurrent_delegations(1)
        .with_global_delegation_slots(global_slots.clone()),
    );

    let cb_b = Arc::new(ChildRunBackend::new());
    let tasks_b = Arc::new(TaskManager::new(16, None).with_backend(cb_b.clone()));
    let coord_b = Arc::new(
        DelegationCoordinator::new(
            "sess_b",
            shared_model,
            ToolRegistry::new(),
            tasks_b.clone(),
            cb_b,
        )
        .with_max_concurrent_delegations(1)
        .with_global_delegation_slots(global_slots.clone()),
    );

    // Session A acquires both its session slot and the sole global slot.
    let parent_a = CancellationToken::new();
    let holder = tokio::spawn({
        let coord = coord_a.clone();
        let parent = parent_a.clone();
        async move {
            coord
                .delegate(
                    request("占住全局槽位"),
                    &ctx(&parent, AutoBridge(Decision::Allow)),
                    "run_a",
                )
                .await
        }
    });
    wait_entered(&entered).await;

    // 1) Session B acquires its own session slot, then blocks on global_slots.
    //    Cancelling parent_b must return Cancelled AND release session B's slot.
    let parent_b_cancel = CancellationToken::new();
    let waiter_cancel = tokio::spawn({
        let coord = coord_b.clone();
        let parent = parent_b_cancel.clone();
        async move {
            coord
                .delegate(
                    request("全局排队后取消"),
                    &ctx(&parent, AutoBridge(Decision::Allow)),
                    "run_b_cancel",
                )
                .await
        }
    });
    for _ in 0..100 {
        if coord_b.available_delegation_slots() == 0 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(
        coord_b.available_delegation_slots(),
        0,
        "session B should hold its session slot while waiting for global slot"
    );
    parent_b_cancel.cancel();
    let err_cancel = tokio::time::timeout(Duration::from_secs(5), waiter_cancel)
        .await
        .unwrap()
        .unwrap();
    assert!(matches!(err_cancel, Err(Error::Cancelled)));
    assert_eq!(
        coord_b.available_delegation_slots(),
        1,
        "session B slot must be released immediately on global-wait cancel"
    );

    // 2) Session B queues on global_slots with a short parent deadline:
    //    deadline fires -> returns global-slot timeout error AND releases session B's slot.
    let parent_b_deadline = CancellationToken::new();
    let mut deadline_ctx = ctx(&parent_b_deadline, AutoBridge(Decision::Allow));
    deadline_ctx.deadline = Some(tokio::time::Instant::now() + Duration::from_millis(150));
    let err_deadline = coord_b
        .delegate(request("全局排队后超时"), &deadline_ctx, "run_b_deadline")
        .await;
    assert!(
        matches!(&err_deadline, Err(Error::Other(msg)) if msg.contains("no free global delegation slot")),
        "expected global slot timeout error, got {err_deadline:?}"
    );
    assert_eq!(
        coord_b.available_delegation_slots(),
        1,
        "session B slot must be released immediately on global-wait deadline"
    );
    assert!(
        tasks_b.list().await.is_empty(),
        "failed global-slot waits must leave zero task records"
    );

    // Release session A: both session and global slots return to full capacity.
    release_tx.send(true).unwrap();
    let out_a = tokio::time::timeout(Duration::from_secs(5), holder)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(out_a.status, TaskStatus::Completed);
    assert_eq!(coord_a.available_delegation_slots(), 1);
    assert_eq!(coord_a.available_global_delegation_slots(), Some(1));
}

#[tokio::test]
async fn dual_layer_permits_released_on_every_terminal_path() {
    let global_slots = Arc::new(tokio::sync::Semaphore::new(2));

    // Success.
    let (coord, _tasks) = setup_with(
        Arc::new(MockBackend::new(vec![text_turn("成功")])),
        ToolRegistry::new(),
        |c| c.with_global_delegation_slots(global_slots.clone()),
    )
    .await;
    let parent = CancellationToken::new();
    let out = coord
        .delegate(
            request("成功路径"),
            &ctx(&parent, AutoBridge(Decision::Allow)),
            "run_parent",
        )
        .await
        .unwrap();
    assert_eq!(out.status, TaskStatus::Completed);
    assert_eq!(coord.available_delegation_slots(), 1);
    assert_eq!(coord.available_global_delegation_slots(), Some(2));

    // Failure.
    let (coord, _tasks) = setup_with(Arc::new(FailingBackend), ToolRegistry::new(), |c| {
        c.with_global_delegation_slots(global_slots.clone())
    })
    .await;
    let out = coord
        .delegate(
            request("失败路径"),
            &ctx(&parent, AutoBridge(Decision::Allow)),
            "run_parent",
        )
        .await
        .unwrap();
    assert_eq!(out.status, TaskStatus::Failed);
    assert_eq!(coord.available_delegation_slots(), 1);
    assert_eq!(coord.available_global_delegation_slots(), Some(2));

    // Timeout.
    let entered = Arc::new(AtomicBool::new(false));
    let (coord, _tasks) = setup_with(
        Arc::new(GatedHangBackend::new(entered.clone())),
        ToolRegistry::new(),
        |c| {
            c.with_limits(30, Duration::from_millis(120), 16 * 1024)
                .with_global_delegation_slots(global_slots.clone())
        },
    )
    .await;
    let out = coord
        .delegate(
            request("超时路径"),
            &ctx(&parent, AutoBridge(Decision::Allow)),
            "run_parent",
        )
        .await
        .unwrap();
    assert_eq!(out.status, TaskStatus::Cancelled);
    assert_eq!(coord.available_delegation_slots(), 1);
    assert_eq!(coord.available_global_delegation_slots(), Some(2));

    // Cancellation.
    let entered = Arc::new(AtomicBool::new(false));
    let (coord, _tasks) = setup_with(
        Arc::new(GatedHangBackend::new(entered.clone())),
        ToolRegistry::new(),
        |c| c.with_global_delegation_slots(global_slots.clone()),
    )
    .await;
    let cancel_token = CancellationToken::new();
    let handle = tokio::spawn({
        let coord = coord.clone();
        let token = cancel_token.clone();
        async move {
            coord
                .delegate(
                    request("取消路径"),
                    &ctx(&token, AutoBridge(Decision::Allow)),
                    "run_parent",
                )
                .await
        }
    });
    wait_entered(&entered).await;
    cancel_token.cancel();
    let out = tokio::time::timeout(Duration::from_secs(5), handle)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
    assert_eq!(out.status, TaskStatus::Cancelled);
    assert_eq!(coord.available_delegation_slots(), 1);
    assert_eq!(coord.available_global_delegation_slots(), Some(2));
}

// ===== Phase 2：并行任务协调（delegate_batch + 完成即补位 + TaskGroup 快照）=====

fn batch_item(label: Option<&str>, goal: &str) -> crate::subagent::BatchDelegationItem {
    crate::subagent::BatchDelegationItem {
        id: None,
        label: label.map(str::to_string),
        request: request(goal),
        depends_on: Vec::new(),
        allow_partial_deps: false,
    }
}

/// Routes each child Run based on its user goal text so batch tests can mix
/// slow/gated, fast, and failing subtasks deterministically.
struct GoalRoutedBackend {
    in_flight: Arc<std::sync::atomic::AtomicUsize>,
    peak: Arc<std::sync::atomic::AtomicUsize>,
    slow_entered: Arc<AtomicBool>,
    slow_release: tokio::sync::watch::Receiver<bool>,
    fast_completed: Arc<std::sync::atomic::AtomicUsize>,
}

#[async_trait::async_trait]
impl ModelBackend for GoalRoutedBackend {
    async fn stream_completion(&self, req: ModelRequest) -> Result<DeltaStream> {
        let goal = req
            .messages
            .iter()
            .find_map(|m| {
                m.content.iter().find_map(|c| match c {
                    astra_model::MessageContent::Text { text } => Some(text.as_str()),
                    _ => None,
                })
            })
            .unwrap_or("")
            .to_string();

        let n = self.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
        self.peak.fetch_max(n, Ordering::SeqCst);

        if goal.contains("[HANG]") {
            self.slow_entered.store(true, Ordering::SeqCst);
            // Keep in_flight decremented via Drop guard when cancelled.
            struct InFlightDrop(Arc<std::sync::atomic::AtomicUsize>);
            impl Drop for InFlightDrop {
                fn drop(&mut self) {
                    self.0.fetch_sub(1, Ordering::SeqCst);
                }
            }
            let guard = InFlightDrop(self.in_flight.clone());
            return Ok(Box::pin(futures::stream::unfold(guard, |g| async move {
                std::future::pending::<()>().await;
                Some((
                    Ok(Delta::Text {
                        text: String::new(),
                    }),
                    g,
                ))
            })));
        }

        if goal.contains("[SLOW]") {
            self.slow_entered.store(true, Ordering::SeqCst);
            let _ = self.slow_release.clone().wait_for(|open| *open).await;
            self.in_flight.fetch_sub(1, Ordering::SeqCst);
            return Ok(Box::pin(futures::stream::iter(
                text_turn(&format!("完成:{goal}")).into_iter().map(Ok),
            )));
        }

        if goal.contains("[FAIL]") {
            self.in_flight.fetch_sub(1, Ordering::SeqCst);
            return Err(Error::Model(format!("上游错误:{goal}")));
        }

        // Fast subtask: completes immediately and increments fast_completed.
        self.fast_completed.fetch_add(1, Ordering::SeqCst);
        self.in_flight.fetch_sub(1, Ordering::SeqCst);
        Ok(Box::pin(futures::stream::iter(
            text_turn(&format!("完成:{goal}")).into_iter().map(Ok),
        )))
    }
}

#[tokio::test]
async fn batch_bounded_concurrency_and_immediate_slot_refill_with_live_task_group() {
    use crate::subagent::{BatchDelegationRequest, TaskGroupItemStatus, TaskGroupStatus};

    let (release_tx, release_rx) = tokio::sync::watch::channel(false);
    let slow_entered = Arc::new(AtomicBool::new(false));
    let in_flight = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let peak = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let fast_completed = Arc::new(std::sync::atomic::AtomicUsize::new(0));

    let model: Arc<dyn ModelBackend> = Arc::new(GoalRoutedBackend {
        in_flight: in_flight.clone(),
        peak: peak.clone(),
        slow_entered: slow_entered.clone(),
        slow_release: release_rx,
        fast_completed: fast_completed.clone(),
    });
    let (coord, tasks, child_backend) = setup_with_full(model, ToolRegistry::new(), |c| {
        c.with_max_concurrent_delegations(2)
    })
    .await;

    let parent = CancellationToken::new();
    let req = BatchDelegationRequest {
        goal: Some("并行分析 5 个模块".into()),
        tasks: vec![
            batch_item(Some("慢模块"), "[SLOW] module-0"),
            batch_item(Some("快模块 1"), "module-1"),
            batch_item(Some("快模块 2"), "module-2"),
            batch_item(Some("快模块 3"), "module-3"),
            batch_item(Some("快模块 4"), "module-4"),
        ],
        max_concurrency: Some(2),
        fail_fast: false,
    };

    let handle = tokio::spawn({
        let coord = coord.clone();
        let parent = parent.clone();
        async move {
            coord
                .delegate_batch(
                    req,
                    &ctx(&parent, AutoBridge(Decision::Allow)),
                    "run_parent",
                )
                .await
        }
    });

    // While task 0 ([SLOW]) holds slot 1, all 4 fast tasks MUST refill slot 2
    // immediately and complete before [SLOW] is ever released ("完成即补位").
    wait_entered(&slow_entered).await;
    for _ in 0..200 {
        if fast_completed.load(Ordering::SeqCst) == 4 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(15)).await;
    }
    assert_eq!(
        fast_completed.load(Ordering::SeqCst),
        4,
        "all 4 fast tasks must refill slot 2 and finish while slow task 0 is still running"
    );
    assert!(
        peak.load(Ordering::SeqCst) <= 2,
        "peak concurrency must never exceed max_concurrency=2, got {}",
        peak.load(Ordering::SeqCst)
    );

    // Live TaskGroup snapshot mid-flight: 4 completed, 1 running, 0 queued.
    let groups = child_backend.task_groups(Some("sess_test")).await;
    assert_eq!(groups.len(), 1);
    let live = &groups[0];
    assert_eq!(live.goal, "并行分析 5 个模块");
    assert_eq!(live.status, TaskGroupStatus::Running);
    assert_eq!(live.total, 5);
    assert_eq!(live.running, 1);
    assert_eq!(live.items[0].status, TaskGroupItemStatus::Running);
    assert_eq!(live.items[0].label, "慢模块");

    // Release slow task 0 and verify terminal outcome & snapshot.
    release_tx.send(true).unwrap();
    let out = tokio::time::timeout(Duration::from_secs(5), handle)
        .await
        .unwrap()
        .unwrap()
        .unwrap();

    assert_eq!(out.status, TaskGroupStatus::Completed);
    assert_eq!(out.total, 5);
    assert_eq!(out.completed, 5);
    assert_eq!(out.failed, 0);
    assert_eq!(out.cancelled, 0);
    // Original submission order preserved.
    assert_eq!(out.items[0].label, "慢模块");
    assert!(out.items[0].summary.contains("[SLOW] module-0"));
    for (i, item) in out.items.iter().enumerate().take(5).skip(1) {
        assert_eq!(item.index, i);
        assert!(item.ok);
        assert!(item.summary.contains(&format!("module-{i}")));
    }

    // Terminal TaskGroup snapshot reflects 5/5 completed.
    let term = child_backend.task_group(&out.group_id).await.unwrap();
    assert_eq!(term.status, TaskGroupStatus::Completed);
    assert_eq!(term.completed, 5);
    assert_eq!(term.running, 0);
    assert_eq!(term.queued, 0);
    assert_eq!(tasks.list().await.len(), 5);
    assert_eq!(coord.available_delegation_slots(), 2, "all slots released");
}

#[tokio::test]
async fn batch_partial_failure_tolerant_by_default_preserves_order_and_siblings() {
    use crate::subagent::{BatchDelegationRequest, TaskGroupStatus};

    let (_release_tx, release_rx) = tokio::sync::watch::channel(true);
    let model: Arc<dyn ModelBackend> = Arc::new(GoalRoutedBackend {
        in_flight: Arc::new(0.into()),
        peak: Arc::new(0.into()),
        slow_entered: Arc::new(AtomicBool::new(false)),
        slow_release: release_rx,
        fast_completed: Arc::new(0.into()),
    });
    let (coord, _tasks, child_backend) = setup_with_full(model, ToolRegistry::new(), |c| {
        c.with_max_concurrent_delegations(2)
    })
    .await;

    let parent = CancellationToken::new();
    let out = coord
        .delegate_batch(
            BatchDelegationRequest {
                goal: Some("部分失败容错测试".into()),
                tasks: vec![
                    batch_item(Some("子任务 0"), "ok-0"),
                    batch_item(Some("故障子任务"), "[FAIL] bad-1"),
                    batch_item(Some("子任务 2"), "ok-2"),
                    batch_item(Some("子任务 3"), "ok-3"),
                ],
                max_concurrency: Some(2),
                fail_fast: false,
            },
            &ctx(&parent, AutoBridge(Decision::Allow)),
            "run_parent",
        )
        .await
        .unwrap();

    assert_eq!(out.status, TaskGroupStatus::PartialFailed);
    assert_eq!(out.completed, 3);
    assert_eq!(out.failed, 1);
    assert_eq!(out.cancelled, 0);
    assert!(out.items[0].ok);
    assert!(!out.items[1].ok);
    assert_eq!(out.items[1].status, TaskStatus::Failed);
    assert!(out.items[1].summary.contains("上游错误"));
    assert!(out.items[2].ok);
    assert!(out.items[3].ok);

    let snap = child_backend.task_group(&out.group_id).await.unwrap();
    assert_eq!(snap.status, TaskGroupStatus::PartialFailed);
    assert_eq!(snap.completed, 3);
    assert_eq!(snap.failed, 1);
    assert_eq!(coord.available_delegation_slots(), 2);
}

#[tokio::test]
async fn batch_fail_fast_cancels_running_and_queued_without_cancelling_parent() {
    use crate::subagent::BatchDelegationRequest;

    let (_release_tx, release_rx) = tokio::sync::watch::channel(false);
    let model: Arc<dyn ModelBackend> = Arc::new(GoalRoutedBackend {
        in_flight: Arc::new(0.into()),
        peak: Arc::new(0.into()),
        slow_entered: Arc::new(AtomicBool::new(false)),
        slow_release: release_rx,
        fast_completed: Arc::new(0.into()),
    });
    let (coord, _tasks, _child_backend) = setup_with_full(model, ToolRegistry::new(), |c| {
        c.with_max_concurrent_delegations(2)
    })
    .await;

    let parent = CancellationToken::new();
    let out = tokio::time::timeout(
        Duration::from_secs(5),
        coord.delegate_batch(
            BatchDelegationRequest {
                goal: Some("fail_fast 测试".into()),
                tasks: vec![
                    batch_item(Some("立即失败"), "[FAIL] fail-0"),
                    batch_item(Some("挂起任务"), "[HANG] hang-1"),
                    batch_item(Some("排队任务 2"), "queued-2"),
                    batch_item(Some("排队任务 3"), "queued-3"),
                ],
                max_concurrency: Some(2),
                fail_fast: true,
            },
            &ctx(&parent, AutoBridge(Decision::Allow)),
            "run_parent",
        ),
    )
    .await
    .expect("fail_fast must not hang on [HANG] sibling")
    .unwrap();

    assert!(
        !parent.is_cancelled(),
        "fail_fast must NOT cancel parent Run"
    );
    assert_eq!(out.items[0].status, TaskStatus::Failed);
    assert_eq!(out.items[1].status, TaskStatus::Cancelled);
    assert_eq!(out.items[2].status, TaskStatus::Cancelled);
    assert_eq!(out.items[3].status, TaskStatus::Cancelled);
    assert_eq!(out.failed, 1);
    assert_eq!(out.cancelled, 3);
    assert_eq!(coord.available_delegation_slots(), 2, "zero slot leak");
}

#[tokio::test]
async fn batch_parent_cancellation_unwinds_running_and_queued_with_zero_slot_leak() {
    use crate::subagent::{BatchDelegationRequest, TaskGroupStatus};

    let (_release_tx, release_rx) = tokio::sync::watch::channel(false);
    let entered = Arc::new(AtomicBool::new(false));
    let global_slots = Arc::new(tokio::sync::Semaphore::new(4));
    let model: Arc<dyn ModelBackend> = Arc::new(GoalRoutedBackend {
        in_flight: Arc::new(0.into()),
        peak: Arc::new(0.into()),
        slow_entered: entered.clone(),
        slow_release: release_rx,
        fast_completed: Arc::new(0.into()),
    });
    let (coord, _tasks, _child_backend) = setup_with_full(model, ToolRegistry::new(), |c| {
        c.with_max_concurrent_delegations(2)
            .with_global_delegation_slots(global_slots.clone())
    })
    .await;

    let parent = CancellationToken::new();
    let handle = tokio::spawn({
        let coord = coord.clone();
        let parent = parent.clone();
        async move {
            coord
                .delegate_batch(
                    BatchDelegationRequest {
                        goal: Some("父取消测试".into()),
                        tasks: vec![
                            batch_item(None, "[HANG] h0"),
                            batch_item(None, "[HANG] h1"),
                            batch_item(None, "[HANG] h2"),
                            batch_item(None, "[HANG] h3"),
                        ],
                        max_concurrency: Some(2),
                        fail_fast: false,
                    },
                    &ctx(&parent, AutoBridge(Decision::Allow)),
                    "run_parent",
                )
                .await
        }
    });

    wait_entered(&entered).await;
    parent.cancel();

    let out = tokio::time::timeout(Duration::from_secs(5), handle)
        .await
        .expect("batch must unwind cleanly on parent cancel")
        .unwrap()
        .unwrap();

    assert_eq!(out.status, TaskGroupStatus::Cancelled);
    assert_eq!(out.cancelled, 4);
    assert_eq!(coord.available_delegation_slots(), 2);
    assert_eq!(coord.available_global_delegation_slots(), Some(4));
}

#[tokio::test]
async fn batch_validation_zero_residue_and_child_registry_strips_delegate_batch() {
    use crate::subagent::{BatchDelegationRequest, DelegateBatchTool, DELEGATE_BATCH_TOOL_NAME};

    let (coord, tasks, child_backend) = setup_with_full(
        Arc::new(MockBackend::new(vec![text_turn("x")])),
        ToolRegistry::new(),
        |c| c.with_max_batch_tasks(2),
    )
    .await;

    let parent = CancellationToken::new();
    // 1) Empty batch rejected.
    assert!(coord
        .delegate_batch(
            BatchDelegationRequest {
                goal: None,
                tasks: vec![],
                max_concurrency: None,
                fail_fast: false,
            },
            &ctx(&parent, AutoBridge(Decision::Allow)),
            "run_parent",
        )
        .await
        .is_err());

    // 2) Batch exceeding max_batch_tasks rejected.
    assert!(coord
        .delegate_batch(
            BatchDelegationRequest {
                goal: None,
                tasks: vec![
                    batch_item(None, "a"),
                    batch_item(None, "b"),
                    batch_item(None, "c"),
                ],
                max_concurrency: None,
                fail_fast: false,
            },
            &ctx(&parent, AutoBridge(Decision::Allow)),
            "run_parent",
        )
        .await
        .is_err());

    // 3) One invalid item rejects the whole batch with zero residue.
    assert!(coord
        .delegate_batch(
            BatchDelegationRequest {
                goal: None,
                tasks: vec![batch_item(None, "valid"), batch_item(None, "   ")],
                max_concurrency: None,
                fail_fast: false,
            },
            &ctx(&parent, AutoBridge(Decision::Allow)),
            "run_parent",
        )
        .await
        .is_err());

    assert!(
        tasks.list().await.is_empty(),
        "zero task records on invalid batch"
    );
    assert!(
        child_backend.task_groups(None).await.is_empty(),
        "zero task groups on invalid batch"
    );

    // 4) Structural recursion guard: child_registry strips BOTH delegate_task and delegate_batch.
    let reg_with_both = ToolRegistry::new()
        .register(StubDelegateTool)
        .register(DelegateBatchTool::new(coord.clone()))
        .register(EchoTool::ok("echo", "ok", Arc::new(Mutex::new(Vec::new()))));
    let (coord2, _tasks2) = setup(
        Arc::new(MockBackend::new(vec![text_turn("ok")])),
        reg_with_both,
    )
    .await;
    let child_names = coord2.child_registry().names();
    assert!(!child_names.iter().any(|n| n == DELEGATE_TOOL_NAME));
    assert!(!child_names.iter().any(|n| n == DELEGATE_BATCH_TOOL_NAME));
    assert!(child_names.iter().any(|n| n == "echo"));
}

#[tokio::test]
async fn delegate_batch_tool_end_to_end_formats_summary_and_keeps_full_task_results() {
    use crate::subagent::DelegateBatchTool;

    let (_release_tx, release_rx) = tokio::sync::watch::channel(true);
    let model: Arc<dyn ModelBackend> = Arc::new(GoalRoutedBackend {
        in_flight: Arc::new(0.into()),
        peak: Arc::new(0.into()),
        slow_entered: Arc::new(AtomicBool::new(false)),
        slow_release: release_rx,
        fast_completed: Arc::new(0.into()),
    });
    let (coord, tasks, _child_backend) = setup_with_full(model, ToolRegistry::new(), |c| {
        c.with_max_concurrent_delegations(2)
    })
    .await;
    let tool = DelegateBatchTool::new(coord);

    let parent = CancellationToken::new();
    let mut call_ctx = ctx(&parent, AutoBridge(Decision::Allow));
    call_ctx.run_id = Some("run_batch_tool".into());

    let output = tool
        .call(
            serde_json::json!({
                "goal": "调研两个框架",
                "max_concurrency": 2,
                "tasks": [
                    { "label": "框架 A", "goal": "分析框架 A" },
                    { "label": "框架 B", "goal": "分析框架 B" }
                ]
            }),
            &call_ctx,
        )
        .await
        .unwrap();

    assert!(output.content.contains("batch grp_"));
    assert!(output.content.contains("2/2 completed"));
    assert!(output.content.contains("框架 A"));
    assert!(output.content.contains("框架 B"));
    assert!(output.content.contains("完成:分析框架 A"));
    assert!(output.content.contains("完成:分析框架 B"));
    assert_eq!(tasks.list().await.len(), 2);
}

// ===== Phase 3：依赖任务协调（顺序执行、部分依赖、任务汇合、上游证据透传）=====

/// Records every child Run's received user goal in execution order so Phase 3
/// tests can verify exact dependency ordering and `[Upstream Results]` injection.
struct RecordingDependencyBackend {
    seen_goals: Arc<Mutex<Vec<String>>>,
}

#[async_trait::async_trait]
impl ModelBackend for RecordingDependencyBackend {
    async fn stream_completion(&self, req: ModelRequest) -> Result<DeltaStream> {
        let goal = req
            .messages
            .iter()
            .find_map(|m| {
                m.content.iter().find_map(|c| match c {
                    astra_model::MessageContent::Text { text } => Some(text.as_str()),
                    _ => None,
                })
            })
            .unwrap_or("")
            .to_string();

        self.seen_goals.lock().unwrap().push(goal.clone());

        if goal.contains("[FAIL]") && !goal.contains("[Upstream Results]") {
            return Err(Error::Model("审计失败: 权限不足".into()));
        }
        if goal.contains("[BIG_OUTPUT]") && !goal.contains("[Upstream Results]") {
            return Ok(Box::pin(futures::stream::iter(
                text_turn(&"冗".repeat(1000)).into_iter().map(Ok),
            )));
        }

        // Produce a concise, recognizable finding based on the task goal.
        let reply = if goal.contains("[Task Goal]") {
            let tail = goal.split("[Task Goal]").nth(1).unwrap_or("").trim();
            format!("综合结论:{tail}")
        } else {
            format!("审计发现:{goal}")
        };
        Ok(Box::pin(futures::stream::iter(
            text_turn(&reply).into_iter().map(Ok),
        )))
    }
}

#[tokio::test]
async fn batch_dependency_fan_in_scenario_b_injects_upstream_evidence_and_preserves_order() {
    use crate::subagent::{BatchDelegationItem, BatchDelegationRequest, TaskGroupStatus};

    let seen_goals = Arc::new(Mutex::new(Vec::new()));
    let model: Arc<dyn ModelBackend> = Arc::new(RecordingDependencyBackend {
        seen_goals: Arc::clone(&seen_goals),
    });
    let (coord, tasks, child_backend) = setup_with_full(model, ToolRegistry::new(), |c| {
        c.with_max_concurrent_delegations(3)
    })
    .await;

    let parent = CancellationToken::new();
    let out = coord
        .delegate_batch(
            BatchDelegationRequest {
                goal: Some("场景 B：三模块并行审计后汇合制定统一优化方案".into()),
                tasks: vec![
                    BatchDelegationItem {
                        id: Some("runtime".into()),
                        label: Some("Runtime 审计".into()),
                        request: request("审计 Runtime 生命周期"),
                        depends_on: vec![],
                        allow_partial_deps: false,
                    },
                    BatchDelegationItem {
                        id: Some("memory".into()),
                        label: Some("Memory 审计".into()),
                        request: request("审计 Memory 召回机制"),
                        depends_on: vec![],
                        allow_partial_deps: false,
                    },
                    BatchDelegationItem {
                        id: Some("storage".into()),
                        label: Some("Storage 审计".into()),
                        request: request("审计 Storage 持久化"),
                        depends_on: vec![],
                        allow_partial_deps: false,
                    },
                    BatchDelegationItem {
                        id: Some("plan".into()),
                        label: Some("统一优化方案".into()),
                        request: request("基于三项审计结果制定统一优化方案"),
                        depends_on: vec!["runtime".into(), "memory".into(), "storage".into()],
                        allow_partial_deps: false,
                    },
                ],
                max_concurrency: Some(3),
                fail_fast: false,
            },
            &ctx(&parent, AutoBridge(Decision::Allow)),
            "run_parent",
        )
        .await
        .unwrap();

    assert_eq!(out.status, TaskGroupStatus::Completed);
    assert_eq!(out.completed, 4);
    assert_eq!(out.failed, 0);
    assert_eq!(out.cancelled, 0);
    assert_eq!(tasks.list().await.len(), 4);

    // `plan` MUST have executed strictly LAST (after all 3 upstream audits).
    let recorded = seen_goals.lock().unwrap().clone();
    assert_eq!(recorded.len(), 4);
    let plan_prompt = recorded.last().expect("plan prompt");
    assert!(
        plan_prompt.contains("[Upstream Results]"),
        "downstream task must receive [Upstream Results], got: {plan_prompt}"
    );
    assert!(plan_prompt.contains("id=runtime, status=completed"));
    assert!(plan_prompt.contains("id=memory, status=completed"));
    assert!(plan_prompt.contains("id=storage, status=completed"));
    assert!(plan_prompt.contains("审计发现:审计 Runtime 生命周期"));
    assert!(plan_prompt.contains("审计发现:审计 Memory 召回机制"));
    assert!(plan_prompt.contains("审计发现:审计 Storage 持久化"));
    assert!(plan_prompt.contains("基于三项审计结果制定统一优化方案"));
    // Each upstream task_id is cited in the downstream prompt so the child can
    // fetch full details via `task_result`.
    for item in out.items.iter().take(3) {
        let tid = item.task_id.as_ref().unwrap();
        assert!(
            plan_prompt.contains(&format!("task_id={}", tid.0)),
            "upstream task_id {} missing from downstream prompt",
            tid.0
        );
    }

    // TaskGroupSnapshot records `id` and `depends_on` for UI/diagnostics.
    let snap = child_backend.task_group(&out.group_id).await.unwrap();
    assert_eq!(snap.items[3].id, "plan");
    assert_eq!(
        snap.items[3].depends_on,
        vec![
            "runtime".to_string(),
            "memory".to_string(),
            "storage".to_string()
        ]
    );
    assert_eq!(coord.available_delegation_slots(), 3, "zero slot leak");
}

#[tokio::test]
async fn batch_dependency_sequential_chain_passes_results_step_by_step() {
    use crate::subagent::{BatchDelegationItem, BatchDelegationRequest, TaskGroupStatus};

    let seen_goals = Arc::new(Mutex::new(Vec::new()));
    let model: Arc<dyn ModelBackend> = Arc::new(RecordingDependencyBackend {
        seen_goals: Arc::clone(&seen_goals),
    });
    let (coord, _tasks, _child_backend) = setup_with_full(model, ToolRegistry::new(), |c| {
        c.with_max_concurrent_delegations(3)
    })
    .await;

    let parent = CancellationToken::new();
    let out = coord
        .delegate_batch(
            BatchDelegationRequest {
                goal: Some("顺序流水线 A -> B -> C".into()),
                tasks: vec![
                    BatchDelegationItem {
                        id: Some("step_a".into()),
                        label: Some("步骤 A".into()),
                        request: request("提取原始数据"),
                        depends_on: vec![],
                        allow_partial_deps: false,
                    },
                    BatchDelegationItem {
                        id: Some("step_b".into()),
                        label: Some("步骤 B".into()),
                        request: request("清洗数据"),
                        depends_on: vec!["step_a".into()],
                        allow_partial_deps: false,
                    },
                    BatchDelegationItem {
                        id: Some("step_c".into()),
                        label: Some("步骤 C".into()),
                        request: request("输出报告"),
                        depends_on: vec!["step_b".into()],
                        allow_partial_deps: false,
                    },
                ],
                max_concurrency: Some(3),
                fail_fast: false,
            },
            &ctx(&parent, AutoBridge(Decision::Allow)),
            "run_parent",
        )
        .await
        .unwrap();

    assert_eq!(out.status, TaskGroupStatus::Completed);
    let recorded = seen_goals.lock().unwrap().clone();
    assert_eq!(recorded.len(), 3);
    assert_eq!(recorded[0], "提取原始数据");
    assert!(recorded[1].contains("id=step_a") && recorded[1].contains("清洗数据"));
    assert!(recorded[2].contains("id=step_b") && recorded[2].contains("输出报告"));
}

#[tokio::test]
async fn batch_dependency_upstream_failure_skips_downstream_by_default_and_cascades() {
    use crate::subagent::{BatchDelegationItem, BatchDelegationRequest, TaskGroupStatus};

    let seen_goals = Arc::new(Mutex::new(Vec::new()));
    let model: Arc<dyn ModelBackend> = Arc::new(RecordingDependencyBackend {
        seen_goals: Arc::clone(&seen_goals),
    });
    let (coord, tasks, _child_backend) = setup_with_full(model, ToolRegistry::new(), |c| {
        c.with_max_concurrent_delegations(2)
    })
    .await;

    let parent = CancellationToken::new();
    let out = coord
        .delegate_batch(
            BatchDelegationRequest {
                goal: Some("上游失败级联跳过测试".into()),
                tasks: vec![
                    BatchDelegationItem {
                        id: Some("ok_sibling".into()),
                        label: Some("独立分支".into()),
                        request: request("独立任务正常执行"),
                        depends_on: vec![],
                        allow_partial_deps: false,
                    },
                    BatchDelegationItem {
                        id: Some("bad_root".into()),
                        label: Some("失败上游".into()),
                        request: request("[FAIL] 会失败的上游"),
                        depends_on: vec![],
                        allow_partial_deps: false,
                    },
                    BatchDelegationItem {
                        id: Some("downstream_1".into()),
                        label: Some("下游一".into()),
                        request: request("依赖失败上游"),
                        depends_on: vec!["bad_root".into()],
                        allow_partial_deps: false,
                    },
                    BatchDelegationItem {
                        id: Some("downstream_2".into()),
                        label: Some("下游二".into()),
                        request: request("二级下游"),
                        depends_on: vec!["downstream_1".into()],
                        allow_partial_deps: false,
                    },
                ],
                max_concurrency: Some(2),
                fail_fast: false,
            },
            &ctx(&parent, AutoBridge(Decision::Allow)),
            "run_parent",
        )
        .await
        .unwrap();

    assert_eq!(out.status, TaskGroupStatus::PartialFailed);
    assert_eq!(out.completed, 1);
    assert_eq!(out.failed, 1);
    assert_eq!(out.cancelled, 2);

    assert_eq!(out.items[0].status, TaskStatus::Completed);
    assert_eq!(out.items[1].status, TaskStatus::Failed);
    assert_eq!(out.items[2].status, TaskStatus::Cancelled);
    assert!(
        out.items[2].task_id.is_none(),
        "skipped downstream must not spawn a child Run"
    );
    assert!(out.items[2]
        .summary
        .contains("skipped: upstream dependency 'bad_root'"));
    assert_eq!(out.items[3].status, TaskStatus::Cancelled);
    assert!(out.items[3].task_id.is_none());
    assert!(out.items[3]
        .summary
        .contains("skipped: upstream dependency 'downstream_1'"));

    // Only the two root tasks actually spawned child Runs.
    assert_eq!(tasks.list().await.len(), 2);
    assert_eq!(seen_goals.lock().unwrap().len(), 2);
    assert_eq!(coord.available_delegation_slots(), 2);
}

#[tokio::test]
async fn batch_dependency_allow_partial_deps_runs_synthesis_with_failure_notice() {
    use crate::subagent::{BatchDelegationItem, BatchDelegationRequest, TaskGroupStatus};

    let seen_goals = Arc::new(Mutex::new(Vec::new()));
    let model: Arc<dyn ModelBackend> = Arc::new(RecordingDependencyBackend {
        seen_goals: Arc::clone(&seen_goals),
    });
    let (coord, tasks, _child_backend) = setup_with_full(model, ToolRegistry::new(), |c| {
        c.with_max_concurrent_delegations(2)
    })
    .await;

    let parent = CancellationToken::new();
    let out = coord
        .delegate_batch(
            BatchDelegationRequest {
                goal: Some("部分依赖容错汇合".into()),
                tasks: vec![
                    BatchDelegationItem {
                        id: Some("runtime".into()),
                        label: Some("Runtime".into()),
                        request: request("审计 Runtime"),
                        depends_on: vec![],
                        allow_partial_deps: false,
                    },
                    BatchDelegationItem {
                        id: Some("memory".into()),
                        label: Some("Memory".into()),
                        request: request("[FAIL] 审计 Memory"),
                        depends_on: vec![],
                        allow_partial_deps: false,
                    },
                    BatchDelegationItem {
                        id: Some("plan".into()),
                        label: Some("容错汇总".into()),
                        request: request("尽力汇总可用结果"),
                        depends_on: vec!["runtime".into(), "memory".into()],
                        allow_partial_deps: true,
                    },
                ],
                max_concurrency: Some(2),
                fail_fast: false,
            },
            &ctx(&parent, AutoBridge(Decision::Allow)),
            "run_parent",
        )
        .await
        .unwrap();

    assert_eq!(out.status, TaskGroupStatus::PartialFailed);
    assert_eq!(out.completed, 2);
    assert_eq!(out.failed, 1);
    assert_eq!(out.cancelled, 0);
    assert_eq!(out.items[2].status, TaskStatus::Completed);
    assert_eq!(tasks.list().await.len(), 3);

    let recorded = seen_goals.lock().unwrap().clone();
    let plan_prompt = recorded.last().expect("plan prompt");
    assert!(plan_prompt.contains("id=runtime, status=completed"));
    assert!(plan_prompt.contains("id=memory, status=failed"));
    assert!(plan_prompt.contains("审计失败: 权限不足"));
}

#[tokio::test]
async fn batch_dependency_validation_rejects_cycles_unknown_self_and_duplicates_with_zero_residue()
{
    use crate::subagent::{BatchDelegationItem, BatchDelegationRequest};

    let (coord, tasks, child_backend) = setup_with_full(
        Arc::new(MockBackend::new(vec![text_turn("不应到达")])),
        ToolRegistry::new(),
        |c| c.with_max_concurrent_delegations(2),
    )
    .await;
    let parent = CancellationToken::new();

    // 1) Duplicate task id.
    let err = coord
        .delegate_batch(
            BatchDelegationRequest {
                goal: None,
                tasks: vec![
                    BatchDelegationItem {
                        id: Some("dup".into()),
                        label: None,
                        request: request("a"),
                        depends_on: vec![],
                        allow_partial_deps: false,
                    },
                    BatchDelegationItem {
                        id: Some("dup".into()),
                        label: None,
                        request: request("b"),
                        depends_on: vec![],
                        allow_partial_deps: false,
                    },
                ],
                max_concurrency: None,
                fail_fast: false,
            },
            &ctx(&parent, AutoBridge(Decision::Allow)),
            "run_parent",
        )
        .await
        .unwrap_err();
    assert!(err.to_string().contains("duplicate task id"), "got: {err}");

    // 2) Unknown depends_on target.
    let err = coord
        .delegate_batch(
            BatchDelegationRequest {
                goal: None,
                tasks: vec![BatchDelegationItem {
                    id: Some("a".into()),
                    label: None,
                    request: request("a"),
                    depends_on: vec!["ghost".into()],
                    allow_partial_deps: false,
                }],
                max_concurrency: None,
                fail_fast: false,
            },
            &ctx(&parent, AutoBridge(Decision::Allow)),
            "run_parent",
        )
        .await
        .unwrap_err();
    assert!(err.to_string().contains("unknown id"), "got: {err}");

    // 3) Self-dependency.
    let err = coord
        .delegate_batch(
            BatchDelegationRequest {
                goal: None,
                tasks: vec![BatchDelegationItem {
                    id: Some("self_task".into()),
                    label: None,
                    request: request("a"),
                    depends_on: vec!["self_task".into()],
                    allow_partial_deps: false,
                }],
                max_concurrency: None,
                fail_fast: false,
            },
            &ctx(&parent, AutoBridge(Decision::Allow)),
            "run_parent",
        )
        .await
        .unwrap_err();
    assert!(
        err.to_string().contains("cannot depend on itself"),
        "got: {err}"
    );

    // 4) Cycle (a -> b -> c -> a).
    let err = coord
        .delegate_batch(
            BatchDelegationRequest {
                goal: None,
                tasks: vec![
                    BatchDelegationItem {
                        id: Some("a".into()),
                        label: None,
                        request: request("a"),
                        depends_on: vec!["c".into()],
                        allow_partial_deps: false,
                    },
                    BatchDelegationItem {
                        id: Some("b".into()),
                        label: None,
                        request: request("b"),
                        depends_on: vec!["a".into()],
                        allow_partial_deps: false,
                    },
                    BatchDelegationItem {
                        id: Some("c".into()),
                        label: None,
                        request: request("c"),
                        depends_on: vec!["b".into()],
                        allow_partial_deps: false,
                    },
                ],
                max_concurrency: None,
                fail_fast: false,
            },
            &ctx(&parent, AutoBridge(Decision::Allow)),
            "run_parent",
        )
        .await
        .unwrap_err();
    assert!(err.to_string().contains("dependency cycle"), "got: {err}");

    assert!(
        tasks.list().await.is_empty(),
        "zero task records on invalid graph"
    );
    assert!(
        child_backend.task_groups(None).await.is_empty(),
        "zero task groups on invalid graph"
    );
}

#[tokio::test]
async fn batch_dependency_upstream_injection_strictly_respects_goal_max_bytes() {
    use crate::subagent::{BatchDelegationItem, BatchDelegationRequest, TaskGroupStatus};

    let seen_goals = Arc::new(Mutex::new(Vec::new()));
    let model: Arc<dyn ModelBackend> = Arc::new(RecordingDependencyBackend {
        seen_goals: Arc::clone(&seen_goals),
    });
    // Tight goal cap (512 bytes) while upstream produces 3000 bytes of CJK.
    let (coord, _tasks, _child_backend) = setup_with_full(model, ToolRegistry::new(), |c| {
        c.with_max_concurrent_delegations(2)
            .with_goal_max_bytes(512)
    })
    .await;

    let parent = CancellationToken::new();
    let out = coord
        .delegate_batch(
            BatchDelegationRequest {
                goal: Some("上游结果截断边界测试".into()),
                tasks: vec![
                    BatchDelegationItem {
                        id: Some("big".into()),
                        label: Some("长输出上游".into()),
                        request: request("[BIG_OUTPUT] produce large output"),
                        depends_on: vec![],
                        allow_partial_deps: false,
                    },
                    BatchDelegationItem {
                        id: Some("sink".into()),
                        label: Some("下游汇合".into()),
                        request: request("汇总关键结论"),
                        depends_on: vec!["big".into()],
                        allow_partial_deps: false,
                    },
                ],
                max_concurrency: Some(2),
                fail_fast: false,
            },
            &ctx(&parent, AutoBridge(Decision::Allow)),
            "run_parent",
        )
        .await
        .unwrap();

    assert_eq!(out.status, TaskGroupStatus::Completed);
    let recorded = seen_goals.lock().unwrap().clone();
    assert_eq!(recorded.len(), 2);
    assert!(
        recorded[1].len() <= 512,
        "augmented downstream goal must fit within goal_max_bytes (512), got {}",
        recorded[1].len()
    );
    assert!(recorded[1].contains("汇总关键结论"));
    assert!(recorded[1].contains("task_result"));
}

#[tokio::test]
async fn delegate_batch_tool_end_to_end_supports_depends_on_and_allow_partial_deps() {
    use crate::subagent::DelegateBatchTool;

    let seen_goals = Arc::new(Mutex::new(Vec::new()));
    let model: Arc<dyn ModelBackend> = Arc::new(RecordingDependencyBackend {
        seen_goals: Arc::clone(&seen_goals),
    });
    let (coord, tasks, _child_backend) = setup_with_full(model, ToolRegistry::new(), |c| {
        c.with_max_concurrent_delegations(3)
    })
    .await;
    let tool = DelegateBatchTool::new(coord);

    let parent = CancellationToken::new();
    let mut call_ctx = ctx(&parent, AutoBridge(Decision::Allow));
    call_ctx.run_id = Some("run_dep_tool".into());

    let output = tool
        .call(
            serde_json::json!({
                "goal": "工具层依赖汇合",
                "max_concurrency": 3,
                "tasks": [
                    { "id": "a", "label": "审计 A", "goal": "分析 A" },
                    { "id": "b", "label": "审计 B", "goal": "分析 B" },
                    {
                        "id": "merge",
                        "label": "汇合结论",
                        "goal": "合并 A 与 B 的结论",
                        "depends_on": ["a", "b"],
                        "allow_partial_deps": false
                    }
                ]
            }),
            &call_ctx,
        )
        .await
        .unwrap();

    assert!(
        output.content.contains("3/3 completed"),
        "got: {}",
        output.content
    );
    assert!(output.content.contains("[id=a]"));
    assert!(output.content.contains("[id=b]"));
    assert!(output.content.contains("[id=merge]"));
    assert!(output.content.contains("综合结论:合并 A 与 B 的结论"));
    assert_eq!(tasks.list().await.len(), 3);
}

// ===== Phase 4：动态 Agent 协作（非阻塞委派 + task_wait + 中途取消 + 父退出防孤儿）=====

/// Phase 4 Scenario C（动态探索）：
/// 父 Agent 非阻塞启动 2 个并行探测子任务（fast + hang）→ `task_wait(mode="any")`
/// 在快任务完成时立即唤醒（不被慢任务阻塞）→ 用 `task_cancel` 放弃低价值慢任务 →
/// 基于快任务结论动态追加后续子任务并完成 → 所有槽位归零、无孤儿。
#[tokio::test]
async fn dynamic_exploration_scenario_c_background_wait_any_cancel_and_followup() {
    use crate::subagent::DelegateTaskTool;

    let (_release_tx, release_rx) = tokio::sync::watch::channel(false);
    let slow_entered = Arc::new(AtomicBool::new(false));
    let model: Arc<dyn ModelBackend> = Arc::new(GoalRoutedBackend {
        in_flight: Arc::new(0.into()),
        peak: Arc::new(0.into()),
        slow_entered: slow_entered.clone(),
        slow_release: release_rx,
        fast_completed: Arc::new(0.into()),
    });
    let (coord, tasks, _child_backend) = setup_with_full(model, ToolRegistry::new(), |c| {
        c.with_max_concurrent_delegations(2)
    })
    .await;

    let reg = astra_tools::task_tools::register(
        ToolRegistry::new().register(DelegateTaskTool::new(Arc::clone(&coord))),
        Arc::clone(&tasks),
    );
    let delegate_tool = reg.get("delegate_task").unwrap();
    let wait_tool = reg.get("task_wait").unwrap();
    let cancel_tool = reg.get("task_cancel").unwrap();

    let parent = CancellationToken::new();
    let mut call_ctx = ctx(&parent, AutoBridge(Decision::Allow));
    call_ctx.run_id = Some("run_scenario_c".into());

    // 1) 非阻塞启动两个探测方向：方向 A 永远挂起，方向 B 立即产出关键线索。
    let out_a = delegate_tool
        .call(
            serde_json::json!({
                "goal": "[HANG] 方向 A：耗时探测",
                "background": true
            }),
            &call_ctx,
        )
        .await
        .unwrap();
    let out_b = delegate_tool
        .call(
            serde_json::json!({
                "goal": "方向 B：命中核心线索",
                "background": true
            }),
            &call_ctx,
        )
        .await
        .unwrap();
    assert!(out_a.content.contains("running in background"));
    assert!(out_b.content.contains("running in background"));

    let parse_task_id = |s: &str| -> String {
        s.split("subtask ")
            .nth(1)
            .and_then(|rest| rest.split_whitespace().next())
            .expect("task_id in background reply")
            .to_string()
    };
    let id_a = parse_task_id(&out_a.content);
    let id_b = parse_task_id(&out_b.content);
    wait_entered(&slow_entered).await;

    // 2) task_wait(mode="any") 在方向 B 完成时立即唤醒，方向 A 仍在运行。
    let wait_out = tokio::time::timeout(
        Duration::from_secs(5),
        wait_tool.call(
            serde_json::json!({
                "task_ids": [id_a.clone(), id_b.clone()],
                "mode": "any",
                "timeout_secs": 10
            }),
            &call_ctx,
        ),
    )
    .await
    .expect("task_wait(any) must wake immediately on fast probe")
    .unwrap();
    assert!(
        wait_out.content.contains("1 terminal, 1 still running"),
        "got: {}",
        wait_out.content
    );
    assert!(wait_out.content.contains("完成:方向 B：命中核心线索"));
    assert!(wait_out.content.contains(&id_a));

    // 3) 放弃低价值慢方向 A，并等待它收敛到 Cancelled。
    cancel_tool
        .call(serde_json::json!({ "task_id": id_a.clone() }), &call_ctx)
        .await
        .unwrap();
    let cancelled_status = tasks
        .wait_terminal(
            &astra_task::TaskId(id_a.clone()),
            Some(Duration::from_secs(5)),
            None,
        )
        .await
        .unwrap();
    assert_eq!(cancelled_status, TaskStatus::Cancelled);

    // 4) 基于方向 B 的线索动态追加后续子任务。
    let followup = delegate_tool
        .call(
            serde_json::json!({
                "goal": "深入验证方向 B 线索",
                "background": false
            }),
            &call_ctx,
        )
        .await
        .unwrap();
    assert!(followup.content.contains("completed"));
    assert!(followup.content.contains("完成:深入验证方向 B 线索"));

    // 5) 零槽位泄漏、全部任务处于预期终态。
    assert_eq!(coord.available_delegation_slots(), 2, "zero slot leak");
    assert_eq!(tasks.list().await.len(), 3);
}

/// 排队中的后台子任务被 `task_cancel` 取消时，应立即收敛到 Cancelled 且不泄漏槽位。
#[tokio::test]
async fn background_queued_child_cancelled_via_task_cancel_leaves_zero_slot_leak() {
    let (_release_tx, release_rx) = tokio::sync::watch::channel(false);
    let slow_entered = Arc::new(AtomicBool::new(false));
    let model: Arc<dyn ModelBackend> = Arc::new(GoalRoutedBackend {
        in_flight: Arc::new(0.into()),
        peak: Arc::new(0.into()),
        slow_entered: slow_entered.clone(),
        slow_release: release_rx,
        fast_completed: Arc::new(0.into()),
    });
    let (coord, tasks, _child_backend) = setup_with_full(model, ToolRegistry::new(), |c| {
        c.with_max_concurrent_delegations(1)
    })
    .await;

    let parent = CancellationToken::new();
    let call_ctx = ctx(&parent, AutoBridge(Decision::Allow));

    // First background child occupies the sole slot.
    let h1 = coord
        .delegate_async(request("[HANG] holder"), &call_ctx, "run_q")
        .await
        .unwrap();
    wait_entered(&slow_entered).await;

    // Second background child is adopted immediately and queues for the slot.
    let h2 = coord
        .delegate_async(request("queued_child"), &call_ctx, "run_q")
        .await
        .unwrap();
    assert_eq!(
        tasks.status(&h2.task_id).await.unwrap(),
        TaskStatus::Running
    );

    // Cancel the queued child before it ever acquires a slot.
    tasks.cancel(&h2.task_id).await.unwrap();
    assert_eq!(
        tasks
            .wait_terminal(&h2.task_id, Some(Duration::from_secs(5)), None)
            .await
            .unwrap(),
        TaskStatus::Cancelled
    );

    // Cancel the slot holder too; slots return to full capacity.
    tasks.cancel(&h1.task_id).await.unwrap();
    assert_eq!(
        tasks
            .wait_terminal(&h1.task_id, Some(Duration::from_secs(5)), None)
            .await
            .unwrap(),
        TaskStatus::Cancelled
    );
    for _ in 0..100 {
        if coord.available_delegation_slots() == 1 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(coord.available_delegation_slots(), 1, "zero slot leak");
}

/// 父 Run 正常完成退出时，尚未结束的后台子 Run 必须被 `run_scope_cancel` 自动取消并收口，
/// 不留孤儿、不泄漏并发槽位，同时不污染调用方外部传入的 `cancel` token。
#[tokio::test]
async fn parent_run_normal_completion_cancels_lingering_background_children_without_orphans() {
    use crate::run::{self, RunConfig};
    use crate::subagent::DelegateTaskTool;
    use astra_events::Envelope;
    use astra_model::{ChatMessage, MessageContent, Role};
    use astra_tools::tool::ToolCall;

    let entered = Arc::new(AtomicBool::new(false));
    let global_slots = Arc::new(tokio::sync::Semaphore::new(2));
    let (coord, tasks, _child_backend) = setup_with_full(
        Arc::new(GatedHangBackend::new(entered.clone())),
        ToolRegistry::new(),
        |c| {
            c.with_max_concurrent_delegations(2)
                .with_global_delegation_slots(global_slots.clone())
        },
    )
    .await;

    // Parent Turn 1 launches a background child that hangs forever;
    // Parent Turn 2 finishes immediately without waiting for or cancelling it.
    let parent_model = Arc::new(MockBackend::new(vec![
        vec![Delta::ToolCalls {
            calls: vec![ToolCall {
                id: "parent_bg_1".into(),
                call_id: None,
                name: DELEGATE_TOOL_NAME.into(),
                arguments: serde_json::json!({
                    "goal": "遗留后台子任务",
                    "background": true
                }),
            }],
        }],
        text_turn("父任务已完成，先收工"),
    ]));
    let parent_registry = ToolRegistry::new().register(DelegateTaskTool::new(Arc::clone(&coord)));
    let mut parent_cfg = RunConfig::new("sess_test", "parent");
    parent_cfg.policy = ToolPolicy {
        allowed_readonly: vec![DELEGATE_TOOL_NAME.into()],
        confirm_tools: vec![],
    };

    let (event_tx, _event_rx) = tokio::sync::mpsc::channel::<Envelope>(64);
    let outer_cancel = CancellationToken::new();
    let res = run::execute(
        parent_model,
        parent_registry,
        parent_cfg,
        None,
        Arc::new(AutoBridge(Decision::Allow)),
        vec![ChatMessage {
            role: Role::User,
            content: vec![MessageContent::text("启动后台探测然后结束")],
        }],
        event_tx,
        outer_cancel.clone(),
    )
    .await;
    assert!(res.is_ok(), "parent run must complete normally: {res:?}");
    assert!(
        !outer_cancel.is_cancelled(),
        "normal parent completion must NOT cancel caller's outer CancellationToken"
    );

    // Wait briefly for the orphan background child to observe run_scope_cancel
    // and settle to Cancelled + release both session and global slots.
    let views = tasks.list().await;
    assert_eq!(views.len(), 1);
    let bg_id = views[0].id.clone();
    let final_status = tasks
        .wait_terminal(&bg_id, Some(Duration::from_secs(5)), None)
        .await
        .expect("orphan background child must settle promptly");
    assert_eq!(
        final_status,
        TaskStatus::Cancelled,
        "lingering background child must be cancelled when parent Run exits"
    );

    for _ in 0..100 {
        if coord.available_delegation_slots() == 2
            && coord.available_global_delegation_slots() == Some(2)
        {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(coord.available_delegation_slots(), 2);
    assert_eq!(coord.available_global_delegation_slots(), Some(2));
}
