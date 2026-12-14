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

/// Records the tool_call_id seen by the host-side bridge and answers with a
/// fixed decision: proves loop-level Confirm requests reach the host with a
/// blanked id (so the host emits a visible card) and the decision flows back.
struct RecordingBridge {
    seen: Mutex<Vec<String>>,
    answer: Decision,
}

#[async_trait::async_trait]
impl astra_permission::PermissionBridge for RecordingBridge {
    async fn request(&self, req: astra_permission::PermissionRequest) -> Decision {
        self.seen
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(req.tool_call_id);
        self.answer
    }
}

/// Loop-level Confirm inside the child must arrive at the host bridge with an
/// empty tool_call_id: the child's PermissionRequested event is swallowed by
/// design, so only the host's in-tool envelope path can surface a card.
#[tokio::test]
async fn child_loop_level_confirm_reaches_host_bridge_with_blanked_id() {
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
        run_id: None,
        tool_call_id: None,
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
    let ids = bridge
        .seen
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    assert_eq!(
        ids.len(),
        1,
        "exactly one permission request reached the host"
    );
    assert!(
        ids[0].is_empty(),
        "loop-level call id must be blanked for the host's visible-envelope path, got {:?}",
        ids[0]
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
