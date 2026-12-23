//! Phase 1 real-process E2E lifecycle verification:
//! 1. Real SQLite file on disk + OS SIGKILL crash & restart recovery
//!    (Completed preserved, Running -> Failed, SubmissionUnknown preserved in
//!    active and manually cancellable, counter advances without ID reuse).
//! 2. Subagent multi-outcome execution (Completed / Failed / Cancelled /
//!    parent deadline aborting uncooperative tool) + SessionAllowList
//!    inheritance and live revocation.
//! 3. >256 terminal tasks stress test: bounded in-memory terminal cache before
//!    and after restart, older non-terminal task never missed, and evicted
//!    historical terminal results still readable via SQLite read-through.

use std::path::PathBuf;
use std::process::Command;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use astra_error::{Error, Result};
use astra_events::{Envelope, RunEvent};
use astra_model::{
    ChatMessage, Delta, DeltaStream, MessageContent, ModelBackend, ModelRequest, Role,
};
use astra_permission::{AutoBridge, Decision, PermissionBridge, PermissionRequest, ToolPolicy};
use astra_runtime::run::{self, RunConfig};
use astra_runtime::session_hub::{SessionAllowList, SessionAllowPrecheck, SessionAllowScope};
use astra_runtime::subagent::{
    ChildRunBackend, DelegateTaskTool, DelegationCoordinator, DelegationRequest, DELEGATE_TOOL_NAME,
};
use astra_store_sqlite::SqliteTaskStore;
use astra_task::backend::{CancelOutcome, StartOutcome, TaskBackend};
use astra_task::manager::StartRequest;
use astra_task::{
    LocalBackend, Task, TaskHandle, TaskId, TaskManager, TaskRecord, TaskResult, TaskSource,
    TaskStatus, TaskStore, DEFAULT_MAX_TERMINAL_CACHE,
};
use astra_tools::tool::{AgentTool, ToolCall, ToolContext, ToolOutput, ToolRegistry};
use astra_tools::{ToolCategory, ToolRisk};
use async_trait::async_trait;
use serde_json::Value;
use tokio_util::sync::CancellationToken;

/// Backend that parks submissions in `SubmissionUnknown` for crash-recovery testing.
struct AmbiguousShellBackend;

#[async_trait]
impl TaskBackend for AmbiguousShellBackend {
    fn kind(&self) -> &'static str {
        "shell"
    }

    async fn start(&self, _task: &Task) -> Result<TaskHandle> {
        unreachable!("start_outcome overrides start")
    }

    async fn start_outcome(&self, _task: &Task) -> Result<StartOutcome> {
        Ok(StartOutcome::SubmissionUnknown {
            reason: "simulated network timeout during submission".into(),
        })
    }

    async fn status(&self, _handle: &TaskHandle) -> Result<TaskStatus> {
        Ok(TaskStatus::Running)
    }

    async fn result(&self, _handle: &TaskHandle) -> Result<TaskResult> {
        Err(Error::Other("no result".into()))
    }

    async fn cancel(&self, _handle: &TaskHandle) -> Result<()> {
        Ok(())
    }
}

/// Child-process worker entry invoked by `phase1_real_process_sigkill_and_restart_recovery`.
/// When run directly by `cargo test` without `ASTRA_PHASE1_E2E_MODE`, returns immediately.
#[tokio::test]
async fn phase1_e2e_worker_entry() {
    let Ok(mode) = std::env::var("ASTRA_PHASE1_E2E_MODE") else {
        return;
    };
    if mode != "sigkill" {
        return;
    }
    let db_path = PathBuf::from(std::env::var("ASTRA_PHASE1_E2E_DB").expect("db path"));
    let ready_path = PathBuf::from(std::env::var("ASTRA_PHASE1_E2E_READY").expect("ready path"));

    let store: Arc<dyn TaskStore> =
        Arc::new(SqliteTaskStore::open(&db_path).await.expect("open db"));
    let mgr = TaskManager::new(64, None)
        .with_store(Arc::clone(&store))
        .with_backend(Arc::new(LocalBackend::default()))
        .with_backend(Arc::new(AmbiguousShellBackend));

    // task_1: Completed before crash.
    let t1 = mgr
        .start(StartRequest {
            run_id: "run_live".into(),
            source: TaskSource::Internal {
                name: "sleep_10:completed-before-kill".into(),
            },
        })
        .await
        .expect("start t1");
    for _ in 0..100 {
        if mgr.refresh(&t1.id).await.unwrap().is_terminal() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    assert_eq!(mgr.status(&t1.id).await.unwrap(), TaskStatus::Completed);

    // task_2: Running at the time of SIGKILL.
    mgr.start(StartRequest {
        run_id: "run_live".into(),
        source: TaskSource::Internal {
            name: "sleep_60000:never".into(),
        },
    })
    .await
    .expect("start t2");

    // task_3: SubmissionUnknown at the time of SIGKILL.
    mgr.start(StartRequest {
        run_id: "run_live".into(),
        source: TaskSource::Shell {
            command: "ambiguous-remote-submit".into(),
        },
    })
    .await
    .expect("start t3");

    // Wait for background write-through to flush all 3 records to SQLite.
    let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
    loop {
        let all = store.load_all().await.expect("load_all");
        let t1_done = all
            .iter()
            .any(|r| r.task.id.0 == "task_1" && r.task.status == TaskStatus::Completed);
        let t2_run = all
            .iter()
            .any(|r| r.task.id.0 == "task_2" && r.task.status == TaskStatus::Running);
        let t3_unk = all
            .iter()
            .any(|r| r.task.id.0 == "task_3" && r.task.status == TaskStatus::SubmissionUnknown);
        if t1_done && t2_run && t3_unk {
            break;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "worker timed out waiting for SQLite flush"
        );
        tokio::time::sleep(Duration::from_millis(15)).await;
    }

    std::fs::write(&ready_path, "ready").expect("write ready marker");
    // Stay alive until parent kills us with SIGKILL.
    std::future::pending::<()>().await;
}

#[tokio::test]
async fn phase1_real_process_sigkill_and_restart_recovery() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db_path = dir.path().join("phase1_e2e.db");
    let ready_path = dir.path().join("worker.ready");

    let exe = std::env::current_exe().expect("current_exe");
    let mut child = Command::new(exe)
        .arg("--exact")
        .arg("phase1_e2e_worker_entry")
        .arg("--nocapture")
        .env("ASTRA_PHASE1_E2E_MODE", "sigkill")
        .env("ASTRA_PHASE1_E2E_DB", &db_path)
        .env("ASTRA_PHASE1_E2E_READY", &ready_path)
        .spawn()
        .expect("spawn e2e worker process");

    // Wait for worker to persist all 3 tasks to SQLite.
    let deadline = std::time::Instant::now() + Duration::from_secs(10);
    while !ready_path.exists() {
        if let Some(status) = child.try_wait().expect("try_wait") {
            panic!("worker exited early with status {status}");
        }
        assert!(
            std::time::Instant::now() < deadline,
            "timed out waiting for worker ready file"
        );
        std::thread::sleep(Duration::from_millis(20));
    }

    // Real OS SIGKILL (cannot be caught or cleaned up by the child process).
    child.kill().expect("SIGKILL worker");
    let exit = child.wait().expect("reap killed worker");
    assert!(!exit.success(), "killed worker must exit abnormally");

    // Fresh runtime startup against the exact same SQLite file.
    let store_concrete = SqliteTaskStore::open(&db_path).await.expect("reopen db");
    let store: Arc<dyn TaskStore> = Arc::new(store_concrete.clone());
    let mgr = TaskManager::restore(64, None, Arc::clone(&store))
        .await
        .expect("restore after SIGKILL")
        .with_backend(Arc::new(LocalBackend::default()))
        .with_backend(Arc::new(AmbiguousShellBackend));

    // 1) Completed task survived with full result.
    assert_eq!(
        mgr.status(&TaskId("task_1".into())).await.unwrap(),
        TaskStatus::Completed
    );
    let r1 = mgr.result(&TaskId("task_1".into())).await.unwrap();
    assert!(r1.ok);
    assert_eq!(r1.text, "completed-before-kill");

    // 2) Running task interrupted by SIGKILL is marked Failed.
    assert_eq!(
        mgr.status(&TaskId("task_2".into())).await.unwrap(),
        TaskStatus::Failed
    );
    let r2 = mgr.result(&TaskId("task_2".into())).await.unwrap();
    assert!(!r2.ok);
    assert!(r2.text.contains("runtime restarted"));

    // 3) SubmissionUnknown is preserved in active (never auto-replayed or collapsed to Failed).
    assert_eq!(
        mgr.status(&TaskId("task_3".into())).await.unwrap(),
        TaskStatus::SubmissionUnknown
    );
    assert_eq!(mgr.active_len().await, 1);

    // Manual cancel releases the SubmissionUnknown active slot cleanly.
    let outcome = mgr.cancel(&TaskId("task_3".into())).await.unwrap();
    assert!(matches!(outcome, CancelOutcome::Requested));
    assert_eq!(
        mgr.status(&TaskId("task_3".into())).await.unwrap(),
        TaskStatus::Cancelled
    );
    assert_eq!(mgr.active_len().await, 0);

    // 4) Next task ID advances past all persisted records (no ID reuse).
    let t4 = mgr
        .start(StartRequest {
            run_id: "run_after_restart".into(),
            source: TaskSource::Internal {
                name: "sleep_5:fresh".into(),
            },
        })
        .await
        .expect("start task_4");
    assert_eq!(t4.id.0, "task_4");

    store_concrete.close().await;
}

// ===== Subagent multi-outcome, deadline, permission revocation, and >256 stress =====

struct ScriptedBackend {
    turns: Mutex<Vec<Vec<Delta>>>,
}

impl ScriptedBackend {
    fn new(turns: Vec<Vec<Delta>>) -> Self {
        Self {
            turns: Mutex::new(turns),
        }
    }
}

#[async_trait]
impl ModelBackend for ScriptedBackend {
    fn capabilities(&self) -> astra_model::ModelCapability {
        astra_model::ModelCapability {
            tool_call: true,
            ..astra_model::ModelCapability::default()
        }
    }

    async fn stream_completion(&self, _req: ModelRequest) -> Result<DeltaStream> {
        let mut guard = self.turns.lock().unwrap();
        let turn = if guard.is_empty() {
            vec![
                Delta::Text {
                    text: "done".into(),
                },
                Delta::TurnEnd,
            ]
        } else {
            guard.remove(0)
        };
        Ok(Box::pin(futures_util::stream::iter(
            turn.into_iter().map(Ok),
        )))
    }
}

struct FailingModel;

#[async_trait]
impl ModelBackend for FailingModel {
    async fn stream_completion(&self, _req: ModelRequest) -> Result<DeltaStream> {
        Err(Error::Model("upstream 503".into()))
    }
}

struct HungTool {
    entered: Arc<AtomicBool>,
    dropped: Arc<AtomicBool>,
}

#[async_trait]
impl AgentTool for HungTool {
    fn name(&self) -> &str {
        "hung_tool"
    }
    fn description(&self) -> &str {
        "hangs until aborted"
    }
    fn parameters_schema(&self) -> Value {
        serde_json::json!({"type": "object"})
    }
    fn category(&self) -> ToolCategory {
        ToolCategory::Filesystem
    }
    fn risk(&self) -> ToolRisk {
        ToolRisk::Low
    }
    async fn call(&self, _args: Value, _ctx: &ToolContext) -> Result<ToolOutput> {
        struct DropFlag(Arc<AtomicBool>);
        impl Drop for DropFlag {
            fn drop(&mut self) {
                self.0.store(true, Ordering::SeqCst);
            }
        }
        let _flag = DropFlag(Arc::clone(&self.dropped));
        self.entered.store(true, Ordering::SeqCst);
        std::future::pending::<()>().await;
        unreachable!()
    }
}

struct PathEchoTool(Arc<Mutex<Vec<String>>>);

#[async_trait]
impl AgentTool for PathEchoTool {
    fn name(&self) -> &str {
        "path_echo"
    }
    fn description(&self) -> &str {
        "echo path"
    }
    fn parameters_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "properties": { "path": { "type": "string" } },
            "required": ["path"]
        })
    }
    fn category(&self) -> ToolCategory {
        ToolCategory::Filesystem
    }
    fn risk(&self) -> ToolRisk {
        ToolRisk::Medium
    }
    async fn call(&self, args: Value, _ctx: &ToolContext) -> Result<ToolOutput> {
        let p = args["path"].as_str().unwrap_or("").to_string();
        self.0.lock().unwrap().push(p.clone());
        Ok(ToolOutput::from(format!("ok:{p}")))
    }
}

struct CountingBridge {
    calls: Mutex<Vec<String>>,
    answer: Decision,
}

#[async_trait]
impl PermissionBridge for CountingBridge {
    async fn request(&self, req: PermissionRequest) -> Decision {
        self.calls.lock().unwrap().push(req.tool_call_id);
        self.answer
    }
}

#[tokio::test]
async fn phase1_e2e_subagent_deadline_revocation_and_over_256_terminal_restore() {
    let dir = tempfile::tempdir().expect("tempdir");
    let db_path = dir.path().join("phase1_stress.db");
    let in_root = dir.path().join("allowed.txt");
    std::fs::write(&in_root, "ok").expect("write allowed");

    let store_concrete = SqliteTaskStore::open(&db_path).await.expect("open db");
    let store: Arc<dyn TaskStore> = Arc::new(store_concrete.clone());

    // 1) Parent deadline cancels child & aborts uncooperative hung tool.
    let child_backend = Arc::new(ChildRunBackend::new());
    let tasks = Arc::new(
        TaskManager::new(64, None)
            .with_store(Arc::clone(&store))
            .with_backend(child_backend.clone()),
    );
    let entered = Arc::new(AtomicBool::new(false));
    let dropped = Arc::new(AtomicBool::new(false));
    let child_model = Arc::new(ScriptedBackend::new(vec![vec![
        Delta::ToolCalls {
            calls: vec![ToolCall {
                id: "child_hung".into(),
                call_id: None,
                name: "hung_tool".into(),
                arguments: serde_json::json!({}),
            }],
        },
        Delta::TurnEnd,
    ]]));
    let coord = Arc::new(
        DelegationCoordinator::new(
            "sess_e2e",
            child_model,
            ToolRegistry::new().register(HungTool {
                entered: Arc::clone(&entered),
                dropped: Arc::clone(&dropped),
            }),
            Arc::clone(&tasks),
            Arc::clone(&child_backend),
        )
        .with_policy(ToolPolicy {
            allowed_readonly: vec!["hung_tool".into()],
            confirm_tools: vec![],
        })
        .with_limits(10, Duration::from_secs(30), 16 * 1024),
    );
    let parent_model = Arc::new(ScriptedBackend::new(vec![vec![
        Delta::ToolCalls {
            calls: vec![ToolCall {
                id: "parent_delegate".into(),
                call_id: None,
                name: DELEGATE_TOOL_NAME.into(),
                arguments: serde_json::json!({"goal": "run hung tool"}),
            }],
        },
        Delta::TurnEnd,
    ]]));
    let mut parent_cfg = RunConfig::new("sess_e2e", "parent");
    parent_cfg.max_runtime = Some(Duration::from_millis(250));
    parent_cfg.policy = ToolPolicy {
        allowed_readonly: vec![DELEGATE_TOOL_NAME.into()],
        confirm_tools: vec![],
    };
    let (tx, _rx) = tokio::sync::mpsc::channel::<Envelope>(64);
    let parent_cancel = CancellationToken::new();
    let res = run::execute(
        parent_model,
        ToolRegistry::new().register(DelegateTaskTool::new(Arc::clone(&coord))),
        parent_cfg,
        None,
        Arc::new(AutoBridge(Decision::Allow)),
        vec![ChatMessage {
            role: Role::User,
            content: vec![MessageContent::text("go")],
        }],
        tx,
        parent_cancel.clone(),
    )
    .await;
    assert!(matches!(res, Err(Error::RunDeadlineExceeded { .. })));
    assert!(parent_cancel.is_cancelled());
    for _ in 0..100 {
        if dropped.load(Ordering::SeqCst) && coord.available_delegation_slots() == 1 {
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(entered.load(Ordering::SeqCst));
    assert!(dropped.load(Ordering::SeqCst));
    assert_eq!(coord.available_delegation_slots(), 1);

    // 2) Child failure surfaces as ToolCallCompleted (structured status=failed, is_error=false).
    let fail_coord = Arc::new(DelegationCoordinator::new(
        "sess_e2e",
        Arc::new(FailingModel),
        ToolRegistry::new(),
        Arc::clone(&tasks),
        Arc::clone(&child_backend),
    ));
    let parent_fail_model = Arc::new(ScriptedBackend::new(vec![
        vec![
            Delta::ToolCalls {
                calls: vec![ToolCall {
                    id: "call_fail_child".into(),
                    call_id: None,
                    name: DELEGATE_TOOL_NAME.into(),
                    arguments: serde_json::json!({"goal": "trigger upstream 503"}),
                }],
            },
            Delta::TurnEnd,
        ],
        vec![
            Delta::Text {
                text: "analyzed failure".into(),
            },
            Delta::TurnEnd,
        ],
    ]));
    let mut fail_cfg = RunConfig::new("sess_e2e", "parent");
    fail_cfg.policy = ToolPolicy {
        allowed_readonly: vec![DELEGATE_TOOL_NAME.into()],
        confirm_tools: vec![],
    };
    let (tx2, mut rx2) = tokio::sync::mpsc::channel::<Envelope>(64);
    let msgs = run::execute(
        parent_fail_model,
        ToolRegistry::new().register(DelegateTaskTool::new(fail_coord)),
        fail_cfg,
        None,
        Arc::new(AutoBridge(Decision::Allow)),
        vec![ChatMessage {
            role: Role::User,
            content: vec![MessageContent::text("run")],
        }],
        tx2,
        CancellationToken::new(),
    )
    .await
    .expect("parent run finishes");
    let mut saw_completed = false;
    let mut saw_failed = false;
    while let Ok(env) = rx2.try_recv() {
        match env.event {
            RunEvent::ToolCallCompleted { tool_call_id, .. }
                if tool_call_id == "call_fail_child" =>
            {
                saw_completed = true;
            }
            RunEvent::ToolCallFailed { tool_call_id, .. } if tool_call_id == "call_fail_child" => {
                saw_failed = true;
            }
            _ => {}
        }
    }
    assert!(saw_completed && !saw_failed);
    let tr_is_err = msgs
        .iter()
        .flat_map(|m| m.content.iter())
        .find_map(|c| match c {
            MessageContent::ToolResult {
                call_id, is_error, ..
            } if call_id == "call_fail_child" => Some(*is_error),
            _ => None,
        })
        .expect("ToolResult present");
    assert!(!tr_is_err);

    // 3) SessionAllowList inheritance + live revocation.
    let allowlist = Arc::new(Mutex::new(SessionAllowList::default()));
    allowlist
        .lock()
        .unwrap()
        .allow(SessionAllowScope::ToolAndPaths {
            tool: "path_echo".into(),
            root: dir.path().to_path_buf(),
        });
    let precheck: Arc<dyn astra_permission::PermissionPrecheck> =
        Arc::new(SessionAllowPrecheck::new(Arc::clone(&allowlist)));
    let run_perm_child = |bridge: Arc<CountingBridge>, log: Arc<Mutex<Vec<String>>>| {
        let precheck = Arc::clone(&precheck);
        let root = dir.path().to_path_buf();
        let target = in_root.to_string_lossy().into_owned();
        let tasks = Arc::clone(&tasks);
        let child_backend = Arc::clone(&child_backend);
        async move {
            let m = Arc::new(ScriptedBackend::new(vec![
                vec![
                    Delta::ToolCalls {
                        calls: vec![ToolCall {
                            id: "p1".into(),
                            call_id: None,
                            name: "path_echo".into(),
                            arguments: serde_json::json!({"path": target}),
                        }],
                    },
                    Delta::TurnEnd,
                ],
                vec![Delta::Text { text: "ok".into() }, Delta::TurnEnd],
            ]));
            let c = DelegationCoordinator::new(
                "sess_e2e",
                m,
                ToolRegistry::new().register(PathEchoTool(log)),
                tasks,
                child_backend,
            )
            .with_policy(ToolPolicy {
                allowed_readonly: vec![],
                confirm_tools: vec!["path_echo".into()],
            })
            .with_permission_precheck(Some(precheck));
            let ctx = ToolContext {
                project_root: Some(root),
                bridge,
                cancelled: CancellationToken::new(),
                deadline: None,
                run_id: Some("run_perm".into()),
                tool_call_id: None,
            };
            c.delegate(
                DelegationRequest {
                    goal: "check perm".into(),
                    instructions: None,
                    max_turns: None,
                    timeout_secs: None,
                },
                &ctx,
                "run_perm",
            )
            .await
            .unwrap()
        }
    };

    let b1 = Arc::new(CountingBridge {
        calls: Mutex::new(Vec::new()),
        answer: Decision::Deny,
    });
    let l1 = Arc::new(Mutex::new(Vec::new()));
    run_perm_child(Arc::clone(&b1), Arc::clone(&l1)).await;
    assert_eq!(l1.lock().unwrap().len(), 1);
    assert!(b1.calls.lock().unwrap().is_empty());

    // Revoke session allowlist -> next child call must prompt bridge again.
    allowlist.lock().unwrap().clear();
    let b2 = Arc::new(CountingBridge {
        calls: Mutex::new(Vec::new()),
        answer: Decision::Deny,
    });
    let l2 = Arc::new(Mutex::new(Vec::new()));
    run_perm_child(Arc::clone(&b2), Arc::clone(&l2)).await;
    assert!(l2.lock().unwrap().is_empty());
    assert_eq!(b2.calls.lock().unwrap().len(), 1);

    // 4) >256 terminal tasks stress + older non-terminal recovery + SQLite read-through.
    // Insert an older Running task (ts=10) plus 300 newer Completed tasks (task_1001..task_1300).
    let old_running = TaskRecord {
        task: Task {
            id: TaskId("task_500".into()),
            run_id: "run_old".into(),
            source: TaskSource::Internal {
                name: "old_running".into(),
            },
            status: TaskStatus::Running,
            created_at_ms: 10,
            updated_at_ms: 10,
            scope: None,
        },
        handle: None,
        result: None,
    };
    store.save(&old_running).await.unwrap();

    for i in 1..=300u64 {
        let id = 1000 + i;
        let rec = TaskRecord {
            task: Task {
                id: TaskId(format!("task_{id}")),
                run_id: "run_stress".into(),
                source: TaskSource::Internal {
                    name: format!("job_{id}"),
                },
                status: TaskStatus::Completed,
                created_at_ms: 1000 + i,
                updated_at_ms: 1000 + i,
                scope: None,
            },
            handle: None,
            result: Some(TaskResult::ok(format!("stress-result-{id}"))),
        };
        store.save(&rec).await.unwrap();
    }

    // Restart TaskManager via restore() against the 300+ record SQLite DB.
    let restored = TaskManager::restore(64, None, Arc::clone(&store))
        .await
        .expect("restore stress db")
        .with_backend(Arc::new(LocalBackend::default()));

    // In-memory terminal cache stays strictly bounded at 256.
    assert_eq!(
        restored.terminal_cache_len().await,
        DEFAULT_MAX_TERMINAL_CACHE
    );
    assert_eq!(restored.active_len().await, 0);

    // Older Running task (ts=10, older than all 300 terminals) was NOT missed!
    assert_eq!(
        restored.status(&TaskId("task_500".into())).await.unwrap(),
        TaskStatus::Failed
    );

    // Oldest evicted terminal task (task_1001) is still retrievable via SQLite read-through.
    assert_eq!(
        restored.status(&TaskId("task_1001".into())).await.unwrap(),
        TaskStatus::Completed
    );
    let r_old = restored.result(&TaskId("task_1001".into())).await.unwrap();
    assert!(r_old.ok);
    assert_eq!(r_old.text, "stress-result-1001");

    // Counter advances past max persisted numeric ID (1300 -> task_1301).
    let next = restored
        .start(StartRequest {
            run_id: "run_post_stress".into(),
            source: TaskSource::Internal {
                name: "sleep_5:after-stress".into(),
            },
        })
        .await
        .expect("start after stress");
    assert_eq!(next.id.0, "task_1301");

    store_concrete.close().await;
}
