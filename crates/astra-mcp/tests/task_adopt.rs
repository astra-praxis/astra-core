//! M3: server-materialized tasks (SEP-2663) adopted into the unified task
//! runtime. Flow: `tools/call` → CreateTaskResult →
//! adapter adopt → unified task_id → task_status / task_result polling via
//! `McpTaskBackend` (status → tasks/get, terminal payload → TaskResult).

mod common;

use astra_mcp::{McpClientOptions, McpManager, McpServerConfig, McpSpawnConfig, McpTaskBackend};
use astra_permission::{AutoBridge, Decision};
use astra_task::task::{TaskId, TaskStatus};
use astra_task::TaskManager;
use astra_tools::tool::ToolContext;
use astra_tools::ToolRegistry;
use common::SCENARIO_ENV;
use std::sync::Arc;
use std::time::Duration;
use tokio_util::sync::CancellationToken;

/// Re-exec entry point (each test binary needs its own; see tests/client.rs).
#[test]
fn astra_mcp_test_server_entry() {
    if std::env::args().any(|a| a.contains(common::SERVER_ARG))
        && std::env::var(common::SCENARIO_ENV).is_ok()
    {
        common::run_server_blocking();
    }
}

fn quick_opts() -> McpClientOptions {
    McpClientOptions {
        startup_timeout: Duration::from_secs(5),
        call_timeout: Duration::from_secs(5),
        ..Default::default()
    }
}

fn spawn(scenario: &str) -> McpSpawnConfig {
    McpSpawnConfig {
        program: std::env::current_exe()
            .expect("current_exe")
            .to_string_lossy()
            .into_owned(),
        args: vec![common::SERVER_ARG.to_string()],
        env: vec![(SCENARIO_ENV.to_string(), scenario.to_string())],
        cwd: None,
    }
}

fn tool_ctx() -> ToolContext {
    ToolContext {
        project_root: None,
        bridge: Arc::new(AutoBridge(Decision::Allow)),
        cancelled: CancellationToken::new(),

        deadline: None,
        run_id: None,
        tool_call_id: None,
    }
}

/// Pull the unified task id out of the adapter's adoption reply
/// ("…Unified task tracking task_id=task_N:…").
fn parse_task_id(content: &str) -> String {
    let start = content
        .find("task_id=")
        .expect("adoption reply mentions task_id")
        + "task_id=".len();
    let rest = &content[start..];
    let end = rest
        .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .unwrap_or(rest.len());
    rest[..end].to_string()
}

/// Full D6 rev. loop: task-tool call → adopt → poll → terminal result.
#[tokio::test]
async fn mcp_task_tool_adopts_and_polls_to_completion() {
    let backend = Arc::new(McpTaskBackend::new());
    let tasks = Arc::new(TaskManager::new(8, None).with_backend(backend.clone()));
    let manager = Arc::new(
        McpManager::new(vec![McpServerConfig {
            id: "research".into(),
            spawn: spawn("tasks"),
            options: quick_opts(),
            ..Default::default()
        }])
        .expect("manager")
        .with_task_tracking("sess-1".into(), tasks.clone()),
    );
    // Session routing for the backend (host does this at attach time).
    backend.register_session("sess-1", &manager).await;

    let (registry, report) = manager.load_and_register(ToolRegistry::new()).await;
    assert!(report.failed.is_empty(), "{report:?}");
    assert!(
        registry
            .names()
            .iter()
            .any(|n| n == "mcp_research_research"),
        "{:?}",
        registry.names()
    );

    let tool = registry
        .get("mcp_research_research")
        .expect("research tool");
    let output = tool
        .call(serde_json::json!({}), &tool_ctx())
        .await
        .expect("call");
    let task_id = parse_task_id(&output.content);
    assert!(
        task_id.starts_with("task_"),
        "unified id expected, got: {output:?}"
    );

    // Poll to terminal (fake server completes on the 3rd tasks/get).
    let id = TaskId(task_id.clone());
    let mut status = tasks.refresh(&id).await.expect("refresh");
    for _ in 0..50 {
        if status.is_terminal() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
        status = tasks.refresh(&id).await.expect("refresh");
    }
    assert_eq!(
        status,
        TaskStatus::Completed,
        "task {task_id} should complete"
    );

    let result = tasks.result(&id).await.expect("result");
    assert!(result.ok, "{result:?}");
    assert!(result.text.contains("研究结论"), "{}", result.text);

    Arc::clone(&manager).shutdown_all().await;
}

/// taskSupport=required tool (mirrors the official server-everything
/// simulate-research-query): the first call is rejected pre-execution with
/// -32601 → D6 negotiation automatically re-issues the call with the task
/// parameter → adopt → poll to terminal. Unlike research, the fake server
/// strictly validates the `task` parameter and rejects when missing.
#[tokio::test]
async fn task_required_tool_negotiates_augmentation_and_completes() {
    let backend = Arc::new(McpTaskBackend::new());
    let tasks = Arc::new(TaskManager::new(8, None).with_backend(backend.clone()));
    let manager = Arc::new(
        McpManager::new(vec![McpServerConfig {
            id: "research".into(),
            spawn: spawn("tasks"),
            options: quick_opts(),
            ..Default::default()
        }])
        .expect("manager")
        .with_task_tracking("sess-1".into(), tasks.clone()),
    );
    backend.register_session("sess-1", &manager).await;

    let (registry, report) = manager.load_and_register(ToolRegistry::new()).await;
    assert!(report.failed.is_empty(), "{report:?}");
    assert!(
        registry
            .names()
            .iter()
            .any(|n| n == "mcp_research_research_strict"),
        "{:?}",
        registry.names()
    );

    // First call: client has no task parameter → server -32601 → negotiated
    // re-send → task materialized.
    let tool = registry
        .get("mcp_research_research_strict")
        .expect("strict research tool");
    let output = tool
        .call(serde_json::json!({}), &tool_ctx())
        .await
        .expect("negotiation must land the task-augmented call");
    let task_id = parse_task_id(&output.content);
    assert!(task_id.starts_with("task_"), "got: {output:?}");

    // Poll to terminal (fake server completes on the 3rd tasks/get).
    let id = TaskId(task_id.clone());
    let mut status = tasks.refresh(&id).await.expect("refresh");
    for _ in 0..50 {
        if status.is_terminal() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
        status = tasks.refresh(&id).await.expect("refresh");
    }
    assert_eq!(
        status,
        TaskStatus::Completed,
        "task {task_id} should complete"
    );

    // Learning cache in effect: the second call goes straight to the
    // augmented path (if negotiation broke, the fake server would -32601
    // again and the client would return the error as terminal).
    let output2 = tool
        .call(serde_json::json!({}), &tool_ctx())
        .await
        .expect("second call must go straight to the task-augmented path");
    let task_id2 = parse_task_id(&output2.content);
    assert_ne!(task_id2, task_id, "second call materializes a new task");

    Arc::clone(&manager).shutdown_all().await;
}

/// Wire-error variant of the same negotiation: the server rejects with a
/// JSON-RPC error (-32601) instead of an in-band isError result — covers the
/// client's other negotiation-trigger branch.
#[tokio::test]
async fn task_required_tool_negotiates_via_wire_error() {
    let backend = Arc::new(McpTaskBackend::new());
    let tasks = Arc::new(TaskManager::new(8, None).with_backend(backend.clone()));
    let manager = Arc::new(
        McpManager::new(vec![McpServerConfig {
            id: "research".into(),
            spawn: spawn("tasks"),
            options: quick_opts(),
            ..Default::default()
        }])
        .expect("manager")
        .with_task_tracking("sess-1".into(), tasks.clone()),
    );
    backend.register_session("sess-1", &manager).await;

    let (registry, report) = manager.load_and_register(ToolRegistry::new()).await;
    assert!(report.failed.is_empty(), "{report:?}");
    let tool = registry
        .get("mcp_research_research_strict_wire")
        .expect("wire strict tool");

    let output = tool
        .call(serde_json::json!({}), &tool_ctx())
        .await
        .expect("wire-error negotiation must land the task-augmented call");
    let task_id = parse_task_id(&output.content);
    assert!(task_id.starts_with("task_"), "got: {output:?}");

    Arc::clone(&manager).shutdown_all().await;
}

/// Without task tracking wired, a Task response keeps the transitional
/// explicit error (host chose not to adopt — never a silent drop).
#[tokio::test]
async fn task_response_without_tracking_is_explicit_error() {
    let manager = McpManager::new(vec![McpServerConfig {
        id: "research".into(),
        spawn: spawn("tasks"),
        options: quick_opts(),
        ..Default::default()
    }])
    .expect("manager");

    let (registry, report) = manager.load_and_register(ToolRegistry::new()).await;
    assert!(report.failed.is_empty(), "{report:?}");
    let tool = registry
        .get("mcp_research_research")
        .expect("research tool");

    let err = tool
        .call(serde_json::json!({}), &tool_ctx())
        .await
        .expect_err("unwired Task response must error");
    assert!(err.to_string().contains("not wired"), "{err}");

    Arc::new(manager).shutdown_all().await;
}

/// Session gone → refresh converges to Failed (D7 bounded failure), never
/// stuck Running.
#[tokio::test]
async fn task_after_session_teardown_converges_to_failed() {
    let backend = Arc::new(McpTaskBackend::new());
    let tasks = Arc::new(TaskManager::new(8, None).with_backend(backend.clone()));
    let manager = Arc::new(
        McpManager::new(vec![McpServerConfig {
            id: "research".into(),
            spawn: spawn("tasks"),
            options: quick_opts(),
            ..Default::default()
        }])
        .expect("manager")
        .with_task_tracking("sess-1".into(), tasks.clone()),
    );
    backend.register_session("sess-1", &manager).await;

    let (registry, _report) = manager.load_and_register(ToolRegistry::new()).await;
    let tool = registry
        .get("mcp_research_research")
        .expect("research tool");
    let output = tool
        .call(serde_json::json!({}), &tool_ctx())
        .await
        .expect("call");
    let id = TaskId(parse_task_id(&output.content));

    // Tear the session down, then poll: the backend must report a terminal
    // status instead of erroring forever.
    backend.unregister_session("sess-1").await;
    let status = tasks.refresh(&id).await.expect("refresh");
    assert_eq!(status, TaskStatus::Failed);

    let result = tasks.result(&id).await.expect("result");
    assert!(!result.ok);
    assert!(result.text.contains("sess-1"), "{}", result.text);

    Arc::clone(&manager).shutdown_all().await;
}
