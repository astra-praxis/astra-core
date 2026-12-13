//! Real MCP server compatibility probe ("demon-revealing mirror"): connects
//! to the official test server
//! `@modelcontextprotocol/server-everything` and verifies the full SEP-2663
//! task-tool (`simulate-research-query`, taskSupport=required) closed loop via
//! the M3 adoption path: tools/call → CreateTaskResult → adopt → tasks/get
//! polling → terminal result.
//!
//! Ignored by default (needs node/npx and an external package); run manually:
//!
//! ```sh
//! EVERYTHING_NODE=<absolute path to node> EVERYTHING_JS=<server-everything/dist/index.js> \
//!   cargo test -p astra-mcp --test real_everything -- --ignored --nocapture
//! ```
//!
//! Falls back to `npx -y @modelcontextprotocol/server-everything` when the
//! env vars are unset.
//! The child-process env is whitelist-based (client.rs D10 base env); launching
//! with absolute paths is the most reliable.

use astra_mcp::{McpClientOptions, McpManager, McpServerConfig, McpSpawnConfig, McpTaskBackend};
use astra_permission::{AutoBridge, Decision};
use astra_task::task::{TaskId, TaskStatus};
use astra_task::TaskManager;
use astra_tools::tool::ToolContext;
use astra_tools::ToolRegistry;
use std::sync::Arc;
use std::time::Duration;
use tokio_util::sync::CancellationToken;

fn spawn_cfg() -> McpSpawnConfig {
    match (
        std::env::var("EVERYTHING_NODE"),
        std::env::var("EVERYTHING_JS"),
    ) {
        (Ok(node), Ok(js)) => McpSpawnConfig {
            program: node,
            args: vec![js],
            env: vec![],
            cwd: None,
        },
        _ => McpSpawnConfig {
            program: "npx".into(),
            args: vec![
                "-y".into(),
                "@modelcontextprotocol/server-everything".into(),
            ],
            env: vec![],
            cwd: None,
        },
    }
}

#[tokio::test]
#[ignore = "requires node + @modelcontextprotocol/server-everything; run with --ignored"]
async fn everything_simulate_research_query_full_task_flow() {
    let _ = tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::from_default_env())
        .with_test_writer()
        .try_init();

    let backend = Arc::new(McpTaskBackend::new());
    let tasks = Arc::new(TaskManager::new(8, None).with_backend(backend.clone()));
    let manager = Arc::new(
        McpManager::new(vec![McpServerConfig {
            id: "everything".into(),
            spawn: spawn_cfg(),
            options: McpClientOptions {
                startup_timeout: Duration::from_secs(20),
                call_timeout: Duration::from_secs(30),
                ..Default::default()
            },
            ..Default::default()
        }])
        .expect("manager")
        .with_task_tracking("probe-sess".into(), tasks.clone()),
    );
    backend.register_session("probe-sess", &manager).await;

    let (registry, report) = manager.load_and_register(ToolRegistry::new()).await;
    assert!(report.failed.is_empty(), "{report:?}");
    let name = "mcp_everything_simulate_research_query";
    assert!(
        registry.names().iter().any(|n| n == name),
        "{:?}",
        registry.names()
    );

    let tool = registry.get(name).expect("task tool");
    let ctx = ToolContext {
        project_root: None,
        bridge: Arc::new(AutoBridge(Decision::Allow)),
        cancelled: CancellationToken::new(),
        deadline: None,
        run_id: None,
        tool_call_id: None,
    };
    let output = tool
        .call(
            serde_json::json!({ "topic": "星野 MCP Task 链路", "ambiguous": false }),
            &ctx,
        )
        .await
        .expect("task-materializing call must adopt into unified runtime");
    println!("adoption reply: {}", output.content);

    let start = output
        .content
        .find("task_id=")
        .expect("adoption reply mentions task_id")
        + "task_id=".len();
    let rest = &output.content[start..];
    let end = rest
        .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .unwrap_or(rest.len());
    let id = TaskId(rest[..end].to_string());

    // Server-side 4 phases × 1s; polling budget 30s (the server recommends
    // pollInterval 1000ms; stepping at 500ms converges fast enough without
    // hammering the server).
    let mut status = tasks.refresh(&id).await.expect("refresh");
    for _ in 0..60 {
        if status.is_terminal() {
            break;
        }
        tokio::time::sleep(Duration::from_millis(500)).await;
        status = tasks.refresh(&id).await.expect("refresh");
        println!("poll → {status:?}");
    }
    assert_eq!(
        status,
        TaskStatus::Completed,
        "task {} should complete",
        id.0
    );

    let result = tasks.result(&id).await.expect("result");
    assert!(result.ok, "{result:?}");
    assert!(result.text.contains("Research Report"), "{}", result.text);
    let preview: String = result.text.chars().take(300).collect();
    println!("terminal result (first 300 chars): {preview}");

    Arc::clone(&manager).shutdown_all().await;
}
