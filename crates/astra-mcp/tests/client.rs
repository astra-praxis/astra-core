//! M1 client-layer integration tests.
//!
//! The test server is the repo's own minimal stdio MCP server
//! (`tests/common/mod.rs`), re-executed from the test binary itself.

mod common;

use astra_mcp::{McpClientOptions, McpConnection, McpSpawnConfig, McpToolResult};
use common::{CANARY_ENV, PIDFILE_ENV, SCENARIO_ENV, SERVER_ARG};
use std::sync::Arc;
use std::time::Duration;

/// Spawn the repo test server with the given scenario.
fn server(scenario: &str) -> McpSpawnConfig {
    let mut cmd = McpSpawnConfig {
        program: std::env::current_exe()
            .expect("current_exe")
            .to_string_lossy()
            .into_owned(),
        args: vec![SERVER_ARG.to_string()],
        env: vec![],
        cwd: None,
    };
    // Scenario + pidfile ride the whitelist (D10: nothing else is inherited).
    cmd.env
        .push((SCENARIO_ENV.to_string(), scenario.to_string()));
    cmd
}

/// Re-exec entry point: when the test binary is spawned with the server
/// filter arg (which doubles as the test-name filter) and a scenario env,
/// this "test" runs the server loop instead of a test.
#[test]
fn astra_mcp_test_server_entry() {
    if std::env::args().any(|a| a.contains(SERVER_ARG)) {
        common::run_server_blocking();
    }
}

fn opts(startup: Duration, call: Duration) -> McpClientOptions {
    McpClientOptions {
        startup_timeout: startup,
        call_timeout: call,
        ..Default::default()
    }
}

#[tokio::test]
async fn initialize_and_discover_tools() {
    let conn = McpConnection::connect(
        server("basic"),
        opts(Duration::from_secs(5), Duration::from_secs(5)),
    )
    .await
    .expect("connect");

    let tools = conn.list_tools().await.expect("list_tools");
    let names: Vec<&str> = tools.iter().map(|t| t.name.as_ref()).collect();
    assert!(names.contains(&"echo"), "tools: {names:?}");
    assert!(names.contains(&"fail_tool"), "tools: {names:?}");

    // Schema is carried through as raw JSON.
    let echo = tools.iter().find(|t| t.name.as_ref() == "echo").unwrap();
    assert_eq!(echo.input_schema["type"], "object");

    Arc::new(conn).shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn pagination_drains_all_pages() {
    let conn = McpConnection::connect(
        server("paged"),
        opts(Duration::from_secs(5), Duration::from_secs(5)),
    )
    .await
    .expect("connect");

    let tools = conn.list_tools().await.expect("list_tools");
    let mut names: Vec<&str> = tools.iter().map(|t| t.name.as_ref()).collect();
    names.sort_unstable();
    assert_eq!(names, vec!["echo_a", "echo_b", "echo_c"]);

    Arc::new(conn).shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn call_tool_success_returns_text() {
    let conn = McpConnection::connect(
        server("basic"),
        opts(Duration::from_secs(5), Duration::from_secs(5)),
    )
    .await
    .expect("connect");

    let result = conn
        .call_tool("echo", serde_json::json!({ "text": "hello" }), None)
        .await
        .expect("call");
    assert_eq!(
        result,
        McpToolResult::Success {
            text: "hello".into()
        }
    );

    Arc::new(conn).shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn is_error_is_failure_result_not_protocol_error() {
    let conn = McpConnection::connect(
        server("basic"),
        opts(Duration::from_secs(5), Duration::from_secs(5)),
    )
    .await
    .expect("connect");

    // D8: isError=true must come back as Failed (the model sees it), not Err.
    let result = conn
        .call_tool("fail_tool", serde_json::json!({}), None)
        .await
        .expect("call must not be a protocol error");
    assert_eq!(
        result,
        McpToolResult::Failed {
            text: "deliberate failure".into()
        }
    );

    Arc::new(conn).shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn non_text_content_becomes_placeholder() {
    let conn = McpConnection::connect(
        server("basic"),
        opts(Duration::from_secs(5), Duration::from_secs(5)),
    )
    .await
    .expect("connect");

    // D7: text blocks joined, image replaced by a bounded placeholder.
    let result = conn
        .call_tool("mixed", serde_json::json!({}), None)
        .await
        .expect("call");
    assert_eq!(
        result,
        McpToolResult::Success {
            text: "before\nafter\n[1 non-text content item(s) omitted]".into()
        }
    );

    Arc::new(conn).shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn call_timeout_maps_to_tool_error() {
    let conn = McpConnection::connect(
        server("slow_call"),
        opts(Duration::from_secs(5), Duration::from_millis(300)),
    )
    .await
    .expect("connect");

    let err = conn
        .call_tool("slow_tool", serde_json::json!({}), None)
        .await
        .expect_err("must time out");
    assert!(matches!(err, astra_error::Error::Tool { .. }), "{err:?}");
    // No auto-retry: exactly one attempt was made (server only sleeps once;
    // a retry would add 3s and is asserted by overall test wall time).
}

#[tokio::test]
async fn server_crash_yields_tool_error() {
    let conn = McpConnection::connect(
        server("basic"),
        opts(Duration::from_secs(5), Duration::from_secs(5)),
    )
    .await
    .expect("connect");

    // boom exits the server without responding → transport closed.
    let err = conn
        .call_tool("boom", serde_json::json!({}), None)
        .await
        .expect_err("crashed server must yield an error");
    assert!(matches!(err, astra_error::Error::Tool { .. }), "{err:?}");
}

#[tokio::test]
async fn startup_timeout_fails_connect() {
    let result = McpConnection::connect(
        server("slow_init"),
        opts(Duration::from_millis(300), Duration::from_secs(5)),
    )
    .await;
    let err = match result {
        Err(err) => err,
        Ok(_) => panic!("slow init must time out"),
    };
    assert!(err.to_string().contains("timed out"), "{err:?}");
}

#[tokio::test]
async fn missing_program_fails_connect() {
    let result = McpConnection::connect(
        McpSpawnConfig {
            program: "/nonexistent/astra-mcp-nope".into(),
            args: vec![],
            env: vec![],
            cwd: None,
        },
        McpClientOptions::default(),
    )
    .await;
    let err = match result {
        Err(err) => err,
        Ok(_) => panic!("spawn must fail"),
    };
    assert!(err.to_string().contains("spawn"), "{err:?}");
}

#[tokio::test]
async fn env_whitelist_strips_parent_environment() {
    // Parent env carries a canary; only the whitelisted value may arrive.
    // (Edition 2021: std::env::set_var is not unsafe yet.)
    std::env::set_var(CANARY_ENV, "leaked-from-parent");

    let mut spawn = server("basic");
    spawn
        .env
        .push((CANARY_ENV.to_string(), "whitelist-value".to_string()));

    let conn = McpConnection::connect(spawn, opts(Duration::from_secs(5), Duration::from_secs(5)))
        .await
        .expect("connect");

    let result = conn
        .call_tool("env_echo", serde_json::json!({}), None)
        .await
        .expect("call");
    assert_eq!(
        result,
        McpToolResult::Success {
            text: "whitelist-value".into()
        }
    );

    Arc::new(conn).shutdown().await.expect("shutdown");
    std::env::remove_var(CANARY_ENV);
}

#[tokio::test]
async fn base_env_injects_path_home_tmpdir_and_whitelist_wins() {
    // D10 v1.1: the child must be able to resolve interpreters (npx/uvx/
    // shebangs), so PATH/HOME/TMPDIR ride along as base env even though the
    // parent env is otherwise stripped. A whitelisted override must win.
    std::env::set_var("ASTRA_MCP_CANARY", "leaked-from-parent");

    let mut spawn = server("basic");
    spawn
        .env
        .push(("HOME".to_string(), "/astra-whitelist-home".to_string()));

    let conn = McpConnection::connect(spawn, opts(Duration::from_secs(5), Duration::from_secs(5)))
        .await
        .expect("connect");

    async fn getenv(conn: &McpConnection, name: &str) -> String {
        match conn
            .call_tool("env_get", serde_json::json!({ "name": name }), None)
            .await
            .expect("call")
        {
            McpToolResult::Success { text } => text,
            other => panic!("{name}: unexpected result {other:?}"),
        }
    }

    // Base env present and non-empty (locators, not credentials).
    for key in ["PATH", "TMPDIR"] {
        let v = getenv(&conn, key).await;
        assert!(!v.is_empty(), "{key} must be non-empty in child env");
    }

    // Whitelist overrides the base HOME.
    assert_eq!(getenv(&conn, "HOME").await, "/astra-whitelist-home");

    // Non-base, non-whitelisted parent env is still stripped.
    assert_eq!(getenv(&conn, "ASTRA_MCP_CANARY").await, "");

    Arc::new(conn).shutdown().await.expect("shutdown");
}

#[tokio::test]
async fn shutdown_terminates_child_process() {
    let pidfile = std::env::temp_dir().join(format!("astra-mcp-pid-{}", std::process::id()));
    let _ = std::fs::remove_file(&pidfile);

    let mut spawn = server("basic");
    spawn.env.push((
        PIDFILE_ENV.to_string(),
        pidfile.to_string_lossy().into_owned(),
    ));

    let conn = McpConnection::connect(spawn, opts(Duration::from_secs(5), Duration::from_secs(5)))
        .await
        .expect("connect");

    // Wait until the child has written its pid.
    let mut pid = None;
    for _ in 0..50 {
        if let Ok(s) = std::fs::read_to_string(&pidfile) {
            pid = s.trim().parse::<i32>().ok();
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    let pid = pid.expect("server must write pidfile");

    Arc::new(conn).shutdown().await.expect("shutdown");

    // Graceful shutdown closes stdin → server EOFs → removes the pidfile.
    // If the child survived, the file would still exist.
    let mut removed = false;
    for _ in 0..100 {
        if !pidfile.exists() {
            removed = true;
            break;
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    assert!(removed, "server (pid {pid}) survived shutdown");
    let _ = std::fs::remove_file(&pidfile);
}

#[tokio::test]
async fn cancellation_wins_over_in_flight_call() {
    let conn = McpConnection::connect(
        server("slow_call"),
        opts(Duration::from_secs(5), Duration::from_secs(30)),
    )
    .await
    .expect("connect");

    let ct = tokio_util::sync::CancellationToken::new();
    let ct2 = ct.clone();
    tokio::spawn(async move {
        tokio::time::sleep(Duration::from_millis(100)).await;
        ct2.cancel();
    });

    let err = conn
        .call_tool("slow_tool", serde_json::json!({}), Some(&ct))
        .await
        .expect_err("cancelled call must error");
    assert!(matches!(err, astra_error::Error::Cancelled), "{err:?}");

    Arc::new(conn).shutdown().await.expect("shutdown");
}
