//! M3 manager-layer integration tests.

mod common;

use astra_mcp::{
    McpClientOptions, McpManager, McpServerConfig, McpSpawnConfig, ServerStatus, MAX_SERVERS,
};
use astra_permission::{AutoBridge, Decision};
use astra_tools::tool::ToolContext;
use astra_tools::ToolRegistry;
use common::SCENARIO_ENV;
use std::sync::Arc;
use std::time::Duration;
use tokio_util::sync::CancellationToken;

/// `canonicalize` returns `\\?\`-prefixed verbatim paths on Windows while the
/// child process reports the plain DOS form; strip the prefix so the two
/// compare equal.
fn canonical_cwd(p: &std::path::Path) -> std::path::PathBuf {
    let canon = p.canonicalize().expect("canonicalize cwd");
    if cfg!(windows) {
        let s = canon.to_string_lossy();
        if let Some(rest) = s.strip_prefix(r"\\?\UNC\") {
            return std::path::PathBuf::from(format!(r"\\{rest}"));
        }
        if let Some(rest) = s.strip_prefix(r"\\?\") {
            return std::path::PathBuf::from(rest.to_string());
        }
    }
    canon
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

/// Spawn config for the repo test server with the given scenario.
fn spawn(scenario: &str) -> McpSpawnConfig {
    let mut cmd = McpSpawnConfig {
        program: std::env::current_exe()
            .expect("current_exe")
            .to_string_lossy()
            .into_owned(),
        args: vec![common::SERVER_ARG.to_string()],
        env: vec![],
        cwd: None,
    };
    cmd.env
        .push((SCENARIO_ENV.to_string(), scenario.to_string()));
    cmd
}

fn config(id: &str, scenario: &str) -> McpServerConfig {
    McpServerConfig {
        id: id.to_string(),
        spawn: spawn(scenario),
        options: McpClientOptions {
            startup_timeout: Duration::from_secs(5),
            call_timeout: Duration::from_secs(5),
            ..Default::default()
        },
        ..Default::default()
    }
}

/// Re-exec entry point for the test server (one per test binary; see
/// tests/common/mod.rs).
#[test]
fn astra_mcp_test_server_entry() {
    if std::env::args().any(|a| a.contains(common::SERVER_ARG)) {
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

#[tokio::test]
async fn load_two_servers_and_snapshot() {
    let manager = McpManager::new(vec![
        McpServerConfig {
            id: "srv_a".into(),
            spawn: spawn("basic"),
            options: quick_opts(),
            ..Default::default()
        },
        McpServerConfig {
            id: "srv_b".into(),
            spawn: spawn("paged"),
            options: quick_opts(),
            ..Default::default()
        },
    ])
    .expect("manager");

    let report = manager.load().await;
    assert_eq!(report.loaded, vec!["srv_a", "srv_b"], "{report:?}");
    assert!(report.failed.is_empty(), "{report:?}");
    assert!(report.dropped_tools.is_empty(), "{report:?}");

    let snapshot = manager.snapshot().await;
    assert_eq!(snapshot.len(), 2);
    let a = snapshot.iter().find(|s| s.id == "srv_a").unwrap();
    assert_eq!(a.status, ServerStatus::Ready);
    assert!(a.error.is_none());
    let names: Vec<&str> = a.tools.iter().map(|t| t.name.as_str()).collect();
    assert!(names.contains(&"mcp_srv_a_echo"), "{names:?}");
    // Remote mapping is exposed for permission-config matching.
    let echo = a.tools.iter().find(|t| t.name == "mcp_srv_a_echo").unwrap();
    assert_eq!(echo.remote, "echo");

    Arc::new(manager).shutdown_all().await;
}

#[tokio::test]
async fn load_and_register_namespaces_into_registry() {
    let manager = McpManager::new(vec![McpServerConfig {
        id: "github".into(),
        spawn: spawn("basic"),
        options: quick_opts(),
        ..Default::default()
    }])
    .expect("manager");

    let (registry, report) = manager.load_and_register(ToolRegistry::new()).await;
    assert!(report.failed.is_empty(), "{report:?}");
    let names = registry.names();
    assert!(names.iter().any(|n| n == "mcp_github_echo"), "{names:?}");
    assert!(
        names.iter().any(|n| n == "mcp_github_fail_tool"),
        "{names:?}"
    );

    Arc::new(manager).shutdown_all().await;
}

#[tokio::test]
async fn in_server_name_conflict_fails_whole_server() {
    let manager = McpManager::new(vec![McpServerConfig {
        id: "dup".into(),
        spawn: spawn("dup_names"),
        options: quick_opts(),
        ..Default::default()
    }])
    .expect("manager");

    let report = manager.load().await;
    assert!(report.loaded.is_empty(), "{report:?}");
    assert_eq!(report.failed.len(), 1, "{report:?}");
    let failure = &report.failed[0];
    assert_eq!(failure.id, "dup");
    assert!(
        failure.error.contains("conflict"),
        "error must name the conflict: {}",
        failure.error
    );

    // Nothing leaked into a registry.
    let (registry, _) = manager.load_and_register(ToolRegistry::new()).await;
    assert!(registry.names().is_empty());

    Arc::new(manager).shutdown_all().await;
}

#[tokio::test]
async fn cross_server_name_conflict_fails_later_server() {
    // "a-b" and "a_b" fold to the same server segment; both servers run the
    // "basic" scenario, so both offer "echo" → identical normalized names.
    let manager = McpManager::new(vec![
        McpServerConfig {
            id: "a-b".into(),
            spawn: spawn("basic"),
            options: quick_opts(),
            ..Default::default()
        },
        McpServerConfig {
            id: "a_b".into(),
            spawn: spawn("basic"),
            options: quick_opts(),
            ..Default::default()
        },
    ])
    .expect("manager");

    let report = manager.load().await;
    assert_eq!(report.loaded, vec!["a-b"], "{report:?}");
    assert_eq!(report.failed.len(), 1, "{report:?}");
    assert_eq!(report.failed[0].id, "a_b");
    assert!(
        report.failed[0].error.contains("'mcp_a_b_echo'"),
        "conflict must name the colliding tool: {}",
        report.failed[0].error
    );

    Arc::new(manager).shutdown_all().await;
}

#[tokio::test]
async fn optional_failure_degrades_required_failure_is_flagged() {
    let manager = McpManager::new(vec![
        McpServerConfig {
            id: "optional".into(),
            spawn: McpSpawnConfig {
                program: "/nonexistent/astra-mcp-nope".into(),
                args: vec![],
                env: vec![],
                cwd: None,
            },
            options: quick_opts(),
            required: false,
            ..Default::default()
        },
        McpServerConfig {
            id: "mandatory".into(),
            spawn: McpSpawnConfig {
                program: "/nonexistent/astra-mcp-nope".into(),
                args: vec![],
                env: vec![],
                cwd: None,
            },
            options: quick_opts(),
            required: true,
            ..Default::default()
        },
        config("healthy", "basic"),
    ])
    .expect("manager");

    let report = manager.load().await;
    assert_eq!(report.loaded, vec!["healthy"], "{report:?}");
    assert_eq!(report.failed.len(), 2, "{report:?}");
    let optional = report.failed.iter().find(|f| f.id == "optional").unwrap();
    assert!(!optional.required);
    let mandatory = report.failed.iter().find(|f| f.id == "mandatory").unwrap();
    assert!(mandatory.required, "host must see the blocking flag");

    Arc::new(manager).shutdown_all().await;
}

#[tokio::test]
async fn lazy_reconnect_is_bounded_and_cumulative() {
    let manager = McpManager::new(vec![McpServerConfig {
        id: "crasher".into(),
        spawn: spawn("crash_after_init"),
        options: quick_opts(),
        max_reconnect_attempts: 2,
        ..Default::default()
    }])
    .expect("manager");

    let report = manager.load().await;
    assert_eq!(report.failed.len(), 1, "{report:?}");
    assert_eq!(manager.snapshot().await[0].attempts, 1);

    // Two more attempts exhaust the budget (cumulative: 1 + 2 = 3 failures).
    let r2 = manager.ensure_ready().await;
    assert_eq!(r2.failed.len(), 1);
    let r3 = manager.ensure_ready().await;
    assert_eq!(r3.failed.len(), 1);
    assert_eq!(manager.snapshot().await[0].attempts, 3);

    // Budget spent: ensure_ready becomes a no-op.
    let r4 = manager.ensure_ready().await;
    assert!(r4.failed.is_empty() && r4.loaded.is_empty(), "{r4:?}");
    let snap = manager.snapshot().await;
    assert_eq!(snap[0].attempts, 3);
    assert_eq!(snap[0].status, ServerStatus::Failed);

    Arc::new(manager).shutdown_all().await;
}

#[tokio::test]
async fn manager_rejects_structural_config_errors() {
    // Duplicate ids.
    let err = McpManager::new(vec![
        config("x", "basic"),
        McpServerConfig {
            id: "x".into(),
            spawn: spawn("basic"),
            options: quick_opts(),
            ..Default::default()
        },
    ])
    .expect_err("duplicate id must fail");
    assert!(err.to_string().contains("duplicate"), "{err:?}");

    // Empty id.
    let err = McpManager::new(vec![McpServerConfig {
        id: "  ".into(),
        spawn: spawn("basic"),
        options: quick_opts(),
        ..Default::default()
    }])
    .expect_err("empty id must fail");
    assert!(err.to_string().contains("empty"), "{err:?}");

    // Server bound.
    let many: Vec<McpServerConfig> = (0..MAX_SERVERS + 1)
        .map(|i| config(&format!("s{i}"), "basic"))
        .collect();
    let err = McpManager::new(many).expect_err("server bound must fail");
    assert!(err.to_string().contains("limit"), "{err:?}");
}

#[tokio::test]
async fn reload_replaces_ready_server_wholesale() {
    let manager = McpManager::new(vec![McpServerConfig {
        id: "srv".into(),
        spawn: spawn("basic"),
        options: quick_opts(),
        ..Default::default()
    }])
    .expect("manager");

    let first = manager.load().await;
    assert_eq!(first.loaded, vec!["srv"]);
    assert_eq!(manager.snapshot().await[0].attempts, 0);

    //A reload is a whole-server replacement, success resets attempts.
    let second = manager.load().await;
    assert_eq!(second.loaded, vec!["srv"]);
    let snap = manager.snapshot().await;
    assert_eq!(snap[0].status, ServerStatus::Ready);
    assert!(snap[0].tools.iter().any(|t| t.name == "mcp_srv_echo"));

    Arc::new(manager).shutdown_all().await;
}

#[tokio::test]
async fn default_cwd_is_applied_to_server_process() {
    let workspace = std::env::temp_dir().join(format!("astra-mcp-cwd-{}", std::process::id()));
    std::fs::create_dir_all(&workspace).expect("create workspace dir");

    let manager = McpManager::new(vec![McpServerConfig {
        id: "srv".into(),
        spawn: spawn("basic"),
        options: quick_opts(),
        ..Default::default()
    }])
    .expect("manager")
    .with_default_cwd(&workspace);

    let (registry, report) = manager.load_and_register(ToolRegistry::new()).await;
    assert_eq!(report.loaded, vec!["srv"], "report: {report:?}");

    let tool = registry
        .get("mcp_srv_cwd_echo")
        .expect("cwd_echo tool registered");
    let out = tool
        .call(serde_json::json!({}), &tool_ctx())
        .await
        .expect("cwd_echo call");
    let reported = out.content;
    assert_eq!(
        std::path::Path::new(reported.trim()),
        canonical_cwd(std::path::Path::new(&workspace)),
        "server process must run with the configured cwd"
    );

    Arc::new(manager).shutdown_all().await;
    let _ = std::fs::remove_dir_all(&workspace);
}

#[tokio::test]
async fn per_server_cwd_overrides_manager_default() {
    let default_dir =
        std::env::temp_dir().join(format!("astra-mcp-cwd-def-{}", std::process::id()));
    let override_dir =
        std::env::temp_dir().join(format!("astra-mcp-cwd-ovr-{}", std::process::id()));
    std::fs::create_dir_all(&default_dir).expect("create default dir");
    std::fs::create_dir_all(&override_dir).expect("create override dir");

    let mut spawn_cfg = spawn("basic");
    spawn_cfg.cwd = Some(override_dir.clone());

    let manager = McpManager::new(vec![McpServerConfig {
        id: "srv".into(),
        spawn: spawn_cfg,
        options: quick_opts(),
        ..Default::default()
    }])
    .expect("manager")
    .with_default_cwd(&default_dir);

    let (registry, report) = manager.load_and_register(ToolRegistry::new()).await;
    assert_eq!(report.loaded, vec!["srv"], "report: {report:?}");

    let tool = registry
        .get("mcp_srv_cwd_echo")
        .expect("cwd_echo tool registered");
    let out = tool
        .call(serde_json::json!({}), &tool_ctx())
        .await
        .expect("cwd_echo call");
    let reported = out.content;
    assert_eq!(
        std::path::Path::new(reported.trim()),
        canonical_cwd(std::path::Path::new(&override_dir)),
        "per-server cwd must win over the manager default"
    );

    Arc::new(manager).shutdown_all().await;
    let _ = std::fs::remove_dir_all(&default_dir);
    let _ = std::fs::remove_dir_all(&override_dir);
}

// Arc-shared managers (CLI host path) can only bind the workspace after
// assembly — set_default_cwd must behave like the builder variant.
#[tokio::test]
async fn set_default_cwd_applies_after_manager_is_shared() {
    let workspace = std::env::temp_dir().join(format!("astra-mcp-cwd-set-{}", std::process::id()));
    std::fs::create_dir_all(&workspace).expect("create workspace dir");

    let manager = Arc::new(
        McpManager::new(vec![McpServerConfig {
            id: "srv".into(),
            spawn: spawn("basic"),
            options: quick_opts(),
            ..Default::default()
        }])
        .expect("manager"),
    );
    manager.set_default_cwd(&workspace);

    let (registry, report) = manager.load_and_register(ToolRegistry::new()).await;
    assert_eq!(report.loaded, vec!["srv"], "report: {report:?}");

    let tool = registry
        .get("mcp_srv_cwd_echo")
        .expect("cwd_echo tool registered");
    let out = tool
        .call(serde_json::json!({}), &tool_ctx())
        .await
        .expect("cwd_echo call");
    assert_eq!(
        std::path::Path::new(out.content.trim()),
        canonical_cwd(std::path::Path::new(&workspace)),
        "Arc-shared manager must bind the workspace via set_default_cwd"
    );

    manager.shutdown_all().await;
    let _ = std::fs::remove_dir_all(&workspace);
}
