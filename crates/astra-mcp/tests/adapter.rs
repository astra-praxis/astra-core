//! M2 adapter-layer tests:
//! naming rules, schema safety gate, required-args precheck, output
//! bounding, and registration into the plain `ToolRegistry`.

mod common;

use astra_mcp::{
    normalize_tool_name, AdapterConfig, McpClientOptions, McpConnection, McpSpawnConfig,
    McpToolAdapter,
};
use astra_permission::{AutoBridge, Decision};
use astra_tools::tool::ToolContext;
use astra_tools::{AgentTool, ToolCategory, ToolRegistry, ToolRisk};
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

const OPTS: McpClientOptions = McpClientOptions {
    startup_timeout: Duration::from_secs(5),
    call_timeout: Duration::from_secs(5),
    max_tools: 128,
};

fn spawn_config() -> McpSpawnConfig {
    McpSpawnConfig {
        program: std::env::current_exe()
            .expect("current_exe")
            .to_string_lossy()
            .into_owned(),
        args: vec![common::SERVER_ARG.to_string()],
        env: vec![(common::SCENARIO_ENV.to_string(), "basic".to_string())],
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

/// Load every server tool as adapters (discovery-site semantics; the M3
/// manager adds warnings + conflict detection around this loop).
async fn load_adapters(server_id: &str) -> Vec<McpToolAdapter> {
    let conn = Arc::new(
        McpConnection::connect(spawn_config(), OPTS)
            .await
            .expect("connect"),
    );
    let mut adapters = Vec::new();
    for tool in conn.list_tools().await.expect("list_tools") {
        if let Ok(adapter) = McpToolAdapter::new(
            Arc::clone(&conn),
            server_id,
            &tool,
            AdapterConfig::default(),
        ) {
            adapters.push(adapter);
        }
    }
    adapters
}

// ===== Naming rules =====

#[test]
fn naming_normalization_rule_table() {
    assert_eq!(
        normalize_tool_name("github", "create_issue"),
        "mcp_github_create_issue"
    );
    // Case folding: Astra-GitHub → astra_github (dashes → underscore, fold).
    assert_eq!(
        normalize_tool_name("Astra-GitHub", "Search"),
        "mcp_astra_github_search"
    );
    // Dots/dashes/illegal chars → single underscore (consecutive collapsed).
    assert_eq!(
        normalize_tool_name("fs.server", "read-file!"),
        "mcp_fs_server_read_file"
    );
    // Leading/trailing junk trims away.
    assert_eq!(normalize_tool_name("::gh::", "run()"), "mcp_gh_run");
    // Unicode folds to underscore.
    assert_eq!(normalize_tool_name("服务器", "工具"), "mcp__");
}

#[test]
fn long_names_truncate_with_stable_hash_suffix() {
    let server = "s".repeat(80);
    let tool = "t".repeat(80);
    let a = normalize_tool_name(&server, &tool);
    let b = normalize_tool_name(&server, &tool);
    assert_eq!(a, b, "hash suffix must be deterministic");

    let char_count = a.chars().count();
    assert!(char_count <= 64, "name too long: {char_count}");
    // Suffix shape: last 8 chars are hex.
    let suffix = &a[a.len() - 8..];
    assert!(suffix.chars().all(|c| c.is_ascii_hexdigit()), "{a}");

    // Distinct overlong names never collapse into the same truncated prefix.
    let other = normalize_tool_name(&server, &(tool.clone() + "x"));
    assert_ne!(a, other, "hash suffix must disambiguate");
}

// ===== Schema safety =====

#[tokio::test]
async fn oversized_or_deep_schemas_reject_tool_but_not_server() {
    // The test server's schemas are all valid: every tool must load.
    let adapters = load_adapters("github").await;
    assert_eq!(adapters.len(), 9, "all tools load; got {}", adapters.len());

    // Direct validation checks (unit-level; malformed schemas never come
    // from our test server because rmcp would reject them too).
    let deep = 20;
    let mut schema = serde_json::json!({ "type": "object" });
    for _ in 0..deep {
        schema = serde_json::json!({ "type": "object", "properties": { "x": schema } });
    }
    assert!(
        astra_mcp::schema::validate_schema(&schema).is_err(),
        "depth > 16 must fail"
    );

    let big = serde_json::json!({
        "type": "object",
        "properties": { "x": { "type": "string", "description": "y".repeat(70 * 1024) } },
    });
    assert!(
        astra_mcp::schema::validate_schema(&big).is_err(),
        "schema > 64KB must fail"
    );

    assert!(astra_mcp::schema::validate_schema(&serde_json::json!("not an object")).is_err());
    assert!(astra_mcp::schema::validate_schema(&serde_json::json!({ "type": "string" })).is_err());
    assert!(astra_mcp::schema::validate_schema(&serde_json::json!({
        "type": "object", "required": "not-an-array"
    }))
    .is_err());
}

// ===== Required-args precheck + call semantics =====

#[tokio::test]
async fn missing_required_argument_rejected_before_server() {
    let adapters = load_adapters("github").await;
    let strict = adapters
        .iter()
        .find(|a| a.tool_name() == "strict")
        .expect("strict tool present");

    let ctx = tool_ctx();
    let err = strict
        .call(serde_json::json!({}), &ctx)
        .await
        .expect_err("missing required arg must fail pre-server");
    assert!(err.to_string().contains("required"), "{err:?}");
}

#[tokio::test]
async fn adapter_call_success_maps_to_tool_output() {
    let adapters = load_adapters("github").await;
    let echo = adapters
        .iter()
        .find(|a| a.tool_name() == "echo")
        .expect("echo tool present");
    assert_eq!(echo.name(), "mcp_github_echo");

    let ctx = tool_ctx();
    let out = echo
        .call(serde_json::json!({ "text": "hello" }), &ctx)
        .await
        .expect("call");
    assert_eq!(out.content, "hello");
}

#[tokio::test]
async fn is_error_maps_to_tool_error_with_text() {
    let adapters = load_adapters("github").await;
    let fail = adapters
        .iter()
        .find(|a| a.tool_name() == "fail_tool")
        .expect("fail_tool present");

    let ctx = tool_ctx();
    let err = fail
        .call(serde_json::json!({}), &ctx)
        .await
        .expect_err("isError=true must surface as tool error");
    assert!(err.to_string().contains("deliberate failure"), "{err:?}");
}

#[tokio::test]
async fn oversized_output_is_truncated_with_marker() {
    let conn = Arc::new(
        McpConnection::connect(spawn_config(), OPTS)
            .await
            .expect("connect"),
    );
    let huge = conn
        .list_tools()
        .await
        .expect("list")
        .into_iter()
        .find(|t| t.name.as_ref() == "huge")
        .expect("huge tool");
    let adapter = McpToolAdapter::new(
        Arc::clone(&conn),
        "github",
        &huge,
        AdapterConfig {
            output_limit: 64,
            ..Default::default()
        },
    )
    .expect("adapter");

    let ctx = tool_ctx();
    let out = adapter
        .call(serde_json::json!({}), &ctx)
        .await
        .expect("call");
    assert!(out.content.len() < 200, "must be truncated to ~64 bytes");
    assert!(out.content.contains("output truncated"), "{}", out.content);
    drop(adapter);
    conn.shutdown().await.expect("shutdown");
}

// ===== Registry integration (D1: plain ToolRegistry, no new layer) =====

#[tokio::test]
async fn adapters_register_into_plain_tool_registry() {
    let mut registry = ToolRegistry::new();
    for adapter in load_adapters("github").await {
        registry = registry.register(adapter);
    }

    let names = registry.names();
    assert!(
        names.iter().any(|n| n == "mcp_github_echo"),
        "names: {names:?}"
    );
    assert!(
        names.iter().any(|n| n == "mcp_github_fail_tool"),
        "names: {names:?}"
    );

    let defs = registry.definitions();
    let echo = defs.iter().find(|d| d.name == "mcp_github_echo").unwrap();
    assert_eq!(echo.parameters["type"], "object");

    let manifests = registry.manifests();
    let echo_m = manifests
        .iter()
        .find(|m| m.name == "mcp_github_echo")
        .unwrap();
    assert_eq!(echo_m.category, ToolCategory::External);
    assert_eq!(echo_m.risk, ToolRisk::High, "external defaults to High");
}
