//! Real-network smoke tests (ignored by default: CI may have no network or
//! an unstable environment; skipped there).
//! Run manually: cargo test --test live_net -- --ignored
//!
//! What is verified: htmd conversion does not panic on real pages, DDG
//! returns a parseable result, and the SSRF gate blocks localhost.

use astra_agent::net_tools::parse_ddg_results;
use astra_agent::AgentTool;

#[tokio::test]
#[ignore]
async fn live_fetch_example_com() {
    let tool = astra_agent::FetchTool::new().unwrap();
    let ctx = astra_agent::ToolContext {
        project_root: None,
        bridge: std::sync::Arc::new(astra_agent::AutoBridge(astra_agent::Decision::Allow)),
        cancelled: tokio_util::sync::CancellationToken::new(),
        deadline: None,
        run_id: None,
        tool_call_id: None,
    };
    let out = tool
        .call(serde_json::json!({"url": "https://example.com"}), &ctx)
        .await
        .expect("fetch example.com should succeed");
    assert!(
        out.content.to_lowercase().contains("example"),
        "actual: {}",
        out.content
    );
}

#[tokio::test]
#[ignore]
async fn live_search_web() {
    let tool = astra_agent::WebSearchTool::new().unwrap();
    let ctx = astra_agent::ToolContext {
        project_root: None,
        bridge: std::sync::Arc::new(astra_agent::AutoBridge(astra_agent::Decision::Allow)),
        cancelled: tokio_util::sync::CancellationToken::new(),
        deadline: None,
        run_id: None,
        tool_call_id: None,
    };
    let out = tool
        .call(
            serde_json::json!({"query": "rust programming language"}),
            &ctx,
        )
        .await
        .expect("search_web should succeed");
    assert!(
        out.content.contains("http"),
        "result should contain a link: {}",
        out.content
    );
}

#[test]
#[ignore]
fn live_ddg_parser_on_real_page_shape() {
    // Offline check that the parser tolerates typical DDG markup (no network, fixed sample)
    let html = r##"<a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fwww.rust-lang.org%2F">Rust</a>"##;
    let r = parse_ddg_results(html);
    assert_eq!(r.len(), 1);
    assert_eq!(r[0].url, "https://www.rust-lang.org/");
}

#[tokio::test]
#[ignore]
async fn live_fetch_localhost_blocked() {
    let tool = astra_agent::FetchTool::new().unwrap();
    let ctx = astra_agent::ToolContext {
        project_root: None,
        bridge: std::sync::Arc::new(astra_agent::AutoBridge(astra_agent::Decision::Allow)),
        cancelled: tokio_util::sync::CancellationToken::new(),
        deadline: None,
        run_id: None,
        tool_call_id: None,
    };
    let err = tool
        .call(serde_json::json!({"url": "http://127.0.0.1:1/x"}), &ctx)
        .await
        .unwrap_err();
    assert!(err.to_string().contains("restricted"), "actual: {err}");
}
