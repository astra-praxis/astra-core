//! Live SDK smoke: verify the `AgentRuntime` embedder path against a real
//! OpenAI-compatible model (the offline example covers the same surface with
//! a mock backend; this closes the last untested combination — real streaming
//! backend + builder assembly).
//!
//! Runs two scenarios through the SAME embedder surface as `offline.rs`:
//!   1. `chat` — plain-text streaming round trip, two turns on one thread
//!   2. `tool` — one custom tool call, permission auto-allowed
//!
//! Usage:
//! ```text
//! ASTRA_MODEL_API_KEY=<key> cargo run --example live_sdk -- <base_url> <model>
//! ```
//!
//! The key is read from the environment only — never passed on the command
//! line, never written to disk.
//!
//! Every import comes from `astra_agent::prelude::*` — this example doubles
//! as the proof that the prelude surface is sufficient for a real backend.

use astra_agent::prelude::*;
use serde_json::Value;
use std::sync::Arc;

// ===== Custom tool =====

struct LengthTool;

#[async_trait::async_trait]
impl AgentTool for LengthTool {
    fn name(&self) -> &str {
        "text_length"
    }
    fn description(&self) -> &str {
        "Count the characters in the given text"
    }
    fn parameters_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "properties": { "text": { "type": "string" } },
            "required": ["text"]
        })
    }
    fn category(&self) -> ToolCategory {
        ToolCategory::Document
    }
    fn risk(&self) -> ToolRisk {
        ToolRisk::Low
    }
    async fn call(&self, args: Value, _ctx: &ToolContext) -> Result<ToolOutput> {
        let text = args
            .get("text")
            .and_then(|v| v.as_str())
            .ok_or_else(|| Error::Tool {
                tool: "text_length".into(),
                message: "missing 'text'".into(),
            })?;
        Ok(ToolOutput::from(format!("len={}", text.chars().count())))
    }
}

// ===== Event draining (same shape as offline.rs) =====

/// Drains the stream, prints non-delta events, accumulates the final text.
async fn run_turn(thread: &Thread, input: &str) -> (RunOutcome, String) {
    let (run, mut events) = thread.send_stream(input);
    let mut final_text = String::new();
    while let Some(env) = events.next_event().await {
        match &env.event {
            RunEvent::MessageDelta { text } => {
                final_text.push_str(text);
            }
            RunEvent::ToolCallStarted { tool_name, .. } => {
                println!("  [seq {}] → tool {tool_name}", env.sequence);
            }
            RunEvent::ToolCallCompleted {
                tool_name,
                result_summary,
                ..
            } => {
                println!(
                    "  [seq {}] ✓ tool {tool_name} done: {result_summary}",
                    env.sequence
                );
            }
            RunEvent::ToolCallFailed {
                tool_name, error, ..
            } => {
                println!(
                    "  [seq {}] ✗ tool {tool_name} failed: {error}",
                    env.sequence
                );
            }
            RunEvent::RunFailed { error } => {
                println!("  [seq {}] run failed: {error}", env.sequence);
            }
            _ => {}
        }
    }
    (run.outcome().await, final_text)
}

fn build_runtime(backend: Arc<dyn ModelBackend>, allow_tools: &[&str]) -> AgentRuntime {
    let policy = ToolPolicy {
        allowed_readonly: allow_tools.iter().map(|t| t.to_string()).collect(),
        confirm_tools: vec![],
    };
    AgentRuntime::builder()
        .backend(backend)
        .registry(ToolRegistry::new().register(LengthTool))
        .policy(policy)
        .bridge(Arc::new(AutoBridge(Decision::Allow)))
        .build()
        .expect("runtime built")
}

#[tokio::main]
async fn main() {
    let mut args = std::env::args().skip(1);
    let base_url = args.next().expect("usage: live_sdk <base_url> <model>");
    let model = args.next().expect("usage: live_sdk <base_url> <model>");
    let api_key = std::env::var("ASTRA_MODEL_API_KEY").expect("ASTRA_MODEL_API_KEY must be set");

    let backend: Arc<dyn ModelBackend> = Arc::new(RigBackend::new(base_url, api_key, model));

    // ===== Scenario 1: chat =====
    println!("=== live_sdk: chat (real streaming, two turns on one thread) ===");
    {
        let runtime = build_runtime(backend.clone(), &[]);
        let thread = runtime
            .create_thread("live-chat", "用中文简短回答。")
            .await
            .expect("thread created");

        let (outcome, text) = run_turn(&thread, "用一句话介绍你自己。").await;
        println!("  [outcome] {outcome:?}");
        println!("  [final] {text}");
        assert!(
            matches!(outcome, RunOutcome::Completed { .. }),
            "chat turn 1 must complete"
        );

        let (outcome2, text2) = run_turn(&thread, "再补充一句。").await;
        println!("  [outcome] {outcome2:?}");
        println!("  [final] {text2}");
        assert!(
            matches!(outcome2, RunOutcome::Completed { .. }),
            "chat turn 2 must complete"
        );

        runtime.shutdown().await;
    }

    // ===== Scenario 2: tool call =====
    println!("\n=== live_sdk: tool (real model drives text_length) ===");
    {
        let runtime = build_runtime(backend.clone(), &["text_length"]);
        let thread = runtime
            .create_thread("live-tool", "需要计算文本长度时调用 text_length 工具。")
            .await
            .expect("thread created");

        let (outcome, text) = run_turn(
            &thread,
            "调用工具统计「你好世界」的字符数，然后告诉我结果。",
        )
        .await;
        println!("  [outcome] {outcome:?}");
        println!("  [final] {text}");
        assert!(
            matches!(outcome, RunOutcome::Completed { .. }),
            "tool scenario must complete"
        );

        runtime.shutdown().await;
    }

    println!("\nlive_sdk: all scenarios passed");
}
