//! Offline examples: embed the Astra agent runtime with a scripted fake
//! model — no network, no API key, fully deterministic.
//!
//! These are the reference integration snippets for third-party hosts
//! Each scenario builds an
//! [`AgentRuntime`], creates a [`Thread`], consumes the pull-style event
//! stream and reads the authoritative terminal state via
//! [`RunHandle::outcome`].
//!
//! Usage:
//! ```text
//! cargo run --example offline -- chat               # plain-text conversation loop
//! cargo run --example offline -- tool               # custom tool + permission confirm
//! cargo run --example offline -- deny               # permission denial, model recovers
//! cargo run --example offline -- cancel             # mid-run cancel -> Cancelled outcome
//! cargo run --example offline -- timeout            # wall-clock budget -> BudgetExceeded
//! cargo run --example offline -- error              # model error / tool error + recovery
//! cargo run --example offline -- isolation          # two runtimes, one shared store
//! cargo run --example offline -- isolation-cancel   # cancel one runtime, other unaffected
//! ```
//!
//! Every scenario imports from `astra_agent::prelude::*` only — the prelude
//! is the complete embedder surface; no internal module paths are needed.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use futures::StreamExt;
use serde_json::Value;

use astra_agent::model::DeltaStream;
use astra_agent::prelude::*;

// ===== Fake model backend (offline) =====

/// Scripted backend: plays one scripted turn (a list of deltas) per model
/// call, in order; falls back to a plain text turn once the script runs out.
/// This is the offline stand-in for a real `ModelBackend` (e.g. `RigBackend`)
/// — hosts with an OpenAI-compatible endpoint swap this one type for the
/// real one and everything else stays identical.
struct FakeModel {
    turns: Mutex<Vec<Vec<Delta>>>,
}

impl FakeModel {
    fn new(turns: Vec<Vec<Delta>>) -> Self {
        Self {
            turns: Mutex::new(turns),
        }
    }

    fn one_text(text: &str) -> Self {
        Self::new(vec![vec![Delta::Text { text: text.into() }]])
    }
}

#[async_trait]
impl ModelBackend for FakeModel {
    fn capabilities(&self) -> ModelCapability {
        ModelCapability {
            tool_call: true,
            ..ModelCapability::default()
        }
    }

    async fn stream_completion(&self, _req: ModelRequest) -> astra_agent::Result<DeltaStream> {
        let turn = {
            let mut turns = self.turns.lock().unwrap();
            if turns.is_empty() {
                vec![Delta::Text {
                    text: "fallback".into(),
                }]
            } else {
                turns.remove(0)
            }
        };
        Ok(Box::pin(futures::stream::iter(
            turn.into_iter().map(Ok::<_, astra_agent::Error>),
        )))
    }
}

/// Emits one text delta, then hangs forever — the stand-in for a slow or
/// stalled model, used to demonstrate cancellation mid-stream.
struct OneDeltaThenHang {
    text: &'static str,
}

#[async_trait]
impl ModelBackend for OneDeltaThenHang {
    fn capabilities(&self) -> ModelCapability {
        ModelCapability {
            tool_call: true,
            ..ModelCapability::default()
        }
    }

    async fn stream_completion(&self, _req: ModelRequest) -> astra_agent::Result<DeltaStream> {
        let text = self.text;
        let stream = futures::stream::once(async move {
            Ok::<Delta, astra_agent::Error>(Delta::Text { text: text.into() })
        })
        .chain(futures::stream::pending::<astra_agent::Result<Delta>>());
        Ok(Box::pin(stream))
    }
}

/// Fails the first model call, then recovers — the stand-in for a provider
/// blip (HTTP 5xx, timeout, …). Used to demonstrate the `Failed` outcome,
/// that a failed run never poisons the thread, and that a plain retry
/// succeeds once the provider is back. No retry magic inside the runtime:
/// surfacing and retrying is the host's decision.
struct FlakyModel {
    message: &'static str,
    first_call_failed: AtomicBool,
}

impl FlakyModel {
    fn new(message: &'static str) -> Self {
        Self {
            message,
            first_call_failed: AtomicBool::new(false),
        }
    }
}

#[async_trait]
impl ModelBackend for FlakyModel {
    fn capabilities(&self) -> ModelCapability {
        ModelCapability {
            tool_call: true,
            ..ModelCapability::default()
        }
    }

    async fn stream_completion(&self, _req: ModelRequest) -> astra_agent::Result<DeltaStream> {
        if self.first_call_failed.swap(true, Ordering::SeqCst) {
            let text = "恢复后的回复：_provider 已恢复_。".replace('_', "");
            Ok(Box::pin(futures::stream::iter(vec![Ok(Delta::Text {
                text,
            })])))
        } else {
            Err(astra_agent::Error::Model(self.message.into()))
        }
    }
}

// ===== Custom tool (offline) =====

/// A tiny custom tool: reverses the given text. Demonstrates the third-party
/// tool contract — implement [`AgentTool`], register it in the
/// [`ToolRegistry`], done. No internal registry types are exposed.
struct ReverseTool;

#[async_trait]
impl AgentTool for ReverseTool {
    fn name(&self) -> &str {
        "reverse_text"
    }
    fn description(&self) -> &str {
        "Reverse the given text character by character"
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
    async fn call(&self, args: Value, _ctx: &ToolContext) -> astra_agent::Result<ToolOutput> {
        let text =
            args.get("text")
                .and_then(|v| v.as_str())
                .ok_or_else(|| astra_agent::Error::Tool {
                    tool: "reverse_text".into(),
                    message: "missing 'text'".into(),
                })?;
        Ok(ToolOutput::from(text.chars().rev().collect::<String>()))
    }
}

fn reverse_tool_call_delta() -> Delta {
    reverse_tool_call_with_args(serde_json::json!({ "text": "astra" }))
}

fn reverse_tool_call_with_args(arguments: Value) -> Delta {
    Delta::ToolCalls {
        calls: vec![ToolCall {
            id: "tc1".into(),
            call_id: None,
            name: "reverse_text".into(),
            arguments,
        }],
    }
}

/// Policy that routes `reverse_text` through the host's confirmation flow.
fn confirm_reverse_policy() -> ToolPolicy {
    ToolPolicy {
        allowed_readonly: vec![],
        confirm_tools: vec!["reverse_text".into()],
    }
}

// ===== Event printing =====

fn print_event(env: &Envelope) {
    let seq = env.sequence;
    match &env.event {
        RunEvent::MessageDelta { text } => print!("{text}"),
        RunEvent::StatusChanged { status } => println!("\n[seq {seq}] status → {status:?}"),
        RunEvent::ToolCallStarted {
            tool_name,
            args_summary,
            ..
        } => println!("[seq {seq}] tool started: {tool_name}({args_summary})"),
        RunEvent::ToolCallCompleted {
            tool_name,
            result_summary,
            ..
        } => println!("[seq {seq}] tool completed: {tool_name} → {result_summary}"),
        RunEvent::ToolCallFailed {
            tool_name, error, ..
        } => println!("[seq {seq}] tool failed: {tool_name} → {error}"),
        RunEvent::PermissionRequested {
            tool_name, summary, ..
        } => println!("[seq {seq}] permission requested: {tool_name}({summary})"),
        RunEvent::PermissionDecided { decision, .. } => {
            println!("[seq {seq}] permission decided: {decision:?}")
        }
        RunEvent::RunCompleted { final_text } => {
            println!("\n[seq {seq}] ✓ run completed, {} chars", final_text.len())
        }
        RunEvent::RunFailed { error } => println!("\n[seq {seq}] ✗ run failed: {error}"),
        RunEvent::RunCancelled => println!("\n[seq {seq}] ⏹ run cancelled"),
        _ => {}
    }
}

fn describe_outcome(outcome: &RunOutcome) {
    match outcome {
        RunOutcome::Completed { final_message } => {
            println!(
                "[outcome] Completed, final message: {}",
                final_message
                    .as_ref()
                    .map(|_| "present".to_string())
                    .unwrap_or_else(|| "none".to_string())
            );
        }
        RunOutcome::Cancelled { reason } => println!("[outcome] Cancelled ({reason:?})"),
        RunOutcome::BudgetExceeded { limit } => println!("[outcome] BudgetExceeded ({limit:?})"),
        RunOutcome::Failed { error } => println!("[outcome] Failed: {error}"),
        // `RunOutcome` is `#[non_exhaustive]`: future variants must not break hosts.
        other => println!("[outcome] {other:?}"),
    }
}

fn build_runtime(
    backend: Arc<dyn ModelBackend>,
    bridge: Decision,
    policy: ToolPolicy,
) -> astra_agent::Result<astra_agent::AgentRuntime> {
    AgentRuntime::builder()
        .backend(backend)
        .registry(ToolRegistry::new().register(ReverseTool))
        .bridge(Arc::new(AutoBridge(bridge)))
        .policy(policy)
        .build()
}

// ===== Scenario A: plain-text conversation loop =====

async fn scenario_chat() {
    println!("=== offline example: chat (plain text, no tools) ===");
    let runtime = build_runtime(
        Arc::new(FakeModel::one_text(
            "你好！我是嵌入在你应用里的 Astra agent。",
        )),
        Decision::Allow,
        ToolPolicy {
            allowed_readonly: vec![],
            confirm_tools: vec![],
        },
    )
    .expect("runtime built");

    let thread = runtime
        .create_thread("demo-chat", "你是嵌入在宿主应用中的助手。")
        .await
        .expect("thread created");

    let (run, mut events) = thread.send_stream("用一句话自我介绍");
    while let Some(env) = events.next_event().await {
        print_event(&env);
    }
    // Judge success via the outcome, never by stream closure.
    describe_outcome(&run.outcome().await);

    runtime.shutdown().await;
}

// ===== Scenario B: custom tool + permission confirm =====

async fn scenario_tool() {
    println!("=== offline example: tool (custom tool + permission confirm allowed) ===");
    let runtime = build_runtime(
        Arc::new(FakeModel::new(vec![
            vec![reverse_tool_call_delta()],
            vec![Delta::Text {
                text: "工具说结果就是 arts。".into(),
            }],
        ])),
        Decision::Allow,
        confirm_reverse_policy(),
    )
    .expect("runtime built");

    let thread = runtime
        .create_thread("demo-tool", "需要时调用 reverse_text 工具。")
        .await
        .expect("thread created");

    let (run, mut events) = thread.send_stream("把 astra 反转一下");
    while let Some(env) = events.next_event().await {
        print_event(&env);
    }
    describe_outcome(&run.outcome().await);

    runtime.shutdown().await;
}

// ===== Scenario B2: permission denial, model recovers =====

async fn scenario_deny() {
    println!("=== offline example: deny (permission denied, model recovers) ===");
    let runtime = build_runtime(
        Arc::new(FakeModel::new(vec![
            vec![reverse_tool_call_delta()],
            vec![Delta::Text {
                text: "权限被拒绝了，我直接告诉你：反转 astra 是 arts。".into(),
            }],
        ])),
        Decision::Deny,
        confirm_reverse_policy(),
    )
    .expect("runtime built");

    let thread = runtime
        .create_thread("demo-deny", "需要时调用 reverse_text 工具。")
        .await
        .expect("thread created");

    let (run, mut events) = thread.send_stream("把 astra 反转一下");
    while let Some(env) = events.next_event().await {
        print_event(&env);
    }
    // Denial is NOT a failed run: the model receives the refusal and answers.
    describe_outcome(&run.outcome().await);

    runtime.shutdown().await;
}

// ===== Scenario C: mid-run cancel =====

async fn scenario_cancel() {
    println!("=== offline example: cancel (mid-stream cancel) ===");
    let runtime = build_runtime(
        Arc::new(OneDeltaThenHang {
            text: "慢慢写第一步…",
        }),
        Decision::Allow,
        ToolPolicy {
            allowed_readonly: vec![],
            confirm_tools: vec![],
        },
    )
    .expect("runtime built");

    let thread = runtime
        .create_thread("demo-cancel", "慢慢回复。")
        .await
        .expect("thread created");

    let (run, mut events) = thread.send_stream("写一篇长文");
    let mut cancelled = false;
    while let Some(env) = events.next_event().await {
        let is_delta = matches!(env.event, RunEvent::MessageDelta { .. });
        print_event(&env);
        if is_delta && !cancelled {
            // Cancel only once the run is actually underway: cancelling
            // before the first event would silently short-circuit the run.
            run.cancel();
            cancelled = true;
            println!("[trigger] cancel() called");
        }
    }
    describe_outcome(&run.outcome().await);

    runtime.shutdown().await;
}

// ===== Scenario C2: wall-clock budget stops a hung run =====

async fn scenario_timeout() {
    println!("=== offline example: timeout (max_runtime budget -> BudgetExceeded) ===");
    // The builder default flows into every thread: no internal run-layer
    // access needed to bound a session's wall-clock time.
    let runtime = AgentRuntime::builder()
        .backend(Arc::new(OneDeltaThenHang {
            text: "慢慢写…"
        }))
        .registry(ToolRegistry::new())
        .bridge(Arc::new(AutoBridge(Decision::Allow)))
        .max_runtime(Some(std::time::Duration::from_secs(1)))
        .build()
        .expect("runtime built");

    let thread = runtime
        .create_thread("demo-timeout", "慢慢回复。")
        .await
        .expect("thread created");

    // The model never finishes; the deadline fires and the run settles as
    // BudgetExceeded { RunDeadline } — an authoritative terminal state, not
    // an error the host has to recover from.
    let (run, mut events) = thread.send_stream("写一篇长文");
    while let Some(env) = events.next_event().await {
        print_event(&env);
    }
    describe_outcome(&run.outcome().await);

    runtime.shutdown().await;
}

// ===== Scenario C3: error handling — model error and tool error =====

async fn scenario_error() {
    println!(
        "=== offline example: error (model error -> Failed + retry; tool error -> recovery) ==="
    );

    // (a) Model error: the backend fails before any delta. The run settles
    // as `Failed` with the backend error — the host renders it and decides
    // whether to retry; the runtime itself never retries.
    let runtime = build_runtime(
        Arc::new(FlakyModel::new("provider unavailable (simulated 503)")),
        Decision::Allow,
        ToolPolicy::default(),
    )
    .expect("runtime built");
    let thread = runtime
        .create_thread("demo-error-model", "助手")
        .await
        .expect("thread created");
    let (run, mut events) = thread.send_stream("你好");
    while let Some(env) = events.next_event().await {
        print_event(&env);
    }
    // Error handling pattern: judge by outcome, map the variants to your UI.
    match run.outcome().await {
        RunOutcome::Failed { error } => {
            println!("[error] host decides: show a retry button for `{error}`");
        }
        other => println!("[error] unexpected: {other:?}"),
    }
    // A failed run never poisons the thread (back to Idle): the same thread
    // accepts the retry, and the provider has recovered in the meantime.
    let (run, mut events) = thread.send_stream("再试一次");
    while let Some(env) = events.next_event().await {
        print_event(&env);
    }
    describe_outcome(&run.outcome().await);
    runtime.shutdown().await;

    // (b) Tool-level failure: a malformed tool call is rejected before
    // execution and fed back to the model as `ToolCallFailed` — the model
    // recovers in the next turn, so a tool error is NOT a run failure.
    // (The same recovery path applies to a tool body returning Err.)
    let runtime = build_runtime(
        Arc::new(FakeModel::new(vec![
            // Scripted bad call: missing required `text` argument.
            vec![reverse_tool_call_with_args(serde_json::json!({}))],
            vec![Delta::Text {
                text: "参数传错了，直接告诉你：反转 astra 是 arts。".into(),
            }],
        ])),
        Decision::Allow,
        ToolPolicy::default(),
    )
    .expect("runtime built");
    let thread = runtime
        .create_thread("demo-error-tool", "需要时调用 reverse_text 工具。")
        .await
        .expect("thread created");
    let (run, mut events) = thread.send_stream("把 astra 反转一下");
    while let Some(env) = events.next_event().await {
        print_event(&env);
    }
    describe_outcome(&run.outcome().await);
    runtime.shutdown().await;
}

// ===== Scenario D: two runtimes sharing one store stay isolated =====

async fn scenario_isolation() {
    println!("=== offline example: isolation (two runtimes, one shared store) ===");
    let store = Arc::new(astra_agent::InMemoryThreadStore::new());
    let runtime_a = AgentRuntime::builder()
        .backend(Arc::new(FakeModel::one_text("来自 A 的回复")))
        .registry(ToolRegistry::new())
        .bridge(Arc::new(AutoBridge(Decision::Allow)))
        .store(store.clone())
        .build()
        .expect("runtime A built");
    let runtime_b = AgentRuntime::builder()
        .backend(Arc::new(FakeModel::one_text("来自 B 的回复")))
        .registry(ToolRegistry::new())
        .bridge(Arc::new(AutoBridge(Decision::Allow)))
        .store(store.clone())
        .build()
        .expect("runtime B built");

    let thread_a = runtime_a
        .create_thread("iso-a", "会话 A")
        .await
        .expect("thread A created");
    let thread_b = runtime_b
        .create_thread("iso-b", "会话 B")
        .await
        .expect("thread B created");

    // Run both conversations concurrently on the shared store.
    let (run_a, mut events_a) = thread_a.send_stream("问题 A");
    let (run_b, mut events_b) = thread_b.send_stream("问题 B");
    let (outcome_a, outcome_b) = tokio::join!(
        async {
            while let Some(env) = events_a.next_event().await {
                print_event(&env);
            }
            run_a.outcome().await
        },
        async {
            while (events_b.next_event().await).is_some() {}
            run_b.outcome().await
        }
    );
    describe_outcome(&outcome_a);
    describe_outcome(&outcome_b);

    // Message isolation: each thread only ever saw its own conversation.
    let text_of = |thread: &astra_agent::Thread| {
        thread
            .messages()
            .iter()
            .flat_map(|m| m.content.iter())
            .filter_map(|c| match c {
                astra_agent::MessageContent::Text { text } => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("|")
    };
    let text_a = text_of(&thread_a);
    let text_b = text_of(&thread_b);
    assert!(text_a.contains("来自 A 的回复") && !text_a.contains("来自 B 的回复"));
    assert!(text_b.contains("来自 B 的回复") && !text_b.contains("来自 A 的回复"));
    println!("[isolation] thread A: \"{text_a}\"");
    println!("[isolation] thread B: \"{text_b}\"");

    // Shutdown isolation: draining A leaves B fully operational.
    runtime_a.shutdown().await;
    let thread_b2 = runtime_b
        .create_thread("iso-b2", "会话 B 后续")
        .await
        .expect("runtime B still accepts threads after A shut down");
    let (run, mut events) = thread_b2.send_stream("还在吗");
    while (events.next_event().await).is_some() {}
    describe_outcome(&run.outcome().await);

    runtime_b.shutdown().await;
}

// ===== Scenario E: cancel in one runtime does not touch the other =====

async fn scenario_isolation_cancel() {
    println!("=== offline example: isolation-cancel (cancel A, B keeps running) ===");
    let runtime_a = AgentRuntime::builder()
        .backend(Arc::new(OneDeltaThenHang {
            text: "A 慢慢写…"
        }))
        .registry(ToolRegistry::new())
        .bridge(Arc::new(AutoBridge(Decision::Allow)))
        .build()
        .expect("runtime A built");
    let runtime_b = AgentRuntime::builder()
        .backend(Arc::new(OneDeltaThenHang {
            text: "B 慢慢写…"
        }))
        .registry(ToolRegistry::new())
        .bridge(Arc::new(AutoBridge(Decision::Allow)))
        .build()
        .expect("runtime B built");

    let thread_a = runtime_a.create_thread("c-a", "会话 A").await.unwrap();
    let thread_b = runtime_b.create_thread("c-b", "会话 B").await.unwrap();

    let (run_a, mut events_a) = thread_a.send_stream("任务 A");
    let (run_b, mut events_b) = thread_b.send_stream("任务 B");

    // Drive stream A until its first delta (run underway), then cancel A only.
    loop {
        let Some(env) = events_a.next_event().await else {
            break;
        };
        print_event(&env);
        if matches!(env.event, RunEvent::MessageDelta { .. }) {
            run_a.cancel();
            println!("[trigger] cancel() on runtime A");
            break;
        }
    }
    while let Some(env) = events_a.next_event().await {
        print_event(&env);
    }
    describe_outcome(&run_a.outcome().await);

    // B must be untouched: still running, its own stream alive.
    assert_eq!(thread_b.state(), ThreadState::Running);
    run_b.cancel();
    while let Some(env) = events_b.next_event().await {
        print_event(&env);
    }
    describe_outcome(&run_b.outcome().await);
    assert_eq!(thread_b.state(), ThreadState::Idle);

    runtime_a.shutdown().await;
    runtime_b.shutdown().await;
}

#[tokio::main]
async fn main() {
    let scenario = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "chat".to_string());
    match scenario.as_str() {
        "chat" => scenario_chat().await,
        "tool" => scenario_tool().await,
        "deny" => scenario_deny().await,
        "cancel" => scenario_cancel().await,
        "timeout" => scenario_timeout().await,
        "error" => scenario_error().await,
        "isolation" => scenario_isolation().await,
        "isolation-cancel" => scenario_isolation_cancel().await,
        other => {
            eprintln!(
                "unknown scenario: {other} (expected chat|tool|deny|cancel|timeout|error|isolation|isolation-cancel)"
            );
            std::process::exit(2);
        }
    }
}
