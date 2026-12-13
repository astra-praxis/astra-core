//! agent-core end-to-end probe (phase 1 acceptance).
//!
//! Usage: cargo run --release --example e2e -- <scenario> [provider] [model]
//! Scenarios:
//!   text       plain text streaming (no tools)
//!   tool       tool call + result round trip (verifies tool calls are
//!              **visible** in the event stream)
//!   allow      Confirm tool auto-approved (AutoBridge(Allow); file should be created)
//!   deny       Confirm tool auto-denied (AutoBridge(Deny); file should not be
//!              created, model recovers gracefully)
//!   cancel     cancel mid-stream
//!
//! Provider defaults to "火山" (intranet newApi may be unreachable); reads the
//! real providers.json of the Astra app.

use astra_agent::events::RunEvent;
use astra_agent::model::{ChatMessage, MessageContent, ModelBackend, RigBackend, Role};
use astra_agent::permissions::{AutoBridge, Decision, ToolPolicy};
use astra_agent::run::{execute, RunConfig};
use astra_agent::tool::{AgentTool, ToolContext, ToolOutput, ToolRegistry};
use serde_json::Value;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

#[derive(Debug, serde::Deserialize)]
struct ProviderInfo {
    name: String,
    base_url: String,
    api_key: String,
    active_model: String,
}

fn load_providers() -> Result<Vec<ProviderInfo>, String> {
    let home = std::env::var("HOME").map_err(|_| "cannot determine HOME".to_string())?;
    let path = PathBuf::from(home).join("Library/Application Support/com.astra.app/providers.json");
    let content = std::fs::read_to_string(&path)
        .map_err(|e| format!("failed to read providers.json: {e}"))?;
    serde_json::from_str(&content).map_err(|e| format!("failed to parse providers.json: {e}"))
}

// ===== Probe tools =====

struct ReadFile {
    root: PathBuf,
}

#[async_trait::async_trait]
impl AgentTool for ReadFile {
    fn name(&self) -> &str {
        "read_file"
    }
    fn description(&self) -> &str {
        "Read a text file inside the project"
    }
    fn parameters_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "properties": { "path": { "type": "string", "description": "Path relative to the project root" } },
            "required": ["path"]
        })
    }
    fn category(&self) -> astra_agent::ToolCategory {
        astra_agent::ToolCategory::Filesystem
    }
    fn risk(&self) -> astra_agent::ToolRisk {
        astra_agent::ToolRisk::Low
    }
    async fn call(&self, args: Value, ctx: &ToolContext) -> astra_agent::Result<ToolOutput> {
        let path =
            args.get("path")
                .and_then(|v| v.as_str())
                .ok_or_else(|| astra_agent::Error::Tool {
                    tool: "read_file".into(),
                    message: "missing 'path'".into(),
                })?;
        let full = astra_agent::ensure_within_root(&self.root, &PathBuf::from(path))?;
        let _ = &ctx.cancelled; // illustration: long-running tools should watch cancellation
        let content = tokio::fs::read_to_string(self.root.join(full))
            .await
            .map_err(|e| astra_agent::Error::Tool {
                tool: "read_file".into(),
                message: e.to_string(),
            })?;
        Ok(ToolOutput::from(content))
    }
}

struct WriteFile {
    root: PathBuf,
}

#[async_trait::async_trait]
impl AgentTool for WriteFile {
    fn name(&self) -> &str {
        "write_file"
    }
    fn description(&self) -> &str {
        "Write a text file (relative to the project root)"
    }
    fn parameters_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "properties": {
                "path": { "type": "string" },
                "content": { "type": "string" }
            },
            "required": ["path", "content"]
        })
    }
    fn category(&self) -> astra_agent::ToolCategory {
        astra_agent::ToolCategory::Filesystem
    }
    fn risk(&self) -> astra_agent::ToolRisk {
        astra_agent::ToolRisk::Medium
    }
    async fn call(&self, args: Value, ctx: &ToolContext) -> astra_agent::Result<ToolOutput> {
        let path = args.get("path").and_then(|v| v.as_str()).unwrap_or("");
        let content = args.get("content").and_then(|v| v.as_str()).unwrap_or("");
        let full = astra_agent::ensure_within_root(&self.root, &PathBuf::from(path))?;
        let _ = &ctx.cancelled;
        tokio::fs::write(self.root.join(&full), content)
            .await
            .map_err(|e| astra_agent::Error::Tool {
                tool: "write_file".into(),
                message: e.to_string(),
            })?;
        Ok(ToolOutput::with_artifacts(
            format!("Wrote {path} ({} bytes)", content.len()),
            vec![
                astra_agent::Artifact::new(astra_agent::ArtifactKind::FileChange, path)
                    .with_metadata(serde_json::json!({
                        "mode": "overwrite",
                        "bytes": content.len(),
                    })),
            ],
        ))
    }
}

// ===== Event printing =====

fn print_event(seq: u64, ev: &RunEvent) {
    match ev {
        RunEvent::MessageDelta { text } => print!("{text}"),
        RunEvent::ThinkingDelta { text } => print!("{text}"),
        RunEvent::ToolCallArgsDelta {
            tool_name,
            fragment,
            ..
        } => {
            if !fragment.is_empty() {
                print!("[seq {seq}] {tool_name} args stream: {fragment}")
            }
        }
        RunEvent::StatusChanged { status } => println!("\n[seq {seq}] status → {status:?}"),
        RunEvent::ToolCallStarted {
            tool_name,
            args_summary,
            ..
        } => println!("[seq {seq}] tool started: {tool_name}({args_summary})"),
        RunEvent::ToolCallCompleted {
            tool_name,
            result_summary,
            artifacts,
            ..
        } => println!(
            "[seq {seq}] tool completed: {tool_name} → {result_summary}{}",
            if artifacts.is_empty() {
                String::new()
            } else {
                format!(
                    " (artifacts: {:?})",
                    artifacts
                        .iter()
                        .map(|a| format!("{} ({:?})", a.location, a.kind))
                        .collect::<Vec<_>>()
                )
            }
        ),
        RunEvent::ToolCallFailed {
            tool_name, error, ..
        } => println!("[seq {seq}] tool failed: {tool_name} → {error}"),
        RunEvent::PermissionRequested {
            tool_name, summary, ..
        } => println!("[seq {seq}] awaiting confirmation: {tool_name}({summary})"),
        RunEvent::PermissionDecided { decision, .. } => {
            println!("[seq {seq}] permission decision: {decision:?}")
        }
        RunEvent::RunCompleted { final_text } => {
            println!("\n[seq {seq}] ✓ Run completed, final reply {} chars", final_text.len())
        }
        RunEvent::RunFailed { error } => println!("\n[seq {seq}] ✗ Run failed: {error}"),
        RunEvent::RunCancelled => println!("\n[seq {seq}] ⏹ Run cancelled"),
        RunEvent::PlanUpdated { plan } => {
            println!("[seq {seq}] plan updated: {} steps", plan.steps.len())
        }
        RunEvent::CompactionCompleted => {
            println!("[seq {seq}] context compacted")
        }
        RunEvent::CheckpointCreated {
            checkpoint_id,
            kind,
            thread_seq,
            ..
        } => println!(
            "[seq {seq}] checkpoint created: {checkpoint_id} ({kind}, seq {thread_seq})"
        ),
        RunEvent::CheckpointRestored { checkpoint_id, .. } => {
            println!("[seq {seq}] checkpoint restored: {checkpoint_id}")
        }
        RunEvent::UsageUpdated {
            input_tokens,
            output_tokens,
            total_tokens,
            max_tokens,
            cache_creation_input_tokens,
            cache_read_input_tokens,
        } => println!(
            "[seq {seq}] usage: in={input_tokens:?} out={output_tokens:?} total={total_tokens:?} max={max_tokens:?} cache_new={cache_creation_input_tokens:?} cache_read={cache_read_input_tokens:?}"
        ),
        RunEvent::TaskCreated {
            task_id,
            source,
            description,
        } => println!("[seq {seq}] task created: {task_id} ({source}, {description})"),
        RunEvent::TaskStatusChanged {
            task_id,
            status,
            done,
            error,
        } => println!(
            "[seq {seq}] task status: {task_id} → {status}{}",
            match (done, error) {
                (true, Some(e)) => format!(" failure reason: {e}"),
                (true, None) => " completed".to_string(),
                (false, _) => String::new(),
            }
        ),
    }
}

async fn drain_events(mut rx: mpsc::Receiver<astra_agent::Envelope>) {
    while let Some(env) = rx.recv().await {
        print_event(env.sequence, &env.event);
    }
}

struct TempProject(PathBuf);
impl TempProject {
    fn new(tag: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("astra-agent-e2e-{tag}"));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }
}
impl Drop for TempProject {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[tokio::main]
async fn main() {
    let args: Vec<String> = std::env::args().collect();
    let scenario = args.get(1).map(|s| s.as_str()).unwrap_or("text");
    let provider_name = args.get(2).map(|s| s.as_str()).unwrap_or("火山");
    let model_override = args.get(3).map(|s| s.as_str());

    let providers = load_providers().expect("providers.json");
    let p = providers
        .iter()
        .find(|p| p.name == provider_name)
        .unwrap_or_else(|| panic!("provider {provider_name} not found"));
    let model = model_override.unwrap_or(&p.active_model).to_string();
    println!("=== scenario {scenario} | provider={provider_name} model={model} ===");

    let backend: Arc<dyn ModelBackend> = Arc::new(RigBackend::new(
        p.base_url.clone(),
        p.api_key.clone(),
        model,
    ));

    match scenario {
        "text" => scenario_text(backend).await,
        "tool" => scenario_tool(backend).await,
        "plan" => scenario_plan(backend).await,
        "allow" => scenario_confirm(backend, Decision::Allow).await,
        "deny" => scenario_confirm(backend, Decision::Deny).await,
        "cancel" => scenario_cancel(backend).await,
        other => panic!("unknown scenario: {other}"),
    }
}

async fn scenario_text(backend: Arc<dyn ModelBackend>) {
    let (tx, rx) = mpsc::channel(256);
    let drain = tokio::spawn(drain_events(rx));
    let mut config = RunConfig::new("s1", "你是简洁的中文助手。");
    config.policy = ToolPolicy {
        allowed_readonly: vec![],
        confirm_tools: vec![],
    };
    let token = CancellationToken::new();
    let messages = vec![ChatMessage {
        role: Role::User,
        content: vec![MessageContent::text("用两句话介绍秋天的湖边景色。")],
    }];
    let result = execute(
        backend,
        ToolRegistry::new(),
        config,
        None,
        Arc::new(AutoBridge(Decision::Deny)),
        messages,
        tx,
        token,
    )
    .await;
    match &result {
        Ok(m) => println!("\n[message sequence: {} messages]", m.len()),
        Err(e) => println!("\n[failed] {e}"),
    }
    drain.await.unwrap();
}

async fn scenario_tool(backend: Arc<dyn ModelBackend>) {
    let tmp = TempProject::new("tool");
    std::fs::write(
        tmp.0.join("需求.txt"),
        "项目要求：输出一份三行以内的产品口号。",
    )
    .unwrap();

    let registry = ToolRegistry::new()
        .register(ReadFile {
            root: tmp.0.clone(),
        })
        .register(WriteFile {
            root: tmp.0.clone(),
        });
    println!("registered tools: {:?}", registry.names());

    let (tx, rx) = mpsc::channel(256);
    let drain = tokio::spawn(drain_events(rx));
    let mut config = RunConfig::new("s2", "你是项目助手，只能操作项目内文件。回答保持简短。");
    config.policy = ToolPolicy::default();
    let token = CancellationToken::new();
    let messages = vec![ChatMessage {
        role: Role::User,
        content: vec![MessageContent::text(
            "读取项目里的「需求.txt」，按需求把口号写入「口号.txt」，然后告诉我口号是什么。",
        )],
    }];
    let result = execute(
        backend,
        registry,
        config,
        Some(tmp.0.clone()),
        Arc::new(AutoBridge(Decision::Allow)),
        messages,
        tx,
        token,
    )
    .await;
    match &result {
        Ok(m) => println!("\n[message sequence: {} messages]", m.len()),
        Err(e) => println!("\n[failed] {e}"),
    }
    drain.await.unwrap();
    let written = std::fs::read_to_string(tmp.0.join("口号.txt"));
    println!(
        "[verify] 口号.txt: {}",
        written
            .map(|c| format!("{} lines", c.lines().count()))
            .unwrap_or("missing".into())
    );
}

/// Plan wiring acceptance scenario: the model first declares steps with
/// update_plan, then executes them one by one.
/// Run: cargo run --example e2e -- plan <provider>
async fn scenario_plan(backend: Arc<dyn ModelBackend>) {
    let tmp = TempProject::new("plan");
    std::fs::write(tmp.0.join("需求.txt"), "输出一句话的产品口号。").unwrap();

    let tracker = Arc::new(astra_agent::PlanTracker::new());
    let registry = ToolRegistry::new()
        .register(ReadFile {
            root: tmp.0.clone(),
        })
        .register(WriteFile {
            root: tmp.0.clone(),
        })
        .register(astra_agent::UpdatePlanTool::new(tracker.clone()));
    println!("registered tools: {:?}", registry.names());

    let (tx, rx) = mpsc::channel(256);
    let drain = tokio::spawn(drain_events(rx));
    let mut config = RunConfig::new(
        "s2p",
        "你是项目助手。开始工作前先用 update_plan 声明步骤，\n每步开始前置为 in_progress，完成后置为 completed，再执行工具。",
    );
    config.policy = ToolPolicy::default();
    config.plan_tracker = Some(tracker);
    let token = CancellationToken::new();
    let messages = vec![ChatMessage {
        role: Role::User,
        content: vec![MessageContent::text(
            "读取「需求.txt」，按需求把口号写入「口号.txt」。全程维护计划。",
        )],
    }];
    let result = execute(
        backend,
        registry,
        config,
        Some(tmp.0.clone()),
        Arc::new(AutoBridge(Decision::Allow)),
        messages,
        tx,
        token,
    )
    .await;
    match &result {
        Ok(m) => println!("\n[message sequence: {} messages]", m.len()),
        Err(e) => println!("\n[failed] {e}"),
    }
    drain.await.unwrap();
}

async fn scenario_confirm(backend: Arc<dyn ModelBackend>, decision: Decision) {
    let tmp = TempProject::new(match decision {
        Decision::Allow => "allow",
        _ => "deny",
    });
    let registry = ToolRegistry::new().register(WriteFile {
        root: tmp.0.clone(),
    });
    let (tx, rx) = mpsc::channel(256);
    let drain = tokio::spawn(drain_events(rx));
    let mut config = RunConfig::new("s3", "你是文件助手。");
    config.policy = ToolPolicy::default(); // write_file = Confirm
    let token = CancellationToken::new();
    let messages = vec![ChatMessage {
        role: Role::User,
        content: vec![MessageContent::text(
            "把「agent-core 权限探针运行成功」写入 result.txt。",
        )],
    }];
    let result = execute(
        backend,
        registry,
        config,
        Some(tmp.0.clone()),
        Arc::new(AutoBridge(decision)),
        messages,
        tx,
        token,
    )
    .await;
    match &result {
        Ok(m) => println!("\n[message sequence: {} messages]", m.len()),
        Err(e) => println!("\n[failed] {e}"),
    }
    drain.await.unwrap();
    let exists = tmp.0.join("result.txt").exists();
    println!(
        "[verify] result.txt {} (expected: {})",
        if exists { "created" } else { "not created" },
        if decision == Decision::Allow {
            "created"
        } else {
            "not created"
        }
    );
}

async fn scenario_cancel(backend: Arc<dyn ModelBackend>) {
    let (tx, mut rx) = mpsc::channel(256);
    let token = CancellationToken::new();
    let mut config = RunConfig::new("s4", "你是写作助手。");
    config.policy = ToolPolicy {
        allowed_readonly: vec![],
        confirm_tools: vec![],
    };
    let messages = vec![ChatMessage {
        role: Role::User,
        content: vec![MessageContent::text(
            "写一篇 800 字的短文，介绍湖边的四季。",
        )],
    }];

    let mut runner = tokio::spawn(execute(
        backend,
        ToolRegistry::new(),
        config,
        None,
        Arc::new(AutoBridge(Decision::Deny)),
        messages,
        tx.clone(),
        token.clone(),
    ));

    // Cancel after 3 text deltas
    let mut deltas = 0;
    let mut cancelled_seen = false;
    let mut runner_done = false;
    let deadline = tokio::time::Instant::now() + Duration::from_secs(90);
    loop {
        tokio::select! {
            _ = tokio::time::sleep_until(deadline) => {
                println!("[timeout] cancellation not observed within 90s");
                token.cancel();
                break;
            }
            env = rx.recv() => match env {
                Some(env) => {
                    if matches!(env.event, RunEvent::MessageDelta { .. }) {
                        deltas += 1;
                        if deltas == 3 {
                            println!("\n[trigger] 3rd delta → cancel()");
                            token.cancel();
                        }
                    }
                    if matches!(env.event, RunEvent::RunCancelled) {
                        cancelled_seen = true;
                    }
                    print_event(env.sequence, &env.event);
                }
                None => break,
            },
            result = &mut runner, if !runner_done => {
                match result {
                    Ok(Ok(m)) => println!("\n[run returned] completed with {} messages", m.len()),
                    Ok(Err(e)) => println!("\n[run returned] Err({e})"),
                    Err(e) => println!("\n[join error] {e}"),
                }
                runner_done = true;
                break;
            }
        }
    }
    if !runner_done {
        let _ = runner.await;
    }
    println!(
        "[verify] cancel after 3 deltas → RunCancelled event{}",
        if cancelled_seen {
            " ✓"
        } else {
            " ✗ (not observed)"
        }
    );
}
