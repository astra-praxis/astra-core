//! Shared test fixtures (compiled for test builds only).
//!
//! Provides:
//! - `MockBackend`: scripts Delta responses per turn (no network), counts model calls
//! - `HangingBackend`: emits 1 text delta then hangs forever (mid-stream cancel tests)
//! - `EchoTool`: configurable success/failure tool that logs received arguments (execution & round-trip tests)
//! - `SleepingBridge` / `PendingBridge`: timing control for permission bridges (cancel-priority tests)
//! - Convenience constructors and event assertion helpers

use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use futures::StreamExt;
use serde_json::Value;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

use crate::run::{execute, RunConfig};
use astra_error::{Error, Result};
use astra_events::Envelope;
use astra_model::{
    ChatMessage, Delta, DeltaStream, MessageContent, ModelBackend, ModelRequest, Role,
};
use astra_permission::{AutoBridge, Decision, PermissionBridge, ToolPolicy};
use astra_tools::tool::{AgentTool, ToolCall, ToolContext, ToolOutput, ToolRegistry};

// ===== Mock model backend =====

/// Returns scripted turns in call order; falls back to a plain text turn once
/// the script is exhausted.
pub struct MockBackend {
    turns: Mutex<Vec<Vec<Delta>>>,
    pub call_count: AtomicUsize,
}

impl MockBackend {
    pub fn new(turns: Vec<Vec<Delta>>) -> Self {
        Self {
            turns: Mutex::new(turns),
            call_count: AtomicUsize::new(0),
        }
    }
}

#[async_trait]
impl ModelBackend for MockBackend {
    // Test-scripted backend: declares tool-call capability, same as the real chat backend
    fn capabilities(&self) -> astra_model::ModelCapability {
        astra_model::ModelCapability {
            tool_call: true,
            ..astra_model::ModelCapability::default()
        }
    }

    async fn stream_completion(&self, _req: ModelRequest) -> Result<DeltaStream> {
        let n = self.call_count.fetch_add(1, Ordering::SeqCst);
        let script = self
            .turns
            .lock()
            .unwrap()
            .get(n)
            .cloned()
            .unwrap_or_else(|| {
                vec![Delta::Text {
                    text: "fallback".into(),
                }]
            });
        Ok(Box::pin(futures::stream::iter(script.into_iter().map(Ok))))
    }
}

/// Emits 1 text delta then hangs forever (for mid-stream cancel tests)
pub struct HangingBackend;

/// Scripted backend that records the system prompt of every request
/// (used to verify Skill injection into the model context).
pub struct SystemCaptureBackend {
    pub systems: Mutex<Vec<String>>,
    inner: MockBackend,
}

impl SystemCaptureBackend {
    pub fn new(turns: Vec<Vec<Delta>>) -> Self {
        Self {
            systems: Mutex::new(Vec::new()),
            inner: MockBackend::new(turns),
        }
    }
}

#[async_trait]
impl ModelBackend for SystemCaptureBackend {
    fn capabilities(&self) -> astra_model::ModelCapability {
        self.inner.capabilities()
    }

    async fn stream_completion(&self, req: ModelRequest) -> Result<DeltaStream> {
        self.systems
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(req.system.clone());
        self.inner.stream_completion(req).await
    }
}

/// Scripted backend that records every full `ModelRequest` (used to verify
/// thinking-config passthrough reaches the model layer).
pub struct RequestCaptureBackend {
    pub requests: Mutex<Vec<ModelRequest>>,
    inner: MockBackend,
}

impl RequestCaptureBackend {
    pub fn new(turns: Vec<Vec<Delta>>) -> Self {
        Self {
            requests: Mutex::new(Vec::new()),
            inner: MockBackend::new(turns),
        }
    }
}

#[async_trait]
impl ModelBackend for RequestCaptureBackend {
    fn capabilities(&self) -> astra_model::ModelCapability {
        self.inner.capabilities()
    }

    async fn stream_completion(&self, req: ModelRequest) -> Result<DeltaStream> {
        self.requests
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(req.clone());
        self.inner.stream_completion(req).await
    }
}

#[async_trait]
impl ModelBackend for HangingBackend {
    async fn stream_completion(&self, _req: ModelRequest) -> Result<DeltaStream> {
        let stream =
            futures::stream::once(async { Ok::<Delta, Error>(Delta::Text { text: "首".into() }) })
                .chain(futures::stream::pending::<Result<Delta>>());
        Ok(Box::pin(stream))
    }
}

// ===== Test tools =====

/// Configurable success/failure echo tool that logs every received argument
pub struct EchoTool {
    pub name: String,
    pub output: std::result::Result<String, String>,
    pub log: Arc<Mutex<Vec<String>>>,
}

impl EchoTool {
    pub fn ok(name: &str, output: &str, log: Arc<Mutex<Vec<String>>>) -> Self {
        Self {
            name: name.to_string(),
            output: Ok(output.to_string()),
            log,
        }
    }

    pub fn failing(name: &str, error: &str, log: Arc<Mutex<Vec<String>>>) -> Self {
        Self {
            name: name.to_string(),
            output: Err(error.to_string()),
            log,
        }
    }

    /// Full log of received arguments (in call order)
    #[allow(dead_code)]
    pub fn recorded(&self) -> Vec<String> {
        self.log
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }
}

#[async_trait]
impl AgentTool for EchoTool {
    fn name(&self) -> &str {
        &self.name
    }
    fn description(&self) -> &str {
        "test echo tool"
    }
    fn parameters_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "properties": { "path": { "type": "string" } },
            "required": ["path"]
        })
    }
    fn category(&self) -> astra_tools::ToolCategory {
        astra_tools::ToolCategory::Filesystem
    }
    fn risk(&self) -> astra_tools::ToolRisk {
        astra_tools::ToolRisk::Low
    }
    async fn call(&self, args: Value, _ctx: &ToolContext) -> Result<ToolOutput> {
        self.log
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(args.to_string());
        match &self.output {
            Ok(s) => Ok(ToolOutput::from(s.clone())),
            Err(e) => Err(Error::Tool {
                tool: self.name.clone(),
                message: e.clone(),
            }),
        }
    }
}

/// Test-only tool that always succeeds and emits one fixed-location
/// artifact (Phase 4 wiring tests). Each call mints a fresh process-unique
/// artifact id. Deliberately named `Fake*` so it can never be mistaken for
/// a production tool.
pub struct FakeArtifactProducerTool {
    name: String,
}

impl FakeArtifactProducerTool {
    pub fn new(name: &str) -> Self {
        Self {
            name: name.to_string(),
        }
    }
}

#[async_trait]
impl AgentTool for FakeArtifactProducerTool {
    fn name(&self) -> &str {
        &self.name
    }
    fn description(&self) -> &str {
        "test artifact tool: succeeds and produces an artifact at a fixed location"
    }
    fn parameters_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "properties": { "path": { "type": "string" } },
            "required": ["path"]
        })
    }
    fn category(&self) -> astra_tools::ToolCategory {
        astra_tools::ToolCategory::Filesystem
    }
    fn risk(&self) -> astra_tools::ToolRisk {
        astra_tools::ToolRisk::Medium
    }
    async fn call(&self, _args: Value, _ctx: &ToolContext) -> Result<ToolOutput> {
        Ok(ToolOutput::with_artifacts(
            "artifact created",
            vec![astra_events::Artifact::new(
                astra_events::ArtifactKind::FileChange,
                "out/proposal.md",
            )],
        ))
    }
}

/// Panics during execution (verifies panic isolation: does not punch through
/// the runtime; the error is returned to the model)
pub struct PanicTool {
    pub name: String,
}

impl PanicTool {
    pub fn new(name: &str) -> Self {
        Self {
            name: name.to_string(),
        }
    }
}

#[async_trait]
impl AgentTool for PanicTool {
    fn name(&self) -> &str {
        &self.name
    }
    fn description(&self) -> &str {
        "test panic tool"
    }
    fn parameters_schema(&self) -> Value {
        serde_json::json!({ "type": "object", "properties": {} })
    }
    fn category(&self) -> astra_tools::ToolCategory {
        astra_tools::ToolCategory::Filesystem
    }
    fn risk(&self) -> astra_tools::ToolRisk {
        astra_tools::ToolRisk::Low
    }
    async fn call(&self, _args: Value, _ctx: &ToolContext) -> Result<ToolOutput> {
        panic!("boom: {}", self.name);
    }
}

// ===== Convenience constructors =====

pub fn user_msg(text: &str) -> ChatMessage {
    ChatMessage {
        role: Role::User,
        content: vec![MessageContent::text(text)],
    }
}

/// One-turn plain-text delta script
pub fn text_turn(text: &str) -> Vec<Delta> {
    vec![Delta::Text {
        text: text.to_string(),
    }]
}

/// One-turn tool-call delta script (fixed argument path=a.txt, satisfying the schema's required)
pub fn tool_call_delta(id: &str, name: &str) -> Delta {
    Delta::ToolCalls {
        calls: vec![ToolCall {
            id: id.to_string(),
            call_id: None,
            name: name.to_string(),
            arguments: serde_json::json!({"path": "a.txt"}),
        }],
    }
}

pub fn text_config(session: &str, system: &str, policy: ToolPolicy) -> RunConfig {
    let mut config = RunConfig::new(session, system);
    config.policy = policy;
    config
}

/// Runs execute once and synchronously collects all events (capacity is large
/// enough that the channel never deadlocks from unconsumed events)
pub async fn run_execute(
    backend: Arc<dyn ModelBackend>,
    registry: ToolRegistry,
    config: RunConfig,
    project_root: Option<PathBuf>,
    bridge: Arc<dyn PermissionBridge>,
    messages: Vec<ChatMessage>,
) -> (Result<Vec<ChatMessage>>, Vec<Envelope>) {
    run_execute_with_cancel(
        backend,
        registry,
        config,
        project_root,
        bridge,
        messages,
        CancellationToken::new(),
    )
    .await
}

pub async fn run_execute_with_cancel(
    backend: Arc<dyn ModelBackend>,
    registry: ToolRegistry,
    config: RunConfig,
    project_root: Option<PathBuf>,
    bridge: Arc<dyn PermissionBridge>,
    messages: Vec<ChatMessage>,
    cancel: CancellationToken,
) -> (Result<Vec<ChatMessage>>, Vec<Envelope>) {
    let (tx, mut rx) = mpsc::channel(4096);
    let result = execute(
        backend,
        registry,
        config,
        project_root,
        bridge,
        messages,
        tx,
        cancel,
    )
    .await;
    let mut events = Vec::new();
    while let Some(env) = rx.recv().await {
        events.push(env);
    }
    (result, events)
}

// ===== Assertion helpers =====

pub fn assert_sequence_contiguous(envelopes: &[Envelope]) {
    assert!(!envelopes.is_empty(), "events must not be empty");
    for (i, env) in envelopes.iter().enumerate() {
        assert_eq!(
            env.sequence as usize,
            i + 1,
            "sequence must increment contiguously from 1; event {i} was actually {}",
            env.sequence
        );
    }
}

/// Waits until the condition holds (polls every 10ms, panics on timeout)
pub async fn wait_until(mut cond: impl FnMut() -> bool, what: &str) {
    for _ in 0..300 {
        if cond() {
            return;
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    panic!("timed out waiting: {what}");
}

/// Explicit alias for AutoBridge — clearer semantics in tests
pub fn allow_bridge() -> Arc<dyn PermissionBridge> {
    Arc::new(AutoBridge(Decision::Allow))
}

pub fn deny_bridge() -> Arc<dyn PermissionBridge> {
    Arc::new(AutoBridge(Decision::Deny))
}
