//! Tool layer: the `AgentTool` trait and the runtime context.
//!
//! Design notes (aligned with the skill docs):
//! - Tools control their own execution; if extra permission is needed, they
//!   suspend via `ToolContext::request_permission` and wait (the
//!   `PermissionBridge` is implemented by the host layer; cancellation takes
//!   priority)
//! - `definition` is a pure-data JSON schema used by the backend to assemble
//!   the `tools` argument
//! - Tool errors are returned to the model as strings (verified in practice:
//!   rig/compatible services let the model self-recover), while the run loop
//!   also emits structured failure events
//!
//! The model-side protocol types `ToolDefinition` / `ToolCall` live in
//! astra-model::tool_call; they are re-exported here to keep existing paths
//! unchanged.

use astra_error::Result;
use astra_permission::{PermissionBridge, PermissionRequest};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::sync::Arc;
use tokio_util::sync::CancellationToken;

pub use astra_events::{Artifact, ArtifactKind, Decision};
pub use astra_model::{ToolCall, ToolDefinition};

/// Output of a tool execution: stored in structured form (not just rendered
/// text); artifact files are listed separately for frontend display and
/// re-rendering.
/// (The data shape is defined in astra-events; re-exported here to keep the
/// path unchanged)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolOutput {
    pub content: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub artifacts: Vec<Artifact>,
    /// Inline normalized images; excluded from event summaries and artifact metadata.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<astra_model::ImageContent>,
}

impl From<String> for ToolOutput {
    fn from(content: String) -> Self {
        Self {
            content,
            artifacts: vec![],
            images: vec![],
        }
    }
}

impl ToolOutput {
    pub fn with_image(content: impl Into<String>, image: astra_model::ImageContent) -> Self {
        Self {
            content: content.into(),
            artifacts: vec![],
            images: vec![image],
        }
    }

    pub fn with_artifacts(content: impl Into<String>, artifacts: Vec<Artifact>) -> Self {
        Self {
            content: content.into(),
            artifacts,
            images: vec![],
        }
    }
}

/// Tool execution context: permission bridge + cancellation signal + project root.
/// Tool execution context. Cheap to clone (Arc/token fields); `execute`
/// clones it per isolated tool task so a panic cannot kill the run loop.
#[derive(Clone)]
pub struct ToolContext {
    /// Project root directory (None = pure chat mode, no project bound)
    pub project_root: Option<std::path::PathBuf>,
    /// Runtime approval bridge: implemented by the host layer (Tauri) — sends
    /// events to the frontend and waits for the decision via a oneshot
    pub bridge: Arc<dyn PermissionBridge>,
    /// Cancellation token: long-running operations inside tools should listen
    /// to this signal (e.g. to terminate child processes)
    pub cancelled: CancellationToken,
    /// Whole-run wall-clock deadline (None = unlimited). Long-running tools
    /// can consult [`remaining_time`](Self::remaining_time) to respect the
    /// shared Run budget; the runtime also enforces it externally.
    pub deadline: Option<tokio::time::Instant>,
    /// Id of the Run this tool call executes in (None = standalone/test
    /// construction). Identifies the currently executing Run — not a Thread
    /// or Session id. Orchestration tools (e.g. `delegate_task`) use it as
    /// the parent linkage; child Runs mint their own id via RunConfig.
    pub run_id: Option<String>,
    /// Id of the specific tool call this context was cloned for (None on the
    /// Run-level context; stamped per call by the run loop before dispatch).
    /// Orchestration tools report it back (e.g. `ChildActivity
    /// .parent_tool_call_id`) so hosts can correlate child work with the
    /// exact originating conversation card — never via session matching.
    pub tool_call_id: Option<String>,
}

impl ToolContext {
    /// Remaining time before the run deadline (None = no deadline).
    /// Zero/negative remaining maps to None — an expired deadline is reported
    /// through [`is_expired`](Self::is_expired), not as a zero duration.
    pub fn remaining_time(&self) -> Option<std::time::Duration> {
        self.deadline
            .and_then(|d| d.checked_duration_since(tokio::time::Instant::now()))
    }

    /// Whether the run deadline has passed.
    pub fn is_expired(&self) -> bool {
        self.deadline
            .is_some_and(|d| tokio::time::Instant::now() >= d)
    }

    /// Request permission mid-execution (supplementary authorization for
    /// Confirm-class tools).
    /// Cancellation takes priority: if the run is cancelled, returns Deny
    /// immediately and the request the host received is cancelled (bridge
    /// implementors should also listen to `cancelled`, or check before
    /// deciding).
    pub async fn request_permission(&self, tool_name: &str, summary: String) -> Decision {
        let req = PermissionRequest {
            tool_call_id: String::new(),
            tool_name: tool_name.to_string(),
            summary,
            arguments: serde_json::Value::Null,
            origin: astra_permission::PermissionOrigin::InTool,
            correlation: astra_permission::PermissionCorrelation {
                run_id: self.run_id.clone(),
                parent_run_id: None,
                parent_tool_call_id: self.tool_call_id.clone(),
            },
        };
        tokio::select! {
            _ = self.cancelled.cancelled() => Decision::Deny,
            decision = self.bridge.request(req) => decision,
        }
    }
}

use crate::manifest::{ToolCategory, ToolManifest, ToolRisk};

/// Agent tool trait. Implementations go into the registry as Box<dyn AgentTool>.
#[async_trait]
pub trait AgentTool: Send + Sync {
    fn name(&self) -> &str;
    fn description(&self) -> &str;
    /// JSON Schema (declarative registration: the parameter contract is
    /// obvious at a glance and unit-testable)
    fn parameters_schema(&self) -> Value;
    /// Primary side-effect surface
    fn category(&self) -> ToolCategory;
    /// Declared risk level
    fn risk(&self) -> ToolRisk;
    /// Execute. Error messages are returned to the model; implementations
    /// must ensure paths/arguments are validated.
    async fn call(&self, args: Value, ctx: &ToolContext) -> Result<ToolOutput>;
}

/// Type-erased registry
#[derive(Default, Clone)]
pub struct ToolRegistry {
    tools: Vec<Arc<dyn AgentTool>>,
}

impl ToolRegistry {
    pub fn new() -> Self {
        Self::default()
    }

    /// Register a tool. Duplicate names are ignored with a warning — the
    /// first registration wins (G-1). This keeps the
    /// builder API host-compatible while guaranteeing `definitions` never
    /// sends duplicate tool schemas to the model. An SDK-style
    /// `try_register -> Result` can be added when a consumer exists.
    pub fn register(mut self, tool: impl AgentTool + 'static) -> Self {
        let name = tool.name().to_string();
        if self.tools.iter().any(|t| t.name() == name) {
            tracing::warn!(
                tool = %name,
                "duplicate tool registration ignored; first registration wins"
            );
            return self;
        }
        self.tools.push(Arc::new(tool));
        self
    }

    /// Register an already-shared tool (e.g. MCP adapters that are also held
    /// by the manager snapshot). Same duplicate semantics as [`register`]
    /// (G-1): first registration wins, duplicates are ignored with a warning.
    pub fn register_arc(mut self, tool: Arc<dyn AgentTool>) -> Self {
        let name = tool.name().to_string();
        if self.tools.iter().any(|t| t.name() == name) {
            tracing::warn!(
                tool = %name,
                "duplicate tool registration ignored; first registration wins"
            );
            return self;
        }
        self.tools.push(tool);
        self
    }

    pub fn get(&self, name: &str) -> Option<Arc<dyn AgentTool>> {
        self.tools.iter().find(|t| t.name() == name).cloned()
    }

    /// Remove a tool by name (Agent Profile support: hosts may hide tools
    /// from the model for a given profile). Returns true when a tool was
    /// removed; removing an unknown name is a no-op.
    pub fn unregister(&mut self, name: &str) -> bool {
        let before = self.tools.len();
        self.tools.retain(|t| t.name() != name);
        let removed = self.tools.len() != before;
        if removed {
            tracing::info!(tool = %name, "tool unregistered by host");
        }
        removed
    }

    pub fn definitions(&self) -> Vec<ToolDefinition> {
        self.tools
            .iter()
            .map(|t| ToolDefinition {
                name: t.name().to_string(),
                description: t.description().to_string(),
                parameters: t.parameters_schema(),
            })
            .collect()
    }

    /// Export declarative metadata in the same order as `definitions`.
    /// Hosts consume this for tool panels / UI;
    /// it never feeds the permission decision chain.
    pub fn manifests(&self) -> Vec<ToolManifest> {
        self.tools
            .iter()
            .map(|t| ToolManifest {
                name: t.name().to_string(),
                description: t.description().to_string(),
                category: t.category(),
                risk: t.risk(),
                parameters: t.parameters_schema(),
            })
            .collect()
    }

    pub fn names(&self) -> Vec<String> {
        self.tools.iter().map(|t| t.name().to_string()).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use astra_permission::{AutoBridge, Decision, PermissionRequest};
    use std::time::Duration;
    use tokio_util::sync::CancellationToken;

    // ===== Permission bridges (inlined from astra-core test_support: only
    // needed by this module's tests) =====

    /// Returns a fixed decision after a delay (tests cancellation priority)
    struct SleepingBridge {
        millis: u64,
        decision: Decision,
    }

    impl SleepingBridge {
        fn new(millis: u64, decision: Decision) -> Self {
            Self { millis, decision }
        }
    }

    #[async_trait]
    impl PermissionBridge for SleepingBridge {
        async fn request(&self, _req: PermissionRequest) -> Decision {
            tokio::time::sleep(Duration::from_millis(self.millis)).await;
            self.decision
        }
    }

    /// A bridge that never returns (tests that with an already-cancelled
    /// token, select! can only take the cancel branch)
    struct PendingBridge;

    #[async_trait]
    impl PermissionBridge for PendingBridge {
        async fn request(&self, _req: PermissionRequest) -> Decision {
            std::future::pending().await
        }
    }

    struct StubTool {
        name: &'static str,
        schema: Value,
    }

    #[async_trait]
    impl AgentTool for StubTool {
        fn name(&self) -> &str {
            self.name
        }
        fn description(&self) -> &str {
            "stub"
        }
        fn parameters_schema(&self) -> Value {
            self.schema.clone()
        }
        fn category(&self) -> ToolCategory {
            ToolCategory::Filesystem
        }
        fn risk(&self) -> ToolRisk {
            ToolRisk::Low
        }
        async fn call(&self, _args: Value, _ctx: &ToolContext) -> Result<ToolOutput> {
            Ok(ToolOutput::from(String::from("ok")))
        }
    }

    fn ctx(
        bridge: Arc<dyn astra_permission::PermissionBridge>,
        token: CancellationToken,
    ) -> ToolContext {
        ToolContext {
            project_root: None,
            bridge,
            cancelled: token,

            deadline: None,
            run_id: None,
            tool_call_id: None,
        }
    }

    // ===== ToolRegistry =====

    #[test]
    fn registry_register_get_definitions_names() {
        let registry = ToolRegistry::new()
            .register(StubTool {
                name: "read_file",
                schema: serde_json::json!({"type": "object"}),
            })
            .register(StubTool {
                name: "write_file",
                schema: serde_json::json!({"type": "object", "required": ["path"]}),
            });

        assert!(registry.get("read_file").is_some());
        assert!(registry.get("missing").is_none());
        assert_eq!(registry.names(), vec!["read_file", "write_file"]);

        let defs = registry.definitions();
        assert_eq!(defs.len(), 2);
        assert_eq!(defs[0].name, "read_file");
        assert_eq!(defs[1].parameters["required"], serde_json::json!(["path"]));
    }

    #[test]
    fn registry_empty_has_no_definitions() {
        let registry = ToolRegistry::new();
        assert!(registry.get("read_file").is_none());
        assert!(registry.names().is_empty());
        assert!(registry.definitions().is_empty());
    }

    #[test]
    fn registry_unregister_removes_only_named_tool() {
        let mut registry = ToolRegistry::new()
            .register(StubTool {
                name: "read_file",
                schema: Value::Null,
            })
            .register(StubTool {
                name: "write_file",
                schema: Value::Null,
            });
        assert!(registry.unregister("read_file"));
        assert!(registry.get("read_file").is_none());
        assert_eq!(registry.names(), vec!["write_file".to_string()]);
        // removing an unknown name is a no-op
        assert!(!registry.unregister("read_file"));
        assert_eq!(registry.names().len(), 1);
    }

    #[test]
    fn registry_get_returns_shared_arc() {
        let registry = ToolRegistry::new().register(StubTool {
            name: "t",
            schema: Value::Null,
        });
        let a = registry.get("t").unwrap();
        let b = registry.get("t").unwrap();
        assert!(
            Arc::ptr_eq(&a, &b),
            "the same tool should return the same Arc instance"
        );
    }

    #[test]
    fn registry_duplicate_registration_first_wins() {
        // G-1: duplicate registration ignores the later one and warns
        // (first-wins), guaranteeing definitions never sends duplicate
        // schemas to the model
        let registry = ToolRegistry::new()
            .register(StubTool {
                name: "dup",
                schema: serde_json::json!({"type": "object", "required": ["first"]}),
            })
            .register(StubTool {
                name: "dup",
                schema: serde_json::json!({"type": "object", "required": ["second"]}),
            });

        assert_eq!(registry.names(), vec!["dup"], "no duplicate entries");
        let defs = registry.definitions();
        assert_eq!(defs.len(), 1);
        // First registration wins: the schema is the first one
        assert_eq!(defs[0].parameters["required"], serde_json::json!(["first"]));

        // The later registration does not displace the first one's Arc instance
        let a = registry.get("dup").unwrap();
        let b = registry.get("dup").unwrap();
        assert!(Arc::ptr_eq(&a, &b));
    }

    // ===== ToolOutput serde =====

    #[test]
    fn tool_output_from_string_has_no_artifacts_field() {
        let output = ToolOutput::from("内容".to_string());
        let v = serde_json::to_value(&output).unwrap();
        assert_eq!(v["content"], "内容");
        assert!(
            v.get("artifacts").is_none(),
            "empty artifacts should be omitted"
        );
    }

    #[test]
    fn tool_output_artifacts_roundtrip() {
        let output = ToolOutput::with_artifacts(
            "written",
            vec![Artifact {
                id: "art_1".into(),
                kind: ArtifactKind::FileChange,
                location: "out/a.md".into(),
                metadata: serde_json::json!({"mode": "create", "bytes": 42}),
                preview: None,
            }],
        );
        let json = serde_json::to_string(&output).unwrap();
        let back: ToolOutput = serde_json::from_str(&json).unwrap();
        assert_eq!(back.artifacts[0].id, "art_1");
        assert_eq!(back.artifacts[0].location, "out/a.md");
        assert_eq!(back.artifacts[0].kind, ArtifactKind::FileChange);
        assert_eq!(back.artifacts[0].metadata["mode"], "create");
    }

    #[test]
    fn artifact_kind_serializes_snake_case() {
        let v = serde_json::to_value(ArtifactKind::FileChange).unwrap();
        assert_eq!(v, "file_change");
    }

    #[test]
    fn artifact_new_generates_unique_ids() {
        let a = Artifact::new(ArtifactKind::Document, "out/a.md");
        let b = Artifact::new(ArtifactKind::Document, "out/b.md");
        assert_ne!(a.id, b.id, "ids must be process-unique");
        assert!(a.id.starts_with("art_"));
        assert_eq!(a.location, "out/a.md");
        assert!(a.metadata.is_null());
        assert!(a.preview.is_none());
    }

    #[test]
    fn artifact_builder_sets_metadata_and_preview() {
        let a = Artifact::new(ArtifactKind::FileChange, "src/main.rs")
            .with_metadata(serde_json::json!({"insertions": 20, "deletions": 5}))
            .with_preview("- old\n+ new");
        assert_eq!(a.metadata["insertions"], 20);
        assert_eq!(a.preview.as_deref(), Some("- old\n+ new"));
    }

    // ===== ToolContext::request_permission =====

    #[tokio::test]
    async fn request_permission_returns_bridge_decision() {
        let token = CancellationToken::new();
        let context = ctx(Arc::new(AutoBridge(Decision::Allow)), token.clone());
        let d = context
            .request_permission("write_file", "写入 a.txt".into())
            .await;
        assert_eq!(d, Decision::Allow);

        let context = ctx(Arc::new(AutoBridge(Decision::Deny)), token);
        let d = context
            .request_permission("write_file", "写入 a.txt".into())
            .await;
        assert_eq!(d, Decision::Deny);
    }

    #[tokio::test]
    async fn request_permission_cancelled_first_is_deny_without_calling_bridge() {
        // Token already cancelled + bridge never returns: select! can only take
        // the cancel branch → Deny, and the bridge is not called
        let token = CancellationToken::new();
        token.cancel();
        let bridge = Arc::new(PendingBridge);
        let context = ctx(bridge, token);
        let d = context.request_permission("write_file", "x".into()).await;
        assert_eq!(d, Decision::Deny);
    }

    #[tokio::test]
    async fn request_permission_cancel_during_pending_beats_slow_bridge() {
        // Bridge returns Allow after 300ms; cancel at 100ms → should Deny
        // immediately (cancellation takes priority)
        let token = CancellationToken::new();
        let bridge = Arc::new(SleepingBridge::new(300, Decision::Allow));
        let context = ctx(bridge.clone(), token.clone());

        let task =
            tokio::spawn(async move { context.request_permission("write_file", "x".into()).await });
        tokio::time::sleep(Duration::from_millis(100)).await;
        token.cancel();

        let started = std::time::Instant::now();
        let d = task.await.unwrap();
        assert_eq!(
            d,
            Decision::Deny,
            "cancellation should beat a pending approval"
        );
        assert!(
            started.elapsed() < Duration::from_millis(250),
            "should return immediately after cancellation instead of waiting 300ms for the bridge"
        );
    }

    #[tokio::test]
    async fn request_permission_slow_bridge_not_cancelled_returns_decision() {
        // Without cancellation, wait for the bridge's final decision
        let token = CancellationToken::new();
        let bridge = Arc::new(SleepingBridge::new(30, Decision::Deny));
        let context = ctx(bridge, token);
        let d = context.request_permission("write_file", "x".into()).await;
        assert_eq!(d, Decision::Deny);
    }

    #[tokio::test]
    async fn tool_call_arguments_roundtrip() {
        // ToolCall is persisted (Phase 4); the serde shape must stay stable
        let call = ToolCall {
            id: "t1".into(),
            call_id: Some("c1".into()),
            name: "write_file".into(),
            arguments: serde_json::json!({"path": "a.txt", "content": "hi"}),
        };
        let json = serde_json::to_string(&call).unwrap();
        let back: ToolCall = serde_json::from_str(&json).unwrap();
        assert_eq!(back.id, "t1");
        assert_eq!(back.call_id.as_deref(), Some("c1"));
        assert_eq!(back.name, "write_file");
    }

    // Suppress unused warnings (PermissionRequest only appears in the bridge signature)
    #[allow(dead_code)]
    fn _touch(_: PermissionRequest) {}
}
