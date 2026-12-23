//! The curated embedder surface: one glob import that covers everything a
//! host needs to embed the agent — build an [`AgentRuntime`], create
//! threads, implement a backend / bridge / tool, consume the event stream
//! and judge terminal outcomes.
//!
//! This module adds nothing new: every item is a re-export of an
//! already-frozen crate-root path. The root paths
//! stay canonical; the prelude exists so SDK users never have to know which
//! layer crate a type lives in.
//!
//! ```ignore
//! use astra_agent::prelude::*;
//! ```

// ===== Runtime =====
pub use crate::outcome::{BudgetLimit, CancelReason, RunOutcome};
pub use crate::run::{RunEventStream, RunHandle};
pub use crate::runtime::{AgentRuntime, AgentRuntimeBuilder, RuntimeShutdown};
pub use crate::session_hub::{ApprovalDecision, HubEvent, HubFilter, SessionHub, Ticket};
pub use crate::thread::{Thread, ThreadConfig, ThreadState};

// ===== Event protocol =====
pub use crate::events::{Envelope, RunEvent};

// ===== Errors =====
pub use crate::error::{Error, Result};

// ===== Model layer (backend contract + real-backend swap target) =====
pub use crate::model::{
    ChatMessage, Delta, DeltaStream, MessageContent, ModelBackend, ModelCapability, ModelRequest,
    RigBackend, Role, ThinkingConfig,
};

// ===== Permission =====
pub use crate::permissions::{
    AutoBridge, Decision, PermissionBridge, PermissionCorrelation, PermissionOrigin,
    PermissionPrecheck, PermissionRequest, ReadOnlyShellPrecheck, RuleProvider, ToolPolicy,
};

// ===== Question bridge =====
pub use crate::ask_tool::{AskUserTool, AutoAnswerBridge, UserQuestionBridge};

// ===== Tools =====
pub use crate::manifest::{ToolCategory, ToolRisk};
pub use crate::tool::{
    AgentTool, Artifact, ArtifactKind, ToolCall, ToolContext, ToolDefinition, ToolOutput,
    ToolRegistry,
};

// ===== Persistence =====
pub use crate::thread_store::{
    InMemoryThreadStore, MessageRecord, ThreadId, ThreadQuery, ThreadRecord, ThreadStore,
};

// ===== Memory / Skill =====
pub use crate::memory::MemoryProvider;
pub use crate::skill::{Skill, SkillRegistry};

#[cfg(test)]
mod tests {
    /// Compile-time guarantee: the prelude alone is sufficient to write a
    /// complete host — runtime, custom tool, backend, bridge, store, event
    /// consumption and outcome handling — with no other import path.
    #[allow(unused_imports)]
    use super::*;

    #[test]
    fn prelude_covers_the_embedder_surface() {
        // Name every prelude item so a removed re-export breaks this test.
        let _: Option<AgentRuntime> = None;
        let _: Option<AgentRuntimeBuilder> = None;
        let _: Option<Box<dyn RuntimeShutdown>> = None;
        let _: Option<SessionHub> = None;
        let _: Option<ApprovalDecision> = None;
        let _: Option<HubEvent> = None;
        let _: Option<HubFilter> = None;
        let _: Option<Ticket> = None;
        let _: Option<Thread> = None;
        let _: Option<ThreadConfig> = None;
        let _: Option<ThreadState> = None;
        let _: Option<RunHandle> = None;
        let _: Option<RunEventStream> = None;
        let _: Option<RunOutcome> = None;
        let _: Option<CancelReason> = None;
        let _: Option<BudgetLimit> = None;
        let _: Option<Envelope> = None;
        let _: Option<RunEvent> = None;
        let _: Option<Error> = None;
        let _: Option<Result<()>> = None;
        let _: Option<Box<dyn ModelBackend>> = None;
        let _: Option<ModelCapability> = None;
        let _: Option<ModelRequest> = None;
        let _: Option<DeltaStream> = None;
        let _: Option<Delta> = None;
        let _: Option<ChatMessage> = None;
        let _: Option<MessageContent> = None;
        let _: Option<Role> = None;
        let _: Option<ThinkingConfig> = None;
        let _: Option<RigBackend> = None;
        let _: Option<Box<dyn PermissionBridge>> = None;
        let _: Option<PermissionRequest> = None;
        let _: Option<Decision> = None;
        let _: Option<ToolPolicy> = None;
        let _: Option<AutoBridge> = None;
        let _: Option<Box<dyn RuleProvider>> = None;
        let _: Option<Box<dyn PermissionPrecheck>> = None;
        let _: Option<ReadOnlyShellPrecheck> = None;
        let _: Option<AskUserTool> = None;
        let _: Option<AutoAnswerBridge> = None;
        let _: Option<Box<dyn UserQuestionBridge>> = None;
        let _: Option<Box<dyn AgentTool>> = None;
        let _: Option<ToolCall> = None;
        let _: Option<ToolContext> = None;
        let _: Option<ToolDefinition> = None;
        let _: Option<ToolOutput> = None;
        let _: Option<ToolRegistry> = None;
        let _: Option<ToolCategory> = None;
        let _: Option<ToolRisk> = None;
        let _: Option<Artifact> = None;
        let _: Option<ArtifactKind> = None;
        let _: Option<InMemoryThreadStore> = None;
        let _: Option<MessageRecord> = None;
        let _: Option<ThreadId> = None;
        let _: Option<ThreadQuery> = None;
        let _: Option<ThreadRecord> = None;
        let _: Option<Box<dyn ThreadStore>> = None;
        let _: Option<Box<dyn MemoryProvider>> = None;
        let _: Option<Skill> = None;
        let _: Option<SkillRegistry> = None;
    }
}
