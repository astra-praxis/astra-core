//! # astra-runtime
//!
//! Core runtime of the astra agent: the custom agent loop (`run`) and the
//! long-lived session layer (`thread`). Layer crates are re-exported here
//! under their historical module names so downstream hosts keep their
//! import paths unchanged.
//!
//! Layering (dependency direction, bottom → top):
//! `astra-error` → `astra-events` (pure protocol) / `astra-model` /
//! `astra-permission` → `astra-skill` → `astra-tools` → `astra-runtime` (this crate).
//!
//! Design references: `build-agent-runtime` skill (Zed agent source study).

pub mod artifact_registry;
#[cfg(any(test, feature = "test-suite"))]
#[doc(hidden)]
pub mod artifact_registry_suite;
pub mod checkpoint;
pub mod checkpoint_runtime;
#[cfg(any(test, feature = "test-suite"))]
#[doc(hidden)]
pub mod checkpoint_store_suite;
mod context_compaction;
mod context_view;
pub mod credential;
pub mod execution_record;
pub mod memory;
pub mod outcome;
pub mod prelude;
mod project_rules;
pub mod run;
pub mod runtime;
pub mod session_hub;
pub mod subagent;
pub mod subagent_batch;
pub mod thread;
pub mod thread_store;

#[cfg(any(test, feature = "test-suite"))]
#[doc(hidden)]
pub mod thread_store_suite;

#[cfg(test)]
pub(crate) mod test_support;

#[cfg(test)]
mod subagent_tests;

// ===== Layer crate re-exports (historical module paths) =====

pub use astra_error as error;
pub use astra_error::{Error, Result};

pub use astra_events as events;
pub use astra_events::{Envelope, Plan, PlanStep, PlanStepState, RunEvent, RunStatus, Sequence};

pub use astra_model as model;
pub use astra_model::openai_sse;
pub use astra_model::{
    ChatMessage, Delta, MessageContent, ModelBackend, ModelCapability, ModelRequest, RigBackend,
    Role, ThinkingConfig, TokenUsage,
};

pub use astra_permission as permissions;
pub use astra_permission::texts;
pub use astra_permission::texts::{SharedTextPack, TextPack};
pub use astra_permission::{
    decide, ensure_within_root, ensure_within_root_with, strict_readonly_shell, validate_args,
    validate_args_with, AutoBridge, Decision, PermissionBridge, PermissionCorrelation,
    PermissionOrigin, PermissionPrecheck, PermissionRequest, ReadOnlyShellPrecheck, ToolPolicy,
};

pub use astra_tools::ask_tool::{AskUserTool, AutoAnswerBridge, UserQuestionBridge};
pub use astra_tools::diff::{line_diff, LineDiff};
pub use astra_tools::file_state::FileStateCache;
pub use astra_tools::host_tools::{register as register_host_status_tool, HostStatusProvider};
pub use astra_tools::manifest::{ToolCategory, ToolManifest, ToolRisk};
pub use astra_tools::net_tools::{FetchTool, SearchResult, WebSearchTool};
pub use astra_tools::plan_tools::{PlanTracker, UpdatePlanTool};
pub use astra_tools::tool::{
    AgentTool, Artifact, ArtifactKind, ToolCall, ToolContext, ToolDefinition, ToolOutput,
    ToolRegistry,
};
pub use astra_tools::ChangeTracker;
pub use astra_tools::ShellTaskBackend;
pub use astra_tools::{
    ask_tool, change_tracking, diff, file_state, fs_basic, fs_tools, generation_tools, host_tools,
    manifest, net_tools, plan_tools, shell_background, shell_tool, skill_tools, task_backend,
    task_tools, tool,
};

pub use astra_task as task;
pub use astra_task::{
    ScopeHandle, Task, TaskBackend, TaskHandle, TaskId, TaskManager, TaskRecord, TaskResult,
    TaskSource, TaskStatus, TaskStore, TaskView,
};

pub use astra_skill as skill;
pub use astra_skill::{Skill, SkillRegistry};

// ===== Runtime =====

pub use artifact_registry::{
    ArtifactRecord, ArtifactRegistry, ArtifactStatus, InMemoryArtifactRegistry,
};
pub use checkpoint::{
    generate_checkpoint_id, CheckpointArtifactRef, CheckpointId, CheckpointKind, CheckpointRecord,
    CheckpointState, CheckpointStore, InMemoryCheckpointStore, WorkspaceCheckpoint,
    WorkspaceSnapshot,
};
pub use checkpoint_runtime::{ArtifactReconcileEntry, ArtifactReconcileStatus, RestoreReport};
pub use execution_record::{
    ExecutionRecorder, InMemoryExecutionRecorder, RunRecord, RunRecordOutcome, ToolCallRecord,
};
pub use memory::{MemoryEntry, MemoryProvider, MemoryScope};
pub use outcome::{BudgetLimit, CancelReason, RunOutcome};
pub use run::{
    execute, RunConfig, RunEventStream, RunHandle, DEFAULT_AUTO_COMPACT_TOKENS,
    DEFAULT_MAX_TOOL_CALLS, DEFAULT_MAX_TURNS, EVENT_CHANNEL_CAPACITY,
};
pub use runtime::{AgentRuntime, AgentRuntimeBuilder, RuntimeShutdown};
pub use session_hub::{
    ApprovalDecision, HubDefaults, HubEnvelope, HubEvent, HubFilter, HubSession, HubSubscription,
    QueueItem, SessionAllowList, SessionAllowPrecheck, SessionAllowScope, SessionHub,
    SessionSummary, SubmitOutcome, Ticket, TicketKind, TicketOutcome, TicketResolution,
};
pub use thread::{Thread, ThreadConfig, ThreadState};
pub use thread_store::{
    InMemoryThreadStore, MessageRecord, ThreadId, ThreadQuery, ThreadRecord, ThreadStore,
    UnixMillis,
};
