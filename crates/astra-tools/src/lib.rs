//! # astra-tools
//!
//! Tool system: `AgentTool` trait, type-erased `ToolRegistry`, runtime
//! `ToolContext` (permission bridge + cancellation token + project root) and
//! the built-in tool implementations (filesystem / shell / network / document
//! / skill / ask-user). Tool errors go back to the model as strings so it can
//! self-recover; the run loop also emits structured failure events.

pub mod ask_tool;
pub mod change_tracking;
pub mod diff;
pub mod doc_tools;
pub mod file_state;
pub mod fs_basic;
pub mod fs_outline;
pub mod fs_tools;
pub mod generation_tools;
pub mod host_tools;
mod image_read;
pub mod manifest;
pub mod net_tools;
mod path_input;
pub mod plan_tools;
pub mod shell_background;
pub mod shell_tool;
pub mod skill_tools;
pub mod task_backend;
pub mod task_tools;
pub mod tool;

pub use change_tracking::ChangeTracker;
pub use file_state::FileStateCache;
pub use host_tools::{register as register_host_status_tool, HostStatusProvider};
pub use manifest::{ToolCategory, ToolManifest, ToolRisk};
pub use plan_tools::{PlanTracker, UpdatePlanTool};
pub use task_backend::ShellTaskBackend;
pub use task_tools::register as register_task_tools;
pub use tool::{
    AgentTool, Artifact, ArtifactKind, ToolCall, ToolContext, ToolDefinition, ToolOutput,
    ToolRegistry,
};
