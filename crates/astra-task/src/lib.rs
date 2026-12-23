//! # astra-task
//!
//! Unified async task runtime for Astra: start / track / retrieve / cancel work that
//! does not fit in one synchronous tools/call.
//!
//! Backends: `local` (in-process fake, tests), `shell` (shell-background
//! semantics, astra-tools), `mcp` (SEP-2663, astra-mcp), and `generation`.
//!
//! Core discipline: **Run never suspends** (D1). Task start returns a normal
//! bounded result containing the `task_id`; resumption happens at the Thread
//! level when a completion notification triggers a new Run. The Agent Loop,
//! Run state machine, Checkpoint and Permission Engine are untouched.
//!
//! v1.1 contract additions:
//! - [`TaskSource::Generation`] with session attribution and a persistent
//!   request reference; `Task::run_id` is trace-only.
//! - [`TaskStatus::SubmissionUnknown`] / [`TaskStatus::Cancelling`] — an
//!   ambiguous submission never collapses into `Failed`, and a requested
//!   cancel stays visible until the provider confirms.
//! - [`TaskResult::artifacts`] — ordered generation outputs as asset
//!   references; text summaries are bounded, references are not affected.
//! - Remote completion ≠ local availability: artifacts must be reliably
//!   stored (via the host-injected [`AssetStore`]) before a generation task
//!   reports `Completed`; download retries never resubmit.

pub mod backend;
pub mod generation_backend;
pub mod local_backend;
pub mod manager;
pub mod store;
pub mod task;

pub use backend::{CancelOutcome, StartOutcome, TaskBackend};
pub use generation_backend::{AssetStore, GenerationTaskBackend};
pub use local_backend::LocalBackend;
pub use manager::{
    StartRequest, TaskManager, TaskRecord, TaskView, DEFAULT_MAX_TASKS, DEFAULT_MAX_TERMINAL_CACHE,
};
pub use store::{parse_numeric_task_id, RestoreSnapshot, TaskStore};
pub use task::{
    scope_visible, ScopeHandle, Task, TaskHandle, TaskId, TaskResult, TaskSource, TaskStatus,
    MAX_RESULT_BYTES,
};

#[cfg(test)]
#[path = "generation_backend_tests.rs"]
mod generation_backend_tests;
