//! # astra-error
//!
//! Unified error type shared by every astra agent runtime crate.
//! All fallible operations propagate errors upward via this enum — no silent drops.

use thiserror::Error;

/// `Clone` is required by the per-Run outcome watch (`RunHandle::outcome`);
/// every variant carries only owned `String` / numeric data, so deriving is
/// safe and lossless.
#[derive(Debug, Clone, Error)]
pub enum Error {
    #[error("model request failed: {0}")]
    Model(String),

    #[error("stream cancelled")]
    Cancelled,

    #[error("tool '{tool}' failed: {message}")]
    Tool { tool: String, message: String },

    #[error("permission denied: {message}")]
    PermissionDenied { message: String },

    #[error("resource not found: {0}")]
    NotFound(String),

    #[error("storage failure: {0}")]
    Storage(String),

    #[error("configuration error: {0}")]
    Config(String),

    #[error("path outside allowed roots: {0}")]
    PathEscape(String),

    #[error("run timed out (budget {budget_secs}s)")]
    BudgetExceeded { budget_secs: u64 },

    #[error("run deadline exceeded (max runtime {max_runtime_secs}s)")]
    RunDeadlineExceeded { max_runtime_secs: u64 },

    #[error(
        "reached max turns ({max_turns}); task incomplete — raise the turn budget or split the task and retry"
    )]
    MaxTurnsExceeded { max_turns: u32 },

    #[error(
        "reached max tool calls ({max_tool_calls}); task incomplete — split it into smaller tasks and retry"
    )]
    MaxToolCallsExceeded { max_tool_calls: u32 },

    #[error("context compaction failed: {0}")]
    CompactionFailed(String),

    #[error("{0}")]
    Other(String),
}

impl Error {
    /// Convenience constructor for tool errors (shared by tool modules).
    pub fn tool(tool: &str, message: impl Into<String>) -> Self {
        Error::Tool {
            tool: tool.into(),
            message: message.into(),
        }
    }
}

pub type Result<T> = std::result::Result<T, Error>;
