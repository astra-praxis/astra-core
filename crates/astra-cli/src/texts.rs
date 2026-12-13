//! Host-only copy; runtime/model copy remains in the existing TextPack.

pub const EMPTY_ARGUMENT: &str = "Arguments must not be empty";
pub const MISSING_MODEL: &str = "Please configure [model] in the config file";
pub const MISSING_CONFIG: &str = "The specified config file does not exist or is not a file";
pub const INVALID_WORKSPACE: &str = "The workspace directory does not exist or is not a directory";
pub const RESUME_REQUIRES_STORE: &str =
    "Resuming a session requires a SQLite store to be configured";
pub const INPUT_CLOSED: &str = "Input is unavailable or closed";
pub const QUESTION_REFUSED: &str = "Interactive mode unavailable; question refused";
pub const INVALID_ANSWER: &str = "Invalid answer; question cancelled";
pub const CHAT_PROMPT: &str = "you> ";
pub const CONFIRM_PROMPT: &str = "Allow this operation? [y/N] ";
pub const QUESTION_PROMPT: &str = "Answer (option number or free-form text) > ";
pub const THREAD_LABEL: &str = "Thread ID (does not mean this turn was saved)";
pub const CANCEL_DRAIN: &str = "Cancellation requested; draining event stream…";
pub const DRAIN_TIMEOUT: &str =
    "Drain timed out; task/persistence finalization may not have completed";
pub const MISSING_TERMINAL: &str = "Event stream closed without a terminal event";
pub const FAILED: &str = "Run failed";
pub const DENIED: &str = "Authorization denied for this operation";
pub const PROGRESS: &str = "Progress";
pub const TOOL: &str = "Tool";
pub const ARTIFACT: &str = "Artifact";
pub const CANCELLED: &str = "Run cancelled";
pub const CHECKPOINT_REQUIRES_STORE: &str =
    "Checkpoint operations require a SQLite store to be configured";
pub const CHECKPOINT_MARKED: &str = "Checkpoint created";
pub const CHECKPOINT_RESTORED: &str = "Checkpoint restored";
pub const NO_CHECKPOINTS: &str = "(no checkpoints)";
pub const THREAD_SEQ_LABEL: &str = "Conversation rewound to seq";
pub const WORKSPACE_LABEL: &str = "Workspace";
pub const WORKSPACE_NONE: &str = "no snapshot";
pub const WORKSPACE_RESTORED: &str = "restored";
pub const WORKSPACE_SKIPPED: &str = "skipped";
pub const COMPACTION: &str = "Context compacted";
pub const USAGE_LABEL: &str = "Usage";
pub const PLAN_LABEL: &str = "Plan";
pub const PLAN_DONE: &str = "(all done)";
pub const MCP_SERVER_FAILED: &str = "Failed to load MCP server (continuing in degraded mode)";
pub const MCP_REQUIRED_FAILED: &str = "Failed to load MCP server marked as required; cannot start";
pub const MCP_TOOLS_DROPPED: &str = "MCP tools dropped (schema validation failed)";

/// Escape terminal controls in untrusted metadata, never execute ANSI sequences.
pub fn safe(value: &str) -> String {
    value
        .chars()
        .flat_map(|c| {
            if c.is_control() {
                c.escape_default().collect::<Vec<_>>()
            } else {
                vec![c]
            }
        })
        .collect()
}
