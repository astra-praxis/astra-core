//! Structured process errors: "not found" (with the searched locations) is
//! distinct from "spawn/exec failed" — they demand different user actions.

use thiserror::Error;

#[derive(Debug, Error)]
pub enum ProcessError {
    /// The program name could not be resolved anywhere. `searched` summarizes
    /// the scope probed so the message says what was checked instead of
    /// asserting the program is not installed.
    #[error("program `{program}` not found (searched: {searched})")]
    NotFound { program: String, searched: String },
    /// The spawn itself failed (binary vanished after resolution, permission
    /// denied, exec format error, …).
    #[error("failed to spawn `{program}`: {source}")]
    Spawn {
        program: String,
        #[source]
        source: std::io::Error,
    },
    /// No usable shell for agent command execution (Windows without
    /// PowerShell, or an invalid `ASTRA_SHELL` override). The message says
    /// what was searched and how to override.
    #[error("{message}")]
    ShellUnavailable { message: String },
}
