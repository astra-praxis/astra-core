//! Unified process runtime capability for Astra.
//!
//! Any external process an agent or tool triggers must go through this crate
//! instead of a bare `Command::new("name")`: GUI-launched hosts (Tauri
//! desktop, Finder, Dock) inherit a minimal launchd `PATH` that misses
//! Homebrew and version-manager locations, so ecosystem-standard bare names
//! (`pandoc`, `npx`, `git`, …) fail with ENOENT even though they are installed.
//!
//! Layers:
//!
//! - [`resolver`]: locate a program (host PATH + fallback dirs → login shell
//!   → version-manager shim dirs → interactive login shell), with caching and
//!   structured not-found reporting
//! - [`launcher`]: [`command()`](launcher::command) builds a
//!   [`tokio::process::Command`] on the resolved absolute path, repairs the
//!   child `PATH` (so `#!/usr/bin/env …` shebangs and child tools resolve),
//!   and reports [`ProcessError::NotFound`] (searched locations included)
//!   distinctly from spawn/exec failures
//! - [`shell`]: the agent's shell (POSIX sh on unix; pwsh → Windows
//!   PowerShell 5.1 → explicit error on Windows) and the environment summary
//!   handed to the model
//! - [`output`]: incremental UTF-8 decoding with the Windows ANSI code page
//!   as a per-stream fallback
//! - [`process_group`]: whole-process-tree termination (unix process group /
//!   Windows Job Object)
//!
//! Only explicit absolute paths may bypass this crate.

pub mod error;
pub mod launcher;
pub mod output;
pub mod process_group;
pub mod resolver;
pub mod shell;

pub use error::ProcessError;
pub use launcher::{command, CommandBuilder};
pub use output::{decode_bytes, OutputDecoder};
pub use process_group::ProcessGroup;
pub use resolver::{
    child_path, enriched_path, fallback_path_dirs, find_executable_in_dirs, resolve,
    ResolvedProgram,
};
pub use shell::{agent_shell, Shell, ShellKind};

/// Windows: GUI 宿主（Tauri 桌面）spawn 控制台子系统程序（`cmd`、`git`、
/// `node`/MCP server…）时，系统默认会给子进程新建控制台窗口，表现为
/// 对话/工具执行时闪黑框。`CREATE_NO_WINDOW` 抑制之；其他平台无操作。
///
/// 所有经本 crate 路径解析后的 spawn 都应调用（shell 工具、git、MCP…）。
/// 与 stdin/stdout/stderr 的 pipe 重定向兼容，不影响输出采集。
pub fn hide_console_window(cmd: &mut tokio::process::Command) {
    #[cfg(windows)]
    {
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    #[cfg(not(windows))]
    {
        let _ = cmd;
    }
}

/// std counterpart of [`hide_console_window`]: the synchronous probe helpers
/// (shell / OS version detection) build `std::process::Command`, which does
/// not fit the tokio-typed helper. Same flag, same "no-op elsewhere" rule.
pub fn hide_console_window_std(cmd: &mut std::process::Command) {
    #[cfg(windows)]
    {
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    #[cfg(not(windows))]
    {
        let _ = cmd;
    }
}

/// Same as [`resolve`] but without shell probing, for synchronous callers.
/// Only the filesystem tiers run (host PATH + fallback dirs + shim dirs);
/// an unresolved bare name is returned as-is and not negatively cached (the
/// async [`resolve`] may still find it through the user's shell).
pub use resolver::resolve_sync;
