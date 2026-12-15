//! Shell selection for agent command execution (P0-1).
//!
//! Both agent execution paths (`shell_execute` / `shell_background`) and the
//! Tauri host runner (`run_command`) build their child commands here, so the
//! shell is discovered once, cached, and reported consistently.
//!
//! - **Unix**: the user's `$SHELL` (falling back to `/bin/sh`), invoked with
//!   `-c`. Existing POSIX behavior is unchanged.
//! - **Windows**: PowerShell 7 (`pwsh.exe`) when present, then Windows
//!   PowerShell 5.1 (`powershell.exe`). If neither exists the caller gets a
//!   clear error instead of a silent switch to `cmd.exe`, whose syntax is
//!   incompatible with what models usually generate. `cmd.exe` remains
//!   reachable explicitly (`ASTRA_SHELL=cmd`, or `cmd /c …` inside a
//!   command); `.bat`/`.cmd` files still run because PowerShell executes
//!   them directly.
//!
//! PowerShell invocations use `-NoProfile -NonInteractive` (no profile
//! side-effects on the execution environment) and set
//! `[Console]::OutputEncoding` to UTF-8 so native tool output arrives as
//! UTF-8 instead of the system code page.
//!
//! `ASTRA_SHELL` overrides the default: `cmd`, `powershell`, `pwsh` or a
//! shell path. An unknown path is classified by file name; POSIX-style shells
//! (bash/zsh/…) get `-c`.

use crate::error::ProcessError;
#[cfg(windows)]
use crate::resolver::resolve_sync;
use std::path::PathBuf;
use std::sync::OnceLock;

/// Which argument convention the shell uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShellKind {
    /// POSIX shell: `-c <command>`.
    Sh,
    /// PowerShell (5.1 or 7): `-NoProfile -NonInteractive -Command <command>`.
    PowerShell,
    /// `cmd.exe`: `/C <command>`.
    Cmd,
}

/// A resolved shell: program path, argument convention and fixed flags.
#[derive(Debug, Clone)]
pub struct Shell {
    /// Absolute path when resolution succeeded (required on Windows, where
    /// bare names are looked up against the caller's PATH, not the child's).
    pub program: PathBuf,
    pub kind: ShellKind,
    /// Flags before the command text (`-c`, `/C`, or the PowerShell flag set).
    args: Vec<String>,
}

impl Shell {
    /// Build a tokio child command: program + flags + the wrapped command.
    pub fn command(&self, command: &str) -> tokio::process::Command {
        let mut cmd = tokio::process::Command::new(&self.program);
        cmd.args(self.args_for(command));
        cmd
    }

    /// Same for the host's synchronous `std::process::Command` path
    /// (`run_command` in the Tauri app).
    pub fn std_command(&self, command: &str) -> std::process::Command {
        let mut cmd = std::process::Command::new(&self.program);
        cmd.args(self.args_for(command));
        cmd
    }

    fn args_for(&self, command: &str) -> Vec<String> {
        let mut args = self.args.clone();
        match self.kind {
            ShellKind::PowerShell => args.push(powershell_script(command)),
            ShellKind::Sh | ShellKind::Cmd => args.push(command.to_owned()),
        }
        args
    }

    /// Human-readable syntax family for prompts/logs.
    pub fn syntax_name(&self) -> &'static str {
        match self.kind {
            ShellKind::PowerShell => "PowerShell",
            ShellKind::Cmd => "cmd.exe (batch)",
            ShellKind::Sh => "POSIX shell",
        }
    }
}

/// PowerShell wrapper: force UTF-8 console output for native tools before
/// running the user command. `UTF8Encoding($false)` avoids a BOM.
fn powershell_script(command: &str) -> String {
    format!(
        "$ProgressPreference='SilentlyContinue'; \
         [Console]::OutputEncoding=[System.Text.UTF8Encoding]::new($false); \
         $OutputEncoding=[Console]::OutputEncoding; \
         {command}"
    )
}

/// The agent's default shell, resolved once per process.
pub fn agent_shell() -> Result<&'static Shell, ProcessError> {
    static CACHE: OnceLock<Result<Shell, String>> = OnceLock::new();
    match CACHE.get_or_init(|| resolve_agent_shell().map_err(|e| e.to_string())) {
        Ok(shell) => Ok(shell),
        Err(message) => Err(ProcessError::ShellUnavailable {
            message: message.clone(),
        }),
    }
}

/// Testable shell discovery. Errors carry the searched locations so the
/// message is diagnosable ("both pwsh.exe and powershell.exe missing").
fn resolve_agent_shell() -> Result<Shell, String> {
    if let Some(overridden) = std::env::var_os("ASTRA_SHELL") {
        let raw = overridden.to_string_lossy().into_owned();
        if !raw.trim().is_empty() {
            return shell_from_override(raw.trim());
        }
    }
    #[cfg(windows)]
    {
        choose_windows_shell(find_pwsh(), find_windows_powershell())
    }
    #[cfg(unix)]
    {
        Ok(unix_shell())
    }
}

/// Unix default: `$SHELL` when absolute, else `/bin/sh`.
#[cfg(unix)]
fn unix_shell() -> Shell {
    let program = std::env::var_os("SHELL")
        .map(PathBuf::from)
        .filter(|p| p.is_absolute())
        .unwrap_or_else(|| PathBuf::from("/bin/sh"));
    Shell {
        program,
        kind: ShellKind::Sh,
        args: vec!["-c".into()],
    }
}

/// Explicit override: `cmd` | `powershell` | `pwsh` | `<path>`.
fn shell_from_override(raw: &str) -> Result<Shell, String> {
    let lower = raw.to_ascii_lowercase();
    let file_name = lower.rsplit(['/', '\\']).next().unwrap_or(&lower);
    match lower.as_str() {
        "cmd" | "cmd.exe" => return cmd_shell().ok_or_else(cmd_missing_message),
        "powershell" | "powershell.exe" => {
            #[cfg(windows)]
            {
                let found = find_windows_powershell();
                return match found {
                    Some(program) => Ok(powershell_shell(program)),
                    None => Err("ASTRA_SHELL=powershell but powershell.exe was not found \
                         (searched PATH and %SystemRoot%\\System32\\WindowsPowerShell\\v1.0)"
                        .into()),
                };
            }
            #[cfg(unix)]
            {
                // A Windows shell does not exist on unix; treat as a path probe.
                let _ = file_name;
            }
        }
        "pwsh" | "pwsh.exe" => {
            #[cfg(windows)]
            {
                let found = find_pwsh();
                return match found {
                    Some(program) => Ok(powershell_shell(program)),
                    None => Err(
                        "ASTRA_SHELL=pwsh but pwsh.exe was not found (searched PATH, \
                         %ProgramFiles%\\PowerShell\\7)"
                            .into(),
                    ),
                };
            }
            #[cfg(unix)]
            {
                let _ = file_name;
            }
        }
        _ => {}
    }
    if file_name.starts_with("pwsh") || file_name.contains("powershell") {
        return Ok(powershell_shell(PathBuf::from(raw)));
    }
    if file_name.starts_with("cmd") {
        return Ok(cmd_shell_for(PathBuf::from(raw)));
    }
    // Any other shell path (bash/zsh/fish…): POSIX-style `-c`.
    Ok(Shell {
        program: PathBuf::from(raw),
        kind: ShellKind::Sh,
        args: vec!["-c".into()],
    })
}

/// Pure Windows selection policy (testable on every platform).
///
/// PowerShell 7 wins; PowerShell 5.1 is the fallback; `cmd` is *not* a silent
/// fallback for agent commands — the error says what was searched.
#[cfg_attr(not(windows), allow(dead_code))]
fn choose_windows_shell(
    pwsh: Option<PathBuf>,
    powershell: Option<PathBuf>,
) -> Result<Shell, String> {
    if let Some(program) = pwsh {
        return Ok(powershell_shell(program));
    }
    if let Some(program) = powershell {
        return Ok(powershell_shell(program));
    }
    Err(
        "no PowerShell found: pwsh.exe (PowerShell 7) and powershell.exe \
         (Windows PowerShell 5.1) are both missing. Install PowerShell 7 or \
         set ASTRA_SHELL=cmd to run agent commands through cmd.exe"
            .into(),
    )
}

fn powershell_shell(program: PathBuf) -> Shell {
    Shell {
        program,
        kind: ShellKind::PowerShell,
        args: vec![
            "-NoProfile".into(),
            "-NonInteractive".into(),
            "-ExecutionPolicy".into(),
            "Bypass".into(),
            "-Command".into(),
        ],
    }
}

/// `cmd.exe` for explicit use (ASTRA_SHELL=cmd, `.bat` workarounds).
pub fn cmd_shell() -> Option<Shell> {
    cmd_shell_program().map(cmd_shell_for)
}

fn cmd_shell_for(program: PathBuf) -> Shell {
    Shell {
        program,
        kind: ShellKind::Cmd,
        args: vec!["/C".into()],
    }
}

fn cmd_missing_message() -> String {
    "cmd.exe not found (searched %COMSPEC% and %SystemRoot%\\System32)".into()
}

fn cmd_shell_program() -> Option<PathBuf> {
    if let Some(comspec) = std::env::var_os("COMSPEC") {
        let p = PathBuf::from(comspec);
        if p.is_file() {
            return Some(p);
        }
    }
    #[cfg(windows)]
    {
        if let Some(root) = std::env::var_os("SystemRoot") {
            let p = PathBuf::from(root).join("System32").join("cmd.exe");
            if p.is_file() {
                return Some(p);
            }
        }
    }
    None
}

#[cfg(windows)]
fn find_pwsh() -> Option<PathBuf> {
    let resolved = resolve_sync("pwsh");
    if resolved.resolved {
        return Some(PathBuf::from(resolved.program));
    }
    let mut candidates: Vec<PathBuf> = Vec::new();
    if let Some(pf) = std::env::var_os("ProgramFiles") {
        candidates.push(
            PathBuf::from(pf)
                .join("PowerShell")
                .join("7")
                .join("pwsh.exe"),
        );
    }
    if let Some(local) = std::env::var_os("LOCALAPPDATA") {
        candidates.push(
            PathBuf::from(local)
                .join("Microsoft")
                .join("WindowsApps")
                .join("pwsh.exe"),
        );
    }
    candidates.into_iter().find(|p| p.is_file())
}

#[cfg(windows)]
fn find_windows_powershell() -> Option<PathBuf> {
    let resolved = resolve_sync("powershell");
    if resolved.resolved {
        return Some(PathBuf::from(resolved.program));
    }
    let root = std::env::var_os("SystemRoot")?;
    let p = PathBuf::from(root)
        .join("System32")
        .join("WindowsPowerShell")
        .join("v1.0")
        .join("powershell.exe");
    p.is_file().then_some(p)
}

// ===== Environment reporting (P1-1) =====

/// One compact, factual block describing the real execution environment.
/// Used in the shell tools' descriptions so the model writes commands for the
/// shell that will actually run them — not for an assumed OS.
pub fn environment_summary() -> String {
    let mut lines: Vec<String> = Vec::new();
    lines.push(format!(
        "OS: {} {} ({})",
        os_display_name(),
        os_version().unwrap_or_else(|| "version unknown".into()),
        std::env::consts::ARCH
    ));
    match agent_shell() {
        Ok(shell) => {
            let version = shell_version(shell).unwrap_or_else(|| "version unknown".into());
            lines.push(format!(
                "Shell: {} ({}, {version})",
                shell.program.display(),
                shell.syntax_name()
            ));
            lines.push(match shell.kind {
                ShellKind::PowerShell => {
                    "Syntax: PowerShell ($env:NAME for variables, `Get-ChildItem`/`ls` aliases, \
                     `;` separates statements, `2>$null` redirects errors). POSIX sh syntax \
                     (export, $VAR, $(...), /dev/null) is NOT available."
                        .into()
                }
                ShellKind::Cmd => {
                    "Syntax: cmd.exe batch (`%VAR%` variables, `&&`, `2>NUL`). POSIX sh syntax \
                     is NOT available."
                        .into()
                }
                ShellKind::Sh => {
                    "Syntax: POSIX sh (`VAR=value`, `$VAR`, `$(...)`, `2>/dev/null`, `&&`).".into()
                }
            });
        }
        Err(e) => lines.push(format!("Shell: unavailable — {e}")),
    }
    lines.push(format!(
        "PATH entries separated by '{}'; working directory is fixed to the project root",
        if cfg!(windows) { ';' } else { ':' }
    ));
    lines.push(if cfg!(windows) {
        "Output decoding: UTF-8 preferred, system ANSI code page fallback".into()
    } else {
        "Output decoding: UTF-8".into()
    });
    lines.join("\n")
}

fn os_display_name() -> &'static str {
    match std::env::consts::OS {
        "windows" => "Windows",
        "macos" => "macOS",
        "linux" => "Linux",
        other => other,
    }
}

/// Shell version, probed once per process (spawned at most once because the
/// description is built on the first tool registration).
fn shell_version(shell: &Shell) -> Option<String> {
    static CACHE: OnceLock<Option<String>> = OnceLock::new();
    CACHE.get_or_init(|| probe_shell_version(shell)).clone()
}

fn probe_shell_version(shell: &Shell) -> Option<String> {
    use std::process::{Command, Stdio};
    let mut cmd = Command::new(&shell.program);
    match shell.kind {
        ShellKind::PowerShell => {
            cmd.args([
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                "$PSVersionTable.PSVersion.ToString()",
            ]);
        }
        ShellKind::Sh => {
            cmd.args(["-c", "echo \"${BASH_VERSION:-$(uname -r)}\""]);
        }
        ShellKind::Cmd => {
            cmd.args(["/C", "ver"]);
        }
    }
    // Console-subsystem probe from a GUI host: suppress the transient
    // console window on Windows (no-op elsewhere).
    crate::hide_console_window_std(&mut cmd);
    let output = cmd
        .stdin(Stdio::null())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let text = crate::output::decode_bytes(&output.stdout);
    let line = text.lines().map(str::trim).find(|l| !l.is_empty())?;
    Some(line.to_owned())
}

/// OS version string, probed once. Best-effort: `None` when no probe applies.
fn os_version() -> Option<String> {
    static CACHE: OnceLock<Option<String>> = OnceLock::new();
    CACHE.get_or_init(probe_os_version).clone()
}

fn probe_os_version() -> Option<String> {
    use std::process::{Command, Stdio};
    #[cfg(unix)]
    {
        let uname = ["/usr/bin/uname", "/bin/uname"]
            .iter()
            .map(PathBuf::from)
            .find(|p| p.is_file())?;
        let mut cmd = Command::new(uname);
        crate::hide_console_window_std(&mut cmd);
        let output = cmd
            .arg("-sr")
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .output()
            .ok()?;
        let text = String::from_utf8_lossy(&output.stdout).trim().to_owned();
        return (!text.is_empty()).then_some(text);
    }
    #[cfg(windows)]
    {
        let powershell = find_windows_powershell()?;
        let mut cmd = Command::new(powershell);
        crate::hide_console_window_std(&mut cmd);
        let output = cmd
            .args([
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                "[System.Environment]::OSVersion.VersionString",
            ])
            .stdin(Stdio::null())
            .stderr(Stdio::null())
            .output()
            .ok()?;
        let text = crate::output::decode_bytes(&output.stdout)
            .trim()
            .to_owned();
        return (!text.is_empty()).then_some(text);
    }
    #[allow(unreachable_code)]
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn windows_selection_prefers_pwsh() {
        let shell = choose_windows_shell(
            Some(PathBuf::from(r"C:\Program Files\PowerShell\7\pwsh.exe")),
            Some(PathBuf::from(
                r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe",
            )),
        )
        .unwrap();
        assert_eq!(shell.kind, ShellKind::PowerShell);
        assert!(shell.program.to_string_lossy().ends_with("pwsh.exe"));
    }

    #[test]
    fn windows_selection_falls_back_to_5_1() {
        let shell = choose_windows_shell(
            None,
            Some(PathBuf::from(
                r"C:\Windows\System32\WindowsPowerShell\v1.0\powershell.exe",
            )),
        )
        .unwrap();
        assert_eq!(shell.kind, ShellKind::PowerShell);
        assert!(shell.program.to_string_lossy().ends_with("powershell.exe"));
    }

    #[test]
    fn windows_selection_never_silently_uses_cmd() {
        let err = choose_windows_shell(None, None).unwrap_err();
        assert!(err.contains("no PowerShell"), "{err}");
        assert!(err.contains("ASTRA_SHELL=cmd"), "diagnosable: {err}");
    }

    #[test]
    fn powershell_args_carry_no_profile_and_utf8_prelude() {
        let shell = powershell_shell(PathBuf::from("pwsh"));
        let args = shell.args_for("Get-ChildItem");
        assert!(args.contains(&"-NoProfile".to_string()));
        assert!(args.contains(&"-NonInteractive".to_string()));
        let script = args.last().unwrap();
        assert!(script.contains("Console]::OutputEncoding"));
        assert!(script.contains("Get-ChildItem"));
    }

    #[test]
    fn cmd_args_use_slash_c() {
        let shell = cmd_shell_for(PathBuf::from("cmd.exe"));
        assert_eq!(shell.args_for("dir"), vec!["/C", "dir"]);
    }

    #[test]
    fn override_classification_by_file_name() {
        assert_eq!(
            shell_from_override("/opt/homebrew/bin/pwsh").unwrap().kind,
            ShellKind::PowerShell
        );
        assert_eq!(
            shell_from_override(r"C:\Program Files\Git\bin\bash.exe")
                .unwrap()
                .kind,
            ShellKind::Sh
        );
        let cmd = shell_from_override(r"C:\Windows\System32\cmd.exe").unwrap();
        assert_eq!(cmd.kind, ShellKind::Cmd);
        assert_eq!(cmd.args_for("dir"), vec!["/C", "dir"]);
    }

    #[cfg(unix)]
    #[test]
    fn unix_shell_uses_dash_c() {
        let shell = agent_shell().expect("unix always has a shell");
        let args = shell.args_for("echo hi");
        assert_eq!(args, vec!["-c", "echo hi"]);
    }

    #[test]
    fn environment_summary_mentions_shell_and_encoding() {
        let summary = environment_summary();
        assert!(summary.contains("OS: "));
        assert!(summary.contains("Shell: "));
        assert!(summary.contains("PATH entries separated by"));
    }
}
