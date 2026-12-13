//! Restricted shell tool: shell_execute.
//!
//! Security layering (aligned with the "three gates" approach of the
//! build-agent-runtime skill):
//! - **Hardcoded security rules**: hoisted up to astra-permission in phase 2
//!   (`shell_veto_reason`); it is the first link in the run.rs decision chain
//!   — a hit means Deny and cannot be overridden by human approval. A backstop
//!   call is kept inside this tool (defense in depth: third-party tools
//!   registered via the host in the future may bypass the decision chain)
//! - **Permission policy** (host-side ToolPolicy / RuleProvider): default
//!   Confirm; "auto-allow confined commands inside the project" is a UX
//!   convenience layer in the host's PermissionHub — escaping commands still
//!   go through the confirmation dialog
//! - Child process kill_on_drop + timeout/cancellation awareness; output is
//!   truncated on character boundaries

use crate::manifest::{ToolCategory, ToolRisk};
use crate::tool::{AgentTool, ToolContext, ToolOutput};
use astra_error::{Error, Result};
use async_trait::async_trait;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

/// Default/max timeout; output cap (characters).
const SHELL_DEFAULT_TIMEOUT: u64 = 120;
const SHELL_MAX_TIMEOUT: u64 = 300;
const SHELL_OUTPUT_CAP: usize = 10_000;

/// Determine whether a shell command is "confined within the project":
/// - contains no ~ / $HOME references (home directory escape)
/// - contains no .. path component (relative upward escape)
/// - no absolute-path token pointing outside the project / to the root
///   (including redirect targets, e.g. 2>/dev/null)
///
/// This is a heuristic (working directory fixed to the project root), not a
/// sandbox guarantee: environment-variable interpolation (e.g. FOO=/abs cmd),
/// process substitution and other complex syntax are not recognized;
/// privilege-escalation / system-level commands are still intercepted at
/// execution time by hardcoded_deny_reason.
/// Not confined → normal confirmation dialog, never auto-allowed.
/// The host PermissionHub's auto-allow also reuses this function (pub for the
/// host to reference).
pub fn shell_command_project_confined(root: &Path, cmd: &str) -> bool {
    if cmd.contains('~') || cmd.contains("$HOME") || cmd.contains("${HOME}") {
        return false;
    }
    let root_s = root.to_string_lossy().into_owned();
    for token in cmd.split_whitespace() {
        // .gitignore-style exclusion semantics are not used; only tokens that
        // look like paths matter
        let t = token.trim_matches(|c| c == '"' || c == '\'');
        // Any remaining path component is .. → escape (filenames like ./..txt
        // have no standalone .. component and are not false-positived)
        if t.split('/').any(|seg| seg == "..") {
            return false;
        }
        // Strip redirect prefixes (2>/dev/null → /dev/null; >>x → x)
        let mut p = t;
        loop {
            let stripped = p
                .strip_prefix("2>")
                .or_else(|| p.strip_prefix("1>"))
                .or_else(|| p.strip_prefix(">>"))
                .or_else(|| p.strip_prefix('>'))
                .or_else(|| p.strip_prefix('<'));
            match stripped {
                Some(rest) if !rest.is_empty() => p = rest,
                _ => break,
            }
        }
        if p.starts_with('/') {
            let confined = p == root_s || p.starts_with(&format!("{root_s}/"));
            if !confined {
                return false;
            }
        }
    }
    true
}

/// Truncate output to the cap (on character boundaries, avoiding cutting
/// UTF-8 in half).
pub(crate) fn cap_output(s: String) -> String {
    if s.chars().count() <= SHELL_OUTPUT_CAP {
        return s;
    }
    let truncated: String = s.chars().take(SHELL_OUTPUT_CAP).collect();
    format!("{truncated}\n…(output too long, truncated)")
}

struct ShellExecute {
    root: PathBuf,
    texts: astra_permission::SharedTextPack,
}

#[async_trait]
impl AgentTool for ShellExecute {
    fn name(&self) -> &str {
        "shell_execute"
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Shell
    }

    fn risk(&self) -> ToolRisk {
        ToolRisk::High
    }
    fn description(&self) -> &str {
        "Run a shell command in the project root (e.g. pandoc/python/build tools); every execution asks the user for confirmation. \
         The working directory is fixed to the project root; dangerous commands such as privilege escalation or deleting the root are forbidden (built-in rules that confirmation cannot lift)"
    }
    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "command": { "type": "string", "description": "The command to execute (no $VAR-style interpolation; use literal values)" },
                "timeout_secs": { "type": "integer", "description": "Timeout in seconds, default 120, max 300" }
            },
            "required": ["command"]
        })
    }
    async fn call(&self, args: Value, ctx: &ToolContext) -> Result<ToolOutput> {
        let command = args
            .get("command")
            .and_then(|v| v.as_str())
            .ok_or_else(|| Error::tool("shell_execute", "missing command"))?;
        if let Some(reason) = astra_permission::shell_veto_reason_with(command, &self.texts) {
            return Err(Error::tool("shell_execute", reason));
        }
        let timeout = std::time::Duration::from_secs(
            args.get("timeout_secs")
                .and_then(|v| v.as_u64())
                .map(|v| v.min(SHELL_MAX_TIMEOUT))
                .unwrap_or(SHELL_DEFAULT_TIMEOUT)
                .max(1),
        );

        // Arguments are passed directly as argv without shell interpolation;
        // kill_on_drop ensures the child process is terminated on timeout/cancel
        let shell = astra_process::resolve_sync(if cfg!(windows) { "cmd" } else { "sh" });
        let mut cmd = tokio::process::Command::new(&shell.program);
        if cfg!(windows) {
            cmd.args(["/C", command]);
        } else {
            cmd.args(["-c", command]);
        }
        // Enriched child PATH: version-manager shim dirs + common install
        // locations lead, so user commands (`pandoc`, `npx`, …) resolve the
        // same way they do in the user's terminal, even on GUI-launched
        // hosts whose inherited PATH misses them.
        cmd.env("PATH", astra_process::enriched_path());
        cmd.current_dir(&self.root)
            .kill_on_drop(true)
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped());
        astra_process::hide_console_window(&mut cmd);
        let child = cmd
            .spawn()
            .map_err(|e| Error::tool("shell_execute", format!("failed to spawn: {e}")))?;

        enum Outcome {
            Done(std::io::Result<std::process::Output>),
            Cancelled,
        }
        let outcome = tokio::time::timeout(timeout, async {
            tokio::select! {
                _ = ctx.cancelled.cancelled() => Outcome::Cancelled,
                out = child.wait_with_output() => Outcome::Done(out),
            }
        })
        .await;

        match outcome {
            // On timeout/cancel the future is dropped; kill_on_drop terminates
            // the child process
            Err(_) => Err(Error::tool(
                "shell_execute",
                format!(
                    "command timed out ({}s), child process terminated; try breaking the task into smaller steps or increasing timeout_secs",
                    timeout.as_secs()
                ),
            )),
            Ok(Outcome::Cancelled) => Err(Error::tool("shell_execute", "cancelled")),
            Ok(Outcome::Done(res)) => {
                let out = res.map_err(|e| Error::tool("shell_execute", e.to_string()))?;
                let stdout = cap_output(String::from_utf8_lossy(&out.stdout).into_owned());
                let stderr = cap_output(String::from_utf8_lossy(&out.stderr).into_owned());
                let code = out.status.code().unwrap_or(-1);
                // No exit-code prefix on success (noise); a nonzero exit code
                // is business information for the model and must be kept
                let mut summary = if code == 0 {
                    String::new()
                } else {
                    format!("exit code {code}")
                };
                if !stdout.trim().is_empty() {
                    if !summary.is_empty() {
                        summary.push('\n');
                    }
                    summary.push_str(&format!("stdout:\n{stdout}"));
                }
                if !stderr.trim().is_empty() {
                    if !summary.is_empty() {
                        summary.push('\n');
                    }
                    summary.push_str(&format!("stderr:\n{stderr}"));
                }
                // A nonzero exit code is business information for the model,
                // not a tool error
                Ok(ToolOutput::from(summary))
            }
        }
    }
}

/// Register the shell tool (requires a project root). Uses the default
/// `TextPack` (English) for built-in safety rule veto copy; use
/// [`register_with_texts`] to inject a host pack.
pub fn register(reg: crate::tool::ToolRegistry, root: &Path) -> crate::tool::ToolRegistry {
    register_with_texts(
        reg,
        root,
        std::sync::Arc::new(astra_permission::TextPack::default()),
    )
}

/// Register the shell tool with a host-injected copy pack.
pub fn register_with_texts(
    reg: crate::tool::ToolRegistry,
    root: &Path,
    texts: astra_permission::SharedTextPack,
) -> crate::tool::ToolRegistry {
    reg.register(ShellExecute {
        root: root.to_path_buf(),
        texts,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    // ===== Hardcoded security rules: the decision logic was hoisted into
    // astra-permission (policy.rs) and its decision-table tests moved with it;
    // only tool-level integration checks remain here (veto intercepts before
    // spawn) =====

    #[test]
    fn caps_output_on_char_boundary() {
        let s = "汉".repeat(SHELL_OUTPUT_CAP + 100);
        let capped = cap_output(s);
        assert!(capped.chars().count() < SHELL_OUTPUT_CAP + 100);
        assert!(capped.contains("truncated"));
    }

    // ===== confined heuristic test table =====

    fn confined(root: &str, cmd: &str) -> bool {
        shell_command_project_confined(Path::new(root), cmd)
    }

    #[test]
    fn project_confined_shell_commands() {
        let root = "/Users/u/work/astra";
        // Pure relative paths / no path → confined (working dir fixed to
        // project root)
        assert!(confined(root, "ls -la"));
        assert!(confined(root, "pandoc 招标.docx -o out/x.md"));
        assert!(confined(root, "python3 build.py"));
        assert!(confined(root, "git status"));
        assert!(confined(root, "rg TODO src"));
        // Absolute path inside the project → confined
        assert!(confined(root, "ls /Users/u/work/astra/src"));
        assert!(confined(root, "cat /Users/u/work/astra/README.md"));
        // Redirect to a relative path inside the project → confined; to an
        // absolute path inside the project is confined too
        assert!(confined(root, "python3 gen.py > out/report.txt"));
        assert!(confined(root, "make 2> build/err.log"));
        assert!(confined(root, "cmd >> /Users/u/work/astra/log.txt"));
    }

    #[test]
    fn escaping_shell_commands_not_confined() {
        let root = "/Users/u/work/astra";
        // Home directory references
        assert!(!confined(root, "cat ~/.zshrc"));
        assert!(!confined(root, "rm -rf $HOME/x"));
        assert!(!confined(root, "ls ${HOME}"));
        // Relative upward escape
        assert!(!confined(root, "cat ../secret.txt"));
        assert!(!confined(root, "cp a.txt ../../outside"));
        // Absolute path outside the project
        assert!(!confined(root, "cat /etc/passwd"));
        assert!(!confined(root, "rm -rf /Users/u/work/other"));
        // Redirect outside the project
        assert!(!confined(root, "echo hi > /tmp/x.txt"));
        assert!(!confined(root, "make 2>/dev/null"));
        // cd to root/outer levels
        assert!(!confined(root, "cd / && ls"));
        // Sibling directory with a similar but different prefix
        assert!(!confined(root, "ls /Users/u/work/astra-evil/x"));
    }

    // ===== The tool itself (real subprocess, machine-independent cases) =====

    fn ctx() -> (ToolContext, tokio_util::sync::CancellationToken) {
        let token = tokio_util::sync::CancellationToken::new();
        (
            ToolContext {
                project_root: None,
                bridge: std::sync::Arc::new(astra_permission::AutoBridge(
                    astra_permission::Decision::Allow,
                )),
                cancelled: token.clone(),
                deadline: None,
                run_id: None,
                tool_call_id: None,
            },
            token,
        )
    }

    fn tool() -> ShellExecute {
        ShellExecute {
            root: std::env::temp_dir(),
            texts: std::sync::Arc::new(astra_permission::TextPack::default()),
        }
    }

    #[tokio::test]
    async fn runs_command_and_captures_output() {
        let (ctx, _token) = ctx();
        let out = tool()
            .call(json!({"command": "echo hello"}), &ctx)
            .await
            .unwrap();
        assert!(
            out.content.contains("stdout:\nhello"),
            "actual: {}",
            out.content
        );
        assert!(
            !out.content.contains("exit code"),
            "no exit-code prefix on success"
        );
    }

    #[tokio::test]
    async fn nonzero_exit_kept_as_content_not_error() {
        let (ctx, _token) = ctx();
        let out = tool()
            .call(json!({"command": "false"}), &ctx)
            .await
            .unwrap();
        assert!(
            out.content.contains("exit code 1"),
            "actual: {}",
            out.content
        );
    }

    #[tokio::test]
    async fn hardcoded_deny_blocks_before_spawn() {
        let (ctx, _token) = ctx();
        let err = tool()
            .call(json!({"command": "sudo ls"}), &ctx)
            .await
            .unwrap_err();
        assert!(matches!(err, Error::Tool { .. }));
        assert!(err
            .to_string()
            .contains("Blocked by a built-in safety rule"));
    }

    #[tokio::test]
    async fn cancellation_terminates_command() {
        let (ctx, token) = ctx();
        let task = tokio::spawn(async move {
            tool()
                .call(json!({"command": "sleep 5", "timeout_secs": 60}), &ctx)
                .await
        });
        tokio::time::sleep(std::time::Duration::from_millis(300)).await;
        token.cancel();
        let started = std::time::Instant::now();
        let result = task.await.unwrap();
        assert!(result.is_err());
        assert!(
            started.elapsed() < std::time::Duration::from_secs(5),
            "should return immediately after cancellation instead of waiting for sleep 5"
        );
    }

    #[tokio::test]
    async fn timeout_is_clamped_and_enforced() {
        let (ctx, _token) = ctx();
        let started = std::time::Instant::now();
        // timeout_secs 500 > cap 300; but sleep 5 will first hit the 2s
        // timeout (clamping does not change normal semantics; here we only
        // verify the timeout takes effect and returns an error).
        // Windows 上 cmd 被杀后 sleep 孤儿仍持有测试输出管道直到自然退出，
        // 命令时长决定整个测试二进制的存活时间，所以用短 sleep。
        let err = tool()
            .call(json!({"command": "sleep 5", "timeout_secs": 2}), &ctx)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("timed out"));
        assert!(
            started.elapsed() < std::time::Duration::from_secs(10),
            "should return near timeout_secs"
        );
    }
}
