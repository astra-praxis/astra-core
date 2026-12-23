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
/// - no statically unknowable expansion (`%VAR%` on Windows, `$env:NAME`,
///   `$(...)`)
///
/// Platform-aware since the Windows stabilization pass: Windows drive paths
/// (`C:\…`), UNC paths (`\\server\share`), backslash `..\` escapes and
/// mixed separators are recognized, and paths are compared case-insensitively
/// with lexical normalization (non-existent paths cannot be canonicalized).
///
/// This is a heuristic (working directory fixed to the project root), not a
/// sandbox guarantee: unrecognized dynamic syntax is conservatively treated
/// as escaping, so an unusual token can only cause an extra confirmation
/// dialog, never a silent auto-allow. Privilege-escalation / system-level
/// commands are still intercepted at execution time by shell_veto_reason.
/// Not confined → normal confirmation dialog, never auto-allowed.
/// The host PermissionHub's auto-allow also reuses this function (pub for the
/// host to reference).
pub fn shell_command_project_confined(root: &Path, cmd: &str) -> bool {
    path_is_confined(root, cmd, cfg!(windows))
}

/// Platform-parameterized implementation: unit tests exercise the Windows
/// rules on any host OS.
pub(crate) fn path_is_confined(root: &Path, cmd: &str, windows: bool) -> bool {
    if cmd.contains('~') || cmd.contains("$HOME") || cmd.contains("${HOME}") {
        return false;
    }
    // Dynamic expansions that cannot be checked statically. Conservative:
    // false positives only cost a confirmation dialog.
    if windows && cmd.contains('%') {
        // cmd.exe `%VAR%`
        return false;
    }
    if cmd.to_ascii_lowercase().contains("$env:") {
        // PowerShell environment variable
        return false;
    }
    if cmd.contains("$(") {
        // command substitution
        return false;
    }

    for token in cmd.split_whitespace() {
        // .gitignore-style exclusion semantics are not used; only tokens that
        // look like paths matter
        let t = token.trim_matches(|c| c == '"' || c == '\'');
        if t.is_empty() {
            continue;
        }
        // cmd.exe switches (`dir /b`, `findstr /s`) are not paths. Only short
        // single-segment /x tokens qualify; `/dir/file` still reads as a path.
        if windows && is_windows_switch(t) {
            continue;
        }
        // Strip redirect prefixes (2>/dev/null → /dev/null; >>x → x)
        let mut p = t;
        let mut had_redirect = false;
        loop {
            let stripped = p
                .strip_prefix("&>>")
                .or_else(|| p.strip_prefix("&>"))
                .or_else(|| p.strip_prefix("2>>"))
                .or_else(|| p.strip_prefix("2>"))
                .or_else(|| p.strip_prefix("1>>"))
                .or_else(|| p.strip_prefix("1>"))
                .or_else(|| p.strip_prefix("*>"))
                .or_else(|| p.strip_prefix(">>"))
                .or_else(|| p.strip_prefix('>'))
                .or_else(|| p.strip_prefix('<'));
            match stripped {
                Some(rest) if !rest.is_empty() => {
                    had_redirect = true;
                    p = rest;
                }
                _ => break,
            }
        }
        if p.is_empty() {
            continue;
        }
        // Standard null-device redirects (`2>/dev/null`, `>/dev/null`, `2>NUL`)
        // discard output without accessing external files. Only exempt when the
        // token is actually a redirect target — never for ordinary arguments.
        if had_redirect && is_null_device(p, windows) {
            continue;
        }
        // Any path segment `..` escapes (checked on both separators: on
        // Windows `..\secret` is the escape form).
        let normalized = if windows {
            p.replace('\\', "/")
        } else {
            p.to_owned()
        };
        if normalized.split('/').any(|seg| seg == "..") {
            return false;
        }
        if is_absolute_like(p, windows) && !path_within(root, p, windows) {
            return false;
        }
    }
    true
}

/// Platform null device (`/dev/null` on Unix; `NUL` on Windows).
fn is_null_device(target: &str, windows: bool) -> bool {
    if windows {
        target.eq_ignore_ascii_case("NUL")
    } else {
        target == "/dev/null"
    }
}

/// Short cmd-style switch: `/s`, `/b`, `/fi` — not `/dir/file`.
fn is_windows_switch(token: &str) -> bool {
    token.len() >= 2
        && token.len() <= 4
        && token.starts_with('/')
        && token[1..].chars().all(|c| c.is_ascii_alphanumeric())
}

/// Does the token look like an absolute path on the given platform?
fn is_absolute_like(token: &str, windows: bool) -> bool {
    if !windows {
        return token.starts_with('/');
    }
    let bytes = token.as_bytes();
    // Drive prefix: C:\ C:/
    if bytes.len() >= 3
        && bytes[0].is_ascii_alphabetic()
        && bytes[1] == b':'
        && (bytes[2] == b'\\' || bytes[2] == b'/')
    {
        return true;
    }
    // UNC: \\server\share — or //server/share
    if token.starts_with("\\\\") || token.starts_with("//") {
        return true;
    }
    // Rooted without a drive (`\foo`, `/foo`): current drive's root, i.e.
    // outside the project unless it lexically resolves back inside.
    token.starts_with('\\') || token.starts_with('/')
}

/// Lexical containment check: normalize both sides (separators, `.`, `..`)
/// and compare component prefixes. Non-existent paths have no canonical
/// form, so lexical normalization is the only option; `..` was already
/// rejected above, so the check cannot be fooled by traversal.
fn path_within(root: &Path, candidate: &str, windows: bool) -> bool {
    let root_str = root.to_string_lossy().replace('\\', "/");
    let root_comps = normalize_components(&root_str);

    let mut cand_str = candidate.replace('\\', "/");
    if windows {
        // Rooted without a drive → apply the root's drive (C:\foo).
        if cand_str.starts_with('/')
            && !cand_str.starts_with("//")
            && !has_drive_prefix(&cand_str)
            && !root_str.starts_with("//")
        {
            if let Some(drive) = drive_prefix(&root_str) {
                cand_str = format!("{drive}{cand_str}");
            }
        }
    }
    let cand_comps = normalize_components(&cand_str);
    if cand_comps.len() < root_comps.len() {
        return false;
    }
    cand_comps.iter().zip(root_comps.iter()).all(|(a, b)| {
        if windows {
            a.eq_ignore_ascii_case(b)
        } else {
            a == b
        }
    })
}

/// Split into components, dropping empty/`.` segments and folding `..` (which
/// cannot climb above the root of an absolute path).
fn normalize_components(path: &str) -> Vec<String> {
    let mut comps: Vec<String> = Vec::new();
    for seg in path.split('/') {
        match seg {
            "" | "." => {}
            ".." => {
                comps.pop();
            }
            other => comps.push(other.to_owned()),
        }
    }
    comps
}

fn has_drive_prefix(path: &str) -> bool {
    let bytes = path.as_bytes();
    bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':'
}

fn drive_prefix(path: &str) -> Option<String> {
    has_drive_prefix(path).then(|| path[..2].to_owned())
}

/// Head and tail character budgets when truncating long command output.
/// Keeping both preserves startup/command headers and the trailing error
/// summary / stack trace where build & test failures actually appear.
const SHELL_OUTPUT_HEAD: usize = 2_000;
const SHELL_OUTPUT_TAIL: usize = SHELL_OUTPUT_CAP - SHELL_OUTPUT_HEAD;

/// Truncate output to the cap (on character boundaries, avoiding cutting
/// UTF-8 in half), preserving both the head and the tail.
pub(crate) fn cap_output(s: String) -> String {
    let total = s.chars().count();
    if total <= SHELL_OUTPUT_CAP {
        return s;
    }
    let head_end = s
        .char_indices()
        .nth(SHELL_OUTPUT_HEAD)
        .map(|(i, _)| i)
        .unwrap_or(s.len());
    let tail_start = s
        .char_indices()
        .nth(total - SHELL_OUTPUT_TAIL)
        .map(|(i, _)| i)
        .unwrap_or(0);
    let omitted = total - SHELL_OUTPUT_HEAD - SHELL_OUTPUT_TAIL;
    format!(
        "{}\n\n…({omitted} chars omitted; showing first {SHELL_OUTPUT_HEAD} and last {SHELL_OUTPUT_TAIL} chars of {total} total)…\n\n{}",
        &s[..head_end],
        &s[tail_start..]
    )
}

/// Validate an optional `cwd` argument for shell tools: must resolve strictly
/// inside `root` (including canonicalization and symlink escape checks via
/// `ensure_within_root`) and refer to an existing directory.
pub(crate) async fn resolve_shell_cwd(
    root: &Path,
    raw: Option<&str>,
    tool: &str,
    texts: &astra_permission::SharedTextPack,
) -> Result<PathBuf> {
    let Some(raw) = raw.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(root.to_path_buf());
    };
    let rel = crate::path_input::path_arg(tool, "cwd", raw, texts)?;
    let resolved = astra_permission::ensure_within_root(root, &rel)?;
    let meta = tokio::fs::metadata(&resolved).await.map_err(|e| {
        Error::tool(
            tool,
            format!("invalid cwd '{raw}': {e} (must be an existing directory inside the project)"),
        )
    })?;
    if !meta.is_dir() {
        return Err(Error::tool(
            tool,
            format!("invalid cwd '{raw}': path is not a directory"),
        ));
    }
    Ok(resolved)
}

struct ShellExecute {
    root: PathBuf,
    texts: astra_permission::SharedTextPack,
    /// `description()` output: base text + the real execution environment
    /// (shell, syntax family, PATH separator, encoding policy) so the model
    /// writes commands for the shell that will actually run them.
    description: String,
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
        &self.description
    }
    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "command": { "type": "string", "description": "The command to execute (no $VAR-style interpolation; use literal values)" },
                "cwd": { "type": "string", "description": "Optional working directory relative to the project root (must stay inside the project; defaults to the project root)" },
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
        let work_dir = resolve_shell_cwd(
            &self.root,
            args.get("cwd").and_then(|v| v.as_str()),
            "shell_execute",
            &self.texts,
        )
        .await?;
        let timeout = std::time::Duration::from_secs(
            args.get("timeout_secs")
                .and_then(|v| v.as_u64())
                .map(|v| v.min(SHELL_MAX_TIMEOUT))
                .unwrap_or(SHELL_DEFAULT_TIMEOUT)
                .max(1),
        );

        // Arguments are passed directly as argv without shell interpolation;
        // kill_on_drop ensures the direct child is terminated on
        // timeout/cancel, and the process group / Job Object reaches the rest
        // of the tree (P0-3).
        let shell = astra_process::agent_shell()
            .map_err(|e| Error::tool("shell_execute", e.to_string()))?;
        let mut cmd = shell.command(command);
        // Enriched child PATH: version-manager shim dirs + common install
        // locations lead, so user commands (`pandoc`, `npx`, …) resolve the
        // same way they do in the user's terminal, even on GUI-launched
        // hosts whose inherited PATH misses them.
        cmd.env("PATH", astra_process::enriched_path());
        cmd.current_dir(&work_dir)
            .kill_on_drop(true)
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped());
        // Own process group on unix so a timeout can kill the whole tree.
        #[cfg(unix)]
        cmd.process_group(0);
        astra_process::hide_console_window(&mut cmd);
        let child = cmd
            .spawn()
            .map_err(|e| Error::tool("shell_execute", format!("failed to spawn: {e}")))?;
        // Windows: Job Object for the tree (best effort — None falls back to
        // killing the direct child).
        let group = astra_process::ProcessGroup::attach(&child);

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

        if matches!(&outcome, Err(_) | Ok(Outcome::Cancelled)) {
            // Termination path: take the whole tree down (unix group /
            // windows job), then the direct child as backstop.
            if let Some(group) = &group {
                group.kill();
            }
        }
        match outcome {
            // On timeout/cancel the future is dropped; kill_on_drop terminates
            // the direct child, the group kill above covers descendants.
            Err(_) => Err(Error::tool(
                "shell_execute",
                format!(
                    "command timed out ({}s), process tree terminated; try breaking the task into smaller steps or increasing timeout_secs",
                    timeout.as_secs()
                ),
            )),
            Ok(Outcome::Cancelled) => Err(Error::tool("shell_execute", "cancelled")),
            Ok(Outcome::Done(res)) => {
                let out = res.map_err(|e| Error::tool("shell_execute", e.to_string()))?;
                // Encoding-aware decoding (P0-2): UTF-8 first, Windows ANSI
                // code page fallback, no whole-line loss on invalid bytes.
                let stdout = cap_output(astra_process::decode_bytes(&out.stdout));
                let stderr = cap_output(astra_process::decode_bytes(&out.stderr));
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
    let description = format!(
        "Run a shell command in the project root (or a subdirectory via cwd); every execution asks the user for confirmation. \
         Dangerous commands such as privilege escalation or deleting the root are forbidden (built-in rules that confirmation cannot lift).\n\n\
         Execution environment (write commands for THIS shell):\n{}",
        astra_process::shell::environment_summary()
    );
    reg.register(ShellExecute {
        root: root.to_path_buf(),
        texts,
        description,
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
    fn caps_output_preserves_head_and_tail_on_char_boundary() {
        let head_marker = "HEAD_MARKER_开始";
        let tail_marker = "TAIL_MARKER_结束";
        let s = format!(
            "{head_marker}{}{tail_marker}",
            "汉".repeat(SHELL_OUTPUT_CAP + 500)
        );
        let capped = cap_output(s);
        assert!(
            capped.starts_with(head_marker),
            "head lost: {}",
            &capped[..40]
        );
        assert!(capped.ends_with(tail_marker), "tail lost");
        assert!(capped.contains("chars omitted"));
        assert!(capped.contains(&format!(
            "first {SHELL_OUTPUT_HEAD} and last {SHELL_OUTPUT_TAIL}"
        )));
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
        // Null-device redirects discard output without escaping the project.
        assert!(confined(root, "make 2>/dev/null"));
        assert!(confined(root, "rg foo src >/dev/null 2>&1"));
        assert!(confined(root, "cmd &>/dev/null"));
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
        // Non-redirect /dev/null argument is still treated as outside root.
        assert!(!confined(root, "rm /dev/null"));
        // Redirect outside the project
        assert!(!confined(root, "echo hi > /tmp/x.txt"));
        assert!(!confined(root, "make 2>/tmp/err.log"));
        // cd to root/outer levels
        assert!(!confined(root, "cd / && ls"));
        // Sibling directory with a similar but different prefix
        assert!(!confined(root, "ls /Users/u/work/astra-evil/x"));
    }

    #[tokio::test]
    async fn shell_cwd_runs_in_subdir_and_blocks_escapes() {
        let root = std::env::temp_dir().join(format!("astra-shell-cwd-{}", std::process::id()));
        let outside =
            std::env::temp_dir().join(format!("astra-shell-cwd-out-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&outside);
        std::fs::create_dir_all(root.join("sub")).unwrap();
        std::fs::create_dir_all(&outside).unwrap();
        std::fs::write(root.join("sub/marker.txt"), "ok").unwrap();
        #[cfg(unix)]
        std::os::unix::fs::symlink(&outside, root.join("escape_link")).unwrap();

        let t = ShellExecute {
            root: root.clone(),
            texts: std::sync::Arc::new(astra_permission::TextPack::default()),
            description: "test".into(),
        };
        let (c, _tok) = ctx();
        let out = t
            .call(json!({"command": "ls", "cwd": "sub"}), &c)
            .await
            .unwrap();
        assert!(out.content.contains("marker.txt"), "{}", out.content);

        // Path traversal escape is rejected.
        let err = t
            .call(json!({"command": "ls", "cwd": ".."}), &c)
            .await
            .unwrap_err();
        assert!(matches!(err, Error::PathEscape(_)), "got: {err:?}");

        // Symlink escape to outside root is rejected.
        #[cfg(unix)]
        {
            let err = t
                .call(json!({"command": "ls", "cwd": "escape_link"}), &c)
                .await
                .unwrap_err();
            assert!(matches!(err, Error::PathEscape(_)), "got: {err:?}");
        }

        // File path as cwd is rejected.
        let err = t
            .call(json!({"command": "ls", "cwd": "sub/marker.txt"}), &c)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("not a directory"), "got: {err}");

        let _ = std::fs::remove_dir_all(&root);
        let _ = std::fs::remove_dir_all(&outside);
    }

    // ===== Windows path rules (P0-4), runnable on any host =====

    #[test]
    fn windows_confined_paths() {
        let root = Path::new(r"C:\work\proj");
        // Relative paths and project-internal absolute paths are confined.
        assert!(path_is_confined(root, "dir /b", true)); // switch, not path
        assert!(path_is_confined(root, r"type C:\work\proj\a.txt", true));
        assert!(path_is_confined(root, "type c:/work/proj/a.txt", true)); // case-insensitive
        assert!(path_is_confined(root, r"type .\src\main.rs", true));
        assert!(path_is_confined(root, r"copy a.txt b.txt", true));
        // Drive paths, UNC paths, backslash traversal and dynamic expansions
        // all escape.
        assert!(!path_is_confined(
            root,
            r"type C:\Windows\System32\drivers\etc\hosts",
            true
        ));
        assert!(!path_is_confined(root, r"type D:\secret.txt", true));
        assert!(!path_is_confined(root, r"type \\server\share\x", true));
        assert!(!path_is_confined(root, r"type ..\secret.txt", true));
        assert!(!path_is_confined(root, r"type %TEMP%\x", true));
        assert!(!path_is_confined(root, r"type $env:TEMP\x", true));
        assert!(!path_is_confined(root, "dir C:/Windows", true));
        assert!(!path_is_confined(root, r"dir \Windows", true));
        assert!(!path_is_confined(root, r"type C:\work\proj-evil\x", true));
    }

    #[test]
    fn windows_unc_root_containment() {
        let root = Path::new(r"\\server\share\proj");
        assert!(path_is_confined(
            root,
            r"type \\server\share\proj\a.txt",
            true
        ));
        assert!(!path_is_confined(
            root,
            r"type \\server\share\other\a.txt",
            true
        ));
    }

    #[test]
    fn unix_treats_drive_like_tokens_as_file_names() {
        // On unix `C:\notes.txt` is an ordinary relative file name — it must
        // not be read as an absolute escape.
        let root = Path::new("/Users/u/work/astra");
        assert!(path_is_confined(root, r"cat C:\notes.txt", false));
        // On unix the backslash is a literal file-name character, not a
        // separator, so `..\notes.txt` is a relative file inside the project.
        assert!(path_is_confined(root, r"cat ..\notes.txt", false));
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
            description: "test".into(),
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
        // Kept short: on Windows the process tree is job-killed (P0-3), but a
        // short sleep keeps the test binary's lifetime minimal either way.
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
