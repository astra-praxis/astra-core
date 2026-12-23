//! Background shell tools: shell_background / shell_status / shell_kill.
//!
//! Complements the synchronous [`crate::shell_tool`] with long-running
//! process management (dev servers, watchers, builds). Security layering
//! mirrors shell_execute:
//! - hardcoded veto rules (`astra_permission::shell_veto_reason`) re-checked
//!   inside the tool as defense in depth
//! - host-level policy: `shell_background` / `shell_kill` are Confirm-class,
//!   `shell_status` is read-only (host must register all three — unlisted
//!   tools are denied by the policy engine)
//!
//! Lifecycle: tasks are owned by the host-shared [`ProcessManager`] (one
//! instance per app, shared across sessions/threads), keyed by numeric task
//! id. The starting session/project are recorded for attribution only —
//! switching sessions never kills a dev server; the host decides teardown
//! (app exit kills everything via process groups).

use crate::manifest::{ToolCategory, ToolRisk};
use crate::tool::{AgentTool, ToolContext, ToolOutput};
use astra_error::{Error, Result};
use astra_task::task::{TaskHandle, TaskSource};
use astra_task::TaskManager;
use async_trait::async_trait;
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

/// Keep the tail of a task's combined stdout+stderr stream; the head is
/// dropped once the cap is hit (cursor math accounts for the trim).
const LOG_BUF_CAP: usize = 256 * 1024;
/// Per-read output cap (chars) — same idea as shell_execute's cap_output.
const STATUS_OUTPUT_CAP: usize = 10_000;
/// Upper bound on concurrently alive background tasks per app.
const MAX_TASKS: usize = 16;
/// Brief grace read after spawn: dev servers usually print their banner
/// (listen addr) quickly, and returning it upfront saves a round-trip.
const READ_GRACE: Duration = Duration::from_millis(400);

struct LogBuffer {
    /// Combined stdout+stderr bytes, tail-capped at LOG_BUF_CAP.
    buf: Vec<u8>,
    /// Logical stream length (= buf.len + dropped head bytes).
    total: u64,
    dropped: u64,
}

impl LogBuffer {
    fn new() -> Self {
        Self {
            buf: Vec::new(),
            total: 0,
            dropped: 0,
        }
    }

    fn append(&mut self, bytes: &[u8]) {
        self.total += bytes.len() as u64;
        self.buf.extend_from_slice(bytes);
        if self.buf.len() > LOG_BUF_CAP {
            let cut = self.buf.len() - LOG_BUF_CAP;
            // Trim to a char boundary-ish newline for readability.
            let cut = cut
                + self.buf[cut..]
                    .iter()
                    .position(|&b| b == b'\n')
                    .unwrap_or(0);
            self.buf.drain(..cut);
            self.dropped += cut as u64;
        }
    }

    /// Bytes appended after `cursor` (absolute offset into logical stream).
    /// Returns the actual start offset used (clamped forward past dropped head).
    fn read_since(&self, cursor: u64) -> (u64, Vec<u8>) {
        let start = cursor.max(self.dropped);
        let from = ((start - self.dropped) as usize).min(self.buf.len());
        (start, self.buf[from..].to_vec())
    }
}

struct ExitInfo {
    code: Option<i32>,
}

/// Per-task exit probe for the astra-task `ShellTaskBackend`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProcessExit {
    /// The process is still alive.
    Running,
    /// The process exited; the code is `None` when killed by a signal.
    Exited(Option<i32>),
}

struct Task {
    command: String,
    project_root: PathBuf,
    started_at: Instant,
    /// Signals the reaper task to terminate the direct child; the reaper owns
    /// the `Child` and records the exit (no polling, no shared child lock).
    kill_tx: tokio::sync::mpsc::UnboundedSender<()>,
    /// Whole-tree handle: unix process group / windows Job Object. `None` when
    /// attachment failed (Windows nested-job restriction) — `kill` then falls
    /// back to the direct child.
    group: Option<astra_process::ProcessGroup>,
    log: Arc<Mutex<LogBuffer>>,
    exit: Arc<Mutex<Option<ExitInfo>>>,
    /// Incremental read cursor for shell_status (absolute byte offset).
    read_cursor: Mutex<u64>,
    /// Ownership scope snapshot at spawn (see ProcessManager::with_scope).
    scope: Option<String>,
}

impl Task {
    fn status_label(&self) -> &'static str {
        if self
            .exit
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .is_some()
        {
            "exited"
        } else {
            "running"
        }
    }
}

/// Host-owned registry of background tasks. One instance per app, shared by
/// every session's tool registry (`Arc<ProcessManager>` injected at register
/// time). Drop kills all remaining process groups (app-exit cleanup).
pub struct ProcessManager {
    tasks: Mutex<HashMap<u64, Arc<Task>>>,
    next_id: AtomicU64,
    /// Host-bound ownership scope (see [`astra_task::ScopeHandle`]):
    /// stamped onto every spawned task and verified before any access.
    scope: astra_task::ScopeHandle,
}

/// Read-only task view for the host UI (preview panel, status display).
#[derive(Debug, Clone, Serialize)]
pub struct TaskSnapshot {
    pub id: u64,
    pub command: String,
    pub project_root: String,
    /// "running" or "exited"
    pub status: String,
    pub exit_code: Option<i32>,
    /// Seconds since spawn.
    pub runtime_secs: u64,
}

impl Default for ProcessManager {
    fn default() -> Self {
        Self::new()
    }
}

impl ProcessManager {
    pub fn new() -> Self {
        Self {
            tasks: Mutex::new(HashMap::new()),
            next_id: AtomicU64::new(1),
            scope: astra_task::ScopeHandle::default(),
        }
    }

    /// Bind the ownership scope handle (see [`astra_task::ScopeHandle`]).
    /// Shared with other managers so a host updates the active scope in one
    /// place on user switch. Unbound (default) = detached, no isolation.
    pub fn with_scope(mut self, scope: astra_task::ScopeHandle) -> Self {
        self.scope = scope;
        self
    }

    fn visible(&self, task_scope: &Option<String>) -> bool {
        astra_task::scope_visible(&self.scope.current(), task_scope)
    }

    /// Scoped lookup: `None` when the task does not exist OR belongs to
    /// another scope (same not-found semantics, no existence leak).
    /// Module-private: exposes the private `Task` type.
    fn lookup(&self, id: u64) -> Option<Arc<Task>> {
        let tasks = self
            .tasks
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let t = tasks.get(&id)?;
        self.visible(&t.scope).then(|| Arc::clone(t))
    }

    /// Scoped entries for listing (id → task), visibility-filtered.
    /// Module-private: exposes the private `Task` type.
    fn entries(&self) -> Vec<(u64, Arc<Task>)> {
        let tasks = self
            .tasks
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        tasks
            .iter()
            .filter(|(_, t)| self.visible(&t.scope))
            .map(|(id, t)| (*id, Arc::clone(t)))
            .collect()
    }

    /// Spawn a background process in `root`; returns its numeric task id.
    /// Public for the astra-task `ShellTaskBackend` start path.
    pub fn spawn(&self, command: &str, root: &std::path::Path) -> Result<u64> {
        {
            let mut tasks = self
                .tasks
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            // The cap bounds CONCURRENTLY ALIVE processes, not history: count
            // only tasks whose exit has not been observed yet. Exited entries
            // stay in the map (post-exit shell_status / exit-code queries),
            // but are evicted oldest-first to keep room for new spawns.
            let alive = tasks
                .values()
                .filter(|t| {
                    t.exit
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner())
                        .is_none()
                })
                .count();
            let mut exited: Vec<u64> = tasks
                .iter()
                .filter(|(_, t)| {
                    t.exit
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner())
                        .is_some()
                })
                .map(|(id, _)| *id)
                .collect();
            exited.sort_unstable();
            // Evict oldest exited entries so the new task fits under the cap.
            let overflow = (tasks.len() + 1).saturating_sub(MAX_TASKS);
            for id in exited.into_iter().take(overflow) {
                tasks.remove(&id);
            }
            if alive >= MAX_TASKS {
                return Err(Error::tool(
                    "shell_background",
                    format!(
                        "background task limit reached ({MAX_TASKS} running); use shell_kill to stop tasks you no longer need first"
                    ),
                ));
            }
        }

        let shell = astra_process::agent_shell()
            .map_err(|e| Error::tool("shell_background", e.to_string()))?;
        let mut cmd = shell.command(command);
        // Enriched child PATH: see shell_tool.rs — GUI-launched hosts miss
        // version-manager / Homebrew dirs, so user commands inside the
        // background shell would otherwise not resolve.
        cmd.env("PATH", astra_process::enriched_path());
        cmd.current_dir(root)
            .kill_on_drop(true)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped());
        // Own process group on unix so we can kill the whole tree
        // (npm → vite → esbuild) later, not just the direct child.
        #[cfg(unix)]
        cmd.process_group(0);
        astra_process::hide_console_window(&mut cmd);

        let mut child = cmd
            .spawn()
            .map_err(|e| Error::tool("shell_background", format!("failed to spawn: {e}")))?;
        // Windows: Job Object with kill-on-close, so cancelling the task or
        // exiting the app takes the whole tree down (P0-3). On unix this is
        // the process-group handle (the child leads its own group above).
        let group = astra_process::ProcessGroup::attach_owned(&child);

        let id = self.next_id.fetch_add(1, Ordering::Relaxed);
        let log = Arc::new(Mutex::new(LogBuffer::new()));

        // Drain stdout/stderr into the shared buffer until EOF.
        if let Some(out) = child.stdout.take() {
            let log = Arc::clone(&log);
            tokio::spawn(async move {
                let mut out = out;
                let mut buf = [0u8; 8192];
                loop {
                    match tokio::io::AsyncReadExt::read(&mut out, &mut buf).await {
                        Ok(0) | Err(_) => break,
                        Ok(n) => log
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner())
                            .append(&buf[..n]),
                    }
                }
            });
        }
        if let Some(err) = child.stderr.take() {
            let log = Arc::clone(&log);
            tokio::spawn(async move {
                let mut err = err;
                let mut buf = [0u8; 8192];
                loop {
                    match tokio::io::AsyncReadExt::read(&mut err, &mut buf).await {
                        Ok(0) | Err(_) => break,
                        Ok(n) => log
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner())
                            .append(&buf[..n]),
                    }
                }
            });
        }

        // Reaper: owns the child and awaits its exit asynchronously (OS-driven
        // notification — no 50ms polling loop). A kill signal terminates the
        // direct child as backstop (the process group / Job Object usually
        // already took the tree down).
        let exit = Arc::new(Mutex::new(None::<ExitInfo>));
        let (kill_tx, mut kill_rx) = tokio::sync::mpsc::unbounded_channel::<()>();
        let reap_exit = Arc::clone(&exit);
        tokio::spawn(async move {
            let mut child = child;
            let status = tokio::select! {
                res = child.wait() => res,
                _ = kill_rx.recv() => {
                    let _ = child.start_kill();
                    child.wait().await
                }
            };
            // A wait/probe error must not leave the task stuck at "running"
            // forever (the chip would never clear); record an unknown exit.
            let code = status.ok().and_then(|s| s.code());
            *reap_exit
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(ExitInfo { code });
        });

        let task = Arc::new(Task {
            command: command.to_string(),
            project_root: root.to_path_buf(),
            started_at: Instant::now(),
            kill_tx,
            group,
            log,
            exit,
            read_cursor: Mutex::new(0),
            scope: self.scope.current(),
        });
        self.tasks
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(id, task);
        Ok(id)
    }

    /// Kill a task's whole process tree. Returns true when a task was found
    /// and termination was requested. Public for the astra-task
    /// `ShellTaskBackend` cancel path. Scope-checked: a task of another scope
    /// is not found (no kill, no existence leak).
    pub fn kill(&self, id: u64) -> bool {
        let Some(task) = self.lookup(id) else {
            return false;
        };
        // Hold the exit lock across the decision and the signal so the reaper
        // cannot record exit in between (the previous check/signal gap let a
        // just-exited PID be signalled again).
        let exit = task
            .exit
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if exit.is_none() {
            // Whole tree first (unix process group / windows Job Object),
            // then signal the reaper to terminate the direct child as backstop.
            if let Some(group) = &task.group {
                group.kill();
            }
            let _ = task.kill_tx.send(());
        }
        true
    }

    /// Kill everything still alive; called on app exit (Drop).
    fn kill_all(&self) {
        let ids: Vec<u64> = {
            self.tasks
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .keys()
                .copied()
                .collect()
        };
        for id in ids {
            self.kill(id);
        }
    }

    /// Read-only view of every task visible under the current scope (host
    /// UI / preview panel).
    pub fn snapshot(&self) -> Vec<TaskSnapshot> {
        self.entries()
            .iter()
            .map(|(id, t)| TaskSnapshot {
                id: *id,
                command: t.command.clone(),
                project_root: t.project_root.display().to_string(),
                status: t.status_label().to_string(),
                exit_code: t
                    .exit
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .as_ref()
                    .and_then(|e| e.code),
                runtime_secs: t.started_at.elapsed().as_secs(),
            })
            .collect()
    }

    /// Full retained log of a task (tail-capped), for URL detection and UI.
    /// Scope-checked: another scope's task reads as not-found.
    pub fn full_log(&self, id: u64) -> Option<String> {
        let t = self.lookup(id)?;
        let bytes = t
            .log
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .read_since(0)
            .1;
        Some(astra_process::decode_bytes(&bytes))
    }

    /// Exit probe of one task for the astra-task `ShellTaskBackend`:
    /// `None` = unknown id (or another scope's task).
    pub fn exit_status(&self, id: u64) -> Option<ProcessExit> {
        let t = self.lookup(id)?;
        let exit = t
            .exit
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        Some(
            exit.as_ref()
                .map_or(ProcessExit::Running, |e| ProcessExit::Exited(e.code)),
        )
    }
}

impl Drop for ProcessManager {
    fn drop(&mut self) {
        self.kill_all();
    }
}

/// Accept a background-task id in any spelling the model may emit: the
/// ProcessManager's numeric id (JSON integer or numeric string) or the
/// unified `task_N` id minted by the TaskManager on adoption. The unified form resolves through the stored handle
/// (`external_id` = the process id), so both id namespaces stay valid
/// everywhere instead of splitting the tool surface in two.
async fn resolve_task_id(
    raw: Option<&Value>,
    tool: &str,
    tasks: Option<&TaskManager>,
) -> Result<u64> {
    let raw = raw.ok_or_else(|| {
        Error::tool(
            tool,
            "missing task_id (integer or \"task_N\"; call shell_status without task_id to list)",
        )
    })?;
    if let Some(n) = raw.as_u64() {
        return Ok(n);
    }
    let s = raw.as_str().map(str::trim).unwrap_or("");
    if s.is_empty() {
        return Err(Error::tool(tool, "missing task_id"));
    }
    if s.starts_with("task_") {
        let Some(tasks) = tasks else {
            return Err(Error::tool(
                tool,
                format!(
                    "unified task ids are unavailable in this host; use the numeric task_id from shell_background (got {s})"
                ),
            ));
        };
        let handle = tasks
            .handle(&astra_task::task::TaskId(s.to_string()))
            .await
            .filter(|h| h.kind == "shell")
            .ok_or_else(|| Error::tool(tool, format!("task not found: {s}")))?;
        return handle
            .external_id
            .parse::<u64>()
            .map_err(|_| Error::tool(tool, format!("task {s} is not a shell task")));
    }
    s.parse::<u64>().map_err(|_| {
        Error::tool(
            tool,
            format!("invalid task_id: {s} (expected the numeric id or the unified \"task_N\" id)"),
        )
    })
}

/// Head and tail character budgets when truncating background log output.
const STATUS_OUTPUT_HEAD: usize = 2_000;
const STATUS_OUTPUT_TAIL: usize = STATUS_OUTPUT_CAP - STATUS_OUTPUT_HEAD;

fn cap_text(s: String) -> String {
    let total = s.chars().count();
    if total <= STATUS_OUTPUT_CAP {
        return s;
    }
    let head_end = s
        .char_indices()
        .nth(STATUS_OUTPUT_HEAD)
        .map(|(i, _)| i)
        .unwrap_or(s.len());
    let tail_start = s
        .char_indices()
        .nth(total - STATUS_OUTPUT_TAIL)
        .map(|(i, _)| i)
        .unwrap_or(0);
    let omitted = total - STATUS_OUTPUT_HEAD - STATUS_OUTPUT_TAIL;
    format!(
        "{}\n\n…({omitted} chars omitted; showing first {STATUS_OUTPUT_HEAD} and last {STATUS_OUTPUT_TAIL} chars of {total} total)…\n\n{}",
        &s[..head_end],
        &s[tail_start..]
    )
}

fn lossy_capped(bytes: &[u8]) -> String {
    if bytes.is_empty() {
        return String::new();
    }
    // Encoding-aware (P0-2): UTF-8 first, Windows ANSI code page fallback —
    // the buffer may start mid-character after tail trimming, which the
    // decoder absorbs instead of dropping the line.
    cap_text(astra_process::decode_bytes(bytes))
}

/// Extract local dev-server URLs from process output. Recognizes the common
/// banner shapes (vite/next/uvicorn/webpack …): `http://localhost:PORT` and
/// `http://127.0.0.1:PORT`, optionally with a path. Duplicates collapse;
/// order is stable (first appearance first). Returns absolute base URLs.
pub fn detect_local_urls(log: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut rest = log;
    while let Some(pos) = match (rest.find("http://localhost"), rest.find("http://127.0.0.1")) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (Some(a), None) | (None, Some(a)) => Some(a),
        (None, None) => None,
    } {
        let start = &rest[pos..];
        let end = start
            .find(|c: char| c.is_whitespace() || matches!(c, '"' | '\'' | '`' | '<' | '>' | ')'))
            .unwrap_or(start.len());
        let url = start[..end].trim_end_matches(['.', ',', ';', ':', '!']);
        // Normalize 127.0.0.1 → localhost for one canonical preview URL.
        let normalized = match url.strip_prefix("http://127.0.0.1") {
            Some(stripped) => format!("http://localhost{stripped}"),
            None => url.to_string(),
        };
        if !out.contains(&normalized) {
            out.push(normalized);
        }
        rest = &rest[pos + end..];
    }
    out
}

// ===== shell_background =====

struct ShellBackground {
    root: PathBuf,
    manager: Arc<ProcessManager>,
    /// Optional TaskManager: spawned processes are adopted
    /// into the unified task runtime so task_status / task_result / task_cancel
    /// can track them. `None` keeps the legacy behavior (pure shell tools).
    tasks: Option<Arc<TaskManager>>,
    texts: astra_permission::SharedTextPack,
    /// Base text + the real execution environment (shell/syntax/encoding).
    description: String,
}

#[async_trait]
impl AgentTool for ShellBackground {
    fn name(&self) -> &str {
        "shell_background"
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
                "command": { "type": "string", "description": "The command to run in the background (no $VAR-style interpolation; use literal values)" },
                "cwd": { "type": "string", "description": "Optional working directory relative to the project root (must stay inside the project; defaults to the project root)" }
            },
            "required": ["command"]
        })
    }
    async fn call(&self, args: Value, _ctx: &ToolContext) -> Result<ToolOutput> {
        let command = args
            .get("command")
            .and_then(|v| v.as_str())
            .ok_or_else(|| Error::tool("shell_background", "missing command"))?;
        if let Some(reason) = astra_permission::shell_veto_reason_with(command, &self.texts) {
            return Err(Error::tool("shell_background", reason));
        }
        let work_dir = crate::shell_tool::resolve_shell_cwd(
            &self.root,
            args.get("cwd").and_then(|v| v.as_str()),
            "shell_background",
            &self.texts,
        )
        .await?;
        let id = self.manager.spawn(command, &work_dir)?;
        // Adopt into the unified task runtime. run_id is observation-only (D1); a
        // failed adopt (e.g. max_tasks reached) never blocks the spawn.
        let adopted = match &self.tasks {
            Some(tasks) => match tasks
                .adopt(
                    "tool_initiated".into(),
                    TaskSource::Shell {
                        command: command.to_string(),
                    },
                    TaskHandle {
                        kind: "shell".into(),
                        external_id: id.to_string(),
                    },
                )
                .await
            {
                Ok(view) => Some(view.id.0.clone()),
                Err(e) => {
                    tracing::warn!(
                        task = id,
                        error = %e,
                        "task adopt failed (process still runs)"
                    );
                    None
                }
            },
            None => None,
        };
        // Brief grace read: dev servers usually print their banner quickly;
        // including it here saves the model one round-trip.
        tokio::time::sleep(READ_GRACE).await;
        let (label, first_logs) = match self.manager.lookup(id) {
            Some(t) => {
                let (start, bytes) = t
                    .log
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .read_since(0);
                *t.read_cursor
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner()) = start + bytes.len() as u64;
                (t.status_label(), lossy_capped(&bytes))
            }
            None => ("running", String::new()),
        };
        let mut summary = format!(
            "Background task started task_id={id} (current status {label}). Use shell_status to view output, shell_kill to stop."
        );
        match adopted {
            Some(adopted_id) => summary.push_str(&format!(
                "\nAdopted into unified task tracking as task_id={adopted_id}: task_status / task_result / task_cancel accept this unified id; shell_status / shell_kill accept it too (or the numeric task_id above)."
            )),
            None => summary
                .push_str("\n(not adopted into unified task tracking; manageable only via shell_status / shell_kill)"),
        }
        if !first_logs.trim().is_empty() {
            summary.push_str(&format!("\nStartup output:\n{first_logs}"));
        }
        Ok(ToolOutput::from(summary))
    }
}

// ===== shell_status =====

struct ShellStatus {
    manager: Arc<ProcessManager>,
    /// Optional TaskManager: lets `task_id` accept the unified
    /// `task_N` id adopted at spawn, not just the numeric process id.
    tasks: Option<Arc<TaskManager>>,
}

#[async_trait]
impl AgentTool for ShellStatus {
    fn name(&self) -> &str {
        "shell_status"
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Shell
    }

    fn risk(&self) -> ToolRisk {
        ToolRisk::Low
    }
    fn description(&self) -> &str {
        "Show background task status and new log output. Without task_id, lists all tasks; \
         with task_id, returns output since the last read (repeated calls never re-consume context); \
         all=true returns the entire retained log. If a listening port appears in the logs, notify the user of the preview URL"
    }
    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "task_id": { "type": ["integer", "string"], "description": "Background task ID — the number from shell_background or the unified \"task_N\" id (omit to list all tasks)" },
                "all": { "type": "boolean", "description": "When true, return the entire retained log (default returns only the incremental output)" }
            }
        })
    }
    async fn call(&self, args: Value, _ctx: &ToolContext) -> Result<ToolOutput> {
        let want_all = args.get("all").and_then(|v| v.as_bool()).unwrap_or(false);
        let requested = match args.get("task_id") {
            Some(v) if !v.is_null() => {
                Some(resolve_task_id(Some(v), "shell_status", self.tasks.as_deref()).await?)
            }
            _ => None,
        };
        match requested {
            Some(id) => {
                let Some(task) = self.manager.lookup(id) else {
                    return Err(Error::tool("shell_status", format!("task not found: {id}")));
                };
                let (status_line, logs) = {
                    let exit = task
                        .exit
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    let runtime = task.started_at.elapsed().as_secs();
                    let status_line = match &*exit {
                        Some(info) => format!(
                            "task {id} exited ({})",
                            info.code
                                .map(|c| format!("exit code {c}"))
                                .unwrap_or_else(|| "killed".into())
                        ),
                        None => format!("task {id} running ({runtime}s elapsed)"),
                    };
                    let cursor = if want_all {
                        0
                    } else {
                        *task
                            .read_cursor
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner())
                    };
                    let (start, bytes) = task
                        .log
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner())
                        .read_since(cursor);
                    *task
                        .read_cursor
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner()) =
                        start + bytes.len() as u64;
                    (status_line, lossy_capped(&bytes))
                };
                let mut summary = status_line;
                if logs.trim().is_empty() {
                    summary.push_str("\n(no new output)");
                } else {
                    summary.push_str(&format!("\nNew output:\n{logs}"));
                }
                Ok(ToolOutput::from(summary))
            }
            None => {
                let tasks = self.manager.entries();
                if tasks.is_empty() {
                    return Ok(ToolOutput::from("no background tasks".to_string()));
                }
                let mut lines = Vec::new();
                for (id, t) in tasks.iter() {
                    lines.push(format!(
                        "task_id={} [{}] {} ({}, {}s)",
                        id,
                        t.status_label(),
                        t.command,
                        t.project_root.display(),
                        t.started_at.elapsed().as_secs()
                    ));
                }
                Ok(ToolOutput::from(lines.join("\n")))
            }
        }
    }
}

// ===== shell_kill =====

struct ShellKill {
    manager: Arc<ProcessManager>,
    /// Optional TaskManager: lets `task_id` accept the unified
    /// `task_N` id adopted at spawn, not just the numeric process id.
    tasks: Option<Arc<TaskManager>>,
}

#[async_trait]
impl AgentTool for ShellKill {
    fn name(&self) -> &str {
        "shell_kill"
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Shell
    }

    fn risk(&self) -> ToolRisk {
        ToolRisk::High
    }
    fn description(&self) -> &str {
        "Stop a background task (terminates its entire process tree, e.g. vite/esbuild launched by npm are killed too)"
    }
    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "task_id": { "type": ["integer", "string"], "description": "ID of the background task to stop — the number from shell_background or the unified \"task_N\" id" }
            },
            "required": ["task_id"]
        })
    }
    async fn call(&self, args: Value, _ctx: &ToolContext) -> Result<ToolOutput> {
        let id = resolve_task_id(args.get("task_id"), "shell_kill", self.tasks.as_deref()).await?;
        if !self.manager.kill(id) {
            return Err(Error::tool("shell_kill", format!("task not found: {id}")));
        }
        // Give the reaper a moment so the reply reflects the final state.
        tokio::time::sleep(Duration::from_millis(150)).await;
        let status = {
            let tasks = self
                .manager
                .tasks
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            match tasks.get(&id) {
                Some(t) => match &*t
                    .exit
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                {
                    Some(info) => format!(
                        "task {id} stopped ({})",
                        info.code
                            .map(|c| format!("exit code {c}"))
                            .unwrap_or_else(|| "killed".into())
                    ),
                    None => format!("task {id} termination requested (process group signal sent)"),
                },
                None => format!("task {id} not found"),
            }
        };
        Ok(ToolOutput::from(status))
    }
}

/// Register the background-shell toolset. `manager` is host-owned and shared
/// across every session/project (dev servers outlive sessions). Uses the
/// default `TextPack` (English) for built-in safety rule veto copy.
pub fn register(
    reg: crate::tool::ToolRegistry,
    root: &std::path::Path,
    manager: Arc<ProcessManager>,
    tasks: Option<Arc<TaskManager>>,
) -> crate::tool::ToolRegistry {
    register_with_texts(
        reg,
        root,
        manager,
        tasks,
        std::sync::Arc::new(astra_permission::TextPack::default()),
    )
}

/// Register the background-shell toolset with a host-injected copy pack.
pub fn register_with_texts(
    reg: crate::tool::ToolRegistry,
    root: &std::path::Path,
    manager: Arc<ProcessManager>,
    tasks: Option<Arc<TaskManager>>,
    texts: astra_permission::SharedTextPack,
) -> crate::tool::ToolRegistry {
    let description = format!(
        "Start a long-running command in the project root in the background (dev server / watch / long task); returns the task ID immediately. \
         Use shell_status to view output incrementally (to discover listening ports, build errors) and shell_kill to stop. \
         Dangerous commands such as privilege escalation or deleting the root are forbidden (built-in rules that confirmation cannot lift).\n\n\
         Execution environment (write commands for THIS shell):\n{}",
        astra_process::shell::environment_summary()
    );
    reg.register(ShellBackground {
        root: root.to_path_buf(),
        manager: Arc::clone(&manager),
        texts,
        tasks: tasks.clone(),
        description,
    })
    .register(ShellStatus {
        manager: Arc::clone(&manager),
        tasks: tasks.clone(),
    })
    .register(ShellKill { manager, tasks })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp_root(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "astra-shell-bg-{tag}-{}-{:?}",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn ctx() -> ToolContext {
        ToolContext {
            cancelled: tokio_util::sync::CancellationToken::new(),
            project_root: None,
            bridge: Arc::new(AllowBridge),

            deadline: None,
            run_id: None,
            tool_call_id: None,
        }
    }

    struct AllowBridge;

    #[async_trait]
    impl astra_permission::PermissionBridge for AllowBridge {
        async fn request(
            &self,
            _req: astra_permission::PermissionRequest,
        ) -> astra_permission::Decision {
            astra_permission::Decision::Allow
        }
    }

    fn bg_tool(root: &std::path::Path, mgr: &Arc<ProcessManager>) -> ShellBackground {
        ShellBackground {
            root: root.to_path_buf(),
            manager: Arc::clone(mgr),
            tasks: None,
            texts: std::sync::Arc::new(astra_permission::TextPack::default()),
            description: "test".into(),
        }
    }

    fn content(out: ToolOutput) -> String {
        out.content
    }

    #[tokio::test]
    async fn short_command_completes_with_exit_code_and_logs() {
        let mgr = Arc::new(ProcessManager::new());
        let tool = bg_tool(&tmp_root("done"), &mgr);
        // Agent shells are POSIX sh (unix) or PowerShell (windows); both use
        // `;` as a statement separator and `exit N` for the exit code.
        let command = "echo hello-bg; exit 3";
        let out = content(
            tool.call(json!({ "command": command }), &ctx())
                .await
                .unwrap(),
        );
        assert!(
            out.contains("task_id="),
            "summary should carry task id: {out}"
        );
        let id: u64 = out
            .split("task_id=")
            .nth(1)
            .and_then(|s| s.split(&['(', ' '][..]).next())
            .and_then(|s| s.parse().ok())
            .expect("parseable task id");

        // Wait for the reaper to record exit.
        for _ in 0..50 {
            {
                let tasks = mgr
                    .tasks
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                if tasks
                    .get(&id)
                    .map(|t| {
                        t.exit
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner())
                            .is_some()
                    })
                    .unwrap_or(false)
                {
                    break;
                }
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }

        let status = ShellStatus {
            manager: Arc::clone(&mgr),
            tasks: None,
        };
        let out = content(
            status
                .call(json!({ "task_id": id, "all": true }), &ctx())
                .await
                .unwrap(),
        );
        assert!(out.contains("exited"), "status should report exit: {out}");
        assert!(
            out.contains("exit code 3"),
            "exit code surfaced to model: {out}"
        );
        assert!(out.contains("hello-bg"), "stdout captured: {out}");
    }

    #[tokio::test]
    async fn spawn_is_adopted_into_task_manager_when_present() {
        let mgr = Arc::new(ProcessManager::new());
        let root = tmp_root("adopt");
        // Same ProcessManager shared between tool and backend (host wiring).
        let task_mgr = Arc::new(astra_task::TaskManager::new(8, None).with_backend(Arc::new(
            crate::task_backend::ShellTaskBackend::new(root.clone(), Arc::clone(&mgr)),
        )));
        let tool = ShellBackground {
            root,
            manager: Arc::clone(&mgr),
            tasks: Some(Arc::clone(&task_mgr)),
            texts: std::sync::Arc::new(astra_permission::TextPack::default()),
            description: "test".into(),
        };
        let out = content(
            tool.call(json!({ "command": "echo adopted; exit 0" }), &ctx())
                .await
                .unwrap(),
        );
        assert!(
            out.contains("Adopted into unified task tracking as task_id=task_"),
            "summary should surface the unified task id: {out}"
        );
        let unified_id = out
            .split("Adopted into unified task tracking as task_id=")
            .nth(1)
            .and_then(|s| s.split(&[':', ' '][..]).next())
            .expect("unified task id in summary")
            .to_string();

        // The adopted task is queryable through the task tools' path.
        let unified = astra_task::task::TaskId(unified_id);
        let status = task_mgr
            .refresh(&unified)
            .await
            .expect("adopted task visible to TaskManager");
        // Wait for the reaper to record exit, then refresh converges.
        let mut final_status = status;
        for _ in 0..50 {
            if final_status == astra_task::task::TaskStatus::Completed {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
            final_status = task_mgr.refresh(&unified).await.expect("refresh");
        }
        assert_eq!(
            final_status,
            astra_task::task::TaskStatus::Completed,
            "adopted shell task should reach Completed"
        );
        let result = task_mgr.result(&unified).await.expect("result");
        assert!(
            result.text.contains("adopted"),
            "result text should carry process output: {:?}",
            result.text
        );
    }

    #[tokio::test]
    async fn shell_tools_accept_unified_task_id_and_numeric_string() {
        let mgr = Arc::new(ProcessManager::new());
        let root = tmp_root("unified-id");
        // Same ProcessManager shared between tool and backend (host wiring).
        let task_mgr = Arc::new(astra_task::TaskManager::new(8, None).with_backend(Arc::new(
            crate::task_backend::ShellTaskBackend::new(root.clone(), Arc::clone(&mgr)),
        )));
        let tool = ShellBackground {
            root,
            manager: Arc::clone(&mgr),
            tasks: Some(Arc::clone(&task_mgr)),
            texts: std::sync::Arc::new(astra_permission::TextPack::default()),
            description: "test".into(),
        };
        let out = content(
            tool.call(json!({ "command": "sleep 30" }), &ctx())
                .await
                .unwrap(),
        );
        let unified_id = out
            .split("Adopted into unified task tracking as task_id=")
            .nth(1)
            .and_then(|s| s.split(&[':', ' '][..]).next())
            .expect("unified task id in summary")
            .to_string();

        // The exact failure that motivated the dual-id fix: killing by the
        // unified id reported in the adoption line.
        let kill = ShellKill {
            manager: Arc::clone(&mgr),
            tasks: Some(Arc::clone(&task_mgr)),
        };
        let out = content(
            kill.call(json!({ "task_id": unified_id }), &ctx())
                .await
                .unwrap(),
        );
        assert!(
            out.contains("stopped") || out.contains("termination requested"),
            "unified id should be killable: {out}"
        );

        // Numeric string form stays valid too (status on a fresh spawn).
        let out = content(
            tool.call(json!({ "command": "echo numstr; exit 0" }), &ctx())
                .await
                .unwrap(),
        );
        let numeric_id = out
            .split("task_id=")
            .nth(1)
            .and_then(|s| s.split(&['(', ' '][..]).next())
            .expect("numeric task id")
            .to_string();
        let status = ShellStatus {
            manager: Arc::clone(&mgr),
            tasks: Some(Arc::clone(&task_mgr)),
        };
        let out = content(
            status
                .call(json!({ "task_id": numeric_id }), &ctx())
                .await
                .unwrap(),
        );
        assert!(out.contains("task"), "numeric string id accepted: {out}");

        // Without a TaskManager the unified id degrades with a clear message.
        let kill_bare = ShellKill {
            manager: Arc::clone(&mgr),
            tasks: None,
        };
        let err = kill_bare
            .call(json!({ "task_id": "task_1" }), &ctx())
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("unified task ids are unavailable"),
            "clear degradation message: {err}"
        );
    }

    #[tokio::test]
    async fn incremental_reads_do_not_repeat_output() {
        let mgr = Arc::new(ProcessManager::new());
        let tool = bg_tool(&tmp_root("incr"), &mgr);
        let out = content(
            tool.call(json!({ "command": "echo one-line" }), &ctx())
                .await
                .unwrap(),
        );
        let id: u64 = out
            .split("task_id=")
            .nth(1)
            .and_then(|s| s.split(&['(', ' '][..]).next())
            .and_then(|s| s.parse().ok())
            .unwrap();

        // The line may be consumed either by the grace read (returned in
        // `out`) or by the first incremental status — but never twice.
        let status = ShellStatus {
            manager: Arc::clone(&mgr),
            tasks: None,
        };
        let a = content(status.call(json!({ "task_id": id }), &ctx()).await.unwrap());
        let b = content(status.call(json!({ "task_id": id }), &ctx()).await.unwrap());
        let count = |s: &str| s.matches("one-line").count();
        assert!(
            count(&out) + count(&a) + count(&b) == 1,
            "line must be served exactly once: spawn={out:?} a={a:?} b={b:?}"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn kill_terminates_process_tree() {
        let mgr = Arc::new(ProcessManager::new());
        let tool = bg_tool(&tmp_root("kill"), &mgr);
        // A shell that spawns a child; killing the group must end both.
        let out = content(
            tool.call(json!({ "command": "sleep 30 & sleep 30" }), &ctx())
                .await
                .unwrap(),
        );
        let id: u64 = out
            .split("task_id=")
            .nth(1)
            .and_then(|s| s.split(&['(', ' '][..]).next())
            .and_then(|s| s.parse().ok())
            .unwrap();

        let kill = ShellKill {
            manager: Arc::clone(&mgr),
            tasks: None,
        };
        let out = content(kill.call(json!({ "task_id": id }), &ctx()).await.unwrap());
        assert!(
            out.contains("stopped") || out.contains("termination requested"),
            "{out}"
        );

        for _ in 0..50 {
            {
                let tasks = mgr
                    .tasks
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                if tasks
                    .get(&id)
                    .map(|t| {
                        t.exit
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner())
                            .is_some()
                    })
                    .unwrap_or(false)
                {
                    break;
                }
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let exited = {
            let tasks = mgr
                .tasks
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            tasks
                .get(&id)
                .map(|t| {
                    t.exit
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner())
                        .is_some()
                })
                .unwrap_or(false)
        };
        assert!(exited, "task must reach exited state after kill");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn vetoed_command_is_rejected_before_spawn() {
        let mgr = Arc::new(ProcessManager::new());
        let tool = bg_tool(&tmp_root("veto"), &mgr);
        for cmd in ["sudo rm -rf x", "rm -rf /"] {
            let err = tool
                .call(json!({ "command": cmd }), &ctx())
                .await
                .unwrap_err()
                .to_string();
            assert!(!err.is_empty(), "veto must reject {cmd}");
        }
        assert!(
            mgr.tasks
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .is_empty(),
            "no task spawned on veto"
        );
    }

    #[tokio::test]
    async fn status_lists_all_tasks_and_reports_missing() {
        let mgr = Arc::new(ProcessManager::new());
        let status = ShellStatus {
            manager: Arc::clone(&mgr),
            tasks: None,
        };
        let out = status.call(json!({}), &ctx()).await.unwrap().content;
        assert!(out.contains("no background tasks"), "{out}");

        let tool = bg_tool(&tmp_root("list"), &mgr);
        tool.call(json!({ "command": "sleep 5" }), &ctx())
            .await
            .unwrap();
        let out = status.call(json!({}), &ctx()).await.unwrap().content;
        assert!(out.contains("task_id=") && out.contains("running"), "{out}");

        let err = status
            .call(json!({ "task_id": 99999 }), &ctx())
            .await
            .unwrap_err()
            .to_string();
        assert!(err.contains("task not found"), "{err}");
    }

    /// The MAX_TASKS cap bounds concurrently alive processes, not history:
    /// exited entries must be evicted to make room for a new spawn instead of
    /// failing with "limit reached" (regression: the table never removed
    /// entries, so 16 historical commands permanently blocked new ones).
    #[cfg(unix)]
    #[tokio::test]
    async fn spawn_evicts_exited_entries_at_task_cap() {
        let mgr = Arc::new(ProcessManager::new());
        let tool = bg_tool(&tmp_root("evict"), &mgr);
        // Fill the table with MAX_TASKS tasks that exit immediately.
        for _ in 0..16 {
            tool.call(json!({ "command": "true" }), &ctx())
                .await
                .unwrap();
        }
        // Wait until every entry has been reaped as exited.
        for _ in 0..100 {
            let all_exited = mgr.tasks.lock().unwrap().values().all(|t| {
                t.exit
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .is_some()
            });
            if all_exited
                && mgr
                    .tasks
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .len()
                    >= 16
            {
                break;
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        assert_eq!(
            mgr.tasks
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .len(),
            16,
            "history preserved"
        );
        // Without eviction this spawn would fail with "limit reached".
        let out = content(
            tool.call(json!({ "command": "echo ok" }), &ctx())
                .await
                .unwrap(),
        );
        assert!(out.contains("task_id="), "spawn must succeed, got: {out}");
        // At least one exited entry was evicted to make room.
        assert!(
            mgr.tasks
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .len()
                <= 16
        );
    }

    /// A reaper probe error must record an unknown exit instead of leaving
    /// the task stuck at "running" forever (chip would never clear).
    #[tokio::test]
    async fn reaper_error_path_records_unknown_exit() {
        // Directly exercise the invariant the reaper must uphold: exit info is
        // always set on every loop exit path. We assert the mapping by
        // checking that an injected Err-equivalent state (exit info present
        // with code None) reads as "exited", never "running".
        let t = Task {
            command: "x".into(),
            project_root: std::path::PathBuf::from("."),
            started_at: Instant::now(),
            kill_tx: {
                let (tx, _rx) = tokio::sync::mpsc::unbounded_channel();
                tx
            },
            group: None,
            log: Arc::new(Mutex::new(LogBuffer::new())),
            exit: Arc::new(Mutex::new(Some(ExitInfo { code: None }))),
            read_cursor: Mutex::new(0),
            scope: None,
        };
        assert_eq!(t.status_label(), "exited");
    }

    #[test]
    fn detect_local_urls_finds_vite_and_localhost_banners() {
        let log = "\
  VITE v6.4.4  ready in 231 ms\n\n  ➜  Local:   http://localhost:5173/\n  ➜  Network: http://192.168.1.5:5173/\n";
        assert_eq!(detect_local_urls(log), vec!["http://localhost:5173/"]);
    }

    #[test]
    fn detect_local_urls_normalizes_loopback_and_collapses_duplicates() {
        let log = "Serving at http://127.0.0.1:8000 and http://localhost:8000/docs\n";
        assert_eq!(
            detect_local_urls(log),
            vec!["http://localhost:8000", "http://localhost:8000/docs"]
        );
    }

    #[test]
    fn detect_local_urls_ignores_non_local_and_plain_text() {
        assert!(detect_local_urls("see https://example.com and http://192.168.0.1:3\n").is_empty());
        assert!(detect_local_urls("no urls here at all").is_empty());
    }

    #[test]
    fn detect_local_urls_strips_trailing_punctuation() {
        let log = "ready at http://localhost:3000.\n";
        assert_eq!(detect_local_urls(log), vec!["http://localhost:3000"]);
    }

    #[tokio::test]
    async fn full_log_and_snapshot_expose_task_state() {
        let mgr = Arc::new(ProcessManager::new());
        let tool = bg_tool(&tmp_root("snap"), &mgr);
        let out = content(
            tool.call(json!({ "command": "echo snap-line" }), &ctx())
                .await
                .unwrap(),
        );
        let id: u64 = out
            .split("task_id=")
            .nth(1)
            .and_then(|s| s.split(&['(', ' '][..]).next())
            .and_then(|s| s.parse().ok())
            .unwrap();
        // full_log may race the stdout reader; either it has the line or the
        // buffer is still empty — but it must never be None.
        let log = mgr.full_log(id).expect("task exists");
        assert!(log.is_empty() || log.contains("snap-line"), "{log:?}");
        let snap = mgr.snapshot();
        assert_eq!(snap.len(), 1);
        assert_eq!(snap[0].id, id);
        assert!(snap[0].status == "running" || snap[0].status == "exited");
        assert_eq!(snap[0].command, "echo snap-line");
    }
    // ===== scope isolation (stamp at spawn, verify before every access) =====

    #[test]
    fn cap_text_preserves_head_and_tail_on_char_boundary() {
        let head_marker = "BG_HEAD_开始";
        let tail_marker = "BG_TAIL_结束";
        let s = format!(
            "{head_marker}{}{tail_marker}",
            "日".repeat(STATUS_OUTPUT_CAP + 400)
        );
        let capped = cap_text(s);
        assert!(capped.starts_with(head_marker));
        assert!(capped.ends_with(tail_marker));
        assert!(capped.contains("chars omitted"));
    }

    #[tokio::test]
    async fn scoped_process_tasks_hidden_from_other_scope() {
        let scope = astra_task::ScopeHandle::new();
        scope.set(Some("account-a".into()));
        let mgr = Arc::new(ProcessManager::new().with_scope(scope.clone()));
        let tool = bg_tool(&tmp_root("scoped"), &mgr);
        let out = content(
            tool.call(json!({ "command": "echo scoped-hi" }), &ctx())
                .await
                .unwrap(),
        );
        assert!(out.contains("task_id="), "spawn ok: {out}");
        let id: u64 = out
            .split("task_id=")
            .nth(1)
            .and_then(|s| s.split(&['(', ' '][..]).next())
            .and_then(|s| s.parse().ok())
            .expect("parseable task id");

        // Same scope: visible everywhere.
        assert!(mgr.lookup(id).is_some());
        assert_eq!(mgr.entries().len(), 1);
        assert_eq!(mgr.snapshot().len(), 1);
        assert!(mgr.full_log(id).is_some());
        assert!(mgr.exit_status(id).is_some());

        // Another scope: not-found semantics on every surface.
        scope.set(Some("account-b".into()));
        assert!(mgr.lookup(id).is_none());
        assert!(mgr.entries().is_empty());
        assert!(mgr.snapshot().is_empty());
        assert!(mgr.full_log(id).is_none());
        assert!(mgr.exit_status(id).is_none());
        assert!(!mgr.kill(id), "cross-scope kill must be refused");

        // Owner scope restored: visible and controllable again.
        scope.set(Some("account-a".into()));
        assert!(mgr.lookup(id).is_some());
        assert!(mgr.kill(id), "owner scope can kill");
    }
}
