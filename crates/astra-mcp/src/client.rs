//! MCP stdio client: spawn, initialize handshake, tool discovery, tool call,
//! shutdown. Thin wrapper over the `rmcp` SDK  that pins the
//! bounds and semantics this spec freezes:
//!
//! - D8: `isError=true` is a *failure result for the model* (`McpToolResult::Failed`),
//!   not a protocol error; protocol/transport/timeout failures are errors.
//!   Neither is ever retried automatically.
//! - D7: result text is the join of text content blocks; non-text content is
//!   replaced by a bounded placeholder.
//! - D10: the child process is spawned directly (no shell) with a minimal
//!   base environment (PATH/HOME/TMPDIR — locators, not credentials) plus the
//!   explicit whitelist from config; nothing else is inherited.
//! - D11: discovery is bounded (`max_tools`; truncated lists fail the load).

use astra_error::{Error, Result};
use rmcp::model::{
    CallToolRequestParams, ClientCapabilities, ClientConfig, ClientRequest, ContentBlock,
    CreateTaskResult, CustomRequest, ErrorCode, Implementation, PaginatedRequestParams,
    ServerResult, Tool,
};
use rmcp::service::{serve_client, RoleClient, RunningService};
use rmcp::transport::TokioChildProcess;
use std::collections::HashSet;
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tokio_util::sync::CancellationToken;

/// Defaults frozen in; astra-config overrides them in M3.
impl Default for McpClientOptions {
    fn default() -> Self {
        Self {
            startup_timeout: Duration::from_secs(10),
            call_timeout: Duration::from_secs(60),
            max_tools: 128,
        }
    }
}

/// Boundedness knobs (D11).
#[derive(Debug, Clone)]
pub struct McpClientOptions {
    /// Handshake budget: process spawn + initialize round trip.
    pub startup_timeout: Duration,
    /// Per-request budget for tools/list and tools/call.
    pub call_timeout: Duration,
    /// Discovery guard: exceeding this fails the load (truncated tool lists
    /// are more dangerous than failure — silent tool loss).
    pub max_tools: usize,
}

/// stdio spawn description (D10). The child is started directly from
/// `program` — never via a shell — and receives a minimal base environment
/// plus the explicit `env` whitelist (which overrides base entries).
/// Base env = `PATH` / `HOME` / `TMPDIR`: locators, not credentials, and
/// prerequisites for ecosystem-standard launch forms like `npx -y …`,
/// `uvx …`, `#!/usr/bin/env …` (v1.1 rev.: a bare `env_clear` leaves even PATH
/// unavailable, so no standard-form server could spawn).
#[derive(Debug, Clone, Default)]
pub struct McpSpawnConfig {
    pub program: String,
    pub args: Vec<String>,
    /// Explicit environment whitelist; secrets go here, not on argv.
    pub env: Vec<(String, String)>,
    /// Working directory for the server process. `None` inherits the host
    /// process cwd — which under a GUI launcher is `/` (unwritable), breaking
    /// servers that write relative paths (e.g. Playwright's `.playwright-mcp/`
    /// snapshots). Hosts should set this to the session workspace or the user
    /// home directory.
    pub cwd: Option<std::path::PathBuf>,
}

// Program resolution lives in the `astra-process` crate (shared with the
// built-in tools): bare names are resolved through host PATH + fallback
// dirs → login shell → version-manager shim dirs → interactive login shell.

/// Result of a `tools/call` that reached the server (D8 failure semantics).
#[derive(Debug, Clone, PartialEq)]
pub enum McpToolResult {
    /// Server completed the call (`isError` absent or false).
    Success { text: String },
    /// Server delivered the call but execution failed (`isError=true`).
    /// Returned to the model as a failed result; never auto-retried.
    Failed { text: String },
    /// SEP-2663 (D6 rev.): the server materialized a task for this call.
    /// Carries seed state (`Task`: task_id/status/poll_interval_ms/ttl_ms
    /// etc.) — the adapter adopts it into the global TaskManager and the model
    /// gets a unified task_id (D1 polling path).
    /// Box suppresses large_enum_variant (the other variants are small text
    /// strings).
    Task(Box<CreateTaskResult>),
}

/// Upper bound for waiting on transport closure when shutting down a shared
/// connection.
const SHUTDOWN_DRAIN: Duration = Duration::from_secs(5);

/// `task` augmentation TTL (ms) for the D6 negotiation path: the retention
/// period the client requests from the server. Fixed in v1; may move into
/// config later.
const TASK_AUGMENT_TTL_MS: u64 = 600_000;

/// One live connection to one MCP server (stdio subprocess).
pub struct McpConnection {
    service: RunningService<RoleClient, ClientConfig>,
    call_timeout: Duration,
    max_tools: usize,
    /// D6 negotiation learning cache: tools confirmed to need task
    /// augmentation (recorded after the first call is rejected with
    /// `-32601 task augmentation`; later calls go straight to the augmented
    /// path).
    task_augmented_tools: Mutex<HashSet<String>>,
}

impl McpConnection {
    /// Spawn the server subprocess and run the initialize handshake.
    ///
    /// Fails (and kills the child) when the handshake exceeds
    /// `options.startup_timeout` or the server rejects negotiation.
    pub async fn connect(spawn: McpSpawnConfig, options: McpClientOptions) -> Result<Self> {
        let resolved = astra_process::resolve(&spawn.program).await;
        let mut command = tokio::process::Command::new(&resolved.program);
        command
            .args(&spawn.args)
            .env_clear()
            // D10 base env (v1.1): locators, not credentials. Whitelisted
            // entries below are applied afterwards and win on conflict.
            // The resolved bin dir leads the child PATH so shebang
            // re-resolution (`#!/usr/bin/env node`) succeeds even on
            // GUI-launched hosts whose inherited PATH misses it.
            .env(
                "PATH",
                astra_process::child_path(resolved.path_prepend.as_deref())
                    .to_string_lossy()
                    .into_owned(),
            );
        // POSIX home/tmp locators. Windows rarely sets `HOME`; fall back to
        // `USERPROFILE`/`TEMP` instead of the POSIX `/tmp`.
        #[cfg(windows)]
        {
            if let Ok(home) = std::env::var("USERPROFILE") {
                command.env("HOME", home);
            }
            if let Ok(tmp) = std::env::var("TEMP").or_else(|_| std::env::var("TMP")) {
                command.env("TMPDIR", tmp);
            }
        }
        #[cfg(not(windows))]
        command
            .env(
                "HOME",
                std::env::var("HOME").unwrap_or_else(|_| "/tmp".into()),
            )
            .env(
                "TMPDIR",
                socket_safe_tmpdir(std::env::var("TMPDIR").ok().as_deref()),
            );
        // Windows: `.cmd`/`.bat` wrappers run through cmd.exe, and node
        // hard-fails at boot without system locators (missing `SystemRoot`
        // aborts it with an `ncrypto::CSPRNG` assertion, closing stdio
        // before the initialize handshake). These are system locators, not
        // credentials (D10); user-provided `spawn.env` still wins below.
        #[cfg(windows)]
        for key in [
            "SystemRoot",
            "windir",
            "ComSpec",
            "PATHEXT",
            "SystemDrive",
            "TEMP",
            "TMP",
            "USERPROFILE",
            "APPDATA",
            "LOCALAPPDATA",
        ] {
            if let Ok(value) = std::env::var(key) {
                command.env(key, value);
            }
        }
        command.envs(spawn.env.iter().map(|(k, v)| (k.as_str(), v.as_str())));
        // Session workspace (see McpSpawnConfig::cwd): without it a GUI host
        // leaves the child at `/`, where relative-path writes fail.
        if let Some(cwd) = &spawn.cwd {
            command.current_dir(cwd);
        }
        // Own process group: the supervisor can end the whole
        // tree and the child cannot drag the host into its group.
        #[cfg(unix)]
        command.process_group(0);
        astra_process::hide_console_window(&mut command);

        let transport = TokioChildProcess::new(command).map_err(|e| {
            tracing::warn!(program = %spawn.program, "mcp: failed to spawn server: {e}");
            Error::Other(format!("mcp: failed to spawn server: {e}"))
        })?;

        let mut capabilities = ClientCapabilities::default();
        // D6 rev.: declare the SEP-2663 tasks extension — only then may the
        // server materialize tasks (the protocol forbids returning task
        // handles to parties that did not declare it). Servers without tasks
        // support behave exactly as before (synchronous responses). Inserted
        // manually: the rmcp builder macro needs the `macros` feature and the
        // struct is non_exhaustive, so only functional construction works.
        capabilities
            .extensions
            .get_or_insert_with(Default::default)
            .insert(
                rmcp::model::TASKS_EXTENSION_ID.to_string(),
                Default::default(),
            );

        let client = ClientConfig::new(
            capabilities,
            Implementation::new("astra-agent", env!("CARGO_PKG_VERSION")),
        );

        let service =
            tokio::time::timeout(options.startup_timeout, serve_client(client, transport))
                .await
                .map_err(|_| {
                    tracing::warn!(
                        program = %spawn.program,
                        timeout = ?options.startup_timeout,
                        "mcp: initialize handshake timed out"
                    );
                    Error::Other(format!(
                        "mcp: initialize handshake timed out after {:?}",
                        options.startup_timeout
                    ))
                })?
                .map_err(|e| {
                    tracing::warn!(program = %spawn.program, "mcp: initialize failed: {e}");
                    Error::Other(format!("mcp: initialize failed: {e}"))
                })?;

        tracing::debug!(program = %spawn.program, "mcp: server connected");

        Ok(Self {
            service,
            call_timeout: options.call_timeout,
            max_tools: options.max_tools,
            task_augmented_tools: Mutex::new(HashSet::new()),
        })
    }

    /// Discover tools, draining all `nextCursor` pages. Truncation at
    /// `max_tools` fails the discovery (fail-fast, never a silent subset).
    pub async fn list_tools(&self) -> Result<Vec<Tool>> {
        let mut cursor: Option<String> = None;
        let mut tools = Vec::new();
        loop {
            let page = tokio::time::timeout(
                self.call_timeout,
                self.service
                    .list_tools(Some(PaginatedRequestParams::default().with_cursor(cursor))),
            )
            .await
            .map_err(|_| {
                tracing::warn!("mcp: tools/list timed out");
                Error::Other("mcp: tools/list timed out".into())
            })?
            .map_err(|e| {
                tracing::warn!("mcp: tools/list failed: {e}");
                Error::Other(format!("mcp: tools/list failed: {e}"))
            })?;

            tools.extend(page.tools);
            if tools.len() > self.max_tools {
                tracing::warn!(
                    count = tools.len(),
                    max_tools = self.max_tools,
                    "mcp: tool list exceeds limit; refusing partial load"
                );
                return Err(Error::Other(format!(
                    "mcp: tool list exceeds limit of {} tools; refusing partial load",
                    self.max_tools
                )));
            }
            cursor = page.next_cursor;
            if cursor.is_none() {
                tracing::debug!(count = tools.len(), "mcp: tool discovery complete");
                return Ok(tools);
            }
        }
    }

    /// Call a remote tool by its *MCP-side* name (the `mcp_{server}_{tool}`
    /// namespacing lives in the adapter, not here).
    ///
    /// `cancelled` wires the run-loop cancellation token: cancellation wins
    /// over an in-flight request and yields [`Error::Cancelled`]. The request
    /// itself is NOT retried and no cancellation notification is sent to the
    /// server (its side effects may already have landed).
    ///
    /// D6 rev. (task augmentation negotiation): tools with
    /// `taskSupport=required` are rejected pre-execution by the server with
    /// `-32601` when the `task` parameter is absent. This error means the
    /// request never executed (no side effects), so the response triggers a
    /// **new call via protocol negotiation** (re-sent with the `task`
    /// parameter) — not the side-effect retry forbidden by D10; the tool name
    /// goes into the learning cache and later calls take the augmented path
    /// directly.
    pub async fn call_tool(
        &self,
        tool_name: &str,
        arguments: serde_json::Value,
        cancelled: Option<&CancellationToken>,
    ) -> Result<McpToolResult> {
        let arguments = match arguments {
            serde_json::Value::Object(map) => Some(map),
            serde_json::Value::Null => None,
            _ => {
                return Err(Error::tool(tool_name, "arguments must be a JSON object"));
            }
        };

        // Learning-cache hit: tools known to need task augmentation go
        // straight to the augmented path.
        if self
            .task_augmented_tools
            .lock()
            .expect("task_augmented_tools")
            .contains(tool_name)
        {
            tracing::debug!(tool = %tool_name, "mcp: learned task-augmented tool, calling with task param");
            return self
                .call_tool_task_augmented(tool_name, arguments, cancelled)
                .await;
        }

        let params = CallToolRequestParams::new(tool_name.to_string())
            // Negotiation may need to re-send arguments later; clone to keep
            // the original value.
            .with_arguments(arguments.clone().unwrap_or_default());

        let call = self.service.call_tool_once(params);
        let response = tokio::select! {
            _ = async {
                match cancelled {
                    Some(ct) => ct.cancelled().await,
                    None => std::future::pending::<()>().await,
                }
            } => {
                tracing::debug!(tool = %tool_name, "mcp: tool call cancelled");
                return Err(Error::Cancelled);
            }
            result = tokio::time::timeout(self.call_timeout, call) => result,
        };

        let response = response.map_err(|_| {
            tracing::warn!(
                tool = %tool_name,
                timeout = ?self.call_timeout,
                "mcp: tool call timed out"
            );
            Error::tool(tool_name, "call timed out")
        })?;

        let response = match response {
            // D6 negotiation: server pre-execution rejection (-32601 + "task
            // augmentation"), the request had no side effects — record it in
            // the learning cache and re-issue a new call with the `task`
            // parameter.
            Err(rmcp::ServiceError::McpError(e))
                if e.code.0 == ErrorCode::METHOD_NOT_FOUND.0
                    && e.message.to_lowercase().contains("task augmentation") =>
            {
                tracing::info!(
                    tool = %tool_name,
                    "mcp: server requires task augmentation; re-issuing with task param"
                );
                self.task_augmented_tools
                    .lock()
                    .expect("task_augmented_tools")
                    .insert(tool_name.to_string());
                return self
                    .call_tool_task_augmented(tool_name, arguments, cancelled)
                    .await;
            }
            Err(e) => {
                tracing::warn!(tool = %tool_name, "mcp: tool call failed: {e}");
                return Err(Error::tool(tool_name, format!("call failed: {e}")));
            }
            Ok(r) => r,
        };

        match response {
            rmcp::model::CallToolResponse::Complete(result) => {
                let text = extract_text(&result.content);
                if result.is_error.unwrap_or(false) {
                    // D6 negotiation (in-band path): some servers (e.g. the
                    // official server-everything) return the taskSupport=required
                    // rejection as an isError=true result (the SDK catches the
                    // McpError thrown by the tool handler and converts it into
                    // an error result) instead of a JSON-RPC error. The request
                    // again never executed (the tool never ran, no side
                    // effects); re-issuing a new call with the task parameter
                    // is protocol negotiation, not bound by D10.
                    if text.to_lowercase().contains("task augmentation") {
                        tracing::info!(
                            tool = %tool_name,
                            "mcp: in-band task augmentation rejection; re-issuing with task param"
                        );
                        self.task_augmented_tools
                            .lock()
                            .expect("task_augmented_tools")
                            .insert(tool_name.to_string());
                        return self
                            .call_tool_task_augmented(tool_name, arguments, cancelled)
                            .await;
                    }
                    tracing::warn!(tool = %tool_name, "mcp: tool call returned isError=true");
                    Ok(McpToolResult::Failed { text })
                } else {
                    tracing::debug!(tool = %tool_name, bytes = text.len(), "mcp: tool call succeeded");
                    Ok(McpToolResult::Success { text })
                }
            }
            // v1 does not implement elicitation (MRTR) or task-based calls;
            // treat as a delivered-but-unsupported failure (D8, no retry).
            rmcp::model::CallToolResponse::InputRequired(_) => {
                tracing::warn!(tool = %tool_name, "mcp: server requested elicitation; not supported");
                Err(Error::tool(
                    tool_name,
                    "server requested interactive input (elicitation), not supported",
                ))
            }
            // D6 rev.: task materialization is a legitimate path — hand the
            // handle to the adapter for adoption instead of reporting
            // unsupported (root cause of the earlier
            // simulate_research_query failure).
            rmcp::model::CallToolResponse::Task(result) => {
                Ok(McpToolResult::Task(Box::new(result)))
            }
            other => {
                tracing::warn!(tool = %tool_name, "mcp: unsupported tool response: {other:?}");
                Err(Error::tool(
                    tool_name,
                    format!("unsupported tool response: {other:?}"),
                ))
            }
        }
    }

    /// D6 negotiation path: `tools/call` with `task` augmentation.
    ///
    /// rmcp 3.5.1's type layer does not carry the request-side task parameter
    /// (`CallToolRequestParams` has no `task` field; the SEP-2663 request-side
    /// enhancement is unimplemented; `Tool.execution.taskSupport` is likewise
    /// dropped by the type layer, so it cannot be predicted from tools/list).
    /// Therefore a `CustomRequest` sends raw params:
    /// `{"name", "arguments"?, "task": {"ttl"}}`. On the response side the
    /// same `ServerResult` union is reused — `CreateTaskResult` precedes
    /// `CallToolResult` in the untagged union, so `resultType: "task"` cannot
    /// mismatch.
    ///
    /// Semantics: a new call triggered by negotiation, not a retry of a
    /// failed call (the rejected first request never executed, no side
    /// effects); D10 does not apply.
    async fn call_tool_task_augmented(
        &self,
        tool_name: &str,
        arguments: Option<rmcp::model::JsonObject>,
        cancelled: Option<&CancellationToken>,
    ) -> Result<McpToolResult> {
        let mut params = serde_json::Map::new();
        params.insert(
            "name".into(),
            serde_json::Value::String(tool_name.to_string()),
        );
        if let Some(args) = arguments {
            params.insert("arguments".into(), serde_json::Value::Object(args));
        }
        params.insert(
            "task".into(),
            serde_json::json!({ "ttl": TASK_AUGMENT_TTL_MS }),
        );

        let request = ClientRequest::CustomRequest(CustomRequest::new(
            "tools/call",
            Some(serde_json::Value::Object(params)),
        ));

        let call = self.service.send_request(request);
        let response = tokio::select! {
            _ = async {
                match cancelled {
                    Some(ct) => ct.cancelled().await,
                    None => std::future::pending::<()>().await,
                }
            } => {
                tracing::debug!(tool = %tool_name, "mcp: task-augmented call cancelled");
                return Err(Error::Cancelled);
            }
            result = tokio::time::timeout(self.call_timeout, call) => result,
        };

        let response = response
            .map_err(|_| {
                tracing::warn!(
                    tool = %tool_name,
                    timeout = ?self.call_timeout,
                    "mcp: task-augmented call timed out"
                );
                Error::tool(tool_name, "call timed out")
            })?
            .map_err(|e| {
                tracing::warn!(tool = %tool_name, "mcp: task-augmented call failed: {e}");
                Error::tool(tool_name, format!("call failed: {e}"))
            })?;

        match response {
            // The server chose to complete synchronously (task augmentation
            // only declares the client's willingness to receive tasks; it does
            // not force materialization) — treat as a normal result.
            ServerResult::CallToolResult(result) => {
                let text = extract_text(&result.content);
                if result.is_error.unwrap_or(false) {
                    tracing::warn!(tool = %tool_name, "mcp: task-augmented call returned isError=true");
                    Ok(McpToolResult::Failed { text })
                } else {
                    tracing::debug!(tool = %tool_name, bytes = text.len(), "mcp: task-augmented call succeeded inline");
                    Ok(McpToolResult::Success { text })
                }
            }
            ServerResult::CreateTaskResult(result) => {
                tracing::debug!(tool = %tool_name, "mcp: server materialized task");
                Ok(McpToolResult::Task(Box::new(result)))
            }
            // legacy (≤2025-11-25) servers' task-creation response: no
            // resultType discriminator, the rmcp type layer falls to
            // CustomResult — normalized here.
            ServerResult::CustomResult(v) => legacy_task_object(&v.0)
                .map(|task| {
                    tracing::debug!(tool = %tool_name, "mcp: server materialized task (legacy shape)");
                    McpToolResult::Task(Box::new(CreateTaskResult::new(task)))
                })
                .ok_or_else(|| {
                    tracing::warn!(tool = %tool_name, "mcp: unrecognized task-augmented response: {v:?}");
                    Error::tool(
                        tool_name,
                        "unrecognized task-augmented response shape",
                    )
                }),
            ServerResult::InputRequiredResult(_) => {
                tracing::warn!(tool = %tool_name, "mcp: elicitation requested in task-augmented call; not supported");
                Err(Error::tool(
                    tool_name,
                    "server requested interactive input (elicitation), not supported",
                ))
            }
            other => {
                tracing::warn!(tool = %tool_name, "mcp: unsupported task-augmented response: {other:?}");
                Err(Error::tool(
                    tool_name,
                    format!("unsupported tool response: {other:?}"),
                ))
            }
        }
    }

    /// SEP-2663 `tasks/get`: poll the server-side task status (D6 rev.).
    /// Returns the full DetailedTask — the payload carries the terminal
    /// result/error; the caller maps it by status.
    ///
    /// Uses a raw `CustomRequest` instead of the rmcp typed path: rmcp 3.5.1
    /// only parses the SEP-2663 new shape (flat top-level taskId/...), while
    /// legacy servers (2025-11-25 protocol, e.g. the official
    /// server-everything) return a nested `{task: {...}}` shape whose typed
    /// parsing lands in `CustomResult` — normalized here (see
    /// `legacy_get_task`).
    pub async fn get_task(&self, task_id: &str) -> Result<rmcp::model::GetTaskResult> {
        let mut params = serde_json::Map::new();
        params.insert(
            "taskId".into(),
            serde_json::Value::String(task_id.to_string()),
        );
        let request = ClientRequest::CustomRequest(CustomRequest::new(
            "tasks/get",
            Some(serde_json::Value::Object(params)),
        ));
        let response = tokio::time::timeout(self.call_timeout, self.service.send_request(request))
            .await
            .map_err(|_| {
                tracing::warn!(task_id = %task_id, timeout = ?self.call_timeout, "mcp: tasks/get timed out");
                Error::Other("mcp: tasks/get timed out".into())
            })?
            .map_err(|e| {
                tracing::warn!(task_id = %task_id, "mcp: tasks/get failed: {e}");
                Error::Other(format!("mcp: tasks/get failed: {e}"))
            })?;
        let result = match response {
            // New shape / fake server (flat top level): the type layer parses
            // it directly.
            ServerResult::GetTaskResult(r) => r,
            ServerResult::CustomResult(v) => legacy_get_task(&v.0).ok_or_else(|| {
                tracing::warn!(task_id = %task_id, "mcp: unrecognized tasks/get response shape");
                Error::Other("mcp: unrecognized tasks/get response".into())
            })?,
            other => {
                tracing::warn!(task_id = %task_id, "mcp: unsupported tasks/get response: {other:?}");
                return Err(Error::Other(format!(
                    "mcp: unsupported tasks/get response: {other:?}"
                )));
            }
        };
        tracing::debug!(task_id = %task_id, status = ?result.task.status(), "mcp: tasks/get ok");
        Ok(result)
    }

    /// legacy (≤2025-11-25) `tasks/result`: fetch the terminal task result.
    /// The new shape (rmcp's SEP-2663 draft) inlines the result in the
    /// `tasks/get` response; the legacy protocol uses a separate request whose
    /// response is `{"result": {content, isError?}}` (CallToolResult shape).
    /// Only called as a fallback when the new-shape path yields an empty
    /// result.
    pub async fn task_result_legacy(
        &self,
        task_id: &str,
    ) -> Result<serde_json::Map<String, serde_json::Value>> {
        let mut params = serde_json::Map::new();
        params.insert(
            "taskId".into(),
            serde_json::Value::String(task_id.to_string()),
        );
        let request = ClientRequest::CustomRequest(CustomRequest::new(
            "tasks/result",
            Some(serde_json::Value::Object(params)),
        ));
        let response = tokio::time::timeout(self.call_timeout, self.service.send_request(request))
            .await
            .map_err(|_| {
                tracing::warn!(task_id = %task_id, "mcp: tasks/result timed out");
                Error::Other("mcp: tasks/result timed out".into())
            })?
            .map_err(|e| {
                tracing::warn!(task_id = %task_id, "mcp: tasks/result failed: {e}");
                Error::Other(format!("mcp: tasks/result failed: {e}"))
            })?;
        // The response may be a CallToolResult (new-shape type layer) or a
        // CustomResult (unknown shape).
        let obj = match response {
            ServerResult::CallToolResult(r) => {
                let v = serde_json::to_value(&r).unwrap_or(serde_json::Value::Null);
                v.as_object().cloned()
            }
            ServerResult::CustomResult(v) => match v.0.as_object() {
                // legacy wrapper: {"result": {...}} → take the inner object.
                Some(o) => o
                    .get("result")
                    .and_then(|r| r.as_object())
                    .cloned()
                    .or_else(|| Some(o.clone())),
                None => None,
            },
            _ => None,
        };
        obj.ok_or_else(|| {
            tracing::warn!(task_id = %task_id, "mcp: unrecognized tasks/result response");
            Error::Other("mcp: unrecognized tasks/result response".into())
        })
    }

    /// SEP-2663 `tasks/cancel`: cooperative cancellation — the ack does not
    /// guarantee the task has stopped.
    pub async fn cancel_task(&self, task_id: &str) -> Result<()> {
        tokio::time::timeout(
            self.call_timeout,
            self.service
                .cancel_task(rmcp::model::CancelTaskParams::new(task_id)),
        )
        .await
        .map_err(|_| {
            tracing::warn!(task_id = %task_id, timeout = ?self.call_timeout, "mcp: tasks/cancel timed out");
            Error::Other("mcp: tasks/cancel timed out".into())
        })?
        .map_err(|e| {
            tracing::warn!(task_id = %task_id, "mcp: tasks/cancel failed: {e}");
            Error::Other(format!("mcp: tasks/cancel failed: {e}"))
        })?;
        tracing::debug!(task_id = %task_id, "mcp: tasks/cancel acked");
        Ok(())
    }

    /// Graceful shutdown: close the transport (child stdin EOF lets a
    /// well-behaved server exit), then ensure the process is gone.
    ///
    /// Takes `Arc<Self>` because supervisors (the M3 manager) hold shared
    /// connections. Exclusive ownership awaits full graceful completion;
    /// shared ownership cancels via the service token and bounds the wait on
    /// transport closure  — remaining holders keep a closed transport,
    /// so subsequent calls fail fast instead of hanging.
    pub async fn shutdown(self: Arc<Self>) -> Result<()> {
        match Arc::try_unwrap(self) {
            Ok(connection) => connection
                .service
                .cancel()
                .await
                .map(|_| tracing::debug!("mcp: connection shut down gracefully"))
                .map_err(|e| {
                    tracing::warn!("mcp: shutdown failed: {e}");
                    Error::Other(format!("mcp: shutdown failed: {e}"))
                }),
            Err(shared) => {
                shared.service.cancellation_token().cancel();
                let deadline = tokio::time::Instant::now() + SHUTDOWN_DRAIN;
                while !shared.service.is_transport_closed() {
                    if tokio::time::Instant::now() >= deadline {
                        tracing::warn!(
                            drain = ?SHUTDOWN_DRAIN,
                            "mcp: shutdown timed out waiting for transport close"
                        );
                        return Err(Error::Other(
                            "mcp: shutdown timed out waiting for transport close".into(),
                        ));
                    }
                    tokio::time::sleep(Duration::from_millis(20)).await;
                }
                tracing::debug!("mcp: shared connection transport closed");
                Ok(())
            }
        }
    }
}

/// D7: join text blocks; replace non-text content with a bounded placeholder.
fn extract_text(content: &[ContentBlock]) -> String {
    let mut parts: Vec<String> = Vec::new();
    let mut replaced = 0usize;
    for block in content {
        match block {
            ContentBlock::Text(text) => parts.push(text.text.clone()),
            _ => replaced += 1,
        }
    }
    if replaced > 0 {
        parts.push(format!("[{replaced} non-text content item(s) omitted]"));
    }
    parts.join("\n")
}

/// Unix-domain-socket-safe TMPDIR for MCP server children.
///
/// MCP servers commonly create sockets under TMPDIR (Playwright's async
/// init is a known case). `sun_path` is 104 bytes on macOS, and a GUI-launched
/// host inherits a long per-app TMPDIR (`/var/folders/...`), which made server
/// startup fail with "Socket directory path is too long (102 bytes); set
/// PWTEST_SOCKETS_DIR to a shorter location". Keep the host value when it is
/// socket-safe; otherwise fall back to a short dedicated directory so no
/// per-server configuration is needed. `host` = resolved host TMPDIR, if set.
#[cfg_attr(windows, allow(dead_code))] // only called from the Unix branch
fn socket_safe_tmpdir(host: Option<&str>) -> String {
    /// Leave ≥ ~24 bytes of headroom below the 104-byte `sun_path` limit for
    /// server-side socket file names.
    const MAX_TMPDIR_BYTES: usize = 80;
    if let Some(dir) = host {
        if !dir.is_empty() && dir.len() <= MAX_TMPDIR_BYTES {
            return dir.to_string();
        }
    }
    // String-literal construction keeps "/tmp/astra-mcp" stable across
    // platforms (PathBuf::join inserts `\` on Windows); the fallback only
    // ever matters on Unix, where the literal is identical.
    let fallback = std::path::PathBuf::from("/tmp/astra-mcp");
    // Best effort: /tmp always exists; a racing create_dir_all is harmless.
    let _ = std::fs::create_dir_all(&fallback);
    fallback.to_string_lossy().into_owned()
}

/// legacy (≤2025-11-25) task wire-shape normalization (D6 rev.).
///
/// rmcp 3.5.1's task model only parses the SEP-2663 new shape: the
/// `resultType: "task"` discriminator + `ttlMs`/`pollIntervalMs` field names.
/// Under the negotiated 2025-11-25 protocol version, the official SDK (the
/// dependency of server-everything) never sends `resultType`, and the field
/// names are `ttl`/`pollInterval` with the task object nested under the
/// `task` key — rmcp's type layer fails to parse and lands in the untagged
/// union's `CustomResult`. Recognized and mapped by hand here.
///
/// Recognition rules: take the nested `task` object, falling back to the top
/// level when absent; must have `taskId` + `status`.
/// Field names are old/new compatible (`ttl`/`ttlMs`,
/// `pollInterval`/`pollIntervalMs`).
fn legacy_task_object(v: &serde_json::Value) -> Option<rmcp::model::Task> {
    let obj = v
        .get("task")
        .and_then(|t| t.as_object())
        .or_else(|| v.as_object())?;
    let task_id = obj.get("taskId")?.as_str()?.to_string();
    let status: rmcp::model::TaskStatus =
        serde_json::from_value(obj.get("status")?.clone()).ok()?;
    let created = obj
        .get("createdAt")
        .and_then(|t| t.as_str())
        .unwrap_or("")
        .to_string();
    let updated = obj
        .get("lastUpdatedAt")
        .and_then(|t| t.as_str())
        .unwrap_or("")
        .to_string();
    let mut task = rmcp::model::Task::new(task_id, status, created, updated);
    if let Some(msg) = obj.get("statusMessage").and_then(|m| m.as_str()) {
        task = task.with_status_message(msg.to_string());
    }
    let ttl = obj
        .get("ttlMs")
        .or_else(|| obj.get("ttl"))
        .and_then(|t| t.as_u64());
    if let Some(ttl) = ttl {
        task = task.with_ttl_ms(ttl);
    }
    let poll = obj
        .get("pollIntervalMs")
        .or_else(|| obj.get("pollInterval"))
        .and_then(|p| p.as_u64());
    if let Some(poll) = poll {
        task = task.with_poll_interval_ms(poll);
    }
    Some(task)
}

/// legacy `tasks/get` response normalization: `{task: {...}, result?/error?}`
/// (or flat top level) → rmcp `GetTaskResult`. The payload maps by status;
/// `input_required` is expressed as empty input_requests (legacy has no such
/// field; v1 does not support in-task interaction, and the backend cancels
/// the task and marks it Failed).
fn legacy_get_task(v: &serde_json::Value) -> Option<rmcp::model::GetTaskResult> {
    let task = legacy_task_object(v)?;
    let nested = v.get("task").and_then(|t| t.as_object());
    let payload_field = |name: &str| -> Option<serde_json::Map<String, serde_json::Value>> {
        v.get(name)
            .or_else(|| nested.and_then(|n| n.get(name)))
            .and_then(|p| p.as_object())
            .cloned()
    };
    let payload = match task.status {
        rmcp::model::TaskStatus::Completed => rmcp::model::TaskPayload::Completed {
            result: payload_field("result").unwrap_or_default(),
        },
        rmcp::model::TaskStatus::Failed => rmcp::model::TaskPayload::Failed {
            error: payload_field("error").unwrap_or_default(),
        },
        rmcp::model::TaskStatus::InputRequired => rmcp::model::TaskPayload::InputRequired {
            input_requests: Default::default(),
        },
        rmcp::model::TaskStatus::Working => rmcp::model::TaskPayload::Working,
        // non_exhaustive: unknown statuses are treated as working (keep
        // polling until TTL).
        _ => rmcp::model::TaskPayload::Working,
    };
    Some(rmcp::model::GetTaskResult::new(
        rmcp::model::DetailedTask::new(task, payload),
    ))
}

#[cfg(test)]
mod tmpdir_tests {
    use super::socket_safe_tmpdir;

    #[test]
    fn keeps_short_host_tmpdir() {
        assert_eq!(
            socket_safe_tmpdir(Some("/var/folders/_3/xx/T/")),
            "/var/folders/_3/xx/T/"
        );
    }

    #[test]
    fn falls_back_on_long_gui_tmpdir() {
        // macOS GUI-app TMPDIR can exceed the socket-safe budget; the child
        // must get a short directory instead.
        let long = format!("/var/folders/{}", "a".repeat(70));
        assert!(long.len() > 80);
        let resolved = socket_safe_tmpdir(Some(&long));
        assert!(resolved.len() <= 80, "got: {resolved}");
        assert!(resolved.starts_with("/tmp/astra-mcp"));
    }

    #[test]
    fn falls_back_on_missing_or_empty_host_tmpdir() {
        assert_eq!(socket_safe_tmpdir(None), "/tmp/astra-mcp");
        assert_eq!(socket_safe_tmpdir(Some("")), "/tmp/astra-mcp");
    }

    #[test]
    fn boundary_exactly_80_bytes_is_kept() {
        let dir = format!("/{}", "a".repeat(79));
        assert_eq!(dir.len(), 80);
        assert_eq!(socket_safe_tmpdir(Some(&dir)), dir);
    }
}
