//! MCP task backend: tracks tasks that an MCP server
//! materialized during `tools/call` (SEP-2663). The server owns execution;
//! this backend only maps protocol state onto the unified task runtime:
//!
//! - `status` → `tasks/get` mapped Working→Running / Completed→Completed /
//!   Failed→Failed / Cancelled→Cancelled; InputRequired cancels the task and
//!   reports Failed (in-task elicitation unsupported, D8 stance)
//! - `result` → terminal payload: `Completed{result}` text is extracted and
//!   reported as success; `Failed{error}` becomes the failure reason
//! - `cancel` → `tasks/cancel` (cooperative; local state goes Cancelled)
//! - `start` is always an error: MCP tasks are *materialized by the server*
//!   and adopted
//!
//! Routing: the global TaskManager outlives sessions, but MCP connections are
//! per-session. `TaskHandle.external_id` therefore encodes
//! `session_id/server_id/mcp_task_id` and the backend holds
//! `session → McpManager` weak references registered by the host at attach
//! time. A missing session/server/connection resolves to `Failed`
//! ("connection lost") instead of an error — bounded failure (D7), never a
//! task stuck in Running.

use crate::client::McpConnection;
use crate::manager::McpManager;
use astra_error::{Error, Result};
use astra_task::task::{Task, TaskHandle, TaskResult, TaskStatus};
use astra_task::TaskBackend;
use async_trait::async_trait;
use std::collections::HashMap;
use std::sync::{Arc, Weak};
use tokio::sync::Mutex;

/// External-id separator. Session ids and server ids must not contain it
/// (host session ids are UUIDs; MCP server ids are config keys) — parsing
/// still splits from the right so only the task id (server-generated) could
/// ever break it, and the spec does not constrain it further.
const EXTERNAL_ID_SEP: char = '/';

/// Parse `session_id/server_id/mcp_task_id` into its three parts.
fn parse_external_id(external_id: &str) -> Result<(String, String, String)> {
    let (head, task_id) = external_id
        .rsplit_once(EXTERNAL_ID_SEP)
        .ok_or_else(|| Error::tool("mcp_task", format!("malformed handle {external_id}")))?;
    let (session_id, server_id) = head
        .rsplit_once(EXTERNAL_ID_SEP)
        .ok_or_else(|| Error::tool("mcp_task", format!("malformed handle {external_id}")))?;
    if session_id.is_empty() || server_id.is_empty() || task_id.is_empty() {
        return Err(Error::tool(
            "mcp_task",
            format!("malformed handle {external_id}"),
        ));
    }
    Ok((
        session_id.to_string(),
        server_id.to_string(),
        task_id.to_string(),
    ))
}

/// Build the opaque external id for an adopted MCP task.
pub fn external_id(session_id: &str, server_id: &str, task_id: &str) -> String {
    format!("{session_id}{EXTERNAL_ID_SEP}{server_id}{EXTERNAL_ID_SEP}{task_id}")
}

/// Map a remote `TaskStatus` onto the local state machine (D6 rev.).
/// InputRequired is *resolved here*: the remote task is cancelled and
/// reported Failed because in-task elicitation is unsupported (v1).
fn map_status(remote: rmcp::model::TaskStatus) -> TaskStatus {
    match remote {
        rmcp::model::TaskStatus::Working => TaskStatus::Running,
        rmcp::model::TaskStatus::InputRequired => TaskStatus::Waiting,
        rmcp::model::TaskStatus::Completed => TaskStatus::Completed,
        rmcp::model::TaskStatus::Failed => TaskStatus::Failed,
        rmcp::model::TaskStatus::Cancelled => TaskStatus::Cancelled,
        other => {
            tracing::warn!(
                ?other,
                "mcp_task: unknown remote status, treating as Failed"
            );
            TaskStatus::Failed
        }
    }
}

/// Extract the text of a terminal `Completed{result}` payload. The payload is
/// the serialized `CallToolResult` of the original call: `content` blocks with
/// `type:"text"` entries are joined; non-text blocks collapse to a placeholder
/// (D7: same bounded-text stance as the tool-result path).
fn result_payload_text(result: &serde_json::Map<String, serde_json::Value>) -> String {
    let mut parts: Vec<String> = Vec::new();
    if let Some(blocks) = result.get("content").and_then(|v| v.as_array()) {
        for block in blocks {
            match block.get("type").and_then(|v| v.as_str()) {
                Some("text") => {
                    if let Some(text) = block.get("text").and_then(|v| v.as_str()) {
                        parts.push(text.to_string());
                    }
                }
                Some(other) => parts.push(format!("[non-text content: {other}]")),
                None => parts.push("[non-text content]".to_string()),
            }
        }
    }
    if parts.is_empty() {
        "(the server returned no result content)".to_string()
    } else {
        parts.join("\n")
    }
}

/// Connection registry: session id → live manager (weak; the host's
/// SessionExtensions owns the strong arc). The backend itself holds no
/// connection lifetime — when a session dies its tasks fail bounded (D7).
#[derive(Default)]
pub struct McpTaskBackend {
    sessions: Mutex<HashMap<String, Weak<McpManager>>>,
}

impl McpTaskBackend {
    pub fn new() -> Self {
        Self::default()
    }

    /// Host-side registration at attach time (per session, one manager).
    pub async fn register_session(&self, session_id: &str, manager: &Arc<McpManager>) {
        self.sessions
            .lock()
            .await
            .insert(session_id.to_string(), Arc::downgrade(manager));
    }

    /// Host-side teardown when a session's extensions are dropped.
    pub async fn unregister_session(&self, session_id: &str) {
        self.sessions.lock().await.remove(session_id);
    }

    async fn connection(
        &self,
        handle: &TaskHandle,
    ) -> Result<(Arc<McpConnection>, String, String, String)> {
        let (session_id, server_id, task_id) = parse_external_id(&handle.external_id)?;
        let manager = self
            .sessions
            .lock()
            .await
            .get(&session_id)
            .and_then(|weak| weak.upgrade())
            .ok_or_else(|| {
                Error::tool(
                    "mcp_task",
                    format!("session {session_id} has ended, task connection unreachable"),
                )
            })?;
        let connection = manager.connection_for(&server_id).await.ok_or_else(|| {
            Error::tool(
                "mcp_task",
                format!("server {server_id} not ready, task connection unreachable"),
            )
        })?;
        Ok((connection, session_id, server_id, task_id))
    }
}

#[async_trait]
impl TaskBackend for McpTaskBackend {
    fn kind(&self) -> &'static str {
        "mcp"
    }

    /// Always an error: the server materializes MCP tasks during tools/call;
    /// the adapter adopts the handle. Nothing calls start.
    async fn start(&self, _task: &Task) -> Result<TaskHandle> {
        Err(Error::tool(
            "mcp_task",
            "MCP tasks are materialized by the server during tools/call and then adopted; cannot start directly",
        ))
    }

    async fn status(&self, handle: &TaskHandle) -> Result<TaskStatus> {
        // Connection lost is a *status*, not an error: refresh must converge
        // the task to a terminal state (D7), never leave it running forever.
        let Ok((connection, _, _, task_id)) = self.connection(handle).await else {
            return Ok(TaskStatus::Failed);
        };
        match connection.get_task(&task_id).await {
            Ok(result) => {
                let status = map_status(result.task.status());
                if status == TaskStatus::Waiting {
                    // In-task elicitation unsupported (D6 rev.): cancel the
                    // remote task; the local Failed transition lands via
                    // result with the reason. Best-effort — a failed cancel
                    // doesn't change the verdict.
                    if let Err(e) = connection.cancel_task(&task_id).await {
                        tracing::warn!(task_id = %task_id, "mcp_task: input_required cancel failed: {e}");
                    }
                    return Ok(TaskStatus::Failed);
                }
                Ok(status)
            }
            Err(e) => {
                // Transient protocol/transport failures must not terminate the
                // task — the remote execution may still be running (D10: never
                // assume failure without server evidence). Report Running; the
                // next refresh retries.
                tracing::warn!(task_id = %task_id, "mcp_task: tasks/get failed, keeping Running: {e}");
                Ok(TaskStatus::Running)
            }
        }
    }

    async fn result(&self, handle: &TaskHandle) -> Result<TaskResult> {
        let (connection, session_id, server_id, task_id) = match self.connection(handle).await {
            Ok(found) => found,
            Err(e) => {
                return Ok(TaskResult {
                    ok: false,
                    text: e.to_string(),
                    truncated: false,
                    artifacts: Vec::new(),
                });
            }
        };
        match connection.get_task(&task_id).await {
            Ok(result) => match result.task.payload {
                rmcp::model::TaskPayload::Completed { result } => {
                    // legacy (≤2025-11-25) servers do not inline terminal
                    // results: completed with an empty result → fall back to a
                    // separate `tasks/result` request.
                    // Fallback failure is not fatal — degrade to an empty-result
                    // note (D7 bounded failure).
                    let map = if result.is_empty() {
                        match connection.task_result_legacy(&task_id).await {
                            Ok(fetched) => fetched,
                            Err(e) => {
                                tracing::warn!(task_id = %task_id, "mcp_task: legacy tasks/result fallback failed: {e}");
                                result
                            }
                        }
                    } else {
                        result
                    };
                    Ok(TaskResult {
                        ok: true,
                        text: result_payload_text(&map),
                        truncated: false,
                        artifacts: Vec::new(),
                    })
                }
                rmcp::model::TaskPayload::Failed { error } => Ok(TaskResult {
                    ok: false,
                    text: format!("server task failed: {error:?}"),
                    truncated: false,
                    artifacts: Vec::new(),
                }),
                rmcp::model::TaskPayload::InputRequired { .. } => Ok(TaskResult {
                    ok: false,
                    text: "in-task interaction (input_required) unsupported, task cancelled".to_string(),
                    truncated: false,
                    artifacts: Vec::new(),
                }),
                rmcp::model::TaskPayload::Cancelled => Ok(TaskResult {
                    ok: false,
                    text: "task cancelled".to_string(),
                    truncated: false,
                    artifacts: Vec::new(),
                }),
                rmcp::model::TaskPayload::Working => Ok(TaskResult {
                    ok: false,
                    text: format!(
                        "task still running (session {session_id} / server {server_id}); retry with task_result later"
                    ),
                    truncated: false,
                    artifacts: Vec::new(),
                }),
                other => Ok(TaskResult {
                    ok: false,
                    text: format!("unknown task payload: {other:?}"),
                    truncated: false,
                    artifacts: Vec::new(),
                }),
            },
            Err(e) => Ok(TaskResult {
                ok: false,
                text: format!(
                    "task connection unreachable (session {session_id} / server {server_id}): {e}"
                ),
                truncated: false,
                artifacts: Vec::new(),
            }),
        }
    }

    async fn cancel(&self, handle: &TaskHandle) -> Result<()> {
        let (connection, _, _, task_id) = self.connection(handle).await?;
        // Cooperative cancel: the ack doesn't guarantee the remote stopped,
        // but local state legitimately goes Cancelled either way.
        connection.cancel_task(&task_id).await
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn external_id_roundtrips_through_parse() {
        let id = external_id("sess-1", "everything", "task_abc");
        assert_eq!(id, "sess-1/everything/task_abc");
        let (s, v, t) = parse_external_id(&id).expect("parse");
        assert_eq!(s, "sess-1");
        assert_eq!(v, "everything");
        assert_eq!(t, "task_abc");
    }

    #[test]
    fn parse_rejects_malformed_ids() {
        for bad in ["no-sep", "only/two", "/server/task", "session//task"] {
            assert!(parse_external_id(bad).is_err(), "should reject: {bad}");
        }
    }

    #[test]
    fn remote_status_maps_to_local_machine() {
        assert_eq!(
            map_status(rmcp::model::TaskStatus::Working),
            TaskStatus::Running
        );
        assert_eq!(
            map_status(rmcp::model::TaskStatus::Completed),
            TaskStatus::Completed
        );
        assert_eq!(
            map_status(rmcp::model::TaskStatus::Failed),
            TaskStatus::Failed
        );
        assert_eq!(
            map_status(rmcp::model::TaskStatus::Cancelled),
            TaskStatus::Cancelled
        );
    }

    #[test]
    fn completed_payload_text_extracts_and_bounds() {
        let mut result = serde_json::Map::new();
        result.insert(
            "content".to_string(),
            serde_json::json!([
                {"type": "text", "text": "第一段"},
                {"type": "image", "data": "..."},
                {"type": "text", "text": "第二段"},
            ]),
        );
        let text = result_payload_text(&result);
        assert_eq!(text, "第一段\n[non-text content: image]\n第二段");

        let empty = serde_json::Map::new();
        assert!(result_payload_text(&empty).contains("no result content"));
    }

    #[tokio::test]
    async fn missing_session_resolves_to_failed_status_and_result() {
        let backend = McpTaskBackend::new();
        let handle = TaskHandle {
            kind: "mcp".into(),
            external_id: external_id("ghost-session", "server", "t1"),
        };
        // D7: a vanished connection is a terminal status, never an error —
        // refresh must converge instead of leaving the task running forever.
        assert_eq!(backend.status(&handle).await.unwrap(), TaskStatus::Failed);
        let result = backend.result(&handle).await.unwrap();
        assert!(!result.ok);
        assert!(result.text.contains("ghost-session"));
    }

    #[tokio::test]
    async fn start_is_always_rejected() {
        let backend = McpTaskBackend::new();
        let task = Task {
            id: astra_task::task::TaskId("task_1".into()),
            run_id: "r".into(),
            source: astra_task::task::TaskSource::Mcp {
                server: "s".into(),
                tool: "t".into(),
            },
            status: TaskStatus::Created,
            created_at_ms: 0,
            updated_at_ms: 0,
            scope: None,
        };
        assert!(backend.start(&task).await.is_err());
    }
}
