//! `McpToolAdapter`: adapts one remote MCP tool into the existing
//! `AgentTool` model so it registers into the plain `ToolRegistry` and rides
//! the existing permission pipeline.
//!
//! The adapter never makes permission decisions and never retries a call
//! (D8). Its only semantic additions over the raw client are the frozen
//! naming rules, schema safety  and output bounding.

use crate::client::McpConnection;
use crate::schema::{check_required_arguments, validate_schema};
use astra_error::{Error, Result};
use astra_task::task::{TaskHandle, TaskSource};
use astra_task::TaskManager;
use astra_tools::tool::AgentTool;
use astra_tools::{ToolCategory, ToolOutput, ToolRisk};
use async_trait::async_trait;
use serde_json::Value;
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::sync::Arc;
use tokio::sync::Semaphore;

/// Frozen naming bound: `mcp_{server}_{tool}`, max 64 chars.
pub const MAX_TOOL_NAME_CHARS: usize = 64;

/// Frozen single-call output bound.
pub const MAX_OUTPUT_BYTES: usize = 256 * 1024;

/// Adapter tuning; host config overrides via astra-config in M3.
#[derive(Clone)]
pub struct AdapterConfig {
    /// MCP tools are external code: descriptive risk defaults to High.
    /// Lowering to Low is an explicit host configuration decision, never
    /// derived from server annotations.
    pub risk: ToolRisk,
    /// Single call result bound; truncated with a marker when exceeded.
    pub output_limit: usize,
    /// Per-server call concurrency bound. The manager owns the semaphore and hands the
    /// same `Arc` to every adapter of that server; adapters only acquire.
    /// `None` = unbounded (direct single-connection use, M1/M2 tests).
    pub permits: Option<Arc<Semaphore>>,
    /// Unified-task adoption wiring: when `Some`, tasks
    /// materialized by the server (`McpToolResult::Task`) are adopted into the
    /// global TaskManager and the model gets a unified task_id; `None` keeps
    /// the old semantics (explicit "not wired" error).
    pub task_tracking: Option<TaskTracking>,
}

/// Adoption context for server-materialized tasks: the global manager plus
/// the session id that scopes MCP task routing (external_id encoding, D6).
#[derive(Clone)]
pub struct TaskTracking {
    pub tasks: Arc<TaskManager>,
    pub session_id: String,
}

impl Default for AdapterConfig {
    fn default() -> Self {
        Self {
            risk: ToolRisk::High,
            output_limit: MAX_OUTPUT_BYTES,
            permits: None,
            task_tracking: None,
        }
    }
}

/// One remote MCP tool exposed as an `AgentTool`.
pub struct McpToolAdapter {
    connection: Arc<McpConnection>,
    /// Server identifier from configuration (used in the namespaced name).
    server_id: String,
    /// Tool name as the MCP server knows it (call target).
    tool_name: String,
    /// Namespaced model-facing name: `mcp_{server}_{tool}` (D6).
    name: String,
    description: String,
    parameters: Value,
    risk: ToolRisk,
    output_limit: usize,
    permits: Option<Arc<Semaphore>>,
    task_tracking: Option<TaskTracking>,
}

impl McpToolAdapter {
    /// Validate the remote schema and freeze the namespaced identity.
    ///
    /// `Err` here means "drop this tool, load the rest of the server"
    ///  — the discovery site (M3 manager) turns it into a warning.
    pub fn new(
        connection: Arc<McpConnection>,
        server_id: &str,
        tool: &rmcp::model::Tool,
        config: AdapterConfig,
    ) -> Result<Self> {
        let schema_value = Value::Object((*tool.input_schema).clone());
        validate_schema(&schema_value)?;
        let parameters = schema_value;
        Ok(Self {
            connection,
            server_id: server_id.to_string(),
            tool_name: tool.name.to_string(),
            name: normalize_tool_name(server_id, &tool.name),
            description: tool
                .description
                .as_ref()
                .map(|d| d.to_string())
                .unwrap_or_default(),
            parameters,
            risk: config.risk,
            output_limit: config.output_limit,
            permits: config.permits,
            task_tracking: config.task_tracking,
        })
    }

    /// Namespaced tool name (D6) — also the ToolRegistry identity key.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Server identifier from configuration.
    pub fn server_id(&self) -> &str {
        &self.server_id
    }

    /// Tool name on the MCP side (the remote call target).
    pub fn tool_name(&self) -> &str {
        &self.tool_name
    }
}

#[async_trait]
impl AgentTool for McpToolAdapter {
    fn name(&self) -> &str {
        &self.name
    }

    fn description(&self) -> &str {
        &self.description
    }

    fn parameters_schema(&self) -> Value {
        self.parameters.clone()
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::External
    }

    fn risk(&self) -> ToolRisk {
        self.risk
    }

    async fn call(&self, args: Value, ctx: &astra_tools::tool::ToolContext) -> Result<ToolOutput> {
        check_required_arguments(&self.parameters, &args)?;

        // max_concurrent_calls: held across the remote call only. The
        // permission decision already happened before dispatch, so queueing
        // here never reorders or bypasses it.
        let _permit = match &self.permits {
            Some(sem) => Some(sem.clone().acquire_owned().await.map_err(|e| {
                tracing::warn!(tool = %self.name, "mcp: server call queue closed: {e}");
                Error::tool(&self.name, format!("server call queue closed: {e}"))
            })?),
            None => None,
        };

        match self
            .connection
            .call_tool(&self.tool_name, args, Some(&ctx.cancelled))
            .await?
        {
            crate::client::McpToolResult::Success { text } => {
                if text.len() > self.output_limit {
                    tracing::warn!(
                        tool = %self.name,
                        bytes = text.len(),
                        limit = self.output_limit,
                        "mcp: tool output truncated"
                    );
                }
                Ok(ToolOutput::from(bound(text, self.output_limit)))
            }
            // D8: the call was delivered and failed remotely. surfacing as a
            // tool error keeps the structured failure event accurate; the
            // message text still reaches the model for self-recovery.
            crate::client::McpToolResult::Failed { text } => Err(Error::tool(&self.name, text)),
            // D6 rev.: the server materialized a task — adopt it into the
            // unified task runtime. Adoption
            // failure only warns, the call is not retracted (the server is
            // already executing, D10).
            crate::client::McpToolResult::Task(result) => {
                match &self.task_tracking {
                    Some(tracking) => {
                        let external = crate::task_backend::external_id(
                            &tracking.session_id,
                            &self.server_id,
                            &result.task.task_id,
                        );
                        match tracking
                            .tasks
                            .adopt(
                                "tool_initiated".into(),
                                TaskSource::Mcp {
                                    server: self.server_id.clone(),
                                    tool: self.tool_name.clone(),
                                },
                                TaskHandle {
                                    kind: "mcp".into(),
                                    external_id: external,
                                },
                            )
                            .await
                        {
                            Ok(view) => Ok(ToolOutput::from(format!(
                                "The server turned this call into an async task. Unified task tracking task_id={}:\
                                 use task_status to check status, task_result to fetch the result, task_cancel to cancel.",
                                view.id.0
                            ))),
                            Err(e) => {
                                tracing::warn!(
                                    tool = %self.name,
                                    remote = %result.task.task_id,
                                    "mcp_task: adopt failed (remote task still runs): {e}"
                                );
                                Ok(ToolOutput::from(format!(
                                    "The server turned this call into an async task (remote id {}), but adopting it into unified tracking failed: {e}.\
                                     This result cannot be queried via task_status/task_result.",
                                    result.task.task_id
                                )))
                            }
                        }
                    }
                    // Pre-M3 transitional semantics: handle delivered but the
                    // host never wired tracking up.
                    None => Err(Error::tool(
                        &self.name,
                        format!(
                            "server materialized a task (id {}); async tracking not wired",
                            result.task.task_id
                        ),
                    )),
                }
            }
        }
    }
}

///Lowercase, non-`[a-z0-9_]` folded to `_`, consecutive `_` collapsed,
/// `mcp_` prefix; over 64 chars truncate and append an 8-hex hash suffix so
/// distinct long names stay distinct. Pure function — collisions *between
/// servers* are detected at discovery (D6), not papered over here.
pub fn normalize_tool_name(server: &str, tool: &str) -> String {
    fn fold(input: &str) -> String {
        let mut out = String::with_capacity(input.len());
        let mut pending_underscore = false;
        for c in input.chars() {
            if c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_' {
                if c == '_' && pending_underscore {
                    continue;
                }
                pending_underscore = c == '_';
                out.push(c);
            } else if c.is_ascii_uppercase() {
                pending_underscore = false;
                out.push(c.to_ascii_lowercase());
            } else {
                pending_underscore = true;
                out.push('_');
            }
        }
        out.trim_matches('_').to_string()
    }

    let name = format!("mcp_{}_{}", fold(server), fold(tool));
    if name.chars().count() <= MAX_TOOL_NAME_CHARS {
        return name;
    }
    let kept: String = name.chars().take(MAX_TOOL_NAME_CHARS - 9).collect();
    let mut hasher = DefaultHasher::new();
    name.hash(&mut hasher);
    format!("{kept}_{:08x}", hasher.finish() as u32)
}

/// `max_output_bytes`: truncate on a UTF-8 char boundary with a marker.
fn bound(text: String, limit: usize) -> String {
    if text.len() <= limit {
        return text;
    }
    let mut cut = limit;
    while !text.is_char_boundary(cut) {
        cut -= 1;
    }
    format!("{}\n[output truncated at {limit} bytes]", &text[..cut])
}
