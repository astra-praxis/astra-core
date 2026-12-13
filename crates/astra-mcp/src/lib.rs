//! # astra-mcp
//!
//! MCP capability provider for Astra.
//!
//! MCP is a *protocol adapter layer*: it connects external MCP servers and
//! adapts their tools into Astra's existing [`AgentTool`] model. It does not
//! introduce a second execution model — discovered tools register into the
//! existing `ToolRegistry` and ride the existing permission pipeline.
//!
//! Layering (D2): this crate depends only on `astra-tools` (trait
//! definitions) + `astra-error`. It must never depend on `astra-core` or
//! `astra-permission`.
//!
//! Scope: protocol layer (spawn/initialize/discover/call/shutdown over
//! stdio, backed by the `rmcp` official SDK, D13, default features off), the
//! [`AgentTool`] adapter (naming, schema safety, output bounding, call
//! concurrency), and the multi-server [`McpManager`] (lifecycle, conflict
//! detection, lazy reconnect). Connection startup and `required` blocking
//! stay host concerns.

mod adapter;
mod client;
mod manager;
pub mod schema;
pub mod task_backend;

pub use adapter::{normalize_tool_name, AdapterConfig, McpToolAdapter, MAX_OUTPUT_BYTES};
pub use client::{McpClientOptions, McpConnection, McpSpawnConfig, McpToolResult};
pub use manager::{
    DroppedTool, FailedServer, LoadReport, McpManager, McpServerConfig, ServerSnapshot,
    ServerStatus, SnapshotTool, DEFAULT_MAX_CONCURRENT_CALLS, DEFAULT_MAX_RECONNECT_ATTEMPTS,
    MAX_SERVERS,
};
pub use task_backend::{external_id as mcp_task_external_id, McpTaskBackend};
