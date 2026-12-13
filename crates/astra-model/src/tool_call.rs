//! Model-side tool protocol types.
//!
//! Extracted from the former tool.rs: `ToolDefinition` is sent to the LLM as
//! part of the request, `ToolCall` comes back in the model's response — both
//! are model wire-format types, so they belong to the model layer. The tool
//! layer re-exports them for path compatibility.

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Tool definition sent to an OpenAI-compatible API
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolDefinition {
    pub name: String,
    pub description: String,
    pub parameters: Value,
}

/// A single tool call (model-side ID + name + arguments)
///
/// `arguments` must be a JSON **object** (`serde_json::json!({...})`).
/// Beware: `Value: From<&str>` makes `arguments: "{\"key\":1}".into()`
/// compile, but it produces a `Value::String` carrying JSON text — the
/// registry's required-args precheck will reject it.
/// `call_id` is the runtime-internal correlation id set at dispatch time;
/// backends always construct with `None`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    pub call_id: Option<String>,
    pub name: String,
    pub arguments: Value,
}
