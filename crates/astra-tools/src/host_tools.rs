//! Host status tool: lets the model query its execution host's state.
//!
//! Core knows nothing about entities, serve processes or ports — host
//! capabilities are injected as traits (same boundary as
//! [`crate::ask_tool::UserQuestionBridge`] / [`crate::tool::ToolContext`]).
//! The host implements [`HostStatusProvider`] and returns a host-defined
//! JSON object; the tool passes it through verbatim so the payload stays
//! under the host's control (serve reports pipeline stage / run status,
//! desktop may report something else entirely).

use crate::manifest::{ToolCategory, ToolRisk};
use crate::tool::{AgentTool, ToolContext, ToolOutput, ToolRegistry};
use astra_error::{Error, Result};
use serde_json::{json, Value};
use std::sync::Arc;

/// Source of host-side status for the `host_status` tool. Implemented by
/// hosts; the returned value should be a JSON object (the tool marks
/// non-object payloads as a tool error rather than feeding the model
/// malformed context).
#[async_trait::async_trait]
pub trait HostStatusProvider: Send + Sync {
    async fn status(&self) -> Value;
}

struct HostStatusTool {
    provider: Arc<dyn HostStatusProvider>,
}

#[async_trait::async_trait]
impl AgentTool for HostStatusTool {
    fn name(&self) -> &str {
        "host_status"
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Interaction
    }

    fn risk(&self) -> ToolRisk {
        ToolRisk::Low
    }

    fn description(&self) -> &str {
        "Query the execution host's own status (run state, current stage, \
         pause flags, configuration). Takes no parameters. Use it when you \
         need to know your current runtime state, progress or where you are \
         running"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {}
        })
    }

    async fn call(&self, _args: Value, _ctx: &ToolContext) -> Result<ToolOutput> {
        let status = self.provider.status().await;
        if !status.is_object() {
            return Err(Error::tool(
                "host_status",
                "host returned a non-object status payload",
            ));
        }
        let text = serde_json::to_string_pretty(&status)
            .map_err(|e| Error::tool("host_status", format!("status not serializable: {e}")))?;
        Ok(ToolOutput::from(text))
    }
}

/// Register `host_status` backed by the given provider.
pub fn register(reg: ToolRegistry, provider: Arc<dyn HostStatusProvider>) -> ToolRegistry {
    reg.register_arc(Arc::new(HostStatusTool { provider }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    struct FixedProvider(Value);

    #[async_trait::async_trait]
    impl HostStatusProvider for FixedProvider {
        async fn status(&self) -> Value {
            self.0.clone()
        }
    }

    fn ctx() -> ToolContext {
        ToolContext {
            project_root: None,
            bridge: Arc::new(astra_permission::AutoBridge(
                astra_permission::Decision::Allow,
            )),
            cancelled: tokio_util::sync::CancellationToken::new(),
            deadline: None,
            run_id: None,
            tool_call_id: None,
        }
    }

    #[test]
    fn register_adds_host_status_tool() {
        let reg = register(
            ToolRegistry::new(),
            Arc::new(FixedProvider(json!({"status": "running"}))),
        );
        let names: Vec<String> = reg.definitions().iter().map(|d| d.name.clone()).collect();
        assert!(names.contains(&"host_status".to_string()), "{names:?}");
    }

    #[tokio::test]
    async fn call_returns_provider_payload_pretty() {
        let tool_reg = register(
            ToolRegistry::new(),
            Arc::new(FixedProvider(json!({
                "status": "running",
                "stage": "develop",
                "entity_paused": false
            }))),
        );
        let tool = tool_reg.get("host_status").expect("host_status");
        let out = tool.call(json!({}), &ctx()).await.unwrap();
        assert!(
            out.content.contains("\"status\": \"running\""),
            "{}",
            out.content
        );
        assert!(
            out.content.contains("\"entity_paused\": false"),
            "{}",
            out.content
        );
    }

    #[tokio::test]
    async fn non_object_payload_is_a_tool_error() {
        let tool_reg = register(
            ToolRegistry::new(),
            Arc::new(FixedProvider(json!("not an object"))),
        );
        let tool = tool_reg.get("host_status").expect("host_status");
        let err = tool.call(json!({}), &ctx()).await.unwrap_err();
        assert!(err.to_string().contains("non-object"), "{err}");
    }

    #[test]
    fn tool_policy_posture_allows_readonly() {
        // host_status is read-only introspection: a host policy that treats
        // registered read-only tools uniformly should be able to Allow it
        // without extra rules. The manifest risk stays Low.
        let reg = register(ToolRegistry::new(), Arc::new(FixedProvider(json!({}))));
        let tool = reg.get("host_status").unwrap();
        assert_eq!(tool.risk(), ToolRisk::Low);
        assert_eq!(tool.name(), "host_status");
    }
}
