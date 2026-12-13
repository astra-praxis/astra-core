//! Task tools: task_status / task_result / task_cancel.
//!
//! Host-facing surface of [`astra_task::TaskManager`] for the model:
//! - `task_status` / `task_result` are read-only (Low risk → read-allow);
//!   `task_status` polls the backend (refresh) so the model gets the live
//!   state, `task_result` fetches the bounded terminal text (D4);
//! - `task_cancel` is side-effectful and maps to normal tool permission
//!   (default confirm at host policy level, D3);
//! - no `task_start` tool: task initiation belongs to the source tools
//!   themselves (e.g. shell 的后台模式).
//!
//! Task ids are strings (`task_{n}`, restored ids included). The manager is
//! host-shared (one per app), mirroring `ProcessManager` semantics.

use crate::manifest::{ToolCategory, ToolRisk};
use crate::tool::{AgentTool, ToolContext, ToolOutput, ToolRegistry};
use astra_error::{Error, Result};
use astra_events::{Artifact, ArtifactKind};
use astra_generation::media::GenerationOutput;
use astra_task::manager::TaskManager;
use astra_task::task::{TaskId, TaskStatus};
use serde_json::{json, Value};
use std::sync::Arc;

fn parse_task_id(args: &Value) -> Result<TaskId> {
    let raw = args
        .get("task_id")
        .and_then(|v| v.as_str())
        .ok_or_else(|| Error::tool("task_status", "missing task_id (string, e.g. \"task_1\")"))?;
    if raw.is_empty() {
        return Err(Error::tool("task_status", "task_id must not be empty"));
    }
    Ok(TaskId(raw.to_string()))
}

fn status_label(status: TaskStatus) -> &'static str {
    match status {
        TaskStatus::Created => "created",
        TaskStatus::Running => "running",
        TaskStatus::Waiting => "waiting",
        TaskStatus::SubmissionUnknown => "submission_unknown",
        TaskStatus::Cancelling => "cancelling",
        TaskStatus::Completed => "completed",
        TaskStatus::Failed => "failed",
        TaskStatus::Cancelled => "cancelled",
        TaskStatus::Expired => "expired",
    }
}

// ===== task_status =====

struct TaskStatusTool {
    manager: Arc<TaskManager>,
}

#[async_trait::async_trait]
impl AgentTool for TaskStatusTool {
    fn name(&self) -> &str {
        "task_status"
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Shell
    }

    fn risk(&self) -> ToolRisk {
        ToolRisk::Low
    }

    fn description(&self) -> &str {
        "Query async task status (polls the backend for the live state). \
         Without task_id, lists all tasks; with task_id, returns the current \
         state of that task. Once a task reaches a terminal state, fetch its \
         result with task_result"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "task_id": { "type": "string", "description": "Task ID (omit to list all tasks)" }
            }
        })
    }

    async fn call(&self, args: Value, _ctx: &ToolContext) -> Result<ToolOutput> {
        match args.get("task_id").and_then(|v| v.as_str()) {
            Some(raw) => {
                let id = TaskId(raw.to_string());
                // refresh polls the backend and applies the frozen transition
                // table; terminal tasks short-circuit (no backend round trip).
                let status = self
                    .manager
                    .refresh(&id)
                    .await
                    .map_err(|e| Error::tool("task_status", e.to_string()))?;
                Ok(ToolOutput::from(format!(
                    "task {raw} status: {}{}",
                    status_label(status),
                    if status.is_terminal() {
                        " (terminal; fetch the result with task_result)"
                    } else {
                        " (running; poll again with task_status later)"
                    }
                )))
            }
            None => {
                let views = self.manager.list().await;
                if views.is_empty() {
                    return Ok(ToolOutput::from("no registered tasks".to_string()));
                }
                let mut lines: Vec<String> = views
                    .into_iter()
                    .map(|v| {
                        format!(
                            "{} [{}] {}",
                            v.id.0,
                            status_label(v.status),
                            match &v.source {
                                astra_task::TaskSource::Mcp { server, tool } => {
                                    format!("mcp:{server}.{tool}")
                                }
                                astra_task::TaskSource::Shell { command } => command.clone(),
                                astra_task::TaskSource::Internal { name } => name.clone(),
                                astra_task::TaskSource::Subagent { parent_run_id } => {
                                    format!("subagent (parent run {parent_run_id})")
                                }
                                astra_task::TaskSource::Generation {
                                    model_id,
                                    operation,
                                    request_ref,
                                    ..
                                } => format!(
                                    "generation {model_id}/{operation} (request {request_ref})"
                                ),
                            }
                        )
                    })
                    .collect();
                lines.sort();
                Ok(ToolOutput::from(lines.join("\n")))
            }
        }
    }
}

// ===== task_result =====

struct TaskResultTool {
    manager: Arc<TaskManager>,
}

#[async_trait::async_trait]
impl AgentTool for TaskResultTool {
    fn name(&self) -> &str {
        "task_result"
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Shell
    }

    fn risk(&self) -> ToolRisk {
        ToolRisk::Low
    }

    fn description(&self) -> &str {
        "Fetch the terminal result of an async task (terminal states only). \
         Fails with a hint to keep polling if the task has not reached a \
         terminal state yet; Completed returns the output text with ok=true, \
         Failed/Cancelled return the failure reason"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "task_id": { "type": "string", "description": "Task ID" }
            },
            "required": ["task_id"]
        })
    }

    async fn call(&self, args: Value, _ctx: &ToolContext) -> Result<ToolOutput> {
        let id = parse_task_id(&args)?;
        // One refresh before fetching: saves the model a round-trip when the
        // task just finished; non-terminal tasks still fail result by D4.
        let _ = self.manager.refresh(&id).await;
        let result = self
            .manager
            .result(&id)
            .await
            .map_err(|e| Error::tool("task_result", e.to_string()))?;
        let header = if result.ok {
            "task completed"
        } else {
            "task failed"
        };
        let mut text = format!("{header} ({}) :\n{}", id.0, result.text);
        if result.truncated {
            text.push_str("\n(result too long, truncated)");
        }
        // Generation artifacts are asset references, not text: list them so the model can reference the media downstream,
        // and emit them as structured artifacts so the host frontend can
        // render inline media previews. Only Stored
        // media becomes an artifact; needs_download entries stay text-only
        // because the host cannot yet resolve them by asset id.
        let mut artifacts = Vec::new();
        if !result.artifacts.is_empty() {
            text.push_str("\nmedia outputs:");
            for artifact in &result.artifacts {
                match artifact {
                    GenerationOutput::Text { text: fragment } => {
                        text.push_str(&format!("\n- text: {fragment}"));
                    }
                    GenerationOutput::Media { media } => {
                        let kind = match media.kind {
                            astra_generation::media::MediaKind::Image => "image",
                            astra_generation::media::MediaKind::Video => "video",
                        };
                        text.push_str(&format!(
                            "\n- {} asset '{}' ({}, {} bytes{} flags)",
                            kind,
                            media.asset_id,
                            media.mime_type,
                            media.byte_size,
                            if media.needs_download() {
                                ", needs download"
                            } else {
                                ""
                            }
                        ));
                        if !media.needs_download() && !media.asset_id.is_empty() {
                            let artifact_kind = match media.kind {
                                astra_generation::media::MediaKind::Image => ArtifactKind::Image,
                                astra_generation::media::MediaKind::Video => ArtifactKind::Video,
                            };
                            artifacts.push(
                                Artifact::new(artifact_kind, format!("asset:{}", media.asset_id))
                                    .with_metadata(json!({
                                        "asset_id": media.asset_id,
                                        "mime_type": media.mime_type,
                                        "byte_size": media.byte_size,
                                    })),
                            );
                        }
                    }
                }
            }
        }
        Ok(ToolOutput {
            content: text,
            artifacts,
            images: Vec::new(),
        })
    }
}

// ===== task_cancel =====

struct TaskCancelTool {
    manager: Arc<TaskManager>,
}

#[async_trait::async_trait]
impl AgentTool for TaskCancelTool {
    fn name(&self) -> &str {
        "task_cancel"
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Shell
    }

    fn risk(&self) -> ToolRisk {
        ToolRisk::Medium
    }

    fn description(&self) -> &str {
        "Cancel a non-terminal async task (stops its backend execution). \
         Terminal tasks cannot be cancelled"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "task_id": { "type": "string", "description": "Task ID" }
            },
            "required": ["task_id"]
        })
    }

    async fn call(&self, args: Value, _ctx: &ToolContext) -> Result<ToolOutput> {
        let id = parse_task_id(&args)?;
        self.manager
            .cancel(&id)
            .await
            .map_err(|e| Error::tool("task_cancel", e.to_string()))?;
        Ok(ToolOutput::from(format!(
            "task {} cancellation requested",
            id.0
        )))
    }
}

/// Register the three task tools onto `reg` (host supplies the shared
/// [`TaskManager`]; registration order does not matter, first wins).
pub fn register(reg: ToolRegistry, manager: Arc<TaskManager>) -> ToolRegistry {
    reg.register(TaskStatusTool {
        manager: Arc::clone(&manager),
    })
    .register(TaskResultTool {
        manager: Arc::clone(&manager),
    })
    .register(TaskCancelTool { manager })
}

#[cfg(test)]
mod tests {
    use super::*;
    use astra_permission::Decision;
    use astra_permission::PermissionBridge;
    use astra_task::manager::StartRequest;
    use astra_task::{LocalBackend, TaskSource};
    use std::time::Duration;
    use tokio_util::sync::CancellationToken;

    struct AllowBridge;
    #[async_trait::async_trait]
    impl PermissionBridge for AllowBridge {
        async fn request(
            &self,
            _req: astra_permission::PermissionRequest,
        ) -> astra_permission::Decision {
            Decision::Allow
        }
    }

    fn ctx() -> ToolContext {
        ToolContext {
            project_root: None,
            bridge: Arc::new(AllowBridge),
            cancelled: CancellationToken::new(),

            deadline: None,
            run_id: None,
            tool_call_id: None,
        }
    }

    async fn manager() -> Arc<TaskManager> {
        let mgr = TaskManager::new(16, None).with_backend(Arc::new(LocalBackend::default()));
        Arc::new(mgr)
    }

    #[tokio::test]
    async fn task_status_lists_and_polls_single_task() {
        let mgr = manager().await;
        let view = mgr
            .start(StartRequest {
                run_id: "run_1".into(),
                source: TaskSource::Internal {
                    name: "sleep_10000:never".into(),
                },
            })
            .await
            .expect("start");

        let tool = TaskStatusTool {
            manager: Arc::clone(&mgr),
        };
        // List all.
        let out = tool.call(json!({}), &ctx()).await.expect("list");
        assert!(out.content.contains(&view.id.0));
        // Single: non-terminal path mentions polling.
        let out = tool
            .call(json!({ "task_id": view.id.0 }), &ctx())
            .await
            .expect("single");
        assert!(out.content.contains("running"), "text: {}", out.content);
    }

    #[tokio::test]
    async fn task_result_returns_terminal_text_and_rejects_non_terminal() {
        let mgr = manager().await;
        let view = mgr
            .start(StartRequest {
                run_id: "run_1".into(),
                source: TaskSource::Internal {
                    name: "sleep_10:done-value".into(),
                },
            })
            .await
            .expect("start");

        let tool = TaskResultTool {
            manager: Arc::clone(&mgr),
        };
        // Immediately: non-terminal → tool error mentioning polling.
        let err = tool
            .call(json!({ "task_id": view.id.0 }), &ctx())
            .await
            .expect_err("non-terminal must fail");
        assert!(err.to_string().contains("is not terminal"));

        // Wait for completion, then the same call fetches the result
        // (tool refreshes once first — no extra task_status round trip).
        for _ in 0..100 {
            if mgr.refresh(&view.id).await.unwrap().is_terminal() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let out = tool
            .call(json!({ "task_id": view.id.0 }), &ctx())
            .await
            .expect("terminal");
        assert!(out.content.contains("task completed"));
        assert!(out.content.contains("done-value"));
    }

    #[tokio::test]
    async fn task_result_carries_failure_reason_for_failed_tasks() {
        let mgr = manager().await;
        let view = mgr
            .start(StartRequest {
                run_id: "run_1".into(),
                source: TaskSource::Internal {
                    name: "sleep_10:fail:boom".into(),
                },
            })
            .await
            .expect("start");
        for _ in 0..100 {
            if mgr.refresh(&view.id).await.unwrap().is_terminal() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        let tool = TaskResultTool { manager: mgr };
        let out = tool
            .call(json!({ "task_id": view.id.0 }), &ctx())
            .await
            .expect("result");
        assert!(out.content.contains("task failed"));
        assert!(out.content.contains("boom"));
    }

    #[tokio::test]
    async fn task_cancel_stops_running_task_and_rejects_terminal() {
        let mgr = manager().await;
        let view = mgr
            .start(StartRequest {
                run_id: "run_1".into(),
                source: TaskSource::Internal {
                    name: "sleep_10000:never".into(),
                },
            })
            .await
            .expect("start");

        let tool = TaskCancelTool {
            manager: Arc::clone(&mgr),
        };
        let out = tool
            .call(json!({ "task_id": view.id.0 }), &ctx())
            .await
            .expect("cancel");
        assert!(out.content.contains("cancellation requested"));
        assert_eq!(mgr.status(&view.id).await.unwrap(), TaskStatus::Cancelled);

        // Second cancel: terminal → error back to the model.
        let err = tool
            .call(json!({ "task_id": view.id.0 }), &ctx())
            .await
            .expect_err("terminal must fail");
        assert!(err.to_string().contains("is terminal"));
    }

    #[tokio::test]
    async fn missing_or_empty_task_id_is_tool_error() {
        let mgr = manager().await;
        let tool = TaskResultTool { manager: mgr };
        let err = tool.call(json!({}), &ctx()).await.expect_err("missing");
        assert!(err.to_string().contains("missing task_id"));
        let err = tool
            .call(json!({ "task_id": "" }), &ctx())
            .await
            .expect_err("empty");
        assert!(err.to_string().contains("must not be empty"));
    }

    #[test]
    fn register_adds_three_tools() {
        let mgr = Arc::new(TaskManager::new(16, None));
        let reg = register(crate::tool::ToolRegistry::new(), mgr);
        let defs = reg.definitions();
        let names: Vec<&str> = defs.iter().map(|d| d.name.as_str()).collect();
        assert!(names.contains(&"task_status"));
        assert!(names.contains(&"task_result"));
        assert!(names.contains(&"task_cancel"));
    }

    /// In-memory asset store: persists every TemporaryUrl to a Stored ref
    /// (no download — the test only needs the backend's Completed gate).
    struct InlineStore;

    #[async_trait::async_trait]
    impl astra_task::AssetStore for InlineStore {
        async fn persist(
            &self,
            media: &astra_generation::media::MediaRef,
        ) -> astra_error::Result<astra_generation::media::MediaRef> {
            Ok(astra_generation::media::MediaRef::stored(
                format!("stored-{}", media.asset_id),
                media.kind,
                media.mime_type.clone(),
                media.byte_size,
            ))
        }
    }

    /// Task_result on a completed generation task
    /// emits structured media artifacts (kind + `asset:` location +
    /// metadata) so the host frontend can render inline media previews.
    #[tokio::test]
    async fn task_result_emits_structured_media_artifacts_for_generation_tasks() {
        use astra_generation::mock::MockProvider;
        use astra_generation::provider::GenerationProvider;
        use astra_model::capability::OperationConstraints;
        use astra_task::manager::StartRequest;
        use astra_task::{GenerationTaskBackend, TaskSource};

        let constraints = OperationConstraints {
            max_output_images: Some(2),
            ..Default::default()
        };
        let provider = Arc::new(MockProvider::new("mock-image", constraints));
        let backend = Arc::new(GenerationTaskBackend::new(
            Arc::clone(&provider) as Arc<dyn GenerationProvider>,
            Arc::new(InlineStore),
        ));
        let mgr = Arc::new(
            TaskManager::new(16, None)
                .with_backend(Arc::clone(&backend) as Arc<dyn astra_task::TaskBackend>),
        );

        let request = astra_generation::request::GenerationRequest {
            model_id: "mock-image".into(),
            operation: astra_model::capability::OperationKind::ImageGeneration,
            prompt: "a green field".into(),
            inputs: vec![],
            parameters: astra_generation::request::RequestParameters::Image {
                image: astra_generation::request::ImageParameters {
                    count: 1,
                    aspect_ratio: None,
                    resolution: None,
                },
            },
            provider_params: Default::default(),
        };
        backend
            .register_request(astra_generation::error::SubmittedRequestRecord::new(
                request, "cr-1",
            ))
            .await;
        let view = mgr
            .start(StartRequest {
                run_id: "run_1".into(),
                source: TaskSource::Generation {
                    session_id: "sess-1".into(),
                    model_id: "mock-image".into(),
                    operation: "image_generation".into(),
                    request_ref: "cr-1".into(),
                },
            })
            .await
            .expect("start");
        // Drive the mock provider to Completed (submit lands Queued).
        provider.complete_task(
            "mock-job-1",
            vec![astra_generation::media::GenerationOutput::Media {
                media: astra_generation::media::MediaRef::temporary_image(
                    "mock-job-1-asset-0",
                    "https://mock.invalid/mock-job-1/0?signature=secret",
                    "image/png",
                    2048,
                    Some(1024),
                    Some(1024),
                ),
            }],
        );
        for _ in 0..200 {
            if mgr.refresh(&view.id).await.unwrap().is_terminal() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert_eq!(mgr.status(&view.id).await.unwrap(), TaskStatus::Completed);

        let tool = TaskResultTool { manager: mgr };
        let out = tool
            .call(json!({ "task_id": view.id.0 }), &ctx())
            .await
            .expect("result");
        assert!(out.content.contains("media outputs:"));
        assert_eq!(out.artifacts.len(), 1);
        let artifact = &out.artifacts[0];
        assert!(matches!(artifact.kind, ArtifactKind::Image));
        assert!(artifact.location.starts_with("asset:stored-"));
        assert_eq!(artifact.metadata["mime_type"], "image/png");
        assert!(artifact.metadata["byte_size"].is_u64());
    }
}
