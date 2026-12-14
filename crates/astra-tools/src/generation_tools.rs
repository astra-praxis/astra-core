//! Generation tools: `generate_image` — the model-facing entry point for
//! paid media generation.
//!
//! Flow per call: parse → validate against the provider descriptor (local,
//! deterministic, zero side effects) → explicit permission request (the call
//! creates a paid task) → persist the [`SubmittedRequestRecord`] on the
//! generation backend → `TaskManager::start` with a `Generation` source →
//! return the task id. The Run is never blocked: the task outlives the Run
//! and completes in the background; the model polls with
//! `task_status` / `task_result`.
//!
//! No `generate_video` tool yet: the video flow is identical except for the
//! parameters shape; it lands with the first real video adapter (M4).
//!
//! `run_id` is left empty on the task: generation tasks outlive the Run and
//! may be user-initiated  — attribution lives in the
//! `session_id` field, injected at host assembly time.

use crate::manifest::{ToolCategory, ToolRisk};
use crate::tool::{AgentTool, ToolContext, ToolOutput, ToolRegistry};
use astra_error::{Error, Result};
use astra_generation::error::SubmittedRequestRecord;
use astra_generation::provider::GenerationProvider;
use astra_generation::request::{
    GenerationRequest, ImageParameters, InputResource, RequestParameters,
};
use astra_model::capability::OperationKind;
use astra_task::manager::{StartRequest, TaskManager};
use astra_task::task::TaskSource;
use astra_task::GenerationTaskBackend;
use serde_json::{json, Value};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

/// Process-unique suffix for client request ids.
static REQUEST_SEQ: AtomicU64 = AtomicU64::new(0);

/// Maximum prompt characters echoed into the permission summary (the full
/// prompt still goes to the provider; the summary is UI-facing only).
const SUMMARY_PROMPT_CHARS: usize = 120;

/// Everything the tool needs: the shared manager (with the generation
/// backend registered), the backend itself (request records), and the
/// provider (descriptor lookups). The session id is injected at host
/// assembly time — one tool instance per session/thread.
pub struct GenerateImageTool {
    manager: Arc<TaskManager>,
    backend: Arc<GenerationTaskBackend>,
    provider: Arc<dyn GenerationProvider>,
    session_id: String,
}

impl GenerateImageTool {
    pub fn new(
        manager: Arc<TaskManager>,
        backend: Arc<GenerationTaskBackend>,
        provider: Arc<dyn GenerationProvider>,
        session_id: impl Into<String>,
    ) -> Self {
        Self {
            manager,
            backend,
            provider,
            session_id: session_id.into(),
        }
    }

    /// Mint a process-unique client request id (`gen_{millis}_{seq}`).
    fn client_request_id() -> String {
        let millis = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0);
        let seq = REQUEST_SEQ.fetch_add(1, Ordering::Relaxed);
        format!("gen_{millis}_{seq}")
    }
}

/// Parsed and coerced tool arguments (raw JSON → typed request draft).
struct ImageArgs {
    model_id: Option<String>,
    prompt: String,
    count: u32,
    aspect_ratio: Option<String>,
    resolution: Option<String>,
    reference_asset_ids: Vec<String>,
}

fn parse_args(args: &Value) -> std::result::Result<ImageArgs, String> {
    let obj = args
        .as_object()
        .ok_or_else(|| "arguments must be a JSON object".to_string())?;
    let model_id = match obj.get("model_id") {
        None | Some(Value::Null) => None,
        Some(v) => Some(
            v.as_str()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| "model_id must be a non-empty string when provided".to_string())?
                .to_string(),
        ),
    };
    let prompt = obj
        .get("prompt")
        .and_then(Value::as_str)
        .ok_or_else(|| "missing prompt (string)".to_string())?
        .to_string();
    if prompt.trim().is_empty() {
        return Err("prompt must not be empty".into());
    }
    let count = match obj.get("count") {
        None | Some(Value::Null) => 1,
        Some(v) => v
            .as_u64()
            .filter(|c| (1..=20).contains(c))
            .ok_or_else(|| "count must be an integer between 1 and 20".to_string())?
            as u32,
    };
    let aspect_ratio = match obj.get("aspect_ratio") {
        None | Some(Value::Null) => None,
        Some(v) => Some(
            v.as_str()
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| "aspect_ratio must be a non-empty \"w:h\" string".to_string())?
                .to_string(),
        ),
    };
    let resolution = match obj.get("resolution") {
        None | Some(Value::Null) => None,
        Some(v) => Some(
            v.as_str()
                .filter(|s| !s.trim().is_empty())
                .ok_or_else(|| "resolution must be a non-empty string".to_string())?
                .to_string(),
        ),
    };
    let reference_asset_ids = match obj.get("reference_asset_ids") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(items)) => items
            .iter()
            .map(|v| {
                v.as_str().map(str::to_string).ok_or_else(|| {
                    "reference_asset_ids must be an array of asset id strings".to_string()
                })
            })
            .collect::<std::result::Result<Vec<_>, _>>()?,
        Some(_) => return Err("reference_asset_ids must be an array of asset id strings".into()),
    };
    Ok(ImageArgs {
        model_id,
        prompt,
        count,
        aspect_ratio,
        resolution,
        reference_asset_ids,
    })
}

#[async_trait::async_trait]
impl AgentTool for GenerateImageTool {
    fn name(&self) -> &str {
        "generate_image"
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Network
    }

    fn risk(&self) -> ToolRisk {
        ToolRisk::High
    }

    fn description(&self) -> &str {
        "Submit an image generation task (paid external call). Returns a task \
         id immediately; poll task_status and fetch task_result when it \
         completes. The Run does not wait for the image"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "model_id": { "type": "string", "description": "Optional: image generation model id; omit to use the host-configured default model" },
                "prompt": { "type": "string", "description": "Image description" },
                "count": { "type": "integer", "minimum": 1, "maximum": 20,
                           "description": "Number of images (default 1)" },
                "aspect_ratio": { "type": "string",
                                  "description": "Aspect ratio \"w:h\", must be declared by the model" },
                "resolution": { "type": "string",
                                "description": "Resolution string, must be declared by the model" },
                "reference_asset_ids": { "type": "array", "items": { "type": "string" },
                                         "description": "Stored asset ids used as reference images" }
            },
            "required": ["prompt"]
        })
    }

    async fn call(&self, args: Value, ctx: &ToolContext) -> Result<ToolOutput> {
        let parsed = parse_args(&args).map_err(|e| Error::tool("generate_image", e))?;

        // Resolve the model: an explicit argument wins, otherwise the host's
        // configured default (a single-model host), so the model never has to
        // guess an id it cannot see.
        let model_id = match parsed
            .model_id
            .clone()
            .or_else(|| self.provider.default_model())
        {
            Some(id) => id,
            None => {
                return Err(Error::tool(
                    "generate_image",
                    "missing model_id and the host has no default image model configured; pass model_id explicitly",
                ));
            }
        };

        // Descriptor lookup is local: unknown models never reach the network.
        let Some(descriptor) = self.provider.descriptor(&model_id) else {
            let available = self.provider.model_ids();
            let suffix = if available.is_empty() {
                String::new()
            } else {
                format!(" (available: {})", available.join(", "))
            };
            return Err(Error::tool(
                "generate_image",
                format!("unknown model '{model_id}': no descriptor declared{suffix}"),
            ));
        };

        let request = GenerationRequest {
            model_id: model_id.clone(),
            operation: OperationKind::ImageGeneration,
            prompt: parsed.prompt.clone(),
            inputs: parsed
                .reference_asset_ids
                .into_iter()
                .map(|asset_id| InputResource::AssetId { asset_id })
                .collect(),
            parameters: RequestParameters::Image {
                image: ImageParameters {
                    count: parsed.count,
                    aspect_ratio: parsed.aspect_ratio,
                    resolution: parsed.resolution,
                },
            },
            provider_params: Default::default(),
        };

        // Deterministic validation against the declared constraints; failure
        // here is a model-correctable request error, before any permission
        // prompt or network activity.
        let request = request
            .try_new(&descriptor)
            .map_err(|e| Error::tool("generate_image", e.to_string()))?;

        // Explicit consent: this call creates a paid external task. Approval
        // covers exactly this fixed request (model/prompt/count); the host
        // re-prompts when the arguments change.
        let summary_prompt: String = parsed.prompt.chars().take(SUMMARY_PROMPT_CHARS).collect();
        let summary = format!(
            "generate {} image(s) with model '{}' (paid external call): {summary_prompt}",
            parsed.count, model_id
        );
        if ctx.request_permission("generate_image", summary).await
            == astra_permission::Decision::Deny
        {
            return Err(Error::tool(
                "generate_image",
                "permission denied: no generation task was created",
            ));
        }

        // Persist the request record before submission: the
        // client request id anchors ambiguous-submission recovery.
        let client_request_id = Self::client_request_id();
        self.backend
            .register_request(SubmittedRequestRecord::new(request, &client_request_id))
            .await;

        let view = self
            .manager
            .start(StartRequest {
                // Observability only; generation attribution lives in
                // session_id.
                run_id: String::new(),
                source: TaskSource::Generation {
                    session_id: self.session_id.clone(),
                    model_id: model_id.clone(),
                    operation: OperationKind::ImageGeneration.as_str().to_string(),
                    request_ref: client_request_id,
                },
            })
            .await
            .map_err(|e| Error::tool("generate_image", e.to_string()))?;

        Ok(ToolOutput::from(format!(
            "image generation task {} submitted (model {}, {} image(s)); \
             poll with task_status, fetch with task_result when terminal",
            view.id.0, model_id, parsed.count
        )))
    }
}

/// Register the generation tools onto `reg`. The host supplies the shared
/// [`TaskManager`] (with the generation backend registered), the backend and
/// provider, and the owning session id.
pub fn register(
    reg: ToolRegistry,
    manager: Arc<TaskManager>,
    backend: Arc<GenerationTaskBackend>,
    provider: Arc<dyn GenerationProvider>,
    session_id: impl Into<String>,
) -> ToolRegistry {
    reg.register(GenerateImageTool::new(
        manager, backend, provider, session_id,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use astra_generation::media::MediaRef as TaskMediaRef;
    use astra_generation::media::{GenerationOutput, MediaRef};
    use astra_generation::mock::MockProvider;
    use astra_model::capability::OperationConstraints;
    use astra_permission::{Decision, PermissionBridge, PermissionRequest};
    use astra_task::AssetStore;
    use tokio_util::sync::CancellationToken;

    /// In-memory [`AssetStore`]: marks every reference stored, counting calls.
    #[derive(Default)]
    struct MemoryStore {
        calls: std::sync::atomic::AtomicUsize,
    }

    #[async_trait::async_trait]
    impl AssetStore for MemoryStore {
        async fn persist(&self, media: &TaskMediaRef) -> astra_error::Result<TaskMediaRef> {
            self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Ok(TaskMediaRef::stored(
                format!("stored-{}", media.asset_id),
                media.kind,
                media.mime_type.clone(),
                media.byte_size,
            ))
        }
    }

    fn image_constraints() -> OperationConstraints {
        OperationConstraints {
            max_output_images: Some(4),
            ..Default::default()
        }
    }

    struct ScriptedBridge(Decision);

    #[async_trait::async_trait]
    impl PermissionBridge for ScriptedBridge {
        async fn request(&self, _req: PermissionRequest) -> Decision {
            self.0
        }
    }

    fn ctx(decision: Decision) -> ToolContext {
        ToolContext {
            project_root: None,
            bridge: Arc::new(ScriptedBridge(decision)),
            cancelled: CancellationToken::new(),

            deadline: None,
            run_id: None,
            tool_call_id: None,
        }
    }

    struct Fixture {
        manager: Arc<TaskManager>,
        tool: GenerateImageTool,
        provider: Arc<MockProvider>,
    }

    async fn setup() -> Fixture {
        let provider = Arc::new(MockProvider::new("mock-image", image_constraints()));
        let store = Arc::new(MemoryStore::default());
        let backend = Arc::new(GenerationTaskBackend::new(
            provider.clone() as Arc<dyn GenerationProvider>,
            store,
        ));
        let manager = Arc::new(
            TaskManager::new(astra_task::DEFAULT_MAX_TASKS, None)
                .with_backend(backend.clone() as Arc<dyn astra_task::TaskBackend>),
        );
        let tool = GenerateImageTool::new(
            manager.clone(),
            backend,
            provider.clone() as Arc<dyn GenerationProvider>,
            "sess-1",
        );
        Fixture {
            manager,
            tool,
            provider,
        }
    }

    fn image_args() -> Value {
        json!({ "model_id": "mock-image", "prompt": "a quiet harbor", "count": 2 })
    }

    #[tokio::test]
    async fn denied_permission_creates_no_task() {
        let f = setup().await;
        let err = f
            .tool
            .call(image_args(), &ctx(Decision::Deny))
            .await
            .expect_err("denied");
        assert!(err.to_string().contains("permission denied"));
        assert!(f.manager.list().await.is_empty(), "no task may exist");
    }

    #[tokio::test]
    async fn submit_creates_task_and_completes_end_to_end() {
        let f = setup().await;
        let out = f
            .tool
            .call(image_args(), &ctx(Decision::Allow))
            .await
            .expect("submit");
        let text = out.content;
        assert!(text.contains("submitted"), "output: {text}");
        let id = text
            .split_whitespace()
            .nth(3)
            .expect("task id in output")
            .to_string();

        // Drive the provider to completion and let the backend download.
        let view = &f.manager.list().await[0];
        let astra_task::TaskSource::Generation { request_ref, .. } = &view.source else {
            panic!("generation source");
        };
        assert!(!request_ref.is_empty());
        // The remote handle was persisted on the backend; recover it through
        // a refresh cycle: queued/running → completed.
        let provider = f.provider.clone();
        let status = f
            .manager
            .refresh(&astra_task::TaskId(id.clone()))
            .await
            .unwrap();
        assert_eq!(status, astra_task::TaskStatus::Running);
        let handle = "mock-job-1".to_string();
        provider.start_task(&handle);
        let status = f
            .manager
            .refresh(&astra_task::TaskId(id.clone()))
            .await
            .unwrap();
        assert_eq!(status, astra_task::TaskStatus::Running);
        provider.complete_task(
            &handle,
            vec![GenerationOutput::Media {
                media: MediaRef::temporary_image(
                    "asset-1",
                    "https://mock.invalid/1?signature=secret",
                    "image/png",
                    2048,
                    Some(64),
                    Some(64),
                ),
            }],
        );
        let status = f
            .manager
            .refresh(&astra_task::TaskId(id.clone()))
            .await
            .unwrap();
        assert_eq!(status, astra_task::TaskStatus::Completed);

        let result = f.manager.result(&astra_task::TaskId(id)).await.unwrap();
        assert!(result.ok);
        assert_eq!(result.artifacts.len(), 1, "media artifact recorded");
    }

    #[tokio::test]
    async fn task_result_tool_lists_media_outputs() {
        let f = setup().await;
        let out = f
            .tool
            .call(image_args(), &ctx(Decision::Allow))
            .await
            .expect("submit");
        let id = out
            .content
            .split_whitespace()
            .nth(3)
            .expect("task id")
            .to_string();
        let provider = f.provider.clone();
        let _ = f
            .manager
            .refresh(&astra_task::TaskId(id.clone()))
            .await
            .unwrap();
        provider.complete_task(
            "mock-job-1",
            vec![
                GenerationOutput::Text {
                    text: "a serene harbor".into(),
                },
                GenerationOutput::Media {
                    media: MediaRef::temporary_image(
                        "asset-9",
                        "https://mock.invalid/9?signature=secret",
                        "image/png",
                        4096,
                        Some(128),
                        Some(128),
                    ),
                },
            ],
        );
        assert_eq!(
            f.manager
                .refresh(&astra_task::TaskId(id.clone()))
                .await
                .unwrap(),
            astra_task::TaskStatus::Completed
        );

        // The task_result tool surfaces ordered media references. Built via
        // the public registration path so the test exercises the shipped tool.
        let registry =
            super::super::task_tools::register(crate::tool::ToolRegistry::new(), f.manager.clone());
        let tool = registry.get("task_result").expect("task_result registered");
        let out = tool
            .call(json!({ "task_id": id }), &ctx(Decision::Allow))
            .await
            .expect("result fetch");
        assert!(out.content.contains("media outputs"), "{}", out.content);
        assert!(out.content.contains("text: a serene harbor"));
        assert!(out.content.contains("image asset 'stored-asset-9'"));
        assert!(!out.content.contains("needs download"), "persisted already");
        assert!(!out.content.contains("signature=secret"), "no signed urls");
    }

    #[tokio::test]
    async fn unknown_model_fails_before_permission() {
        let f = setup().await;
        let args = json!({ "model_id": "nonexistent", "prompt": "x" });
        let err = f
            .tool
            .call(args, &ctx(Decision::Allow))
            .await
            .expect_err("unknown model");
        assert!(err.to_string().contains("unknown model"));
        assert!(f.manager.list().await.is_empty());
    }

    #[tokio::test]
    async fn constraint_violation_fails_before_permission() {
        let f = setup().await;
        // max_output_images = 4 on the mock descriptor
        let args = json!({ "model_id": "mock-image", "prompt": "x", "count": 10 });
        let err = f
            .tool
            .call(args, &ctx(Decision::Allow))
            .await
            .expect_err("over budget");
        assert!(err.to_string().contains("constraint"), "err: {err}");
        assert!(f.manager.list().await.is_empty());
    }

    #[tokio::test]
    async fn missing_model_id_uses_provider_default() {
        let f = setup().await;
        let out = f
            .tool
            .call(
                json!({ "prompt": "a quiet harbor", "count": 1 }),
                &ctx(Decision::Allow),
            )
            .await
            .expect("default model resolves");
        assert!(out.content.contains("mock-image"), "{}", out.content);
    }

    #[tokio::test]
    async fn malformed_arguments_are_tool_errors() {
        let f = setup().await;
        let err = f
            .tool
            .call(
                json!({ "model_id": 5, "prompt": "x" }),
                &ctx(Decision::Allow),
            )
            .await
            .expect_err("non-string model_id");
        assert!(err.to_string().contains("model_id"));
        let err = f
            .tool
            .call(
                json!({ "model_id": "mock-image", "prompt": "  " }),
                &ctx(Decision::Allow),
            )
            .await
            .expect_err("empty prompt");
        assert!(err.to_string().contains("prompt"));
        assert!(f.manager.list().await.is_empty());
    }
}
