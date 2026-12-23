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
use astra_generation::AssetSource;
use astra_model::image::MAX_IMAGES_PER_REQUEST;
use astra_model::ImageContent;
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
    /// Read-side access to persisted generation assets; `None` keeps results
    /// artifact-only (SDK usage without a storage backend).
    assets: Option<Arc<dyn AssetSource>>,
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
        // Stored image outputs (provider order), eligible for inlining below.
        let mut stored_images: Vec<String> = Vec::new();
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
                            if media.kind == astra_generation::media::MediaKind::Image {
                                stored_images.push(media.asset_id.clone());
                            }
                        }
                    }
                }
            }
        }
        // Best-effort inline of stored image outputs (MULTIMODAL.md §4): they
        // become first-class chat content (`MessageContent::ToolImage`) and
        // reach the model next turn. Every failure is reported in the text —
        // never a silent drop — and cannot invalidate the successful result;
        // the artifacts above always stay.
        let mut images: Vec<ImageContent> = Vec::new();
        if !stored_images.is_empty() {
            match &self.assets {
                Some(assets) => {
                    let budget = stored_images.len().min(MAX_IMAGES_PER_REQUEST);
                    let mut inlined = 0usize;
                    for asset_id in stored_images.iter().take(budget) {
                        match load_normalized_image(assets.as_ref(), asset_id).await {
                            Ok(image) => {
                                images.push(image);
                                inlined += 1;
                            }
                            Err(reason) => text.push_str(&format!(
                                "\n- image '{asset_id}' was not inlined: {reason}"
                            )),
                        }
                    }
                    if inlined > 0 {
                        text.push_str(&format!("\n{inlined} image(s) inlined into this reply"));
                    }
                    let artifact_only = stored_images.len() - budget;
                    if artifact_only > 0 {
                        text.push_str(&format!(
                            "\n{artifact_only} more image(s) stay artifact-only \
                             (inline budget is {MAX_IMAGES_PER_REQUEST} per reply); \
                             load a specific image with read_file if needed"
                        ));
                    }
                }
                None => {
                    text.push_str(&format!(
                        "\n{} image(s) stay artifact-only (no asset source configured)",
                        stored_images.len()
                    ));
                }
            }
        }
        Ok(ToolOutput {
            content: text,
            artifacts,
            images,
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

// ===== task_wait =====

/// Default wait timeout for `task_wait` when the caller omits `timeout_secs`.
const DEFAULT_WAIT_TIMEOUT_SECS: u64 = 120;
/// Upper bound for `task_wait`'s `timeout_secs` parameter.
const MAX_WAIT_TIMEOUT_SECS: u64 = 600;
/// Gentle background refresh interval so poll-only backends (shell/MCP/local)
/// settle promptly while push-based backends (subagent) still wake immediately
/// via `TaskManager::wait_any` / `wait_all`.
const WAIT_POLL_INTERVAL: std::time::Duration = std::time::Duration::from_millis(200);
/// Per-task preview budget inside `task_wait`'s response.
const WAIT_PREVIEW_PER_TASK_BYTES: usize = 2048;
/// Total response budget for `task_wait`.
const WAIT_TOTAL_MAX_BYTES: usize = 16 * 1024;

fn clip_wait_text(s: &str, max_bytes: usize) -> (&str, bool) {
    if s.len() <= max_bytes {
        return (s, false);
    }
    let mut cut = max_bytes;
    while cut > 0 && !s.is_char_boundary(cut) {
        cut -= 1;
    }
    (&s[..cut], true)
}

struct TaskWaitTool {
    manager: Arc<TaskManager>,
}

#[async_trait::async_trait]
impl AgentTool for TaskWaitTool {
    fn name(&self) -> &str {
        "task_wait"
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Shell
    }

    fn risk(&self) -> ToolRisk {
        ToolRisk::Low
    }

    fn description(&self) -> &str {
        "Wait for one or more async tasks (such as background delegate_task \
         runs, shell_background, or generation tasks) to reach a terminal \
         state. Use mode='any' (default) to wake up as soon as the first task \
         finishes so you can react dynamically (e.g. spawn follow-ups or cancel \
         no-longer-needed sibling tasks with task_cancel), or mode='all' to \
         wait until every listed task settles. Returns terminal statuses with \
         bounded result summaries plus the current status of any still-running \
         tasks. A wait timeout returns current statuses without cancelling the \
         underlying tasks."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "required": ["task_ids"],
            "properties": {
                "task_ids": {
                    "type": "array",
                    "minItems": 1,
                    "items": { "type": "string" },
                    "description": "One or more task IDs to wait for (e.g. [\"task_1\", \"task_2\"])"
                },
                "mode": {
                    "type": "string",
                    "enum": ["any", "all"],
                    "description": "'any' (default) wakes as soon as at least one task finishes; 'all' waits until every task finishes"
                },
                "timeout_secs": {
                    "type": "integer",
                    "description": format!(
                        "Optional wait timeout in seconds (default {DEFAULT_WAIT_TIMEOUT_SECS}, max {MAX_WAIT_TIMEOUT_SECS}; clamped to parent run's remaining time). Reaching timeout does not cancel tasks."
                    )
                }
            }
        })
    }

    async fn call(&self, args: Value, ctx: &ToolContext) -> Result<ToolOutput> {
        let raw_ids = args
            .get("task_ids")
            .and_then(|v| v.as_array())
            .ok_or_else(|| Error::tool("task_wait", "missing task_ids (array of strings)"))?;
        if raw_ids.is_empty() {
            return Err(Error::tool("task_wait", "task_ids must not be empty"));
        }

        let mut task_ids: Vec<TaskId> = Vec::with_capacity(raw_ids.len());
        for (i, entry) in raw_ids.iter().enumerate() {
            let raw = entry.as_str().map(str::trim).ok_or_else(|| {
                Error::tool("task_wait", format!("task_ids[{i}]: expected string"))
            })?;
            if raw.is_empty() {
                return Err(Error::tool(
                    "task_wait",
                    format!("task_ids[{i}]: task_id must not be empty"),
                ));
            }
            let id = TaskId(raw.to_string());
            if !task_ids.iter().any(|existing| existing == &id) {
                task_ids.push(id);
            }
        }

        let mode = match args.get("mode").and_then(|v| v.as_str()) {
            None | Some("any") => "any",
            Some("all") => "all",
            Some(other) => {
                return Err(Error::tool(
                    "task_wait",
                    format!("invalid mode '{other}' (expected 'any' or 'all')"),
                ));
            }
        };

        let requested_secs = args
            .get("timeout_secs")
            .and_then(|v| v.as_u64())
            .unwrap_or(DEFAULT_WAIT_TIMEOUT_SECS)
            .clamp(1, MAX_WAIT_TIMEOUT_SECS);
        let requested_timeout = std::time::Duration::from_secs(requested_secs);
        let effective_timeout = match ctx.remaining_time() {
            Some(rem) => rem.min(requested_timeout),
            None => requested_timeout,
        };

        // Initial refresh validates every id (surfacing NotFound immediately)
        // and updates poll-only backends before blocking.
        for id in &task_ids {
            self.manager
                .refresh(id)
                .await
                .map_err(|e| Error::tool("task_wait", e.to_string()))?;
        }

        // Background refresher for poll-only backends; stopped automatically
        // as soon as the wait future settles.
        let poll_stop = tokio_util::sync::CancellationToken::new();
        let poll_handle = {
            let mgr = Arc::clone(&self.manager);
            let ids = task_ids.clone();
            let stop = poll_stop.clone();
            tokio::spawn(async move {
                let mut ticker = tokio::time::interval(WAIT_POLL_INTERVAL);
                ticker.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
                ticker.tick().await; // skip immediate tick (just refreshed)
                loop {
                    tokio::select! {
                        biased;
                        _ = stop.cancelled() => break,
                        _ = ticker.tick() => {
                            for id in &ids {
                                let _ = mgr.refresh(id).await;
                            }
                        }
                    }
                }
            })
        };

        let wait_result = if mode == "all" {
            self.manager
                .wait_all(&task_ids, Some(effective_timeout), Some(&ctx.cancelled))
                .await
        } else {
            self.manager
                .wait_any(&task_ids, Some(effective_timeout), Some(&ctx.cancelled))
                .await
        };
        poll_stop.cancel();
        let _ = poll_handle.await;

        let timed_out = match wait_result {
            Ok(_) => false,
            Err(Error::Cancelled) => return Err(Error::Cancelled),
            Err(Error::NotFound(msg)) => return Err(Error::tool("task_wait", msg)),
            Err(Error::Other(msg)) if msg.contains("timed out") => true,
            Err(e) => return Err(Error::tool("task_wait", e.to_string())),
        };

        // Snapshot final statuses for all requested task_ids in input order.
        let mut terminal_entries: Vec<(TaskId, TaskStatus)> = Vec::new();
        let mut running_entries: Vec<(TaskId, TaskStatus)> = Vec::new();
        for id in &task_ids {
            let status = self
                .manager
                .status(id)
                .await
                .map_err(|e| Error::tool("task_wait", e.to_string()))?;
            if status.is_terminal() {
                terminal_entries.push((id.clone(), status));
            } else {
                running_entries.push((id.clone(), status));
            }
        }

        let mut out = if timed_out {
            format!(
                "task_wait ({mode}) timed out after {}s — {} terminal, {} still running\n",
                effective_timeout.as_secs(),
                terminal_entries.len(),
                running_entries.len()
            )
        } else {
            format!(
                "task_wait ({mode}) settled — {} terminal, {} still running\n",
                terminal_entries.len(),
                running_entries.len()
            )
        };

        if !terminal_entries.is_empty() {
            let per_task_cap = (WAIT_TOTAL_MAX_BYTES / terminal_entries.len().max(1))
                .min(WAIT_PREVIEW_PER_TASK_BYTES);
            for (id, status) in &terminal_entries {
                out.push_str(&format!("\n[{}] {}", id.0, status_label(*status)));
                if let Ok(res) = self.manager.result(id).await {
                    let trimmed = res.text.trim();
                    if !trimmed.is_empty() {
                        let (preview, clipped) = clip_wait_text(trimmed, per_task_cap);
                        out.push('\n');
                        out.push_str(preview);
                        if clipped || res.truncated {
                            out.push_str(&format!(
                                "\n…[truncated; fetch full output with task_result task_id=\"{}\"]",
                                id.0
                            ));
                        }
                    }
                }
                out.push('\n');
            }
        }

        if !running_entries.is_empty() {
            out.push_str("\nstill running:\n");
            for (id, status) in &running_entries {
                out.push_str(&format!("- {} [{}]\n", id.0, status_label(*status)));
            }
        }

        let (bounded, clipped) = clip_wait_text(&out, WAIT_TOTAL_MAX_BYTES);
        let final_text = if clipped {
            format!("{bounded}\n…[output truncated; inspect individual tasks with task_result]")
        } else {
            out
        };
        Ok(ToolOutput::from(final_text))
    }
}

/// Load one persisted asset and normalize it into a bounded inline PNG.
/// Errors are returned bare (no tool-name prefix) so the task_result text can
/// quote them directly; the caller reports them explicitly (D7).
async fn load_normalized_image(
    assets: &dyn AssetSource,
    asset_id: &str,
) -> std::result::Result<ImageContent, String> {
    // Mirrors image_read's private source-byte ceiling.
    const MAX_SOURCE_BYTES: u64 = 20 * 1024 * 1024;
    let bytes = assets.load(asset_id).await?;
    if bytes.len() as u64 > MAX_SOURCE_BYTES {
        return Err("image source byte budget exceeded".into());
    }
    let format = image::guess_format(&bytes)
        .map_err(|_| "invalid or unsupported image format".to_string())?;
    if !matches!(
        format,
        image::ImageFormat::Png | image::ImageFormat::Jpeg | image::ImageFormat::WebP
    ) {
        return Err("unsupported image format; supported: PNG, JPEG, WebP".into());
    }
    match crate::image_read::normalize(&bytes, format) {
        Ok(image) => Ok(image),
        Err(Error::Tool { message, .. }) => Err(message),
        Err(e) => Err(e.to_string()),
    }
}

/// Register the task tools (`task_status` / `task_result` / `task_cancel` /
/// `task_wait`) onto `reg` (host supplies the shared [`TaskManager`];
/// registration order does not matter, first wins).
pub fn register(reg: ToolRegistry, manager: Arc<TaskManager>) -> ToolRegistry {
    register_with_assets(reg, manager, None)
}

/// Same as [`register`], with an optional asset source that lets stored
/// generation outputs be inlined into the tool result as chat images
/// (MULTIMODAL.md §4). `None` keeps results artifact-only.
pub fn register_with_assets(
    reg: ToolRegistry,
    manager: Arc<TaskManager>,
    assets: Option<Arc<dyn AssetSource>>,
) -> ToolRegistry {
    reg.register(TaskStatusTool {
        manager: Arc::clone(&manager),
    })
    .register(TaskResultTool {
        manager: Arc::clone(&manager),
        assets,
    })
    .register(TaskCancelTool {
        manager: Arc::clone(&manager),
    })
    .register(TaskWaitTool { manager })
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
            assets: None,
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
        let tool = TaskResultTool {
            manager: mgr,
            assets: None,
        };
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
        let tool = TaskResultTool {
            manager: mgr,
            assets: None,
        };
        let err = tool.call(json!({}), &ctx()).await.expect_err("missing");
        assert!(err.to_string().contains("missing task_id"));
        let err = tool
            .call(json!({ "task_id": "" }), &ctx())
            .await
            .expect_err("empty");
        assert!(err.to_string().contains("must not be empty"));
    }

    #[test]
    fn register_adds_task_tools() {
        let mgr = Arc::new(TaskManager::new(16, None));
        let reg = register(crate::tool::ToolRegistry::new(), mgr);
        let defs = reg.definitions();
        let names: Vec<&str> = defs.iter().map(|d| d.name.as_str()).collect();
        assert!(names.contains(&"task_status"));
        assert!(names.contains(&"task_result"));
        assert!(names.contains(&"task_cancel"));
        assert!(names.contains(&"task_wait"));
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

        let tool = TaskResultTool {
            manager: mgr,
            assets: None,
        };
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
        assert!(out.images.is_empty());
        assert!(out.content.contains("1 image(s) stay artifact-only"));
    }

    /// In-memory [`AssetSource`]: asset id → raw image bytes.
    struct MapSource(std::collections::HashMap<String, Vec<u8>>);

    #[async_trait::async_trait]
    impl astra_generation::AssetSource for MapSource {
        async fn load(&self, asset_id: &str) -> std::result::Result<Vec<u8>, String> {
            self.0
                .get(asset_id)
                .cloned()
                .ok_or_else(|| format!("unknown asset: {asset_id}"))
        }
    }

    fn png_bytes(width: u32, height: u32) -> Vec<u8> {
        let image = image::DynamicImage::new_rgb8(width, height);
        let mut bytes = std::io::Cursor::new(Vec::new());
        image
            .write_to(&mut bytes, image::ImageFormat::Png)
            .expect("encode png");
        bytes.into_inner()
    }

    /// Starts a generation task on the mock provider and drives it to
    /// Completed with `count` temporary image outputs (persisted as
    /// `stored-mock-job-1-asset-{i}` by InlineStore).
    async fn completed_generation_task(
        count: usize,
    ) -> (
        Arc<TaskManager>,
        astra_task::manager::TaskView,
        Arc<astra_generation::mock::MockProvider>,
    ) {
        use astra_generation::mock::MockProvider;
        use astra_generation::provider::GenerationProvider;
        use astra_model::capability::OperationConstraints;
        use astra_task::manager::StartRequest;
        use astra_task::{GenerationTaskBackend, TaskSource};

        let constraints = OperationConstraints {
            max_output_images: Some(20),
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
                    count: count as u32,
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
        let outputs = (0..count)
            .map(|i| astra_generation::media::GenerationOutput::Media {
                media: astra_generation::media::MediaRef::temporary_image(
                    format!("mock-job-1-asset-{i}"),
                    format!("https://mock.invalid/mock-job-1/{i}?signature=secret"),
                    "image/png",
                    2048,
                    Some(1024),
                    Some(1024),
                ),
            })
            .collect();
        provider.complete_task("mock-job-1", outputs);
        for _ in 0..200 {
            if mgr.refresh(&view.id).await.unwrap().is_terminal() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        assert_eq!(mgr.status(&view.id).await.unwrap(), TaskStatus::Completed);
        (mgr, view, provider)
    }

    fn stored_asset_ids(count: usize) -> Vec<String> {
        (0..count)
            .map(|i| format!("stored-mock-job-1-asset-{i}"))
            .collect()
    }

    /// Stored image outputs become inline chat images when an asset source
    /// is wired; artifacts stay untouched (MULTIMODAL.md §4 rule 3).
    #[tokio::test]
    async fn task_result_inlines_stored_images_when_asset_source_is_wired() {
        let (mgr, view, _provider) = completed_generation_task(1).await;
        let source = Arc::new(MapSource(
            [("stored-mock-job-1-asset-0".to_string(), png_bytes(6, 4))]
                .into_iter()
                .collect(),
        ));
        let tool = TaskResultTool {
            manager: mgr,
            assets: Some(source),
        };
        let out = tool
            .call(json!({ "task_id": view.id.0 }), &ctx())
            .await
            .expect("result");
        assert_eq!(out.images.len(), 1, "text: {}", out.content);
        assert_eq!((out.images[0].width(), out.images[0].height()), (6, 4));
        out.images[0].validate().expect("valid inline png");
        assert!(out.content.contains("1 image(s) inlined into this reply"));
        assert_eq!(out.artifacts.len(), 1, "artifacts must stay");
        assert!(out.artifacts[0].location.starts_with("asset:stored-"));
    }

    /// Inline budget: at most MAX_IMAGES_PER_REQUEST images are inlined; the
    /// rest stay artifact-only and the text says so — nothing is dropped.
    #[tokio::test]
    async fn task_result_inlines_at_most_four_of_many_images() {
        let (mgr, view, _provider) = completed_generation_task(10).await;
        let map: std::collections::HashMap<String, Vec<u8>> = stored_asset_ids(10)
            .into_iter()
            .map(|id| (id, png_bytes(4, 4)))
            .collect();
        let tool = TaskResultTool {
            manager: mgr,
            assets: Some(Arc::new(MapSource(map))),
        };
        let out = tool
            .call(json!({ "task_id": view.id.0 }), &ctx())
            .await
            .expect("result");
        assert_eq!(out.images.len(), 4);
        assert_eq!(out.artifacts.len(), 10, "every artifact stays");
        assert!(out.content.contains("4 image(s) inlined into this reply"));
        assert!(out.content.contains("6 more image(s) stay artifact-only"));
    }

    /// Without an asset source nothing is inlined; the result stays a
    /// successful artifact-only reply (existing SDK usage keeps working).
    #[tokio::test]
    async fn task_result_without_asset_source_stays_artifact_only() {
        let (mgr, view, _provider) = completed_generation_task(1).await;
        let tool = TaskResultTool {
            manager: mgr,
            assets: None,
        };
        let out = tool
            .call(json!({ "task_id": view.id.0 }), &ctx())
            .await
            .expect("result");
        assert!(out.images.is_empty());
        assert_eq!(out.artifacts.len(), 1);
        assert!(out
            .content
            .contains("1 image(s) stay artifact-only (no asset source configured)"));
    }

    /// An unreadable asset is reported explicitly in the text; the task
    /// result stays successful and the artifact remains (D8 best-effort).
    #[tokio::test]
    async fn task_result_reports_inline_load_failures_explicitly() {
        let (mgr, view, _provider) = completed_generation_task(1).await;
        let tool = TaskResultTool {
            manager: mgr,
            assets: Some(Arc::new(MapSource(
                std::collections::HashMap::new(), // nothing loadable
            ))),
        };
        let out = tool
            .call(json!({ "task_id": view.id.0 }), &ctx())
            .await
            .expect("result stays successful");
        assert!(out.images.is_empty());
        assert!(out
            .content
            .contains("image 'stored-mock-job-1-asset-0' was not inlined"));
        assert_eq!(out.artifacts.len(), 1, "artifact must survive the failure");
    }

    /// A normalization failure (over-budget pixels) is reported explicitly
    /// and keeps the artifact; the result stays successful.
    #[tokio::test]
    async fn task_result_reports_inline_normalization_failures_explicitly() {
        let (mgr, view, _provider) = completed_generation_task(1).await;
        let oversized = png_bytes(16_385, 1); // one pixel over the source edge budget
        let tool = TaskResultTool {
            manager: mgr,
            assets: Some(Arc::new(MapSource(
                [("stored-mock-job-1-asset-0".to_string(), oversized)]
                    .into_iter()
                    .collect(),
            ))),
        };
        let out = tool
            .call(json!({ "task_id": view.id.0 }), &ctx())
            .await
            .expect("result stays successful");
        assert!(out.images.is_empty());
        assert!(out.content.contains("was not inlined"));
        assert!(out.content.contains("pixel budget"));
        assert_eq!(out.artifacts.len(), 1);
    }

    // ===== Phase 4: task_wait =====

    #[tokio::test]
    async fn task_wait_any_returns_first_completed_and_lists_running_siblings() {
        let mgr = manager().await;
        let fast = mgr
            .start(StartRequest {
                run_id: "run_1".into(),
                source: TaskSource::Internal {
                    name: "sleep_30:fast-hit".into(),
                },
            })
            .await
            .expect("start fast");
        let slow = mgr
            .start(StartRequest {
                run_id: "run_1".into(),
                source: TaskSource::Internal {
                    name: "sleep_10000:slow".into(),
                },
            })
            .await
            .expect("start slow");

        let tool = TaskWaitTool {
            manager: Arc::clone(&mgr),
        };
        let out = tool
            .call(
                json!({
                    "task_ids": [slow.id.0, fast.id.0],
                    "mode": "any",
                    "timeout_secs": 5
                }),
                &ctx(),
            )
            .await
            .expect("task_wait any");

        assert!(
            out.content.contains("task_wait (any) settled"),
            "got: {}",
            out.content
        );
        assert!(out.content.contains("fast-hit"), "got: {}", out.content);
        assert!(
            out.content.contains("still running:"),
            "got: {}",
            out.content
        );
        assert!(out.content.contains(&slow.id.0), "got: {}", out.content);
        assert_eq!(mgr.status(&slow.id).await.unwrap(), TaskStatus::Running);
        let _ = mgr.cancel(&slow.id).await;
    }

    #[tokio::test]
    async fn task_wait_all_waits_for_all_tasks_to_settle() {
        let mgr = manager().await;
        let t1 = mgr
            .start(StartRequest {
                run_id: "run_1".into(),
                source: TaskSource::Internal {
                    name: "sleep_20:res-one".into(),
                },
            })
            .await
            .expect("start t1");
        let t2 = mgr
            .start(StartRequest {
                run_id: "run_1".into(),
                source: TaskSource::Internal {
                    name: "sleep_40:res-two".into(),
                },
            })
            .await
            .expect("start t2");

        let tool = TaskWaitTool {
            manager: Arc::clone(&mgr),
        };
        let out = tool
            .call(
                json!({
                    "task_ids": [t1.id.0, t2.id.0],
                    "mode": "all",
                    "timeout_secs": 5
                }),
                &ctx(),
            )
            .await
            .expect("task_wait all");

        assert!(
            out.content
                .contains("task_wait (all) settled — 2 terminal, 0 still running"),
            "got: {}",
            out.content
        );
        assert!(out.content.contains("res-one"));
        assert!(out.content.contains("res-two"));
    }

    #[tokio::test]
    async fn task_wait_timeout_returns_ok_with_running_status_without_cancelling() {
        let mgr = manager().await;
        let slow = mgr
            .start(StartRequest {
                run_id: "run_1".into(),
                source: TaskSource::Internal {
                    name: "sleep_10000:never".into(),
                },
            })
            .await
            .expect("start slow");

        let tool = TaskWaitTool {
            manager: Arc::clone(&mgr),
        };
        let mut short_ctx = ctx();
        short_ctx.deadline = Some(tokio::time::Instant::now() + Duration::from_millis(80));
        let out = tool
            .call(
                json!({
                    "task_ids": [slow.id.0],
                    "mode": "any",
                    "timeout_secs": 30
                }),
                &short_ctx,
            )
            .await
            .expect("timeout should return Ok with current status");

        assert!(out.content.contains("timed out"), "got: {}", out.content);
        assert!(
            out.content.contains("still running:"),
            "got: {}",
            out.content
        );
        assert_eq!(mgr.status(&slow.id).await.unwrap(), TaskStatus::Running);
        let _ = mgr.cancel(&slow.id).await;
    }

    #[tokio::test]
    async fn task_wait_rejects_invalid_args_and_unknown_ids() {
        let mgr = manager().await;
        let tool = TaskWaitTool { manager: mgr };
        assert!(tool.call(json!({}), &ctx()).await.is_err());
        assert!(tool.call(json!({ "task_ids": [] }), &ctx()).await.is_err());
        assert!(tool
            .call(json!({ "task_ids": ["task_1"], "mode": "bogus" }), &ctx())
            .await
            .is_err());
        assert!(tool
            .call(json!({ "task_ids": ["task_missing"] }), &ctx())
            .await
            .is_err());
    }
}
