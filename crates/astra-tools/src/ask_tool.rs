//! ask_user tool: ask the user a question mid-task (question card + options
//! / free text).
//!
//! Mirrors the semantics of Zed's ask_user_tool: the answer is returned
//! verbatim to the model; either at least 2 options or free text must be
//! allowed. The core library has no UI dependency — the question channel is
//! implemented by the host via `UserQuestionBridge` (Tauri events + oneshot),
//! and cancellation takes priority over waiting for an answer.

use crate::manifest::{ToolCategory, ToolRisk};
use crate::tool::{AgentTool, ToolContext, ToolOutput};
use astra_error::{Error, Result};
use async_trait::async_trait;
use serde_json::{json, Value};
use std::sync::Arc;

/// Question bridge: implemented by the host layer (emits question card
/// events and waits for the user's answer).
/// Returning Err means the user cancelled/declined or the channel is broken —
/// the tool forwards the error message back to the model.
#[async_trait]
pub trait UserQuestionBridge: Send + Sync {
    async fn ask(
        &self,
        question: String,
        options: Vec<String>,
        allow_free_text: bool,
    ) -> std::result::Result<String, String>;
}

/// Test helper: bridge that answers automatically
pub struct AutoAnswerBridge(pub String);

#[async_trait]
impl UserQuestionBridge for AutoAnswerBridge {
    async fn ask(
        &self,
        _question: String,
        _options: Vec<String>,
        _allow_free_text: bool,
    ) -> std::result::Result<String, String> {
        Ok(self.0.clone())
    }
}

pub struct AskUserTool {
    bridge: Arc<dyn UserQuestionBridge>,
}

impl AskUserTool {
    pub fn new(bridge: Arc<dyn UserQuestionBridge>) -> Self {
        Self { bridge }
    }
}

#[async_trait]
impl AgentTool for AskUserTool {
    fn name(&self) -> &str {
        "ask_user"
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Interaction
    }

    fn risk(&self) -> ToolRisk {
        ToolRisk::Low
    }
    fn description(&self) -> &str {
        "Ask the user a question and wait for the answer (as a question card). Use when the user needs to make a decision, confirm an assumption, or provide additional information. \
         Provide at least two options (clickable choices), or set allow_free_text to true (free-form user input), \
         or both"
    }
    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "question": { "type": "string", "description": "The question to ask, short and clear" },
                "options": { "type": "array", "items": { "type": "string" },
                    "description": "Optional: options shown to the user (each item is the button label, returned verbatim once selected). Provide at least two, or use allow_free_text instead" },
                "allow_free_text": { "type": "boolean",
                    "description": "Optional: whether to allow the user to answer in free text. Set to true when the options may not be exhaustive" }
            },
            "required": ["question"]
        })
    }
    async fn call(&self, args: Value, ctx: &ToolContext) -> Result<ToolOutput> {
        let question = args
            .get("question")
            .and_then(|v| v.as_str())
            .ok_or_else(|| Error::tool("ask_user", "missing question"))?;
        let options: Vec<String> = args
            .get("options")
            .and_then(|v| v.as_array())
            .map(|a| {
                a.iter()
                    .filter_map(|v| v.as_str().map(|s| s.to_string()))
                    .collect()
            })
            .unwrap_or_default();
        let allow_free_text = args
            .get("allow_free_text")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        // Aligned with Zed: at least two options, or allow free text; otherwise the
        // model should just ask in natural language
        if !allow_free_text && options.len() < 2 {
            return Err(Error::tool(
                "ask_user",
                "ask_user requires at least two options, or allow_free_text set to true; \
                 for open-ended questions, ask directly in natural language in your reply",
            ));
        }

        // Cancellation and the run deadline take priority: a voided question
        // or a run that ran out of wall-clock time must not keep waiting on a
        // user who may be away (headless daemon / scheduled tasks).
        let question = question.to_string();
        let bridge = Arc::clone(&self.bridge);
        let answer = tokio::select! {
            _ = ctx.cancelled.cancelled() => {
                return Err(Error::tool("ask_user", "task cancelled, question voided"));
            }
            _ = wait_for_deadline(ctx.deadline) => {
                return Err(Error::tool(
                    "ask_user",
                    "no answer before the run deadline; the user may be away — \
                     do not wait for them: continue the task with the most \
                     conservative reasonable assumption and state that assumption \
                     in your final answer",
                ));
            }
            r = bridge.ask(question, options, allow_free_text) => r,
        };
        match answer {
            Ok(selected) => Ok(ToolOutput::from(format!("User answer: {selected}"))),
            Err(reason) => Err(Error::tool("ask_user", reason)),
        }
    }
}

/// Sleep until the run deadline, or never when there is none (so the select!
/// branch stays disabled). Deadlines already in the past complete immediately.
async fn wait_for_deadline(deadline: Option<tokio::time::Instant>) {
    match deadline {
        Some(instant) => tokio::time::sleep_until(instant).await,
        None => std::future::pending::<()>().await,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;
    use tokio_util::sync::CancellationToken;

    struct DelayedBridge {
        delay_ms: u64,
        answer: std::result::Result<String, String>,
    }

    #[async_trait]
    impl UserQuestionBridge for DelayedBridge {
        async fn ask(
            &self,
            _question: String,
            _options: Vec<String>,
            _allow_free_text: bool,
        ) -> std::result::Result<String, String> {
            tokio::time::sleep(Duration::from_millis(self.delay_ms)).await;
            self.answer.clone()
        }
    }

    fn ctx(token: CancellationToken) -> ToolContext {
        ToolContext {
            project_root: None,
            bridge: Arc::new(astra_permission::AutoBridge(
                astra_permission::Decision::Allow,
            )),
            cancelled: token,

            deadline: None,
            run_id: None,
            tool_call_id: None,
        }
    }

    #[tokio::test]
    async fn answer_returned_verbatim_with_prefix() {
        let tool = AskUserTool::new(Arc::new(AutoAnswerBridge("方案 B".into())));
        let out = tool
            .call(
                json!({"question": "选哪个方案？", "options": ["方案 A", "方案 B"]}),
                &ctx(CancellationToken::new()),
            )
            .await
            .unwrap();
        assert_eq!(out.content, "User answer: 方案 B");
    }

    #[tokio::test]
    async fn requires_two_options_or_free_text() {
        let tool = AskUserTool::new(Arc::new(AutoAnswerBridge("x".into())));
        let token = CancellationToken::new();
        // Only one option and no free text → parameter error (bridge not invoked)
        let err = tool
            .call(
                json!({"question": "?", "options": ["仅一项"]}),
                &ctx(token.clone()),
            )
            .await
            .unwrap_err();
        assert!(err.to_string().contains("at least two options"));
        // Neither → same error
        let err = tool
            .call(json!({"question": "?"}), &ctx(token.clone()))
            .await
            .unwrap_err();
        assert!(err.to_string().contains("at least two options"));
        // No options but free text allowed → valid (bridge is invoked)
        let out = tool
            .call(
                json!({"question": "?", "allow_free_text": true}),
                &ctx(token),
            )
            .await
            .unwrap();
        assert_eq!(out.content, "User answer: x");
    }

    #[tokio::test]
    async fn missing_question_errors() {
        let tool = AskUserTool::new(Arc::new(AutoAnswerBridge("x".into())));
        let err = tool
            .call(
                json!({"options": ["a", "b"]}),
                &ctx(CancellationToken::new()),
            )
            .await
            .unwrap_err();
        assert!(err.to_string().contains("question"));
    }

    #[tokio::test]
    async fn bridge_error_is_tool_error() {
        let tool = AskUserTool::new(Arc::new(DelayedBridge {
            delay_ms: 1,
            answer: Err("用户拒绝回答".into()),
        }));
        let err = tool
            .call(
                json!({"question": "?", "allow_free_text": true}),
                &ctx(CancellationToken::new()),
            )
            .await
            .unwrap_err();
        assert!(err.to_string().contains("用户拒绝回答"));
    }

    #[tokio::test]
    async fn cancel_beats_pending_question() {
        // Bridge returns after 300ms; cancel at 100ms → immediately reports
        // "task cancelled"
        let tool = AskUserTool::new(Arc::new(DelayedBridge {
            delay_ms: 300,
            answer: Ok("太迟了".into()),
        }));
        let token = CancellationToken::new();
        let t = token.clone();
        let task = tokio::spawn(async move {
            tool.call(json!({"question": "?", "allow_free_text": true}), &ctx(t))
                .await
        });
        tokio::time::sleep(Duration::from_millis(100)).await;
        token.cancel();
        let started = std::time::Instant::now();
        let err = task.await.unwrap().unwrap_err();
        assert!(err.to_string().contains("task cancelled"));
        assert!(
            started.elapsed() < Duration::from_millis(250),
            "cancellation should return immediately without waiting for the bridge"
        );
    }

    #[tokio::test]
    async fn deadline_ends_pending_question_with_guidance() {
        // Unattended run: the user never answers; the run deadline must end
        // the wait instead of hanging until the whole Run is killed.
        let tool = AskUserTool::new(Arc::new(DelayedBridge {
            delay_ms: 5_000,
            answer: Ok("太迟了".into()),
        }));
        let token = CancellationToken::new();
        let mut c = ctx(token);
        c.deadline = Some(tokio::time::Instant::now() + Duration::from_millis(80));
        let started = std::time::Instant::now();
        let err = tool
            .call(json!({"question": "选哪个？", "options": ["A", "B"]}), &c)
            .await
            .unwrap_err();
        assert!(
            err.to_string().contains("deadline"),
            "deadline message: {err}"
        );
        assert!(
            err.to_string().contains("conservative"),
            "must tell the model to continue conservatively: {err}"
        );
        assert!(
            started.elapsed() < Duration::from_millis(1_000),
            "must not wait for the bridge after the deadline"
        );
    }

    #[tokio::test]
    async fn already_expired_deadline_returns_immediately() {
        let tool = AskUserTool::new(Arc::new(DelayedBridge {
            delay_ms: 5_000,
            answer: Ok("too late".into()),
        }));
        let mut c = ctx(CancellationToken::new());
        c.deadline = Some(tokio::time::Instant::now() - Duration::from_secs(1));
        let err = tool
            .call(json!({"question": "?", "allow_free_text": true}), &c)
            .await
            .unwrap_err();
        assert!(err.to_string().contains("deadline"));
    }
}
