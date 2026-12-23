//! Context token estimation and auto-compaction (modeled on Zed agent's
//! thread.rs compact series).

use futures::StreamExt;
use tokio_util::sync::CancellationToken;

use astra_error::{Error, Result};
use astra_model::{ChatMessage, MessageContent, ModelBackend, ModelRequest, Role};

#[cfg(test)]
use crate::context_view::request_view;
use crate::context_view::{micro_compact_view, select_image_view_owned};
use crate::run::{RunConfig, STREAM_IDLE_TIMEOUT};

/// Default context auto-compaction threshold (estimated tokens; modeled on Zed:
/// estimate-triggered when server-side usage is unreliable). When the backend
/// declares a real context window, this default value is scaled by
/// [`DEFAULT_AUTO_COMPACT_RATIO`] instead of being used literally; an explicit
/// non-default `auto_compact_tokens` remains a hard threshold.
pub const DEFAULT_AUTO_COMPACT_TOKENS: u64 = 60_000;
/// Fraction of the model's real context window at which global compaction is
/// triggered (75%~80% is the safe range: enough headroom for the summary
/// response and the next tool batch).
pub const DEFAULT_AUTO_COMPACT_RATIO: f32 = 0.78;

/// Estimated framing tokens per tool definition (JSON wrapper keys such as
/// `type`, `function`, `name`, `description`, `parameters`).
const TOOL_DEF_OVERHEAD_TOKENS: u64 = 12;
/// Estimated framing tokens per chat message (role header / structural wrapper).
const MESSAGE_FRAMING_OVERHEAD_TOKENS: u64 = 4;

fn is_cjk(c: char) -> bool {
    matches!(c as u32,
        0x3000..=0x303F // CJK punctuation
        | 0x3400..=0x4DBF // CJK Extension A
        | 0x4E00..=0x9FFF // CJK Unified Ideographs
        | 0xF900..=0xFAFF // Compatibility Ideographs
        | 0xFF00..=0xFFEF) // Fullwidth Forms
}

struct TokenCounter {
    cjk: u64,
    other_bytes: u64,
}

impl TokenCounter {
    fn new() -> Self {
        Self {
            cjk: 0,
            other_bytes: 0,
        }
    }

    fn push_str(&mut self, s: &str) {
        for ch in s.chars() {
            if is_cjk(ch) {
                self.cjk += 1;
            } else {
                self.other_bytes += ch.len_utf8() as u64;
            }
        }
    }

    fn finish(self) -> u64 {
        self.cjk + self.other_bytes.div_ceil(4)
    }
}

impl std::fmt::Write for TokenCounter {
    fn write_str(&mut self, s: &str) -> std::fmt::Result {
        self.push_str(s);
        Ok(())
    }
}

/// Estimate the token count of a message sequence: CJK chars ≈ 1 token per
/// char, other content ≈ 1 token per 4 bytes.
/// Model-side usage is unreliable (often missing from local llama.cpp), so the
/// same estimator is used end to end; predictability is preferred.
pub(crate) fn estimate_tokens(messages: &[ChatMessage]) -> u64 {
    use std::fmt::Write as _;

    let mut image_tokens: u64 = 0;
    let mut counter = TokenCounter::new();
    for m in messages {
        for c in &m.content {
            match c {
                MessageContent::Text { text } => counter.push_str(text),
                MessageContent::ToolResult { content, .. } => counter.push_str(content),
                // Formats through Value's Display impl directly into the counter:
                // zero heap allocation and byte-identical to `arguments.to_string()`.
                MessageContent::ToolUse { call } => {
                    let _ = write!(&mut counter, "{}", call.arguments);
                }
                MessageContent::Image { image } | MessageContent::ToolImage { image, .. } => {
                    image_tokens += image.estimated_tokens();
                }
            }
        }
    }
    image_tokens + counter.finish()
}

/// Estimate the Run-invariant fixed portion of every model request:
/// `system_prompt` + serialized `ToolDefinition` schemas + per-tool wrapper
/// framing. Computed once per Run and reused across turns.
pub(crate) fn estimate_fixed_request_tokens(
    system_prompt: &str,
    tools: &[astra_model::ToolDefinition],
) -> u64 {
    use std::fmt::Write as _;

    let mut counter = TokenCounter::new();
    counter.push_str(system_prompt);
    for tool in tools {
        counter.push_str(&tool.name);
        counter.push_str(&tool.description);
        let _ = write!(&mut counter, "{}", tool.parameters);
    }
    counter.finish() + (tools.len() as u64) * TOOL_DEF_OVERHEAD_TOKENS
}

/// Total estimated tokens for a single model request:
/// `T_system + T_tools + T_messages + T_overhead`.
/// Uses the same `estimate_tokens` estimator before and after micro-compaction
/// so threshold comparisons stay consistent.
pub(crate) fn estimated_request_tokens(fixed_tokens: u64, messages: &[ChatMessage]) -> u64 {
    fixed_tokens
        + estimate_tokens(messages)
        + (messages.len() as u64) * MESSAGE_FRAMING_OVERHEAD_TOKENS
}

/// Effective compaction threshold: an explicit non-default
/// `auto_compact_tokens` is a hard threshold; the default value scales with
/// the backend's declared context window (75%~80% is the safe range), falling
/// back to the default when the backend reports no window.
pub(crate) fn effective_compact_threshold(
    config: &RunConfig,
    backend: &dyn ModelBackend,
) -> Option<u64> {
    let configured = config.auto_compact_tokens?;
    if configured != DEFAULT_AUTO_COMPACT_TOKENS {
        return Some(configured.max(1));
    }
    let Some(context_tokens) = backend.capabilities().context_tokens else {
        return Some(configured);
    };
    let ratio = if config.auto_compact_ratio.is_finite() {
        config.auto_compact_ratio.clamp(0.1, 0.95)
    } else {
        DEFAULT_AUTO_COMPACT_RATIO
    };
    Some(
        (f64::from(context_tokens) * f64::from(ratio))
            .round()
            .max(1.0) as u64,
    )
}

/// Structural preconditions for compaction (enough content and not just compacted).
pub(crate) fn can_compact(messages: &[ChatMessage]) -> bool {
    messages.len() >= 3 && !matches!(messages.last().map(|m| m.role), Some(Role::Compaction))
}

/// Whether compaction is needed: over threshold, enough content, and not compacted just now (prevents a compaction loop)
#[cfg(test)]
pub(crate) fn should_compact(messages: &[ChatMessage], threshold: u64) -> bool {
    can_compact(messages) && estimate_tokens(&request_view(messages)) >= threshold
}

/// Produce a summary and append a Compaction message to the end of the
/// history (original messages are not deleted; trimming happens when the
/// request is assembled). Returns the summary byte length; cancellation
/// propagates Cancelled; an empty summary counts as failure.
pub(crate) async fn compact_context_from(
    backend: &dyn ModelBackend,
    config: &RunConfig,
    system_prompt: &str,
    messages: &mut Vec<ChatMessage>,
    base_view: Vec<ChatMessage>,
    cancel: &CancellationToken,
    deadline: Option<tokio::time::Instant>,
) -> Result<usize> {
    if cancel.is_cancelled() {
        return Err(Error::Cancelled);
    }
    if let Some(dl) = deadline {
        if tokio::time::Instant::now() >= dl {
            let secs = config.max_runtime.map(|d| d.as_secs()).unwrap_or(0);
            return Err(Error::RunDeadlineExceeded {
                max_runtime_secs: secs,
            });
        }
    }

    // The summary request also benefits from micro-compaction: stale large
    // tool outputs are folded to hints before they reach the summarizer,
    // keeping the compaction request inside the model's context window.
    // Budget-selected like any model request, so an image-heavy history
    // cannot make every compaction attempt fail at the provider's
    // per-request validation.
    let mut req_messages = micro_compact_view(select_image_view_owned(base_view), &config.texts);
    req_messages.push(ChatMessage {
        role: Role::User,
        content: vec![MessageContent::text(
            config.texts.compaction_prompt.as_str(),
        )],
    });
    let request = ModelRequest {
        system: system_prompt.to_string(),
        messages: req_messages,
        tools: vec![],
        temperature: config.temperature,
        max_tokens: config.max_tokens,
        thinking: config.thinking.clone(),
    };

    let mut stream = tokio::select! {
        biased;
        _ = cancel.cancelled() => return Err(Error::Cancelled),
        _ = async {
            match deadline {
                Some(dl) => tokio::time::sleep_until(dl).await,
                None => std::future::pending::<()>().await,
            }
        } => {
            let secs = config.max_runtime.map(|d| d.as_secs()).unwrap_or(0);
            return Err(Error::RunDeadlineExceeded {
                max_runtime_secs: secs,
            });
        }
        s = backend.stream_completion(request) => s?,
    };

    let mut summary = String::new();
    loop {
        let item = tokio::select! {
            biased;
            _ = cancel.cancelled() => return Err(Error::Cancelled),
            _ = async {
                match deadline {
                    Some(dl) => tokio::time::sleep_until(dl).await,
                    None => std::future::pending::<()>().await,
                }
            } => {
                let secs = config.max_runtime.map(|d| d.as_secs()).unwrap_or(0);
                return Err(Error::RunDeadlineExceeded {
                    max_runtime_secs: secs,
                });
            }
            item = tokio::time::timeout(STREAM_IDLE_TIMEOUT, stream.next()) => match item {
                Err(_) => {
                    return Err(Error::BudgetExceeded {
                        budget_secs: STREAM_IDLE_TIMEOUT.as_secs(),
                    });
                }
                Ok(None) => break,
                Ok(Some(v)) => v?,
            },
        };
        if let astra_model::Delta::Text { text } = item {
            summary.push_str(&text);
        }
    }

    if summary.trim().is_empty() {
        return Err(Error::CompactionFailed(config.texts.compaction_empty()));
    }
    let len = summary.len();
    messages.push(ChatMessage {
        role: Role::Compaction,
        content: vec![MessageContent::Text { text: summary }],
    });
    Ok(len)
}
