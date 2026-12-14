//! Hand-rolled SSE streaming client for OpenAI-compatible chat completions
//! (replaces the rig 0.22 streaming layer).
//!
//! Why not rig: rig 0.22's OpenAI streaming accumulates tool argument
//! fragments internally and only yields the complete ToolCall once at stream
//! end — the frontend gets no increments while a large file is being written.
//! The in-house client consumes SSE chunks directly and surfaces three kinds
//! of deltas in real time:
//! text (delta.content), reasoning (delta.reasoning_content / delta.reasoning),
//! and tool argument fragments (delta.tool_calls[].function.arguments).
//!
//! Protocol scope: OpenAI chat completions-compatible endpoints (Volcano Ark /
//! DeepSeek / third-party gateways / local llama.cpp servers). Error retry
//! semantics match the original rig implementation.

use serde_json::{json, Value};

use crate::model::{ChatMessage, MessageContent, ModelRequest, Role};
use astra_error::{Error, Result};

// ===== Request construction =====

/// Convert the flat message-block sequence into an OpenAI messages array
/// (single pass, strictly order-preserving).
/// - User text → user; User ToolResult → role:"tool" (the OpenAI protocol
///   requires a separate message, placed after the text of the same user
///   message)
/// - Assistant text/ToolUse → assistant (ToolUse goes into the tool_calls array)
/// - Compaction → user + prefix note (same as the original rig implementation)
/// - System → system; an empty message list falls back to an empty user message
pub fn to_openai_messages(messages: &[ChatMessage]) -> Result<Vec<Value>> {
    crate::image::validate_images(messages, false)?;
    Ok(text_messages(messages))
}

fn text_messages(messages: &[ChatMessage]) -> Vec<Value> {
    if messages.is_empty() {
        return vec![json!({"role": "user", "content": ""})];
    }
    let mut out: Vec<Value> = Vec::with_capacity(messages.len() + 2);
    for m in messages {
        match m.role {
            Role::System => {
                let text = texts_of(&m.content);
                out.push(json!({"role": "system", "content": text}));
            }
            Role::Compaction => {
                let summary = texts_of(&m.content);
                out.push(json!({"role": "user", "content": Role::compaction_prefixed(&summary)}));
            }
            Role::User => {
                let mut texts: Vec<String> = Vec::new();
                for c in &m.content {
                    if let MessageContent::Text { text } = c {
                        texts.push(text.clone());
                    }
                }
                // Text parts (if any) come first
                if m.content
                    .iter()
                    .any(|c| matches!(c, MessageContent::Image { .. }))
                {
                    let parts: Vec<Value> = m.content.iter().filter_map(|c| match c {
                        MessageContent::Text { text } => Some(json!({"type": "text", "text": text})),
                        MessageContent::Image { image } => Some(json!({"type": "image_url", "image_url": {"url": image.data_url(), "detail": "auto"}})),
                        _ => None,
                    }).collect();
                    out.push(json!({"role": "user", "content": parts}));
                } else if !texts.is_empty() {
                    out.push(json!({"role": "user", "content": texts.join("\n")}));
                }
                // ToolResults are expanded into separate tool messages
                for c in &m.content {
                    if let MessageContent::ToolResult {
                        call_id,
                        content,
                        is_error,
                    } = c
                    {
                        let body = if *is_error {
                            format!("[error] {content}")
                        } else {
                            content.clone()
                        };
                        out.push(json!({
                            "role": "tool",
                            "tool_call_id": call_id,
                            "content": body,
                        }));
                    }
                }
            }
            Role::Assistant => {
                let mut text = String::new();
                let mut tool_calls: Vec<Value> = Vec::new();
                for c in &m.content {
                    match c {
                        MessageContent::Text { text: t } => text.push_str(t),
                        MessageContent::ToolUse { call } => tool_calls.push(json!({
                            "id": call.id,
                            "type": "function",
                            "function": {
                                "name": call.name,
                                "arguments": call.arguments.to_string(),
                            },
                        })),
                        MessageContent::ToolResult { .. }
                        | MessageContent::ToolImage { .. }
                        | MessageContent::Image { .. } => {}
                    }
                }
                if tool_calls.is_empty() {
                    out.push(json!({"role": "assistant", "content": text}));
                } else {
                    let mut msg = json!({"role": "assistant", "tool_calls": tool_calls});
                    if !text.is_empty() {
                        msg["content"] = json!(text);
                    }
                    out.push(msg);
                }
            }
        }
    }
    out
}

/// Extract all text (joined) from content blocks
fn texts_of(content: &[MessageContent]) -> String {
    content
        .iter()
        .filter_map(|c| match c {
            MessageContent::Text { text } => Some(text.clone()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Build the /chat/completions request body
pub fn build_request_body(request: &ModelRequest) -> Result<Value> {
    build_request_body_with_images(request, crate::ImageEncoding::Disabled)
}

fn text_request_body(request: &ModelRequest) -> Value {
    let tools: Vec<Value> = request
        .tools
        .iter()
        .map(|t| {
            json!({
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": t.parameters,
                },
            })
        })
        .collect();
    let mut body = json!({
        "model": "", // filled in by the caller
        "messages": text_messages(&request.messages),
        "stream": true,
        // Request streaming usage stats (OpenAI-compatible); gateways that
        // don't support/ignore this field simply won't return usage, which
        // doesn't affect the main flow (no usage_updated event is emitted)
        "stream_options": { "include_usage": true },
    });
    if !tools.is_empty() {
        body["tools"] = json!(tools);
    }
    if let Some(t) = request.temperature {
        // Temperature is a 2-decimal value at the protocol level, but `f32`
        // serializes its f64 expansion verbatim: `0.4f32` becomes
        // `0.4000000059604645`, which gateways that validate the literal
        // (Volcano Ark's glm family) reject with a bare HTTP 400 that never
        // names the offending field. Round here, in f64 (rounding in f32
        // yields the same distorted value), so 0.4 goes out as `0.4`.
        // Values that are exact in binary (0.25 / 0.5 / 0.75 / 1.0) are
        // unaffected. See `is_parameter_rejection` for the retry path used by
        // providers with even stricter rules (e.g. kimi accepts only 1.0).
        body["temperature"] = json!(((t as f64) * 100.0).round() / 100.0);
    }
    if let Some(m) = request.max_tokens {
        body["max_tokens"] = json!(m);
    }
    // Thinking passthrough (optional fields; None values are not written to
    // the request body, zero impact on strict gateways).
    // Compatibility unverified: field names vary by gateway; unsupported
    // models/gateways will error and the error is returned as-is.
    if let Some(enabled) = request.thinking.enabled {
        body["enable_thinking"] = json!(enabled);
    }
    if let Some(effort) = &request.thinking.effort {
        body["reasoning_effort"] = json!(effort);
    }
    body
}

/// Fallible image-aware entry point. Disabled encoding rejects images rather than dropping them.
pub fn build_request_body_with_images(
    request: &ModelRequest,
    encoding: crate::ImageEncoding,
) -> Result<Value> {
    crate::image::validate_images(
        &request.messages,
        encoding == crate::ImageEncoding::UserImageUrl,
    )?;
    let mut body = text_request_body(request);
    if !request.messages.iter().any(|m| {
        m.content.iter().any(|c| {
            matches!(
                c,
                MessageContent::Image { .. } | MessageContent::ToolImage { .. }
            )
        })
    }) {
        return Ok(body);
    }
    let protocol_error =
        || Error::Model("invalid tool/image association or incomplete tool reply batch".into());
    let mut pending = std::collections::HashSet::new();
    let mut successful = std::collections::HashSet::new();
    let mut supplements = Vec::new();
    let mut out = Vec::new();
    for message in &request.messages {
        // User supplements must never interrupt an assistant tool-call batch.
        if !pending.is_empty()
            && (message.role != Role::User
                || message.content.iter().any(|c| {
                    matches!(
                        c,
                        MessageContent::Text { .. } | MessageContent::Image { .. }
                    )
                }))
        {
            return Err(protocol_error());
        }
        for part in &message.content {
            match part {
                MessageContent::ToolUse { call } => {
                    if message.role != Role::Assistant || !pending.insert(call.id.clone()) {
                        return Err(protocol_error());
                    }
                }
                MessageContent::ToolResult {
                    call_id, is_error, ..
                } => {
                    if message.role != Role::User || !pending.remove(call_id) {
                        return Err(protocol_error());
                    }
                    if !is_error {
                        successful.insert(call_id.clone());
                    }
                }
                _ => {}
            }
        }
        for part in &message.content {
            if let MessageContent::ToolImage { call_id, image } = part {
                if !successful.contains(call_id) {
                    return Err(protocol_error());
                }
                supplements
                    .push(json!({"type": "text", "text": format!("tool_call_id: {call_id}")}));
                supplements.push(json!({"type": "image_url", "image_url": {"url": image.data_url(), "detail": "auto"}}));
            }
        }
        out.extend(text_messages(std::slice::from_ref(message)));
        if pending.is_empty() {
            if !supplements.is_empty() {
                out.push(json!({"role": "user", "content": std::mem::take(&mut supplements)}));
            }
            successful.clear();
        }
    }
    if !pending.is_empty() || !supplements.is_empty() {
        return Err(protocol_error());
    }
    body["messages"] = json!(out);
    Ok(body)
}

// ===== SSE parsing =====

/// Deltas parsed from a single SSE chunk
#[derive(Debug, Clone, PartialEq)]
pub enum SseDelta {
    Text {
        text: String,
    },
    Reasoning {
        text: String,
    },
    /// Tool call fragment: index is used for aggregation; id/name only appear
    /// in the first fragment
    ToolCallFragment {
        index: u32,
        id: Option<String>,
        name: Option<String>,
        args_fragment: String,
    },
    /// The model refused / output was filtered (finish_reason
    /// content_filter): `notice` is a model-visible explanation; the turn
    /// then ends normally
    Refused {
        text: String,
    },
    /// finish_reason non-empty (stream winding-down signal); `reason` carries
    /// the raw finish_reason ("stop" / "tool_calls" / "length" / …) so the
    /// state machine can flag a length-capped (truncated) response
    Finish {
        reason: Option<String>,
    },
    /// usage stats chunk (the final include_usage chunk, or a closing chunk
    /// carrying usage). `finish_reason` carries a finish riding in the same
    /// frame (Volcano Ark style: `{choices:[{delta:{},finish_reason:"length"}],usage:{…}}`) —
    /// it must not be lost, or a length-capped response is mistaken for a
    /// normal success.
    Usage {
        usage: crate::model::TokenUsage,
        finish_reason: Option<String>,
    },
}

/// Parse one SSE data payload line ("data: " prefix already stripped).
/// Returns [] for `[DONE]` and no-information frames.
/// Structure follows the OpenAI chat completions streaming protocol; also
/// compatible with DeepSeek/Volcano's delta.reasoning_content and OpenAI
/// o-series' delta.reasoning.
///
/// A frame can carry MORE than one signal (Volcano Ark merges the last
/// reasoning token with finish_reason + usage in one frame: `{delta:{content:"",
/// reasoning_content:"..."},finish_reason:"length"},usage:{…}}`), so the result
/// is a list: content/reasoning deltas first, then the finish/usage signal —
/// dropping the finish would mistake a length-capped response for success.
pub fn parse_sse_data(data: &str) -> Result<Vec<SseDelta>> {
    let data = data.trim();
    if data.is_empty() || data == "[DONE]" {
        return Ok(Vec::new());
    }
    let v: Value = serde_json::from_str(data)
        .map_err(|e| Error::Model(format!("SSE chunk is not valid JSON: {e}")))?;
    // Error payload: {"error": {...}} (gateway/quota errors may come back as
    // 200 + an error body)
    if let Some(err) = v.get("error") {
        let msg = err
            .get("message")
            .and_then(|m| m.as_str())
            .unwrap_or("the model returned an error");
        return Err(Error::Model(msg.to_string()));
    }
    let Some(choice) = v.get("choices").and_then(|c| c.get(0)) else {
        // usage-only chunk (the final include_usage frame has an empty choices array)
        return Ok(parse_token_usage(v.get("usage"))
            .map(|usage| {
                vec![SseDelta::Usage {
                    usage,
                    finish_reason: None,
                }]
            })
            .unwrap_or_default());
    };
    let delta = choice.get("delta");
    // usage carried in a closing chunk (choices non-empty but no valid delta)
    // is also surfaced;
    // when in the same frame as a content delta, content wins (usage defers to
    // the final usage-only frame)
    let mut out: Vec<SseDelta> = Vec::new();

    // Tool call fragments (possibly several, produced in array order)
    if let Some(tcs) = delta
        .and_then(|d| d.get("tool_calls"))
        .and_then(|t| t.as_array())
    {
        for tc in tcs {
            let index = tc.get("index").and_then(|i| i.as_u64()).unwrap_or(0) as u32;
            let id = tc
                .get("id")
                .and_then(|i| i.as_str())
                .filter(|s| !s.is_empty())
                .map(String::from);
            let function = tc.get("function");
            let name = function
                .and_then(|f| f.get("name"))
                .and_then(|n| n.as_str())
                .filter(|s| !s.is_empty())
                .map(String::from);
            let args_fragment = function
                .and_then(|f| f.get("arguments"))
                .and_then(|a| a.as_str())
                .unwrap_or("")
                .to_string();
            // name and fragment both empty: no-information chunk, skip
            if id.is_none() && name.is_none() && args_fragment.is_empty() {
                continue;
            }
            out.push(SseDelta::ToolCallFragment {
                index,
                id,
                name,
                args_fragment,
            });
        }
    }

    // Reasoning delta (DeepSeek: reasoning_content; OpenAI o-series: reasoning)
    if let Some(d) = delta {
        for key in ["reasoning_content", "reasoning"] {
            if let Some(r) = d.get(key) {
                let text = match r {
                    Value::String(s) => s.clone(),
                    // OpenAI o-series uses an object array {"reasoning": [{"text": ...}]} or a string
                    Value::Array(items) => items
                        .iter()
                        .filter_map(|i| i.get("text").and_then(|t| t.as_str()))
                        .collect::<Vec<_>>()
                        .join(""),
                    _ => String::new(),
                };
                if !text.is_empty() {
                    out.push(SseDelta::Reasoning { text });
                    break;
                }
            }
        }
    }

    // Text delta
    if let Some(t) = delta
        .and_then(|d| d.get("content"))
        .and_then(|c| c.as_str())
    {
        if !t.is_empty() {
            out.push(SseDelta::Text {
                text: t.to_string(),
            });
        }
    }

    // finish_reason (may ride in the same frame as the last content/reasoning
    // delta — see the doc comment above; never dropped)
    if let Some(f) = choice.get("finish_reason") {
        if !f.is_null() {
            // finish is only a winding-down signal (byte-stream end also triggers
            // TurnEnd). When usage rides in the same frame, surface usage first
            // but KEEP the finish reason: a length-capped finish must still reach
            // the state machine or the truncation is mistaken for success.
            if let Some(usage) = parse_token_usage(v.get("usage")) {
                out.push(SseDelta::Usage {
                    usage,
                    finish_reason: f.as_str().map(String::from),
                });
            } else if f.as_str() == Some("content_filter") {
                // Refusal fallback: content_filter means the model's output was
                // filtered. Surface a model-visible notice so the next turn can
                // take a different approach; the turn still ends normally.
                out.push(SseDelta::Refused {
                    text: "输出被内容过滤策略拦截（finish_reason=content_filter）。请调整请求方式后重试。\n\
                        The output was blocked by a content filter (finish_reason=content_filter); adjust the approach and retry."
                        .to_string(),
                });
            } else {
                out.push(SseDelta::Finish {
                    reason: f.as_str().map(String::from),
                });
            }
        }
    }
    Ok(out)
}

/// Parse a usage object: all three fields optional, missing fields stay None
/// (no estimation, no fill-in).
/// If none of the three fields can be parsed → None (treated as a parse
/// failure; upstream emits no usage event).
fn parse_token_usage(v: Option<&Value>) -> Option<crate::model::TokenUsage> {
    let obj = v?.as_object()?;
    let field = |k: &str| obj.get(k).and_then(Value::as_u64);
    // OpenAI-style nested cache detail (prompt_tokens_details.cached_tokens);
    // flat cache_* fields (Anthropic-over-gateway shape) take precedence.
    let cached_tokens = obj
        .get("prompt_tokens_details")
        .and_then(|d| d.get("cached_tokens"))
        .and_then(Value::as_u64);
    let cache_read = field("cache_read_input_tokens").or(cached_tokens);
    let usage = crate::model::TokenUsage {
        prompt_tokens: field("prompt_tokens"),
        completion_tokens: field("completion_tokens"),
        total_tokens: field("total_tokens"),
        cache_creation_input_tokens: field("cache_creation_input_tokens"),
        cache_read_input_tokens: cache_read,
    };
    if usage.prompt_tokens.is_none()
        && usage.completion_tokens.is_none()
        && usage.total_tokens.is_none()
    {
        return None;
    }
    Some(usage)
}

/// Split SSE events line-by-line from a byte-stream buffer. Per the SSE spec,
/// events are separated by blank lines; each chat completions chunk is
/// usually "data: {...}\n\n".
/// Returns (list of complete lines, remaining incomplete buffer); the rest is
/// owned (avoids caller borrow conflicts).
pub fn split_sse_lines(buffer: &str) -> (Vec<String>, String) {
    let mut lines = Vec::new();
    let mut rest = String::new();
    for line in buffer.split_inclusive('\n') {
        if line.ends_with('\n') {
            lines.push(line.trim_end_matches(['\n', '\r']).to_string());
        } else {
            rest.push_str(line);
        }
    }
    (lines, rest)
}

/// Extract the data payload from an SSE line ("data: " prefix stripped);
/// returns None for non-data lines
pub fn sse_data_of(line: &str) -> Option<&str> {
    let line = line.trim_start();
    line.strip_prefix("data:").map(|d| d.trim_start())
}

// ===== Streaming request =====

/// Start a streaming request and return the raw byte stream (SSE parsing is
/// the caller's responsibility).
/// Preserves the original rig implementation's initial-request retry
/// semantics: 3 attempts, exponential backoff (1s/2s) overridden by a
/// server-provided Retry-After (capped), covering only the
/// connection-establishment phase (no retry once the stream has started).
pub async fn open_stream(
    client: &reqwest::Client,
    base_url: &str,
    api_key: &str,
    body: &Value,
) -> Result<impl futures::Stream<Item = Result<bytes::Bytes>>> {
    let has_images = body
        .get("messages")
        .and_then(Value::as_array)
        .is_some_and(|messages| {
            messages.iter().any(|m| {
                m.get("content")
                    .and_then(Value::as_array)
                    .is_some_and(|parts| {
                        parts.iter().any(|part| {
                            part.get("type").and_then(Value::as_str) == Some("image_url")
                        })
                    })
            })
        });
    let url = format!("{}/chat/completions", base_url.trim_end_matches('/'));
    let mut last_err = String::new();
    // Server-provided delay for the next retry (Retry-After), overriding the
    // default exponential backoff
    let mut next_delay = None;
    for attempt in 0..3 {
        if attempt > 0 {
            let delay = next_delay
                .take()
                .unwrap_or(std::time::Duration::from_millis(1000 * attempt as u64));
            tracing::warn!(
                "model request failed, retrying in {}ms (attempt {attempt}/2): {last_err}",
                delay.as_millis() as u64
            );
            tokio::time::sleep(delay).await;
        }
        let resp = client
            .post(&url)
            .bearer_auth(api_key)
            .json(body)
            .send()
            .await;
        match resp {
            Ok(r) if r.status().is_success() => {
                let stream = r.bytes_stream();
                // Debugging aid (ASTRA_SSE_DEBUG=<path>): dump every raw SSE
                // byte chunk to the file for diagnosing gateway quirks (e.g.
                // lost/merged finish_reason frames). Off by default.
                let dump: Option<std::fs::File> = std::env::var("ASTRA_SSE_DEBUG")
                    .ok()
                    .and_then(|path| std::fs::File::create(&path).ok());
                use std::io::Write;
                let mut dump = dump;
                return Ok(futures::StreamExt::map(
                    stream,
                    move |item: std::result::Result<bytes::Bytes, reqwest::Error>| {
                        if let (Some(f), Ok(bytes)) = (dump.as_mut(), &item) {
                            let _ = f.write_all(bytes);
                        }
                        item.map_err(|e| Error::Model(format!("stream interrupted: {e}")))
                    },
                ));
            }
            Ok(r) => {
                let status = r.status();
                let mut category = crate::model::classify_response_error(status.as_u16());
                if let crate::model::ModelErrorCategory::RateLimited { retry_after } = &mut category
                {
                    // read before the body is consumed below
                    *retry_after = r
                        .headers()
                        .get(reqwest::header::RETRY_AFTER)
                        .and_then(|v| v.to_str().ok())
                        .and_then(crate::model::parse_retry_after);
                }
                // Gateways may echo request data in errors; never expose image bodies.
                last_err = if has_images {
                    format!("HTTP {status}: image request rejected; verify model vision and user_image_url gateway support (response body redacted)")
                } else {
                    let body_text = read_error_body(r).await;
                    format_gateway_error(status, &body_text)
                };
                if !category.is_retryable() {
                    return Err(Error::Model(last_err));
                }
                if let crate::model::ModelErrorCategory::RateLimited {
                    retry_after: Some(d),
                } = &category
                {
                    next_delay = Some((*d).min(crate::model::MAX_RATE_LIMIT_BACKOFF));
                }
            }
            Err(e) => {
                last_err = e.to_string();
                if !crate::model::classify_transport_error(&last_err).is_retryable() {
                    return Err(Error::Model(last_err));
                }
            }
        }
    }
    Err(Error::Model(last_err))
}

/// Whether a failed request establishment looks like the gateway rejecting a
/// *parameter* (HTTP 400/422, `InvalidParameter`, `only 1 is allowed for this
/// model`, ...) rather than a credential, billing, or model-scope problem.
///
/// Callers use this to retry once **without** `temperature`: provider-side
/// temperature rules differ (kimi accepts only 1.0, Volcano Ark's glm family
/// accepts at most two decimals) and the error body usually never names the
/// offending field. Safe because it only fires during request establishment,
/// before a single byte of content has been streamed.
///
/// Deliberately excludes 401/403/404/429: those are answered by the host as
/// auth / model-scope / rate-limit problems, and retrying without temperature
/// would not fix them.
pub fn is_parameter_rejection(err_text: &str) -> bool {
    let lower = err_text.to_lowercase();
    // Only 400/422-class parameter errors qualify (the `format_gateway_error`
    // prefix always carries the status).
    let param_status = lower.contains("http 400") || lower.contains("http 422");
    if !param_status {
        return false;
    }
    const HINTS: [&str; 6] = [
        "invalidparameter",
        "invalid_parameter",
        "not valid",
        "invalid request",
        "only 1 is allowed",
        "temperature",
    ];
    // Context overflow also arrives as 400 InvalidParameter, but dropping
    // `temperature` cannot fix it — don't waste a second request on it.
    const NOT_A_TEMPERATURE_PROBLEM: [&str; 4] = [
        "context length",
        "maximum context",
        "too many tokens",
        "too long",
    ];
    if NOT_A_TEMPERATURE_PROBLEM
        .iter()
        .any(|hint| lower.contains(hint))
    {
        return false;
    }
    HINTS.iter().any(|hint| lower.contains(hint))
}

fn truncate(s: &str, max: usize) -> &str {
    match s.char_indices().nth(max) {
        Some((ix, _)) => &s[..ix],
        None => s,
    }
}

/// Render a non-success chat-completions response for `Error::Model`.
///
/// OpenAI-compatible gateways shape failures as
/// `{"error": {"code": ..., "message": ...}}`; surfacing `code` + `message`
/// structurally keeps the event log readable (e.g.
/// `HTTP 404 Not Found [UnsupportedModel]: The requested model ...`) instead
/// of a wall of escaped JSON. Provider-neutral: the runtime never interprets
/// vendor-specific codes; hosts/UI may match on the bracketed code for
/// product hints. Non-JSON bodies and missing fields fall back to the raw
/// truncated body so nothing is lost.
/// Read an error-response body with a hard cap so a gateway echoing a huge
/// payload cannot exhaust memory (256 KB is plenty for error JSON/HTML).
pub(crate) async fn read_error_body(mut r: reqwest::Response) -> String {
    const CAP: usize = 256 * 1024;
    let mut body: Vec<u8> = Vec::new();
    loop {
        match r.chunk().await {
            Ok(Some(chunk)) => {
                if body.len() + chunk.len() > CAP {
                    break;
                }
                body.extend_from_slice(&chunk);
            }
            Ok(None) => break,
            Err(_) => break,
        }
    }
    String::from_utf8_lossy(&body).into_owned()
}

pub(crate) fn format_gateway_error(status: reqwest::StatusCode, body: &str) -> String {
    let parsed = serde_json::from_str::<Value>(body.trim()).ok();
    let err = parsed.as_ref().and_then(|v| v.get("error"));
    let message = err
        .and_then(|e| e.get("message"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|m| !m.is_empty());
    match message {
        Some(message) => {
            let code = err
                .and_then(|e| e.get("code"))
                .map(|c| match c {
                    Value::String(s) => s.clone(),
                    other => other.to_string(),
                })
                .unwrap_or_default();
            if code.is_empty() {
                format!("HTTP {status}: {}", truncate(message, 500))
            } else {
                format!("HTTP {status} [{code}]: {}", truncate(message, 500))
            }
        }
        // Not the standard shape (HTML error pages, plain text, empty body):
        // keep the raw body visible for diagnosis.
        None => format!("HTTP {status}: {}", truncate(body.trim(), 500)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn user(t: &str) -> ChatMessage {
        ChatMessage {
            role: Role::User,
            content: vec![MessageContent::text(t)],
        }
    }

    fn assistant_tool_use(id: &str, name: &str, args: Value) -> ChatMessage {
        ChatMessage {
            role: Role::Assistant,
            content: vec![MessageContent::ToolUse {
                call: crate::tool_call::ToolCall {
                    id: id.into(),
                    call_id: None,
                    name: name.into(),
                    arguments: args,
                },
            }],
        }
    }

    fn tool_result(call_id: &str, content: &str) -> ChatMessage {
        ChatMessage {
            role: Role::User,
            content: vec![MessageContent::ToolResult {
                call_id: call_id.into(),
                content: content.into(),
                is_error: false,
            }],
        }
    }

    // ----- Message conversion -----

    #[test]
    fn empty_messages_fall_back_to_empty_user() {
        let msgs = to_openai_messages(&[]).unwrap();
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0]["role"], "user");
        assert_eq!(msgs[0]["content"], "");
    }

    #[test]
    fn tool_result_becomes_tool_role_message() {
        let msgs = vec![tool_result("t1", "文件内容")];
        let out = to_openai_messages(&msgs).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0]["role"], "tool");
        assert_eq!(out[0]["tool_call_id"], "t1");
        assert_eq!(out[0]["content"], "文件内容");
    }

    #[test]
    fn assistant_tool_use_carries_tool_calls_array() {
        let msgs = vec![assistant_tool_use(
            "t1",
            "read_file",
            json!({"path": "a.txt"}),
        )];
        let out = to_openai_messages(&msgs).unwrap();
        assert_eq!(out.len(), 1);
        assert_eq!(out[0]["role"], "assistant");
        let tc = &out[0]["tool_calls"][0];
        assert_eq!(tc["id"], "t1");
        assert_eq!(tc["type"], "function");
        assert_eq!(tc["function"]["name"], "read_file");
        // arguments must be a string (OpenAI protocol)
        assert!(tc["function"]["arguments"].is_string());
        let args: Value =
            serde_json::from_str(tc["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(args["path"], "a.txt");
    }

    #[test]
    fn mixed_user_text_and_tool_result_order_preserved() {
        let msgs = vec![ChatMessage {
            role: Role::User,
            content: vec![
                MessageContent::text("顺便"),
                MessageContent::ToolResult {
                    call_id: "t2".into(),
                    content: "结果".into(),
                    is_error: true,
                },
            ],
        }];
        let out = to_openai_messages(&msgs).unwrap();
        assert_eq!(out.len(), 2, "text user message + error tool message");
        assert_eq!(out[0]["role"], "user");
        assert_eq!(out[0]["content"], "顺便");
        assert_eq!(out[1]["role"], "tool");
        assert_eq!(out[1]["content"], "[error] 结果");
    }

    #[test]
    fn multi_turn_tool_loop_order_strictly_preserved() {
        // Regression test: the old two-pass conversion duplicated user
        // messages and dropped the trailing assistant.
        // Scenario: a full tool-call turn + final answer, 5 messages in total.
        let msgs = vec![
            user("hi"),
            assistant_tool_use("t1", "read_file", json!({"path": "a.txt"})),
            tool_result("t1", "文件内容"),
            user("继续"),
            ChatMessage {
                role: Role::Assistant,
                content: vec![MessageContent::text("done")],
            },
        ];
        let out = to_openai_messages(&msgs).unwrap();
        let roles: Vec<&str> = out.iter().map(|m| m["role"].as_str().unwrap()).collect();
        assert_eq!(
            roles,
            vec!["user", "assistant", "tool", "user", "assistant"],
            "message order must be strictly preserved"
        );
        assert_eq!(out[1]["tool_calls"][0]["id"], "t1");
        assert_eq!(out[2]["tool_call_id"], "t1");
        assert_eq!(out[3]["content"], "继续");
        assert_eq!(out[4]["content"], "done");
    }

    #[test]
    fn compaction_message_gets_prefix() {
        let msgs = vec![ChatMessage {
            role: Role::Compaction,
            content: vec![MessageContent::text("摘要内容")],
        }];
        let out = to_openai_messages(&msgs).unwrap();
        assert_eq!(out[0]["role"], "user");
        let s = out[0]["content"].as_str().unwrap();
        assert!(
            s.contains("compacted"),
            "expected the compaction prefix: {s}"
        );
        assert!(s.contains("摘要内容"));
    }

    #[test]
    fn request_body_has_tools_and_stream() {
        let req = ModelRequest {
            system: "sys".into(),
            messages: vec![user("hi")],
            tools: vec![crate::tool_call::ToolDefinition {
                name: "read_file".into(),
                description: "读文件".into(),
                parameters: json!({"type": "object"}),
            }],
            temperature: Some(0.5),
            max_tokens: Some(1024),
            thinking: Default::default(),
        };
        let body = build_request_body(&req).unwrap();
        assert_eq!(body["stream"], true);
        assert_eq!(body["temperature"], 0.5);
        assert_eq!(body["max_tokens"], 1024);
        assert_eq!(body["tools"][0]["function"]["name"], "read_file");
        assert_eq!(body["messages"][0]["role"], "user");
    }

    #[test]
    fn request_body_without_thinking_sends_no_new_fields() {
        // Strict-gateway compatibility: with thinking unconfigured the request
        // body gains no new fields
        let req = ModelRequest {
            system: String::new(),
            messages: vec![user("hi")],
            tools: vec![],
            temperature: None,
            max_tokens: None,
            thinking: Default::default(),
        };
        let body = build_request_body(&req).unwrap();
        assert!(body.get("reasoning_effort").is_none());
        assert!(body.get("enable_thinking").is_none());
    }

    #[test]
    fn request_body_encodes_reasoning_effort_when_set() {
        let req = ModelRequest {
            system: String::new(),
            messages: vec![user("hi")],
            tools: vec![],
            temperature: None,
            max_tokens: None,
            thinking: crate::model::ThinkingConfig {
                enabled: None,
                effort: Some("high".into()),
            },
        };
        let body = build_request_body(&req).unwrap();
        assert_eq!(body["reasoning_effort"], "high");
        assert!(
            body.get("enable_thinking").is_none(),
            "None fields are not written"
        );
    }

    #[test]
    fn request_body_encodes_enable_thinking_when_set() {
        let req = ModelRequest {
            system: String::new(),
            messages: vec![user("hi")],
            tools: vec![],
            temperature: None,
            max_tokens: None,
            thinking: crate::model::ThinkingConfig {
                enabled: Some(false),
                effort: Some("low".into()),
            },
        };
        let body = build_request_body(&req).unwrap();
        assert_eq!(body["enable_thinking"], false);
        assert_eq!(body["reasoning_effort"], "low");
    }

    #[test]
    fn request_body_requests_stream_usage() {
        // include_usage: gateways supporting this field return usage stats in
        // the final usage-only chunk
        let req = ModelRequest {
            system: String::new(),
            messages: vec![user("hi")],
            tools: vec![],
            temperature: None,
            max_tokens: None,
            thinking: Default::default(),
        };
        let body = build_request_body(&req).unwrap();
        assert_eq!(body["stream_options"]["include_usage"], true);
    }

    // ----- SSE parsing -----

    #[test]
    fn sse_text_delta_parsed() {
        let line = r#"{"choices":[{"delta":{"content":"你好"},"index":0}]}"#;
        assert_eq!(
            parse_sse_data(line).unwrap(),
            vec![SseDelta::Text {
                text: "你好".into()
            }]
        );
    }

    #[test]
    fn sse_done_and_empty_return_none() {
        assert!(parse_sse_data("[DONE]").unwrap().is_empty());
        assert!(parse_sse_data("").unwrap().is_empty());
        assert!(parse_sse_data("   ").unwrap().is_empty());
    }

    #[test]
    fn sse_reasoning_content_parsed_deepseek_style() {
        let line = r#"{"choices":[{"delta":{"reasoning_content":"让我想想"}}]}"#;
        assert_eq!(
            parse_sse_data(line).unwrap(),
            vec![SseDelta::Reasoning {
                text: "让我想想".into()
            }]
        );
    }

    #[test]
    fn sse_reasoning_object_style_parsed() {
        let line = r#"{"choices":[{"delta":{"reasoning":[{"text":"分析"}]}}]}"#;
        assert_eq!(
            parse_sse_data(line).unwrap(),
            vec![SseDelta::Reasoning {
                text: "分析".into()
            }]
        );
    }

    #[test]
    fn sse_tool_call_start_fragment() {
        let line = r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"write_file","arguments":""}}]}}]}"#;
        let d = parse_sse_data(line).unwrap();
        assert_eq!(d.len(), 1);
        match &d[0] {
            SseDelta::ToolCallFragment {
                index,
                id,
                name,
                args_fragment,
            } => {
                assert_eq!(*index, 0);
                assert_eq!(id.as_deref(), Some("call_1"));
                assert_eq!(name.as_deref(), Some("write_file"));
                assert_eq!(args_fragment, "");
            }
            other => panic!("expected ToolCallFragment, got {other:?}"),
        }
    }

    #[test]
    fn sse_tool_call_args_fragment() {
        let line = r#"{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"path\":"}}]}}]}"#;
        let d = parse_sse_data(line).unwrap();
        assert_eq!(d.len(), 1);
        match &d[0] {
            SseDelta::ToolCallFragment { args_fragment, .. } => {
                assert_eq!(args_fragment, "{\"path\":")
            }
            other => panic!("expected ToolCallFragment, got {other:?}"),
        }
    }

    #[test]
    fn sse_finish_reason_parsed() {
        let line = r#"{"choices":[{"delta":{},"finish_reason":"tool_calls"}]}"#;
        assert_eq!(
            parse_sse_data(line).unwrap(),
            vec![SseDelta::Finish {
                reason: Some("tool_calls".into())
            }]
        );

        // content_filter → Refused with a model-visible notice (refusal fallback)
        let d = parse_sse_data(r#"{"choices":[{"delta":{},"finish_reason":"content_filter"}]}"#)
            .unwrap();
        assert_eq!(d.len(), 1);
        match &d[0] {
            SseDelta::Refused { text } => {
                assert!(text.contains("content_filter"));
            }
            other => panic!("expected Refused, got {other:?}"),
        }
    }

    #[test]
    fn sse_finish_reason_length_carries_reason() {
        let line = r#"{"choices":[{"delta":{},"finish_reason":"length"}]}"#;
        assert_eq!(
            parse_sse_data(line).unwrap(),
            vec![SseDelta::Finish {
                reason: Some("length".into())
            }]
        );
    }

    /// Regression (2026-10 real-run on Volcano Ark): the LAST reasoning token
    /// and finish_reason=length arrive in ONE frame
    /// (`{delta:{content:"",reasoning_content:"..."},finish_reason:"length"}`).
    /// The old single-delta parser returned Reasoning and dropped the finish →
    /// the truncation was never flagged and the Run silently completed empty.
    #[test]
    fn sse_reasoning_and_length_finish_in_one_frame_both_surfaced() {
        let line = r#"{"choices":[{"delta":{"content":"","reasoning_content":". I can read"},"finish_reason":"length","index":0}],"usage":{"completion_tokens":300,"prompt_tokens":11733}}"#;
        let d = parse_sse_data(line).unwrap();
        assert_eq!(
            d,
            vec![
                SseDelta::Reasoning {
                    text: ". I can read".into()
                },
                SseDelta::Usage {
                    usage: crate::model::TokenUsage {
                        prompt_tokens: Some(11733),
                        completion_tokens: Some(300),
                        ..Default::default()
                    },
                    finish_reason: Some("length".into())
                }
            ]
        );
    }

    #[test]
    fn sse_error_payload_is_model_error() {
        let line = r#"{"error":{"message":"配额不足"}}"#;
        let err = parse_sse_data(line).unwrap_err();
        assert!(err.to_string().contains("配额不足"));
    }

    #[test]
    fn sse_usage_only_chunk_parsed() {
        // include_usage final frame: empty choices array + usage object
        let line = r#"{"choices":[],"usage":{"prompt_tokens":10,"completion_tokens":5,"total_tokens":15}}"#;
        assert_eq!(
            parse_sse_data(line).unwrap(),
            vec![SseDelta::Usage {
                usage: crate::model::TokenUsage {
                    prompt_tokens: Some(10),
                    completion_tokens: Some(5),
                    total_tokens: Some(15),
                    ..Default::default()
                },
                finish_reason: None
            }]
        );
    }

    #[test]
    fn sse_usage_with_finish_reason_prefers_usage() {
        // Some gateways carry usage in a closing chunk (non-empty choices + finish_reason)
        let line = r#"{"choices":[{"delta":{},"finish_reason":"stop"}],"usage":{"prompt_tokens":7,"total_tokens":9}}"#;
        let d = parse_sse_data(line).unwrap();
        assert_eq!(d.len(), 1);
        match &d[0] {
            SseDelta::Usage {
                usage,
                finish_reason,
            } => {
                assert_eq!(usage.prompt_tokens, Some(7));
                assert_eq!(
                    usage.completion_tokens, None,
                    "missing fields are not estimated"
                );
                assert_eq!(usage.total_tokens, Some(9));
                assert_eq!(finish_reason.as_deref(), Some("stop"));
            }
            other => panic!("expected Usage, got {other:?}"),
        }
    }

    #[test]
    fn sse_usage_with_length_finish_keeps_reason() {
        // Regression (2026-10 real-run): Volcano Ark sends
        // {choices:[{delta:{},finish_reason:"length"}],usage:{…}} in ONE frame.
        // The old code returned Usage and dropped the finish reason → a
        // length-capped response was mistaken for a normal success (silent
        // empty completion in the UI).
        let line = r#"{"choices":[{"delta":{},"finish_reason":"length"}],"usage":{"prompt_tokens":9167,"completion_tokens":102}}"#;
        let d = parse_sse_data(line).unwrap();
        assert_eq!(d.len(), 1);
        match &d[0] {
            SseDelta::Usage {
                usage,
                finish_reason,
            } => {
                assert_eq!(usage.completion_tokens, Some(102));
                assert_eq!(finish_reason.as_deref(), Some("length"));
            }
            other => panic!("expected Usage, got {other:?}"),
        }
    }

    #[test]
    fn sse_usage_parse_failure_yields_none() {
        // usage object present but no field parseable → parse failure (no event emitted)
        assert!(parse_sse_data(r#"{"choices":[],"usage":{"foo":1}}"#)
            .unwrap()
            .is_empty());
        assert!(parse_sse_data(r#"{"choices":[],"usage":null}"#)
            .unwrap()
            .is_empty());
        assert!(parse_sse_data(r#"{"choices":[]}"#).unwrap().is_empty());
    }

    #[test]
    fn empty_content_chunk_skipped() {
        // Some providers include empty content chunks
        let line = r#"{"choices":[{"delta":{"content":""}}]}"#;
        assert!(parse_sse_data(line).unwrap().is_empty());
    }

    // ----- SSE line splitting -----

    #[test]
    fn split_sse_lines_handles_partial_tail() {
        let buf = "data: {\"a\":1}\n\ndata: {\"b\":";
        let (lines, rest) = split_sse_lines(buf);
        assert_eq!(lines, vec!["data: {\"a\":1}".to_string(), String::new()]);
        assert_eq!(rest, "data: {\"b\":");
    }

    #[test]
    fn split_sse_lines_handles_crlf() {
        let (lines, rest) = split_sse_lines("data: x\r\ndata: y\r\n");
        assert_eq!(lines, vec!["data: x".to_string(), "data: y".to_string()]);
        assert!(rest.is_empty());
    }

    #[test]
    fn sse_data_of_extracts_payload() {
        assert_eq!(sse_data_of("data: hello"), Some("hello"));
        assert_eq!(sse_data_of("data:  spaced"), Some("spaced"));
        assert_eq!(sse_data_of("event: ping"), None);
        assert_eq!(sse_data_of(": comment"), None);
    }

    #[test]
    fn chunked_fragments_across_lines_assemble_to_full_call() {
        // Simulate a real stream: the first fragment carries id+name, later
        // fragments carry only argument pieces
        let chunks = [
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"id":"c1","function":{"name":"write_file","arguments":""}}]}}]}"#,
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"{\"path\":\"out.md\","}}]}}]}"#,
            r#"data: {"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\"content\":\"第一段\"}"}}]}}]}"#,
            "data: [DONE]",
        ];
        let mut id = String::new();
        let mut name = String::new();
        let mut args = String::new();
        for c in chunks {
            if let Some(data) = sse_data_of(c) {
                if let Some(SseDelta::ToolCallFragment {
                    id: i,
                    name: n,
                    args_fragment,
                    ..
                }) = parse_sse_data(data).unwrap().into_iter().next()
                {
                    if let Some(i) = i {
                        id = i;
                    }
                    if let Some(n) = n {
                        name = n;
                    }
                    args.push_str(&args_fragment);
                }
            }
        }
        assert_eq!(id, "c1");
        assert_eq!(name, "write_file");
        let parsed: Value = serde_json::from_str(&args).unwrap();
        assert_eq!(parsed["path"], "out.md");
        assert_eq!(parsed["content"], "第一段");
    }

    // ----- format_gateway_error: structured OpenAI-shaped errors vs fallbacks -----

    #[test]
    fn gateway_error_surfaces_code_and_message_from_standard_shape() {
        let body = r#"{"error":{"code":"UnsupportedModel","message":"The requested model does not support the coding plan feature. Please refer to the docs.","param":"","type":""}}"#;
        let out = format_gateway_error(reqwest::StatusCode::NOT_FOUND, body);
        assert_eq!(
            out,
            "HTTP 404 Not Found [UnsupportedModel]: The requested model does not support the coding plan feature. Please refer to the docs."
        );
    }

    #[test]
    fn gateway_error_handles_numeric_code_and_missing_code() {
        let numeric = r#"{"error":{"code":1234,"message":"boom"}}"#;
        assert_eq!(
            format_gateway_error(reqwest::StatusCode::BAD_REQUEST, numeric),
            "HTTP 400 Bad Request [1234]: boom"
        );
        let no_code = r#"{"error":{"message":"just a message"}}"#;
        assert_eq!(
            format_gateway_error(reqwest::StatusCode::BAD_REQUEST, no_code),
            "HTTP 400 Bad Request: just a message"
        );
    }

    #[test]
    fn gateway_error_falls_back_to_raw_body_for_non_standard_shapes() {
        let non_json = "<html>Bad Gateway</html>";
        assert_eq!(
            format_gateway_error(reqwest::StatusCode::BAD_GATEWAY, non_json),
            "HTTP 502 Bad Gateway: <html>Bad Gateway</html>"
        );
        // JSON but not the error shape: raw body preserved.
        let other_json = r#"{"detail":"missing"}"#;
        assert_eq!(
            format_gateway_error(reqwest::StatusCode::NOT_FOUND, other_json),
            "HTTP 404 Not Found: {\"detail\":\"missing\"}"
        );
        // error object without a message: raw body preserved.
        let code_only = r#"{"error":{"code":"x"}}"#;
        assert_eq!(
            format_gateway_error(reqwest::StatusCode::NOT_FOUND, code_only),
            "HTTP 404 Not Found: {\"error\":{\"code\":\"x\"}}"
        );
        assert_eq!(
            format_gateway_error(reqwest::StatusCode::INTERNAL_SERVER_ERROR, ""),
            "HTTP 500 Internal Server Error: "
        );
    }

    #[test]
    fn gateway_error_truncates_oversized_message() {
        let long = "x".repeat(600);
        let body = format!(r#"{{"error":{{"code":"E","message":"{long}"}}}}"#);
        let out = format_gateway_error(reqwest::StatusCode::NOT_FOUND, &body);
        assert!(out.starts_with("HTTP 404 Not Found [E]: "));
        assert_eq!(out.chars().count(), "HTTP 404 Not Found [E]: ".len() + 500);
    }

    /// Regression: `0.4f32` used to serialize as `0.4000000059604645`, which
    /// Volcano Ark's glm family rejects with a bare 400. The wire value must be
    /// the readable 2-decimal number.
    #[test]
    fn temperature_is_rounded_to_two_decimals_on_the_wire() {
        use crate::model::ModelRequest;
        for (input, expected) in [
            (0.4f32, 0.4f64),
            (0.3, 0.3),
            (0.45, 0.45),
            (0.375, 0.38),
            (0.25, 0.25),
            (0.5, 0.5),
            (0.75, 0.75),
            (1.0, 1.0),
        ] {
            let request = ModelRequest {
                system: String::new(),
                messages: vec![user("hi")],
                tools: Vec::new(),
                temperature: Some(input),
                max_tokens: None,
                thinking: Default::default(),
            };
            let body = build_request_body(&request).unwrap();
            assert_eq!(body["temperature"], expected, "temperature {input}");
            // The literal must not carry f32 noise into the JSON text either.
            let rendered = body["temperature"].to_string();
            assert!(!rendered.contains("0000"), "leaked f32 noise: {rendered}");
        }
    }

    #[test]
    fn parameter_rejections_are_recognized_but_not_auth_errors() {
        // Volcano Ark: generic wording, no field name
        assert!(is_parameter_rejection(
            "model request failed: HTTP 400 Bad Request [InvalidParameter]: A parameter specified in the request is not valid"
        ));
        // kimi: temperature is pinned to 1
        assert!(is_parameter_rejection(
            "model request failed: HTTP 400 Bad Request: `temperature` only 1 is allowed for this model"
        ));
        assert!(is_parameter_rejection(
            "HTTP 422 Unprocessable Entity: invalid request"
        ));
        // Auth / scope / rate-limit problems are not parameter rejections
        assert!(!is_parameter_rejection(
            "HTTP 401 Unauthorized: invalid api key"
        ));
        assert!(!is_parameter_rejection("HTTP 403 Forbidden"));
        assert!(!is_parameter_rejection(
            "HTTP 404 Not Found [UnsupportedModel]: does not support the coding plan feature"
        ));
        assert!(!is_parameter_rejection("HTTP 429 Too Many Requests"));
        // Context overflow is a 400, but dropping temperature would not help
        assert!(!is_parameter_rejection(
            "HTTP 400 Bad Request [InvalidParameter]: maximum context length exceeded"
        ));
    }
}
