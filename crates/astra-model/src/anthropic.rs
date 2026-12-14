//! Hand-rolled SSE streaming client for the Anthropic native Messages API
//! (`POST {base_url}/v1/messages`), mirroring the openai_sse module's role.
//!
//! Why a dedicated adapter: Anthropic's Messages API differs from OpenAI chat
//! completions in wire shape (top-level `system`, content blocks instead of
//! string content, `tool_use`/`tool_result` blocks, `x-api-key` auth header,
//! required `max_tokens`, distinct SSE event grammar), so it cannot ride the
//! OpenAI-compatible path without lossy translation.
//!
//! Unified contract (unchanged): the backend turns a `ModelRequest` into a
//! stream of `Delta`s. Tool calls surface as fragments (`ToolCallStart` →
//! `ToolCallArgsDelta`…), assembled into complete `ToolCall`s at stream end.
//! Only the Astra-side contract is unified — vendor-native wire formats stay
//! as they are.

use async_trait::async_trait;
use futures::{Stream, StreamExt};
use serde_json::{json, Value};
use std::collections::{BTreeMap, VecDeque};

use crate::image::validate_images;
use crate::model::{
    Delta, DeltaStream, MessageContent, ModelBackend, ModelCapability, ModelRequest, Role,
};
use crate::openai_sse::{format_gateway_error, read_error_body, split_sse_lines, sse_data_of};
use crate::tool_call::{ToolCall, ToolDefinition};
use astra_error::{Error, Result};

/// Anthropic requires `max_tokens` on every request; default when the host
/// does not set one.
pub const DEFAULT_ANTHROPIC_MAX_TOKENS: u32 = 8192;
/// Minimum extended-thinking budget accepted by the API.
const MIN_THINKING_BUDGET: u64 = 1024;

// ===== Request construction =====

/// Build the `/messages` request body from a unified `ModelRequest`.
///
/// Mapping notes:
/// - `request.system` plus any history `System` messages form the top-level
///   `system` string (Anthropic has no system role inside `messages`).
/// - `Compaction` history entries become user messages with the shared
///   compaction prefix (same treatment as the OpenAI path).
/// - Consecutive entries with the same Anthropic role are merged into one
///   message: the API requires strict user/assistant alternation, while the
///   Astra history freely interleaves tool results (user) after assistant
///   tool-use turns.
/// - Inside a user message, `tool_result` blocks are emitted first (the API
///   requires them at the beginning of the message content), then text, then
///   images.
pub fn build_request_body(request: &ModelRequest, model_name: &str) -> Result<Value> {
    // Anthropic supports base64 images natively: vision is always on, and the
    // validator enforces user-role placement plus the per-request budget.
    validate_images(&request.messages, true)?;

    let mut system_parts: Vec<String> = Vec::new();
    if !request.system.is_empty() {
        system_parts.push(request.system.clone());
    }

    // (anthropic_role, content blocks) entries, in history order.
    let mut entries: Vec<(Role, Vec<Value>)> = Vec::new();
    let push_entry = |entries: &mut Vec<(Role, Vec<Value>)>, role: Role, mut blocks: Vec<Value>| {
        if blocks.is_empty() {
            return;
        }
        // Merge into the previous entry when the wire role is unchanged.
        if let Some((last_role, last_blocks)) = entries.last_mut() {
            if *last_role == role {
                last_blocks.append(&mut blocks);
                return;
            }
        }
        entries.push((role, blocks));
    };

    for m in &request.messages {
        match m.role {
            Role::System => {
                let text = texts_of(&m.content);
                if !text.is_empty() {
                    system_parts.push(text);
                }
            }
            Role::Compaction => {
                let summary = texts_of(&m.content);
                push_entry(
                    &mut entries,
                    Role::User,
                    vec![json!({"type": "text", "text": Role::compaction_prefixed(&summary)})],
                );
            }
            Role::User => {
                // Wire order: tool results first, then text, then images.
                let mut tool_results: Vec<Value> = Vec::new();
                let mut texts: Vec<Value> = Vec::new();
                let mut images: Vec<Value> = Vec::new();
                for c in &m.content {
                    match c {
                        MessageContent::ToolResult {
                            call_id,
                            content,
                            is_error,
                        } => tool_results.push(json!({
                            "type": "tool_result",
                            "tool_use_id": call_id,
                            "content": content,
                            "is_error": is_error,
                        })),
                        MessageContent::ToolImage { call_id, image } => {
                            tool_results.push(json!({
                                "type": "tool_result",
                                "tool_use_id": call_id,
                                "content": [image_block(image)],
                                "is_error": false,
                            }));
                        }
                        MessageContent::Text { text } => {
                            texts.push(json!({"type": "text", "text": text}))
                        }
                        MessageContent::Image { image } => images.push(image_block(image)),
                        // tool_use blocks belong to the assistant side; a
                        // user-role occurrence is not representable — skip it
                        MessageContent::ToolUse { .. } => {}
                    }
                }
                let mut blocks = tool_results;
                blocks.extend(texts);
                blocks.extend(images);
                push_entry(&mut entries, Role::User, blocks);
            }
            Role::Assistant => {
                let mut blocks: Vec<Value> = Vec::new();
                for c in &m.content {
                    match c {
                        MessageContent::Text { text } => {
                            blocks.push(json!({"type": "text", "text": text}))
                        }
                        MessageContent::ToolUse { call } => blocks.push(json!({
                            "type": "tool_use",
                            "id": call.id,
                            "name": call.name,
                            "input": object_arguments(&call.arguments),
                        })),
                        MessageContent::ToolResult { .. }
                        | MessageContent::ToolImage { .. }
                        | MessageContent::Image { .. } => {}
                    }
                }
                push_entry(&mut entries, Role::Assistant, blocks);
            }
        }
    }

    let messages: Vec<Value> = entries
        .into_iter()
        .map(|(role, blocks)| {
            json!({
                // Role::System never reaches here (consumed into `system` above);
                // the remaining roles serialize exactly as the wire strings.
                "role": match role {
                    Role::User | Role::Compaction | Role::System => "user",
                    Role::Assistant => "assistant",
                },
                "content": blocks,
            })
        })
        .collect();

    let mut body = json!({
        "model": model_name,
        "stream": true,
        // Required by the API: fall back to a bounded default when unset.
        "max_tokens": request.max_tokens.unwrap_or(DEFAULT_ANTHROPIC_MAX_TOKENS),
        "messages": if messages.is_empty() {
            vec![json!({"role": "user", "content": [{"type": "text", "text": ""}]})]
        } else {
            messages
        },
    });
    if !system_parts.is_empty() {
        // Block-array form with a cache breakpoint: the system prompt is the
        // largest static prefix of every request in a session (rules + skill
        // body), so caching it is where the savings are.
        body["system"] = json!([{
            "type": "text",
            "text": system_parts.join("\n\n"),
            "cache_control": {"type": "ephemeral"},
        }]);
    }

    let tools: Vec<Value> = request
        .tools
        .iter()
        .map(|t: &ToolDefinition| {
            json!({
                "name": t.name,
                "description": t.description,
                "input_schema": t.parameters,
            })
        })
        .collect();
    if !tools.is_empty() {
        // The tool table is static across a session too: a breakpoint on the
        // LAST tool caches everything before it (tools are serialized first).
        // Two breakpoints total (system + tools) stays within the API's
        // 4-breakpoint ceiling.
        let mut tools = tools;
        if let Some(last) = tools.last_mut() {
            last["cache_control"] = json!({"type": "ephemeral"});
        }
        body["tools"] = json!(tools);
    }

    // Extended thinking (Anthropic-native shape). `effort` carries the budget:
    // a numeric string is taken verbatim (≥1024), otherwise low/medium/high
    // map to fixed budgets. Extended thinking rejects `temperature`, so it is
    // dropped while thinking is enabled.
    if request.thinking.enabled == Some(true) {
        let budget = thinking_budget(&request.thinking.effort);
        let mut max_tokens = request.max_tokens.unwrap_or(DEFAULT_ANTHROPIC_MAX_TOKENS) as u64;
        if budget >= max_tokens {
            max_tokens = budget + 1024;
        }
        body["max_tokens"] = json!(max_tokens);
        body["thinking"] = json!({"type": "enabled", "budget_tokens": budget});
    } else if let Some(t) = request.temperature {
        // Same 2-decimal rounding as the OpenAI-compatible path: `f32` serializes
        // as its f64 expansion (`0.4f32` → `0.4000000059604645`), which strict
        // gateways reject without naming the field.
        body["temperature"] = json!(((t as f64) * 100.0).round() / 100.0);
    }

    Ok(body)
}

fn thinking_budget(effort: &Option<String>) -> u64 {
    match effort.as_deref() {
        Some("low") => 2048,
        Some("medium") => 8192,
        Some("high") => 16384,
        Some(other) => other
            .parse::<u64>()
            .ok()
            .map(|b| b.max(MIN_THINKING_BUDGET))
            .unwrap_or(4096),
        None => 4096,
    }
}

fn image_block(image: &crate::ImageContent) -> Value {
    json!({
        "type": "image",
        "source": {
            "type": "base64",
            "media_type": "image/png",
            "data": image.base64_data(),
        },
    })
}

/// Tool arguments must be a JSON object; sanitize non-object values.
fn object_arguments(arguments: &Value) -> Value {
    if arguments.is_object() {
        arguments.clone()
    } else {
        json!({})
    }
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

// ===== SSE event parsing =====

/// One in-flight tool_use block keyed by content-block index.
struct ToolBlock {
    id: String,
    name: String,
    args: String,
}

/// Cross-event parsing state (input tokens arrive at `message_start`, output
/// tokens at `message_delta`; tool blocks are tracked by index).
#[derive(Default)]
struct ParseState {
    input_tokens: Option<u64>,
    cache_creation_input_tokens: Option<u64>,
    cache_read_input_tokens: Option<u64>,
    tool_blocks: BTreeMap<u32, ToolBlock>,
    /// stop_reason == "max_tokens" seen (output token cap hit)
    length_capped: bool,
}

/// Parse one SSE `data:` payload into at most one Delta.
/// `None` = informational event (message_start / block stop / ping …) or
/// nothing translatable; `Err` = a protocol-level `error` event.
fn parse_event(data: &str, state: &mut ParseState) -> Result<Option<Delta>> {
    let v: Value = serde_json::from_str(data)
        .map_err(|e| Error::Model(format!("invalid Anthropic SSE payload: {e}")))?;
    match v.get("type").and_then(Value::as_str) {
        Some("message_start") => {
            state.input_tokens = v
                .pointer("/message/usage/input_tokens")
                .and_then(Value::as_u64);
            state.cache_creation_input_tokens = v
                .pointer("/message/usage/cache_creation_input_tokens")
                .and_then(Value::as_u64);
            state.cache_read_input_tokens = v
                .pointer("/message/usage/cache_read_input_tokens")
                .and_then(Value::as_u64);
            Ok(None)
        }
        Some("content_block_start") => {
            let index = v
                .get("index")
                .and_then(Value::as_u64)
                .unwrap_or(u32::MAX as u64) as u32;
            let block = v.get("content_block");
            if block.and_then(|b| b.get("type")).and_then(Value::as_str) == Some("tool_use") {
                let id = block
                    .and_then(|b| b.get("id"))
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string();
                let name = block
                    .and_then(|b| b.get("name"))
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string();
                state.tool_blocks.insert(
                    index,
                    ToolBlock {
                        id,
                        name,
                        args: String::new(),
                    },
                );
                return Ok(Some(Delta::ToolCallStart {
                    id: state.tool_blocks[&index].id.clone(),
                    name: state.tool_blocks[&index].name.clone(),
                }));
            }
            Ok(None)
        }
        Some("content_block_delta") => {
            let index = v
                .get("index")
                .and_then(Value::as_u64)
                .unwrap_or(u32::MAX as u64) as u32;
            let delta = v.get("delta");
            match delta.and_then(|d| d.get("type")).and_then(Value::as_str) {
                Some("text_delta") => Ok(Some(Delta::Text {
                    text: delta
                        .and_then(|d| d.get("text"))
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_string(),
                })),
                Some("thinking_delta") => Ok(Some(Delta::Reasoning {
                    text: delta
                        .and_then(|d| d.get("thinking"))
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_string(),
                })),
                Some("input_json_delta") => {
                    let fragment = delta
                        .and_then(|d| d.get("partial_json"))
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_string();
                    let Some(tb) = state.tool_blocks.get_mut(&index) else {
                        return Ok(None);
                    };
                    tb.args.push_str(&fragment);
                    Ok(Some(Delta::ToolCallArgsDelta {
                        id: tb.id.clone(),
                        name: tb.name.clone(),
                        fragment,
                    }))
                }
                // signature_delta / citations_delta / unknown: nothing to surface
                _ => Ok(None),
            }
        }
        Some("message_delta") => {
            let completion = v.pointer("/usage/output_tokens").and_then(Value::as_u64);
            // Refusal fallback (P3-11): stop_reason == "refusal" means the
            // model refused. Surface a model-visible notice so the next turn
            // can take a different approach; the turn still ends normally.
            if v.pointer("/delta/stop_reason").and_then(Value::as_str) == Some("refusal") {
                return Ok(Some(Delta::Text {
                    text: "模型拒绝了本次请求（stop_reason=refusal）。请调整请求方式后重试。\n\
                        The model refused this request (stop_reason=refusal); adjust the approach and retry."
                        .to_string(),
                }));
            }
            if v.pointer("/delta/stop_reason").and_then(Value::as_str) == Some("max_tokens") {
                state.length_capped = true;
            }
            if state.input_tokens.is_none() && completion.is_none() {
                return Ok(None);
            }
            Ok(Some(Delta::Usage {
                usage: crate::model::TokenUsage {
                    prompt_tokens: state.input_tokens,
                    completion_tokens: completion,
                    total_tokens: None,
                    cache_creation_input_tokens: state.cache_creation_input_tokens,
                    cache_read_input_tokens: state.cache_read_input_tokens,
                },
            }))
        }
        Some("error") => {
            let err = v.get("error");
            let message = err
                .and_then(|e| e.get("message"))
                .and_then(Value::as_str)
                .unwrap_or("unknown Anthropic stream error");
            Err(Error::Model(format!("Anthropic stream error: {message}")))
        }
        // message_stop / content_block_stop / ping / unknown → no delta
        _ => Ok(None),
    }
}

/// Assemble complete ToolCalls from tracked blocks (stream-end flush).
/// Blocks whose argument JSON failed to parse are dropped with a warning —
/// same degradation as the OpenAI path. Returns the calls together with the
/// count of dropped (incomplete) ones — the truncation signal for the Run loop.
fn finish_tool_calls(state: &ParseState) -> (Vec<Delta>, usize) {
    let mut incomplete = 0usize;
    let mut deltas = Vec::new();
    for tb in state.tool_blocks.values() {
        if tb.id.is_empty() || tb.name.is_empty() {
            incomplete += 1;
            continue;
        }
        match serde_json::from_str(&tb.args) {
            Ok(arguments) => deltas.push(Delta::ToolCalls {
                calls: vec![ToolCall {
                    id: tb.id.clone(),
                    call_id: None,
                    name: tb.name.clone(),
                    arguments,
                }],
            }),
            Err(e) => {
                // Incomplete (typically output-capped mid-arguments) or
                // malformed JSON: the call is dropped and counted so the Run
                // loop can continue instead of silently ending the turn.
                tracing::warn!("tool arguments JSON failed to assemble (call dropped): {e}");
                incomplete += 1;
            }
        }
    }
    (deltas, incomplete)
}

// ===== HTTP stream =====

/// Base URL normalization: both the official SDK / Claude Code convention
/// (`ANTHROPIC_BASE_URL` without a version segment, e.g.
/// `https://ark.cn-beijing.volces.com/api/coding`) and the explicit form
/// (`.../v1`) are accepted. If the last path segment is a version segment
/// (`v<digits>`) the endpoint is appended directly; otherwise `/v1` is
/// inserted first — a blind append would produce `/v1/v1/messages`.
fn has_version_segment(base_url: &str) -> bool {
    base_url
        .rsplit('/')
        .next()
        .map(|seg| {
            seg.len() > 1 && seg.starts_with('v') && seg[1..].bytes().all(|b| b.is_ascii_digit())
        })
        .unwrap_or(false)
}

fn messages_url(base_url: &str) -> String {
    let base = base_url.trim_end_matches('/');
    if has_version_segment(base) {
        format!("{base}/messages")
    } else {
        format!("{base}/v1/messages")
    }
}

/// Open the SSE byte stream with Anthropic auth headers. Retry semantics
/// mirror the OpenAI path: only request-establishment failures are retried,
/// with a server-provided Retry-After overriding the default backoff.
async fn open_stream(
    client: &reqwest::Client,
    base_url: &str,
    api_key: &str,
    body: &Value,
    has_images: bool,
) -> Result<impl Stream<Item = Result<bytes::Bytes>>> {
    let url = messages_url(base_url);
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
            // 同时发两种认证头：官方 Anthropic 认 x-api-key（忽略
            // Authorization），Ark 等网关认 Authorization: Bearer（忽略
            // x-api-key）。实测互不干扰，网关型部署两种都兼容。
            .header("x-api-key", api_key)
            .header("Authorization", format!("Bearer {api_key}"))
            .header("anthropic-version", "2023-06-01")
            .json(body)
            .send()
            .await;
        match resp {
            Ok(r) if r.status().is_success() => {
                let stream = r.bytes_stream();
                return Ok(futures::StreamExt::map(stream, |item| {
                    item.map_err(|e| Error::Model(format!("stream interrupted: {e}")))
                }));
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
                    format!("HTTP {status}: image request rejected (response body redacted)")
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

// ===== Backend =====

/// Anthropic native Messages API backend (`x-api-key` + `anthropic-version`
/// headers, content-block wire format, Anthropic SSE event grammar).
/// `base_url` accepts both the ecosystem convention (`https://api.anthropic.com`
/// or Ark's `https://ark.cn-beijing.volces.com/api/coding`) and the explicit
/// versioned form (`https://api.anthropic.com/v1`); a missing version segment
/// gets `/v1` prepended to the endpoint path automatically.
pub struct AnthropicBackend {
    base_url: String,
    api_key: String,
    model_name: String,
    /// Per-provider request gate (P3-11): bounds concurrent request
    /// establishments against the Anthropic API
    request_gate: crate::model::RequestGate,
    /// User-declared capability override (e.g. the real context window from
    /// config); `Some` replaces the built-in defaults entirely.
    declared_capabilities: Option<ModelCapability>,
}

impl AnthropicBackend {
    pub fn new(
        base_url: impl Into<String>,
        api_key: impl Into<String>,
        model_name: impl Into<String>,
    ) -> Self {
        Self {
            base_url: base_url.into(),
            api_key: api_key.into(),
            model_name: model_name.into(),
            request_gate: crate::model::RequestGate::default(),
            declared_capabilities: None,
        }
    }

    /// Set the per-provider request-establishment concurrency (default 4).
    pub fn with_request_concurrency(mut self, max_concurrent: usize) -> Self {
        self.request_gate = crate::model::RequestGate::new(max_concurrent);
        self
    }

    /// Declare the model capabilities explicitly (user-declared, Zed-shaped):
    /// overrides the built-in defaults.
    pub fn with_capabilities(mut self, capabilities: ModelCapability) -> Self {
        self.declared_capabilities = Some(capabilities);
        self
    }

    /// Declare the model's real context window for dynamic context
    /// compaction. Merged into the declared capabilities without changing
    /// tool/vision/reasoning defaults.
    pub fn with_context_tokens(mut self, context_tokens: u32) -> Self {
        let mut capabilities = self.capabilities();
        capabilities.context_tokens = Some(context_tokens);
        self.declared_capabilities = Some(capabilities);
        self
    }
}

#[async_trait]
impl ModelBackend for AnthropicBackend {
    // Tool calling and base64 vision are native Messages API capabilities.
    fn capabilities(&self) -> ModelCapability {
        self.declared_capabilities.unwrap_or(ModelCapability {
            tool_call: true,
            vision: true,
            ..ModelCapability::default()
        })
    }

    async fn stream_completion(&self, request: ModelRequest) -> Result<DeltaStream> {
        let has_images = request.messages.iter().any(|m| {
            m.content.iter().any(|c| {
                matches!(
                    c,
                    MessageContent::Image { .. } | MessageContent::ToolImage { .. }
                )
            })
        });
        // Per-provider rate limiting (covers the connection/retry phase)
        let _permit = self.request_gate.acquire().await;
        // 本机代理端点同样要绕过系统代理（详见 crate::http）
        let client = crate::http::client_for(&self.base_url);
        let body = build_request_body(&request, &self.model_name)?;
        let byte_stream =
            open_stream(&client, &self.base_url, &self.api_key, &body, has_images).await?;
        Ok(Box::pin(stream_state_machine(byte_stream)))
    }
}

/// SSE parsing state machine: byte stream → lines → `data:` payloads →
/// ParseState → Delta. At natural stream end, flushes complete ToolCalls +
/// TurnEnd (mirroring the OpenAI machine: exactly one TurnEnd, and with a
/// single tool call ToolCalls may be the first frame).
fn stream_state_machine(
    byte_stream: impl Stream<Item = Result<bytes::Bytes>> + Unpin,
) -> impl Stream<Item = Result<Delta>> {
    #[derive(Default)]
    struct Queue(VecDeque<Result<Delta>>);

    futures::stream::unfold(
        (
            byte_stream,
            String::new(),
            Some(ParseState::default()),
            Queue::default(),
        ),
        |(mut stream, mut buf, mut state, mut queue)| async move {
            loop {
                if let Some(d) = queue.0.pop_front() {
                    return Some((d, (stream, buf, state, queue)));
                }
                let Some(item) = stream.next().await else {
                    // Byte stream ended: flush complete ToolCalls + TurnEnd (once only).
                    // Length-capped stop or incomplete tool-call arguments → surface
                    // Truncated before TurnEnd (mirrors the OpenAI machine).
                    if let Some(st) = state.take() {
                        let (calls, incomplete) = finish_tool_calls(&st);
                        let mut out: VecDeque<Result<Delta>> = calls.into_iter().map(Ok).collect();
                        if st.length_capped || incomplete > 0 {
                            out.push_back(Ok(Delta::Truncated {
                                incomplete_tool_calls: incomplete,
                            }));
                        }
                        out.push_back(Ok(Delta::TurnEnd));
                        if let Some(d) = out.pop_front() {
                            return Some((d, (stream, buf, state, Queue(out))));
                        }
                    }
                    return None;
                };
                match item {
                    Err(e) => return Some((Err(e), (stream, buf, state, queue))),
                    Ok(bytes) => {
                        buf.push_str(&String::from_utf8_lossy(&bytes));
                        let (lines, rest) = split_sse_lines(&buf);
                        buf = rest;
                        let Some(st) = state.as_mut() else {
                            continue; // already flushed (abnormal tail packet), discard
                        };
                        for line in lines {
                            let Some(data) = sse_data_of(&line) else {
                                continue;
                            };
                            match parse_event(data, st) {
                                Ok(Some(delta)) => queue.0.push_back(Ok(delta)),
                                Ok(None) => {}
                                Err(e) => {
                                    return Some((Err(e), (stream, buf, state, queue)));
                                }
                            }
                        }
                        if let Some(d) = queue.0.pop_front() {
                            return Some((d, (stream, buf, state, queue)));
                        }
                    }
                }
            }
        },
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::image::ImageContent;
    use crate::model::{ChatMessage, ThinkingConfig};

    fn text_request() -> ModelRequest {
        ModelRequest {
            system: "你是助手".into(),
            messages: vec![
                ChatMessage {
                    role: Role::User,
                    content: vec![MessageContent::text("你好")],
                },
                ChatMessage {
                    role: Role::Assistant,
                    content: vec![MessageContent::text("你好！")],
                },
                ChatMessage {
                    role: Role::User,
                    content: vec![MessageContent::text("继续")],
                },
            ],
            tools: vec![ToolDefinition {
                name: "echo".into(),
                description: "回显".into(),
                parameters: json!({"type": "object", "properties": {}}),
            }],
            temperature: Some(0.5),
            max_tokens: Some(2048),
            thinking: ThinkingConfig::default(),
        }
    }

    #[test]
    fn body_has_top_level_system_and_tools() {
        let body = build_request_body(&text_request(), "claude-test").unwrap();
        assert_eq!(body["model"], "claude-test");
        assert_eq!(body["stream"], true);
        assert_eq!(body["max_tokens"], 2048);
        assert_eq!(body["system"][0]["text"], "你是助手");
        assert_eq!(body["temperature"], 0.5);
        let msgs = body["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 3);
        assert_eq!(msgs[0]["role"], "user");
        assert_eq!(msgs[1]["role"], "assistant");
        assert_eq!(msgs[0]["content"][0]["type"], "text");
        let tools = body["tools"].as_array().unwrap();
        assert_eq!(tools[0]["name"], "echo");
        assert_eq!(tools[0]["input_schema"]["type"], "object");
        // OpenAI-style fields must not leak into the Anthropic body
        assert!(body.get("stream_options").is_none());
    }

    #[test]
    fn history_system_messages_join_top_level_system() {
        let mut req = text_request();
        req.messages.insert(
            1,
            ChatMessage {
                role: Role::System,
                content: vec![MessageContent::text("附加规则")],
            },
        );
        let body = build_request_body(&req, "m").unwrap();
        assert_eq!(body["system"][0]["text"], "你是助手\n\n附加规则");
        // the system entry never becomes a message
        for msg in body["messages"].as_array().unwrap() {
            assert!(msg["role"] == "user" || msg["role"] == "assistant");
        }
    }

    #[test]
    fn tool_use_and_results_wire_shapes() {
        let mut req = text_request();
        req.messages = vec![
            ChatMessage {
                role: Role::User,
                content: vec![MessageContent::text("调用工具")],
            },
            ChatMessage {
                role: Role::Assistant,
                content: vec![MessageContent::ToolUse {
                    call: ToolCall {
                        id: "toolu_1".into(),
                        call_id: None,
                        name: "echo".into(),
                        arguments: json!({"x": 1}),
                    },
                }],
            },
            ChatMessage {
                role: Role::User,
                content: vec![
                    MessageContent::ToolResult {
                        call_id: "toolu_1".into(),
                        content: "结果".into(),
                        is_error: false,
                    },
                    MessageContent::text("收到，继续"),
                ],
            },
        ];
        let body = build_request_body(&req, "m").unwrap();
        let msgs = body["messages"].as_array().unwrap();
        let tool_use = &msgs[1]["content"][0];
        assert_eq!(tool_use["type"], "tool_use");
        assert_eq!(tool_use["id"], "toolu_1");
        assert_eq!(tool_use["input"]["x"], 1);
        // tool_result precedes text within the same user message
        assert_eq!(msgs[2]["content"][0]["type"], "tool_result");
        assert_eq!(msgs[2]["content"][0]["tool_use_id"], "toolu_1");
        assert_eq!(msgs[2]["content"][1]["type"], "text");
    }

    #[test]
    fn consecutive_same_role_entries_are_merged() {
        let mut req = text_request();
        req.messages = vec![
            ChatMessage {
                role: Role::User,
                content: vec![MessageContent::text("a")],
            },
            ChatMessage {
                role: Role::User,
                content: vec![MessageContent::text("b")],
            },
            ChatMessage {
                role: Role::Assistant,
                content: vec![MessageContent::text("c")],
            },
        ];
        let body = build_request_body(&req, "m").unwrap();
        let msgs = body["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 2);
        assert_eq!(msgs[0]["content"].as_array().unwrap().len(), 2);
    }

    #[test]
    fn compaction_becomes_user_message_with_prefix() {
        let mut req = text_request();
        req.messages = vec![ChatMessage {
            role: Role::Compaction,
            content: vec![MessageContent::text("摘要")],
        }];
        let body = build_request_body(&req, "m").unwrap();
        let msgs = body["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0]["role"], "user");
        let text = msgs[0]["content"][0]["text"].as_str().unwrap();
        assert!(text.contains("摘要"));
        assert!(text.contains("compacted"));
    }

    #[test]
    fn thinking_enables_budget_and_drops_temperature() {
        let mut req = text_request();
        req.thinking = ThinkingConfig {
            enabled: Some(true),
            effort: Some("medium".into()),
        };
        let body = build_request_body(&req, "m").unwrap();
        assert_eq!(body["thinking"]["type"], "enabled");
        assert_eq!(body["thinking"]["budget_tokens"], 8192);
        assert!(body.get("temperature").is_none());
        // max_tokens must strictly exceed the budget
        assert!(body["max_tokens"].as_u64().unwrap() > 8192);
    }

    #[test]
    fn thinking_budget_never_reaches_max_tokens() {
        let mut req = text_request();
        req.thinking = ThinkingConfig {
            enabled: Some(true),
            effort: Some("16384".into()),
        };
        req.max_tokens = Some(8192);
        let body = build_request_body(&req, "m").unwrap();
        assert_eq!(body["thinking"]["budget_tokens"], 16384);
        assert_eq!(body["max_tokens"], 16384 + 1024);
    }

    // Minimal valid 1x1 PNG; ImageContent validates the real header
    // (same fixture as capability tests).
    const PNG_1X1_B64: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";
    fn png_1x1() -> ImageContent {
        use base64::Engine as _;
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(PNG_1X1_B64)
            .expect("valid test png");
        ImageContent::from_png(&bytes, 1, 1).expect("valid test png")
    }

    #[test]
    fn images_become_base64_blocks() {
        let image = png_1x1();
        let mut req = text_request();
        req.messages = vec![ChatMessage {
            role: Role::User,
            content: vec![
                MessageContent::text("看图"),
                MessageContent::Image { image },
            ],
        }];
        let body = build_request_body(&req, "m").unwrap();
        let part = &body["messages"][0]["content"][1];
        assert_eq!(part["type"], "image");
        assert_eq!(part["source"]["type"], "base64");
        assert_eq!(part["source"]["media_type"], "image/png");
        assert!(!part["source"]["data"].as_str().unwrap().is_empty());
    }

    #[test]
    fn tool_image_becomes_tool_result_with_image_content() {
        let image = png_1x1();
        let mut req = text_request();
        req.messages = vec![ChatMessage {
            role: Role::User,
            content: vec![MessageContent::ToolImage {
                call_id: "toolu_9".into(),
                image,
            }],
        }];
        let body = build_request_body(&req, "m").unwrap();
        let part = &body["messages"][0]["content"][0];
        assert_eq!(part["type"], "tool_result");
        assert_eq!(part["tool_use_id"], "toolu_9");
        assert_eq!(part["content"][0]["type"], "image");
    }

    #[test]
    fn empty_messages_fallback_single_empty_user() {
        let req = ModelRequest {
            system: String::new(),
            messages: vec![],
            tools: vec![],
            temperature: None,
            max_tokens: None,
            thinking: ThinkingConfig::default(),
        };
        let body = build_request_body(&req, "m").unwrap();
        assert_eq!(body["max_tokens"], DEFAULT_ANTHROPIC_MAX_TOKENS);
        let msgs = body["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), 1);
        assert_eq!(msgs[0]["role"], "user");
    }

    // ===== SSE parsing =====

    fn parse_one(state: &mut ParseState, data: &str) -> Option<Delta> {
        parse_event(data, state).unwrap()
    }

    #[test]
    fn sse_text_and_thinking_deltas() {
        let mut st = ParseState::default();
        assert!(matches!(
            parse_one(&mut st, r#"{"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"你"}}"#),
            Some(Delta::Text { text }) if text == "你"
        ));
        assert!(matches!(
            parse_one(&mut st, r#"{"type":"content_block_delta","index":1,"delta":{"type":"thinking_delta","thinking":"推理"}}"#),
            Some(Delta::Reasoning { text }) if text == "推理"
        ));
        // signature_delta carries no translatable payload
        assert!(parse_one(
            &mut st,
            r#"{"type":"content_block_delta","index":1,"delta":{"type":"signature_delta","signature":"x"}}"#
        )
        .is_none());
    }

    #[test]
    fn sse_tool_call_fragments_and_finish() {
        let mut st = ParseState::default();
        assert!(matches!(
            parse_one(&mut st, r#"{"type":"content_block_start","index":2,"content_block":{"type":"tool_use","id":"toolu_1","name":"echo"}}"#),
            Some(Delta::ToolCallStart { id, name }) if id == "toolu_1" && name == "echo"
        ));
        assert!(matches!(
            parse_one(&mut st, r#"{"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"{\"x\":"}}"#),
            Some(Delta::ToolCallArgsDelta { id, fragment, .. }) if id == "toolu_1" && fragment == r#"{"x":"#
        ));
        assert!(matches!(
            parse_one(&mut st, r#"{"type":"content_block_delta","index":2,"delta":{"type":"input_json_delta","partial_json":"1}"}}"#),
            Some(Delta::ToolCallArgsDelta { fragment, .. }) if fragment == "1}"
        ));
        parse_one(&mut st, r#"{"type":"content_block_stop","index":2}"#);
        let flushed: Vec<Delta> = finish_tool_calls(&st).0;
        assert_eq!(flushed.len(), 1);
        match &flushed[0] {
            Delta::ToolCalls { calls } => {
                assert_eq!(calls[0].id, "toolu_1");
                assert_eq!(calls[0].name, "echo");
                assert_eq!(calls[0].arguments["x"], json!(1));
                assert_eq!(calls[0].call_id, None);
            }
            other => panic!("expected ToolCalls, got {other:?}"),
        }
    }

    #[test]
    fn sse_usage_combines_message_start_and_delta() {
        let mut st = ParseState::default();
        assert!(parse_one(
            &mut st,
            r#"{"type":"message_start","message":{"usage":{"input_tokens":120}}}"#
        )
        .is_none());
        match parse_one(
            &mut st,
            r#"{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":45}}"#,
        ) {
            Some(Delta::Usage { usage }) => {
                assert_eq!(usage.prompt_tokens, Some(120));
                assert_eq!(usage.completion_tokens, Some(45));
            }
            other => panic!("expected Usage, got {other:?}"),
        }
    }

    #[test]
    fn sse_refusal_stop_reason_surfaces_notice() {
        let mut st = ParseState::default();
        let d = parse_one(
            &mut st,
            r#"{"type":"message_delta","delta":{"stop_reason":"refusal"}}"#,
        );
        match d {
            Some(Delta::Text { text }) => assert!(text.contains("refusal")),
            other => panic!("expected refusal notice text, got {other:?}"),
        }
    }

    #[test]
    fn sse_error_event_is_err() {
        let mut st = ParseState::default();
        let err = parse_event(
            r#"{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}"#,
            &mut st,
        )
        .unwrap_err();
        assert!(err.to_string().contains("Overloaded"));
    }

    #[test]
    fn sse_ping_and_stop_are_ignored() {
        let mut st = ParseState::default();
        assert!(parse_one(&mut st, r#"{"type":"ping"}"#).is_none());
        assert!(parse_one(&mut st, r#"{"type":"message_stop"}"#).is_none());
        assert!(parse_one(
            &mut st,
            r#"{"type":"content_block_start","index":0,"content_block":{"type":"text"}}"#
        )
        .is_none());
    }

    #[test]
    fn sse_invalid_payload_is_err() {
        let mut st = ParseState::default();
        assert!(parse_event("not json", &mut st).is_err());
    }

    #[test]
    fn system_and_last_tool_carry_cache_control() {
        let body = build_request_body(&text_request(), "m").unwrap();
        let system = body["system"].as_array().unwrap();
        assert_eq!(system.len(), 1);
        assert_eq!(system[0]["type"], "text");
        assert_eq!(system[0]["cache_control"]["type"], "ephemeral");
        let tools = body["tools"].as_array().unwrap();
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0]["cache_control"]["type"], "ephemeral");
    }

    #[test]
    fn cache_control_absent_without_system_and_tools() {
        let req = ModelRequest {
            system: String::new(),
            messages: vec![ChatMessage {
                role: Role::User,
                content: vec![MessageContent::text("hi")],
            }],
            tools: vec![],
            temperature: None,
            max_tokens: None,
            thinking: ThinkingConfig::default(),
        };
        let body = build_request_body(&req, "m").unwrap();
        assert!(body.get("system").is_none());
        assert!(body.get("tools").is_none());
    }

    #[test]
    fn messages_url_follows_claude_code_base_convention() {
        // Claude Code / 官方 SDK 惯例：裸 base 自动补 /v1
        assert_eq!(
            messages_url("https://api.anthropic.com"),
            "https://api.anthropic.com/v1/messages"
        );
        assert_eq!(
            messages_url("https://ark.cn-beijing.volces.com/api/coding"),
            "https://ark.cn-beijing.volces.com/api/coding/v1/messages"
        );
        // 尾随斜杠被归一化
        assert_eq!(
            messages_url("https://api.anthropic.com/"),
            "https://api.anthropic.com/v1/messages"
        );
        // 显式版本段：直接拼 /messages，不产生 /v1/v1
        assert_eq!(
            messages_url("https://api.anthropic.com/v1"),
            "https://api.anthropic.com/v1/messages"
        );
        assert_eq!(
            messages_url("https://ark.cn-beijing.volces.com/api/coding/v1/"),
            "https://ark.cn-beijing.volces.com/api/coding/v1/messages"
        );
        assert_eq!(
            messages_url("https://gateway.internal/v3"),
            "https://gateway.internal/v3/messages"
        );
    }

    #[test]
    fn sse_usage_carries_cache_accounting() {
        let mut st = ParseState::default();
        parse_one(
            &mut st,
            r#"{"type":"message_start","message":{"usage":{"input_tokens":2000,"cache_creation_input_tokens":500,"cache_read_input_tokens":8000}}}"#,
        );
        match parse_one(
            &mut st,
            r#"{"type":"message_delta","delta":{"stop_reason":"end_turn"},"usage":{"output_tokens":100}}"#,
        ) {
            Some(Delta::Usage { usage }) => {
                assert_eq!(usage.prompt_tokens, Some(2000));
                assert_eq!(usage.cache_creation_input_tokens, Some(500));
                assert_eq!(usage.cache_read_input_tokens, Some(8000));
            }
            other => panic!("expected Usage, got {other:?}"),
        }
    }

    #[test]
    fn finish_drops_unparseable_arguments() {
        let mut st = ParseState::default();
        parse_event(
            r#"{"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"t1","name":"echo"}}"#,
            &mut st,
        )
        .unwrap();
        parse_event(
            r#"{"type":"content_block_delta","index":0,"delta":{"type":"input_json_delta","partial_json":"{broken"}}"#,
            &mut st,
        )
        .unwrap();
        let (flushed, incomplete) = finish_tool_calls(&st);
        assert!(flushed.is_empty());
        assert_eq!(
            incomplete, 1,
            "unparseable args count as an incomplete call"
        );
    }
}
