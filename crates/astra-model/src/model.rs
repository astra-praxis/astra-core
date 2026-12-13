//! Model adaptation layer: the `ModelBackend` trait + an OpenAI-compatible
//! implementation.
//!
//! Abstraction boundary: a backend only needs to turn "a request (messages +
//! tool definitions)" into "a stream of deltas".
//! Streaming parsing lives in the openai_sse module (hand-rolled SSE client):
//! text/reasoning are surfaced in real time, and tool calls are surfaced as
//! fragments per the OpenAI protocol (the first fragment carries id+name,
//! subsequent ones carry only argument fragments). Concatenating the
//! fragments of one call yields the full arguments JSON.

use async_trait::async_trait;
use futures::{Stream, StreamExt};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::VecDeque;
use std::pin::Pin;
use std::sync::Arc;

use crate::openai_sse::{self, SseDelta};
use crate::tool_call::{ToolCall, ToolDefinition};
use astra_error::Result;

/// A message content block (modeled as an enum, matching checklist item 1 in the skill)
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum MessageContent {
    /// User-provided inline image, independent of tool results. Requires user role.
    Image {
        image: crate::ImageContent,
    },
    /// Image supplement associated with a successful tool result.
    ToolImage {
        call_id: String,
        image: crate::ImageContent,
    },
    Text {
        text: String,
    },
    ToolUse {
        call: ToolCall,
    },
    ToolResult {
        call_id: String,
        content: String,
        is_error: bool,
    },
}

impl MessageContent {
    pub fn text(t: impl Into<String>) -> Self {
        Self::Text { text: t.into() }
    }
}

/// One message: role + list of content blocks
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: Role,
    pub content: Vec<MessageContent>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    System,
    User,
    Assistant,
    /// Context compaction summary (not shown on the frontend; mapped to User +
    /// a prefix note when converted to a rig request)
    Compaction,
}

impl Role {
    /// Prefix attached when a compaction-summary message is sent to the model
    /// (mirrors Zed's injection style)
    pub fn compaction_prefixed(summary: &str) -> String {
        format!(
            "The previous conversation has been compacted. Continue using the summary below as context:\n\n{summary}"
        )
    }
}

/// Thinking/reasoning toggle and effort level (passed through by the host,
/// optional; when unset it does not affect the request body at all).
/// Gateway compatibility is unverified: the `reasoning_effort` (OpenAI o-series
/// style) and `enable_thinking` (Qwen/DeepSeek style) field names vary by
/// gateway; unsupported gateways/models will error out directly, and the SDK
/// returns the error text as-is without faking success.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ThinkingConfig {
    pub enabled: Option<bool>,
    pub effort: Option<String>,
}

/// A single model request
#[derive(Debug, Clone)]
pub struct ModelRequest {
    /// System prompt (shared rule layer + capability layer, assembled upstream)
    pub system: String,
    /// Full message sequence (including this turn's user input / tool results)
    pub messages: Vec<ChatMessage>,
    /// Available tool definitions
    pub tools: Vec<ToolDefinition>,
    pub temperature: Option<f32>,
    pub max_tokens: Option<u32>,
    /// Thinking config passthrough (None fields are not written to the request body)
    pub thinking: ThinkingConfig,
}

/// Deltas produced by the model stream.
/// Tool calls are surfaced as fragments: `ToolCallStart` (first fragment, with
/// id+name) → 0..n `ToolCallArgsDelta` (argument JSON fragments) →
/// `ToolCalls` at stream end (fully assembled calls; the upstream consumption
/// entry point is unchanged).
#[derive(Debug, Clone)]
pub enum Delta {
    Text {
        text: String,
    },
    Reasoning {
        text: String,
    },
    /// Tool call first fragment: id + name known (argument fragments for the
    /// same id follow)
    ToolCallStart {
        id: String,
        name: String,
    },
    /// Tool call arguments delta (raw JSON fragment; name rides along with the
    /// event so the frontend need not maintain its own mapping)
    ToolCallArgsDelta {
        id: String,
        name: String,
        fragment: String,
    },
    /// Tool calls fully assembled by the backend (a single stream may carry
    /// several; process in production order)
    ToolCalls {
        calls: Vec<ToolCall>,
    },
    /// Token usage as actually reported by the model side (final chunk of
    /// `stream_options.include_usage`).
    /// Missing fields stay None (no estimation, no fill-in); gateways without
    /// support simply never emit this delta.
    Usage {
        usage: TokenUsage,
    },
    /// End of a single stream turn (does not mean the Run ended; the Run loop
    /// decides whether to continue based on whether tool calls were produced)
    TurnEnd,
    /// The model response was cut off before finishing: the provider reported
    /// a length-capped finish (finish_reason=length / stop_reason=max_tokens)
    /// and/or tool-call argument JSON never completed (those calls are dropped
    /// at assembly time and never reach `ToolCalls`). Emitted at most once per
    /// stream, right before `TurnEnd`; the Run loop decides whether to
    /// auto-continue.
    Truncated {
        /// Number of tool calls whose argument JSON never completed (dropped)
        incomplete_tool_calls: usize,
    },
}

/// Parsed OpenAI usage object (all optional: missing fields are not estimated).
/// Cache accounting fields are populated only by backends whose protocol
/// reports them (Anthropic cache_creation/cache_read, OpenAI
/// `prompt_tokens_details.cached_tokens` → `cache_read_input_tokens`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct TokenUsage {
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
    pub total_tokens: Option<u64>,
    /// Tokens written to the prompt cache this request (billed at a premium).
    pub cache_creation_input_tokens: Option<u64>,
    /// Tokens served from the prompt cache this request (billed at a discount).
    pub cache_read_input_tokens: Option<u64>,
}

pub type DeltaStream = Pin<Box<dyn Stream<Item = Result<Delta>> + Send>>;

/// Per-backend request gate: bounds the number of concurrent
/// request-establishments for one provider. Queued instead of hammering the
/// gateway → fewer rate-limit rejections. The permit covers the connection
/// phase only (released once the stream is established).
#[derive(Clone)]
pub struct RequestGate {
    semaphore: Arc<tokio::sync::Semaphore>,
}

impl RequestGate {
    pub fn new(max_concurrent: usize) -> Self {
        Self {
            semaphore: Arc::new(tokio::sync::Semaphore::new(max_concurrent)),
        }
    }

    /// Wait for a request slot. Cheap when the gate is open.
    pub async fn acquire(&self) -> tokio::sync::OwnedSemaphorePermit {
        self.semaphore
            .clone()
            .acquire_owned()
            .await
            .expect("request gate never closed")
    }
}

impl Default for RequestGate {
    fn default() -> Self {
        // A small amount of parallelism lets subagent delegation, memory
        // recall and background work share one provider without degrading
        // into a fully serialized queue. Four is conservative enough for
        // typical gateway rate limits while still removing the accidental
        // head-of-line blocking of the old single-permit default.
        Self::new(DEFAULT_REQUEST_CONCURRENCY)
    }
}

/// Default per-provider concurrent request establishments.
pub const DEFAULT_REQUEST_CONCURRENCY: usize = 4;

/// Model capability declaration (PLAN 1.6, prerequisite for ModelRouter 3.5).
/// Backends declare what they actually support; the Agent guards on
/// capabilities at startup (e.g. tool mode is forbidden without tool_call),
/// and a future Router will route by capability. Defaults are conservative:
/// everything off, context size unknown.
///
/// Note: no streaming field — backends at this layer are streaming interfaces
/// by definition; a non-streaming backend can simply yield all deltas at once.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", default)]
pub struct ModelCapability {
    pub tool_call: bool,
    pub vision: bool,
    pub reasoning: bool,
    pub context_tokens: Option<u32>,
}

/// Model backend abstraction. Implementors must be Send + Sync (the Run
/// rotates across tokio tasks).
#[async_trait]
pub trait ModelBackend: Send + Sync {
    /// Start a streaming completion and return the delta stream.
    /// Cancellation semantics: dropping the returned Stream interrupts the
    /// underlying connection.
    async fn stream_completion(&self, request: ModelRequest) -> Result<DeltaStream>;

    /// Capability declaration. The default implementation is conservative (all
    /// off): backends that actually execute tool calls must override this.
    fn capabilities(&self) -> ModelCapability {
        ModelCapability::default()
    }
}

// ===== In-house OpenAI-compatible implementation (replaces the rig streaming layer) =====

/// OpenAI-compatible backend (in-house SSE streaming client).
/// Covers: cloud OpenAI-compatible APIs, third-party gateways, local
/// llama.cpp servers.
/// Difference from the rig implementation: tool-call argument fragments are
/// surfaced in real time (file writes are visible while streaming).
pub struct RigBackend {
    base_url: String,
    api_key: String,
    model_name: String,
    image_encoding: crate::ImageEncoding,
    /// User-declared capability override (Zed-shaped OpenAI-compatible
    /// capabilities): `Some` replaces the built-in defaults entirely, for
    /// gateways whose real feature set differs from the defaults.
    declared_capabilities: Option<ModelCapability>,
    /// Per-provider request gate (P3-11): bounds concurrent request
    /// establishments against one gateway
    request_gate: RequestGate,
}

impl RigBackend {
    /// Enable only after verifying the model and gateway support this encoding.
    pub fn with_image_encoding(mut self, encoding: crate::ImageEncoding) -> Self {
        self.image_encoding = encoding;
        self
    }

    pub fn new(
        base_url: impl Into<String>,
        api_key: impl Into<String>,
        model_name: impl Into<String>,
    ) -> Self {
        Self {
            base_url: base_url.into(),
            api_key: api_key.into(),
            model_name: model_name.into(),
            image_encoding: crate::ImageEncoding::Disabled,
            declared_capabilities: None,
            request_gate: RequestGate::default(),
        }
    }

    /// Set the per-provider request-establishment concurrency (default 4).
    pub fn with_request_concurrency(mut self, max_concurrent: usize) -> Self {
        self.request_gate = RequestGate::new(max_concurrent);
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

    /// Declare the model capabilities explicitly (user-declared, Zed-shaped
    /// OpenAI-compatible capabilities): overrides the built-in defaults.
    pub fn with_capabilities(mut self, capabilities: ModelCapability) -> Self {
        self.declared_capabilities = Some(capabilities);
        self
    }
}

/// Classification of a failed model-request establishment, deciding the
/// retry behavior of a backend's connection loop (Zed-shaped
/// `ProviderErrorCategory`, adapted to astra's `open_stream` retry loop).
/// Only covers the request-establishment phase: once the stream has started,
/// an error is unrecoverable (the stream cannot resume from a breakpoint),
/// so no retry.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ModelErrorCategory {
    /// Transient connection/gateway failure: retry with exponential backoff
    Transient,
    /// Rate limited: retry honoring the server-provided delay when present
    RateLimited {
        retry_after: Option<std::time::Duration>,
    },
    /// Auth/billing/model/protocol failures: retrying is pointless
    Fatal,
}

impl ModelErrorCategory {
    pub fn is_retryable(&self) -> bool {
        !matches!(self, ModelErrorCategory::Fatal)
    }
}

/// Upper bound for a server-provided `Retry-After` delay: a hostile or
/// misconfigured gateway must not turn one header into an hour-long hang.
pub const MAX_RATE_LIMIT_BACKOFF: std::time::Duration = std::time::Duration::from_secs(60);

/// Classify a gateway response error by status code.
pub fn classify_response_error(status: u16) -> ModelErrorCategory {
    match status {
        // request timeout / too early: connection-layer transients in disguise
        408 | 425 => ModelErrorCategory::Transient,
        429 => ModelErrorCategory::RateLimited { retry_after: None },
        500..=504 => ModelErrorCategory::Transient,
        _ => ModelErrorCategory::Fatal,
    }
}

/// Parse a `Retry-After` header value. Only `delay-seconds` is supported;
/// the `HTTP-date` form returns `None` (parsing a full HTTP date without a
/// dedicated dependency is not worth it — the caller falls back to the
/// normal exponential backoff).
pub fn parse_retry_after(value: &str) -> Option<std::time::Duration> {
    value
        .trim()
        .parse::<u64>()
        .ok()
        .map(std::time::Duration::from_secs)
}

/// Classify a transport-layer (reqwest) failure message. Transport errors
/// carry no status code, so the legacy string matching on messages observed
/// in practice stays as the classifier.
pub fn classify_transport_error(msg: &str) -> ModelErrorCategory {
    let m = msg.to_lowercase();
    // Connection-layer transients (reqwest)
    let transient = m.contains("error sending request")
        || m.contains("connection refused")
        || m.contains("connection reset")
        || m.contains("timed out")
        || m.contains("timeout")
        // Gateway-side transient errors: Volcano Ark was observed returning
        // 502 Bad Gateway in practice; such errors self-heal within seconds,
        // so backing off and retrying is worthwhile
        || m.contains("bad gateway")
        || m.contains("502")
        || m.contains("503")
        || m.contains("504")
        || m.contains("service unavailable");
    if transient {
        ModelErrorCategory::Transient
    } else {
        ModelErrorCategory::Fatal
    }
}

/// Tool-call fragment assembler: aggregates fragments of the same call by the
/// OpenAI protocol's index, producing a complete ToolCall at stream end
/// (matches the original rig behavior; the upstream consumption entry point
/// is unchanged).
#[derive(Default)]
struct ToolCallAssembler {
    /// index → (id, name, accumulated args)
    parts: std::collections::BTreeMap<u32, (String, String, String)>,
}

impl ToolCallAssembler {
    fn ingest(
        &mut self,
        index: u32,
        id: Option<String>,
        name: Option<String>,
        args_fragment: &str,
    ) -> Option<Delta> {
        let entry = self.parts.entry(index).or_default();
        if let Some(i) = id {
            entry.0 = i;
        }
        if let Some(n) = name {
            entry.1 = n;
        }
        entry.2.push_str(args_fragment);
        let (id, name) = (entry.0.clone(), entry.1.clone());
        if id.is_empty() || name.is_empty() {
            return None; // id/name not yet complete, emit no event
        }
        if args_fragment.is_empty() {
            Some(Delta::ToolCallStart { id, name })
        } else {
            Some(Delta::ToolCallArgsDelta {
                id,
                name,
                fragment: args_fragment.to_string(),
            })
        }
    }

    /// Flush assembled calls; returns them together with the count of tool
    /// calls whose argument JSON never completed (dropped) — the truncation
    /// signal for the Run loop.
    fn finish(self) -> (Vec<ToolCall>, usize) {
        let mut incomplete = 0usize;
        let mut calls = Vec::new();
        for (id, name, args) in self.parts.into_values() {
            if id.is_empty() || name.is_empty() {
                incomplete += 1;
                continue;
            }
            match serde_json::from_str(&args) {
                Ok(arguments) => calls.push(ToolCall {
                    id,
                    call_id: None,
                    name,
                    arguments,
                }),
                Err(e) => {
                    // Incomplete (typically output-capped mid-arguments) or
                    // malformed JSON: the call is dropped and counted so the
                    // Run loop can continue instead of silently ending the turn.
                    tracing::warn!("tool arguments JSON failed to assemble (call dropped): {e}");
                    incomplete += 1;
                }
            }
        }
        (calls, incomplete)
    }
}

#[async_trait]
impl ModelBackend for RigBackend {
    // OpenAI-compatible chat completions: tool calling is a built-in protocol
    // capability (verified in practice). A user-declared override wins.
    fn capabilities(&self) -> ModelCapability {
        self.declared_capabilities.unwrap_or(ModelCapability {
            tool_call: true,
            vision: self.image_encoding != crate::ImageEncoding::Disabled,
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
        // Per-provider rate limiting: serialize request establishments (the
        // permit covers the connection/retry phase and drops when the stream
        // is up)
        let _permit = self.request_gate.acquire().await;
        // 本机端点（llama-server 等）绕过系统代理，否则会被 Clash 之类的
        // 代理劫持并回 502；远端端点仍走默认代理。详见 crate::http。
        let client = crate::http::client_for(&self.base_url);
        let mut body = openai_sse::build_request_body_with_images(&request, self.image_encoding)?;
        body["model"] = json!(self.model_name);
        if !request.system.is_empty() {
            // Insert the system prompt at the head of the message list
            let mut msgs = vec![serde_json::json!({"role": "system", "content": request.system})];
            msgs.extend(body["messages"].as_array().cloned().unwrap_or_default());
            body["messages"] = serde_json::json!(msgs);
        }
        let byte_stream =
            match openai_sse::open_stream(&client, &self.base_url, &self.api_key, &body).await {
                Ok(stream) => stream,
                Err(e) => {
                    // Provider-side temperature rules are all over the place (kimi
                    // accepts only 1.0, Volcano Ark's glm family at most two
                    // decimals) and a rejection usually arrives as a bare 400 that
                    // never names the field. The stream has not been established
                    // yet, so dropping `temperature` and retrying once (letting the
                    // provider apply its default) is safe — nothing has been
                    // streamed, so the reply cannot end up spliced together.
                    if body.get("temperature").is_some()
                        && openai_sse::is_parameter_rejection(&e.to_string())
                    {
                        tracing::warn!(
                            base_url = %self.base_url,
                            model = %self.model_name,
                            error = %e,
                            "request parameters rejected; retrying once without temperature"
                        );
                        let mut retry = body.clone();
                        if let Some(obj) = retry.as_object_mut() {
                            obj.remove("temperature");
                        }
                        openai_sse::open_stream(&client, &self.base_url, &self.api_key, &retry)
                            .await?
                    } else {
                        return Err(e);
                    }
                }
            };

        // SSE parsing state machine: byte stream → lines → data payloads → SseDelta → Delta
        Ok(Box::pin(stream_state_machine(byte_stream).map(
            move |item| {
                if has_images {
                    item.map_err(|_| {
                        astra_error::Error::Model(
                            "image response stream failed (error detail redacted)".into(),
                        )
                    })
                } else {
                    item
                }
            },
        )))
    }
}

/// SSE parsing state machine: turns a byte stream into a Delta stream.
/// Keeps buffering (incomplete lines) and tool-argument aggregation across
/// chunks; when the stream ends naturally (with or without finish_reason),
/// flushes the complete ToolCall + TurnEnd.
fn stream_state_machine(
    byte_stream: impl futures::Stream<Item = Result<bytes::Bytes>> + Unpin,
) -> impl futures::Stream<Item = Result<Delta>> {
    #[derive(Default)]
    struct Queue(VecDeque<Result<Delta>>);

    futures::stream::unfold(
        (
            byte_stream,
            String::new(),
            Some(ToolCallAssembler::default()),
            Queue::default(),
            false, // finish_reason=length seen (output token cap)
        ),
        |(mut stream, mut buf, mut assembler, mut queue, mut length_capped)| async move {
            loop {
                // Drain queued deltas first if any
                if let Some(d) = queue.0.pop_front() {
                    return Some((d, (stream, buf, assembler, queue, length_capped)));
                }
                let Some(item) = stream.next().await else {
                    // Byte stream ended: flush complete ToolCalls + TurnEnd (once only).
                    // A length-capped finish or incomplete tool-call arguments means
                    // the response was cut off → surface Truncated before TurnEnd so
                    // the Run loop can auto-continue instead of silently succeeding.
                    if let Some(asm) = assembler.take() {
                        let (calls, incomplete) = asm.finish();
                        let mut out: VecDeque<Result<Delta>> = calls
                            .into_iter()
                            .map(|call| Ok(Delta::ToolCalls { calls: vec![call] }))
                            .collect();
                        if length_capped || incomplete > 0 {
                            out.push_back(Ok(Delta::Truncated {
                                incomplete_tool_calls: incomplete,
                            }));
                        }
                        out.push_back(Ok(Delta::TurnEnd));
                        // Return the first delta directly and queue the rest for
                        // subsequent turns.
                        // Note: the first frame must not be dropped — with a single
                        // tool call, ToolCalls IS the first frame.
                        if let Some(d) = out.pop_front() {
                            return Some((d, (stream, buf, assembler, Queue(out), length_capped)));
                        }
                    }
                    return None;
                };
                match item {
                    Err(e) => {
                        return Some((Err(e), (stream, buf, assembler, queue, length_capped)))
                    }
                    Ok(bytes) => {
                        buf.push_str(&String::from_utf8_lossy(&bytes));
                        let (lines, rest) = {
                            let (l, r) = openai_sse::split_sse_lines(&buf);
                            (l, r)
                        };
                        buf = rest;
                        let Some(asm) = assembler.as_mut() else {
                            continue; // already flushed (abnormal tail packet), discard
                        };
                        for line in lines {
                            let Some(data) = openai_sse::sse_data_of(&line) else {
                                continue;
                            };
                            match openai_sse::parse_sse_data(data) {
                                Ok(deltas) => {
                                    for sse in deltas {
                                        match sse {
                                            SseDelta::Text { text } => {
                                                queue.0.push_back(Ok(Delta::Text { text }))
                                            }
                                            SseDelta::Reasoning { text } => {
                                                queue.0.push_back(Ok(Delta::Reasoning { text }))
                                            }
                                            SseDelta::ToolCallFragment {
                                                index,
                                                id,
                                                name,
                                                args_fragment,
                                            } => {
                                                if let Some(d) =
                                                    asm.ingest(index, id, name, &args_fragment)
                                                {
                                                    queue.0.push_back(Ok(d));
                                                }
                                            }
                                            SseDelta::Usage {
                                                usage,
                                                finish_reason,
                                            } => {
                                                // A length finish riding in the same
                                                // frame as usage (Volcano Ark style)
                                                // must still flag the truncation, or
                                                // the Run silently succeeds.
                                                if finish_reason.as_deref() == Some("length") {
                                                    length_capped = true;
                                                }
                                                queue.0.push_back(Ok(Delta::Usage { usage }))
                                            }
                                            SseDelta::Refused { text } => {
                                                // Refusal fallback: the model's output
                                                // was filtered; surface a model-visible
                                                // notice and end the turn normally (the
                                                // Run continues)
                                                queue.0.push_back(Ok(Delta::Text { text }));
                                            }
                                            SseDelta::Finish { reason } => {
                                                if reason.as_deref() == Some("length") {
                                                    length_capped = true;
                                                }
                                            }
                                        }
                                    }
                                }
                                Err(e) => queue.0.push_back(Err(e)),
                            }
                        }
                    }
                }
            }
        },
    )
}

#[cfg(test)]
mod state_machine_tests {
    use super::*;
    use futures::channel::mpsc as futures_mpsc;
    use futures::{SinkExt, StreamExt};

    /// Pump SSE data lines into a futures channel, then feed
    /// stream_state_machine.
    /// Simulates a reqwest byte stream: one chunk per send (may contain
    /// multiple lines).
    async fn drive(sse_chunks: Vec<String>) -> Vec<Delta> {
        let (mut tx, rx) = futures_mpsc::channel::<Result<bytes::Bytes>>(16);
        let byte_stream = rx.map(|item| item.map(bytes::Bytes::from_owner));
        let mut sm = Box::pin(stream_state_machine(byte_stream));

        let sender = tokio::spawn(async move {
            for c in sse_chunks {
                tx.send(Ok(c.into())).await.unwrap();
            }
            // dropping tx ends the stream
        });

        let mut out = vec![];
        while let Some(d) = sm.next().await {
            out.push(d.expect("no errors expected in the stream"));
        }
        sender.await.unwrap();
        out
    }

    fn tool_call_chunk(id: &str, index: u32, name: Option<&str>, args: &str) -> String {
        // Real SSE format: id lives at the tool_call level, name inside the
        // function object
        let id_part = match id {
            "" => String::new(),
            i => format!(r#""id":"{i}","#),
        };
        let name_part = match name {
            Some(n) => format!(r#""name":"{n}","#),
            None => String::new(),
        };
        // The arguments value is a JSON string; internal quotes must be escaped
        // (matches real SSE)
        let escaped = args.replace('\\', "\\\\").replace('"', "\\\"");
        format!(
            r#"data: {{"choices":[{{"delta":{{"tool_calls":[{{"index":{index},{id_part}"function":{{{name_part}"arguments":"{escaped}"}}}}]}}}}]}}

"#
        )
    }

    /// Regression test: the flush branch used to drop the first delta, so with
    /// a single tool call the run loop only received TurnEnd and the tool was
    /// never executed (list_files hung).
    #[tokio::test]
    async fn single_tool_call_flushed_at_stream_end() {
        let chunks = vec![
            tool_call_chunk("t1", 0, Some("list_files"), ""),
            tool_call_chunk("t1", 0, None, "{\"path\": \".\"}"),
        ];
        let deltas = drive(chunks).await;
        eprintln!("DELTAS: {deltas:?}");
        let calls: Vec<_> = deltas
            .iter()
            .filter_map(|d| match d {
                Delta::ToolCalls { calls } => Some(calls.clone()),
                _ => None,
            })
            .collect();
        assert_eq!(
            calls.len(),
            1,
            "single tool call must flush exactly one ToolCalls group"
        );
        assert_eq!(calls[0][0].id, "t1");
        assert_eq!(calls[0][0].name, "list_files");
        assert_eq!(calls[0][0].arguments["path"], ".");
        // and TurnEnd comes after ToolCalls
        let last = deltas.last().unwrap();
        assert!(matches!(last, Delta::TurnEnd));
    }

    #[tokio::test]
    async fn multiple_tool_calls_all_flushed_at_stream_end() {
        let chunks = vec![
            tool_call_chunk("t1", 0, Some("read_file"), "{\"path\":\"a\"}"),
            tool_call_chunk("t2", 1, Some("read_file"), "{\"path\":\"b\"}"),
        ];
        let deltas = drive(chunks).await;
        let total: usize = deltas
            .iter()
            .map(|d| match d {
                Delta::ToolCalls { calls } => calls.len(),
                _ => 0,
            })
            .sum();
        assert_eq!(total, 2, "both tool calls must be flushed, none dropped");
    }

    #[tokio::test]
    async fn text_then_tool_call_both_delivered() {
        let chunks = vec![
            r#"data: {"choices":[{"delta":{"content":"我先看看"}}]}

"#
            .to_string(),
            tool_call_chunk("t1", 0, Some("list_files"), "{}"),
        ];
        let deltas = drive(chunks).await;
        assert!(deltas
            .iter()
            .any(|d| matches!(d, Delta::Text { text } if text == "我先看看")));
        assert!(deltas.iter().any(|d| matches!(d, Delta::ToolCalls { .. })));
    }

    #[tokio::test]
    async fn plain_text_stream_ends_with_turn_end() {
        let chunks = vec![r#"data: {"choices":[{"delta":{"content":"你好"}}]}

"#
        .to_string()];
        let deltas = drive(chunks).await;
        assert_eq!(deltas.len(), 2);
        assert!(matches!(deltas[0], Delta::Text { .. }));
        assert!(matches!(deltas[1], Delta::TurnEnd));
    }

    // ===== Truncation detection (output token cap / mid-tool-call cut-off) =====

    #[tokio::test]
    async fn finish_reason_length_emits_truncated() {
        let chunks = vec![
            r#"data: {"choices":[{"delta":{"content":"写到一半"}}]}

"#
            .to_string(),
            r#"data: {"choices":[{"delta":{},"finish_reason":"length"}]}

"#
            .to_string(),
        ];
        let deltas = drive(chunks).await;
        assert!(matches!(deltas[0], Delta::Text { .. }));
        assert!(
            matches!(
                deltas[1],
                Delta::Truncated {
                    incomplete_tool_calls: 0
                }
            ),
            "length-capped finish must surface Truncated before TurnEnd"
        );
        assert!(matches!(deltas[2], Delta::TurnEnd));
    }

    #[tokio::test]
    async fn length_finish_riding_in_usage_frame_emits_truncated() {
        // Regression (2026-10 real-run on Volcano Ark): the gateway merges the
        // length finish INTO the usage frame. The old parser returned Usage and
        // discarded the finish reason → no Truncated → the Run silently ended
        // with an empty completion while the model was still mid-reasoning.
        let chunks = vec![
            r#"data: {"choices":[{"delta":{"reasoning_content":"让我想想"}}]}

"#
                .to_string(),
            r#"data: {"choices":[{"delta":{},"finish_reason":"length"}],"usage":{"prompt_tokens":9167,"completion_tokens":102}}

"#
                .to_string(),
        ];
        let deltas = drive(chunks).await;
        assert!(deltas.iter().any(|d| matches!(d, Delta::Usage { .. })));
        assert!(
            deltas.iter().any(|d| matches!(
                d,
                Delta::Truncated {
                    incomplete_tool_calls: 0
                }
            )),
            "length finish merged into the usage frame must still flag truncation"
        );
    }

    #[tokio::test]
    async fn normal_finish_does_not_emit_truncated() {
        let chunks = vec![
            r#"data: {"choices":[{"delta":{"content":"完整回复"}}]}

"#
            .to_string(),
            r#"data: {"choices":[{"delta":{},"finish_reason":"stop"}]}

"#
            .to_string(),
        ];
        let deltas = drive(chunks).await;
        assert!(
            deltas.iter().all(|d| !matches!(d, Delta::Truncated { .. })),
            "normal stop must not be flagged as truncated"
        );
    }

    #[tokio::test]
    async fn incomplete_tool_call_args_emit_truncated_and_call_dropped() {
        // Output cap hit mid-arguments: JSON never completes → the call is
        // dropped at assembly, Truncated carries the dropped count
        let chunks = vec![
            tool_call_chunk("t1", 0, Some("write_file"), ""),
            tool_call_chunk("", 0, None, "{\"path\":"),
        ];
        let deltas = drive(chunks).await;
        assert!(matches!(deltas[0], Delta::ToolCallStart { .. }));
        assert!(matches!(deltas[1], Delta::ToolCallArgsDelta { .. }));
        assert!(
            matches!(
                deltas[2],
                Delta::Truncated {
                    incomplete_tool_calls: 1
                }
            ),
            "cut-off tool call must be counted as incomplete"
        );
        assert!(matches!(deltas[3], Delta::TurnEnd));
        assert!(
            deltas.iter().all(|d| !matches!(d, Delta::ToolCalls { .. })),
            "incomplete call must not surface as ToolCalls"
        );
    }

    #[tokio::test]
    async fn complete_call_plus_truncated_call_both_surfaced() {
        // First call completes normally, second is cut off: complete one must
        // still execute, truncated one counted as dropped
        let chunks = vec![
            tool_call_chunk("t1", 0, Some("read_file"), "{\"path\":\"a\"}"),
            tool_call_chunk("t2", 1, Some("write_file"), ""),
            tool_call_chunk("", 1, None, "{\"content\":\"hal"),
        ];
        let deltas = drive(chunks).await;
        let complete: usize = deltas
            .iter()
            .map(|d| match d {
                Delta::ToolCalls { calls } => calls.len(),
                _ => 0,
            })
            .sum();
        assert_eq!(complete, 1, "complete call must still be flushed");
        assert!(matches!(deltas.last().unwrap(), Delta::TurnEnd));
        assert!(deltas.iter().any(|d| matches!(
            d,
            Delta::Truncated {
                incomplete_tool_calls: 1
            }
        )));
    }
}

#[cfg(test)]
mod retry_tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn connection_layer_errors_are_retryable() {
        // reqwest connection-layer transients seen in practice
        for msg in [
            "error sending request for url (http://localhost:8080/v1/chat/completions)",
            "Connection refused (os error 61)",
            "connection reset by peer",
            "operation timed out",
        ] {
            assert_eq!(
                classify_transport_error(msg),
                ModelErrorCategory::Transient,
                "transport error should be transient: {msg}"
            );
        }
    }

    #[test]
    fn gateway_errors_are_retryable() {
        // gateway transients seen in practice on Volcano Ark
        for status in [502u16, 503, 504] {
            assert!(classify_response_error(status).is_retryable());
        }
    }

    #[test]
    fn protocol_errors_are_not_retryable() {
        // retrying business-layer errors is pointless (401 retried is still 401)
        assert_eq!(
            classify_transport_error("401 Unauthorized"),
            ModelErrorCategory::Fatal
        );
        assert_eq!(
            classify_transport_error("invalid api key"),
            ModelErrorCategory::Fatal
        );
        assert_eq!(
            classify_transport_error("model not found"),
            ModelErrorCategory::Fatal
        );
        assert_eq!(
            classify_transport_error("stream disconnected before completion"),
            ModelErrorCategory::Fatal
        );
        assert!(!classify_response_error(401).is_retryable());
        assert!(!classify_response_error(400).is_retryable());
    }

    #[test]
    fn response_categories_cover_common_statuses() {
        assert_eq!(classify_response_error(408), ModelErrorCategory::Transient);
        assert_eq!(classify_response_error(425), ModelErrorCategory::Transient);
        assert_eq!(
            classify_response_error(429),
            ModelErrorCategory::RateLimited { retry_after: None }
        );
        assert_eq!(classify_response_error(500), ModelErrorCategory::Transient);
        assert_eq!(classify_response_error(502), ModelErrorCategory::Transient);
        // unknown/auth errors are fatal
        assert_eq!(classify_response_error(403), ModelErrorCategory::Fatal);
        assert_eq!(classify_response_error(404), ModelErrorCategory::Fatal);
    }

    #[test]
    fn request_gate_default_allows_parallel_subagent_requests() {
        // Regression guard: the old single-permit default serialized subagent
        // and background requests behind the main stream.
        assert_eq!(DEFAULT_REQUEST_CONCURRENCY, 4);
    }

    #[tokio::test]
    async fn request_gate_bounds_concurrency() {
        let gate = RequestGate::new(2);
        let a = gate.acquire().await;
        let b = gate.acquire().await;
        // third acquire must block until a permit is released
        let gate2 = gate.clone();
        let third = tokio::spawn(async move { gate2.acquire().await });
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        assert!(!third.is_finished(), "third acquire should be queued");
        drop(a);
        let _third = third.await.unwrap();
        drop(b);
        drop(_third);
    }

    #[test]
    fn retry_after_parses_delay_seconds_and_ignores_http_date() {
        assert_eq!(parse_retry_after("30"), Some(Duration::from_secs(30)));
        assert_eq!(parse_retry_after(" 0 "), Some(Duration::from_secs(0)));
        assert_eq!(parse_retry_after(""), None);
        assert_eq!(parse_retry_after("soon"), None);
        // HTTP-date form is not supported (falls back to default backoff)
        assert_eq!(parse_retry_after("Wed, 21 Oct 2015 07:28:00 GMT"), None);
    }
}
