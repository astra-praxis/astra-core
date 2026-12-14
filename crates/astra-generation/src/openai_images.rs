//! Concrete [`GenerationProvider`] adapter for the OpenAI Images API
//! (`POST {base_url}/images/generations`, `b64_json` responses).
//!
//! # Verification status
//!
//! This adapter is tested only against an in-repo HTTP mock
//! (`tests/openai_images.rs`). It has **not** been verified against the real
//! OpenAI gateway; field names, limits and error shapes follow the published
//! API documentation but may drift.
//!
//! # Protocol mapping
//!
//! - Submit is synchronous: the provider answer is mapped to
//!   [`SubmitOutcome::Immediate`]. The Images API has no remote task
//!   registry, so `status`/`result` report [`GenerationError::UnknownTask`]
//!   and `cancel` reports [`CancelOutcome::Unsupported`].
//! - `b64_json` payloads are decoded and handed to the host-injected
//!   [`ImageSink`]; outputs are [`MediaLocation::Stored`] references. The
//!   protocol deliberately forbids inline binaries, so the adapter requires
//!   a sink and never buffers generated media itself.
//! - Network errors are classified carefully: a connection that was never
//!   established maps to [`GenerationError::ProviderUnavailable`] (retryable,
//!   the request was definitely not delivered), while a timeout or mid-flight
//!   failure maps to [`SubmitOutcome::Unknown`] — the provider may have
//!   accepted and billed the request. The adapter never resubmits internally.
//! - The bearer token lives only in the HTTP client call path: it is never
//!   logged, never embedded in errors, and redacted from `Debug`.

use std::collections::BTreeMap;
use std::sync::Arc;
use std::time::Duration;

use astra_model::capability::{
    descriptor_with_operation, image_generation_operation, ModelDescriptor, OperationConstraints,
};
use async_trait::async_trait;
use base64::Engine as _;
use serde_json::{json, Value};

use crate::error::{rejected, submission_unknown, GenerationError, ValidationError};
use crate::media::{GenerationOutput, MediaKind, MediaRef};
use crate::provider::{CancelOutcome, GenerationProvider, ProviderObservation, SubmitOutcome};
use crate::request::{GenerationRequest, ImageParameters, RequestParameters};

/// Maps protocol aspect ratios to OpenAI `size` strings. Adapter policy:
/// the Images API has no aspect-ratio parameter, only pixel sizes.
const RATIO_TO_SIZE: &[(&str, &str)] = &[
    ("1:1", "1024x1024"),
    ("3:2", "1536x1024"),
    ("2:3", "1024x1536"),
    ("7:4", "1792x1024"),
    ("4:7", "1024x1792"),
];

/// Maximum characters accepted in a provider error message before it is
/// surfaced upward; keeps gateway noise out of task records.
const MAX_ERROR_MESSAGE_CHARS: usize = 500;

/// Host-injected sink that durably persists decoded image bytes.
///
/// This is the adapter-side seam for host storage: `astra-task`'s
/// `AssetStore::persist(&MediaRef)` is the download-side equivalent for
/// URL outputs. Hosts wire their storage implementation here so the paid
/// generation result is never lost between the HTTP answer and persistence.
///
/// `Err` means "not persisted yet". The caller reports the failure but must
/// not silently resubmit: the generation already succeeded and a resubmit
/// would be a second paid task (the Images API has no idempotency key).
#[async_trait]
pub trait ImageSink: Send + Sync {
    /// Persists the decoded image bytes and returns the storage-side asset
    /// id used in the resulting `MediaRef::stored` output.
    async fn persist(&self, bytes: Vec<u8>, mime_type: &str) -> Result<String, String>;
}

/// Adapter declaration for one OpenAI image model.
///
/// Preset constructors encode the published limits as versioned descriptor
/// declarations. The adapter never probes paid endpoints to discover
/// capabilities, per the generation protocol contract.
#[derive(Debug, Clone)]
pub struct OpenAIImageModel {
    /// Provider model name sent as the `model` field, e.g. `gpt-image-1`.
    pub model_id: String,
    /// Capability descriptor served by [`GenerationProvider::descriptor`].
    pub descriptor: ModelDescriptor,
    /// Local pre-flight prompt length limit (chars).
    pub max_prompt_chars: usize,
    /// Whether the request body carries `response_format: "b64_json"`.
    /// `gpt-image-1` always returns `b64_json` and rejects the parameter;
    /// the dall-e models require it to avoid URL-mode responses.
    pub sends_response_format: bool,
}

impl OpenAIImageModel {
    /// Adapter declaration with explicit limits; use the presets when they
    /// match the published API, and this when a gateway exposes other
    /// limits. `constraints` must describe the image generation operation.
    pub fn custom(
        model_id: impl Into<String>,
        constraints: OperationConstraints,
        max_prompt_chars: usize,
        sends_response_format: bool,
    ) -> Self {
        let model_id = model_id.into();
        let descriptor =
            descriptor_with_operation(model_id.clone(), image_generation_operation(constraints));
        Self {
            model_id,
            descriptor,
            max_prompt_chars,
            sends_response_format,
        }
    }

    /// `gpt-image-1`: b64_json only, up to 10 images, 32k char prompt.
    pub fn gpt_image_1() -> Self {
        Self::custom(
            "gpt-image-1",
            OperationConstraints {
                max_input_images: Some(0),
                max_output_images: Some(10),
                aspect_ratios: Some(vec!["1:1".into(), "3:2".into(), "2:3".into()]),
                resolutions: Some(vec![
                    "1024x1024".into(),
                    "1536x1024".into(),
                    "1024x1536".into(),
                    "auto".into(),
                ]),
                ..Default::default()
            },
            32_000,
            false,
        )
    }

    /// `dall-e-3`: exactly one image, 1792-class sizes, 4k char prompt.
    pub fn dall_e_3() -> Self {
        Self::custom(
            "dall-e-3",
            OperationConstraints {
                max_input_images: Some(0),
                max_output_images: Some(1),
                aspect_ratios: Some(vec!["1:1".into(), "7:4".into(), "4:7".into()]),
                resolutions: Some(vec![
                    "1024x1024".into(),
                    "1792x1024".into(),
                    "1024x1792".into(),
                ]),
                ..Default::default()
            },
            4_000,
            true,
        )
    }

    /// `dall-e-2`: up to 10 images, square sizes, 1k char prompt.
    pub fn dall_e_2() -> Self {
        Self::custom(
            "dall-e-2",
            OperationConstraints {
                max_input_images: Some(0),
                max_output_images: Some(10),
                aspect_ratios: Some(vec!["1:1".into()]),
                resolutions: Some(vec!["256x256".into(), "512x512".into(), "1024x1024".into()]),
                ..Default::default()
            },
            1_000,
            true,
        )
    }
}

/// Construction settings for [`OpenAIImagesProvider`].
#[derive(Clone)]
pub struct OpenAIImagesConfig {
    /// API root ending at the version segment, e.g. the default
    /// `https://api.openai.com/v1`. The adapter appends `/images/generations`.
    pub base_url: String,
    /// Bearer token sent as `Authorization`. Secret: never logged, never
    /// embedded in errors, redacted from `Debug` (manual impl below — a
    /// derived Debug would print the key).
    pub api_key: String,
    /// Models served by this adapter instance.
    pub models: Vec<OpenAIImageModel>,
    /// Whole-request timeout for the synchronous generation call. Image
    /// generation routinely takes tens of seconds; the default is 120s.
    pub timeout: Duration,
}

impl OpenAIImagesConfig {
    /// Configuration with the default base URL and timeout.
    pub fn new(api_key: impl Into<String>, models: Vec<OpenAIImageModel>) -> Self {
        Self {
            base_url: "https://api.openai.com/v1".into(),
            api_key: api_key.into(),
            models,
            timeout: Duration::from_secs(120),
        }
    }

    /// Overrides the API root (self-hosted / proxied gateways).
    pub fn with_base_url(mut self, base_url: impl Into<String>) -> Self {
        self.base_url = base_url.into();
        self
    }

    /// Overrides the request timeout.
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }
}

impl std::fmt::Debug for OpenAIImagesConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OpenAIImagesConfig")
            .field("base_url", &self.base_url)
            .field("api_key", &"<redacted>")
            .field("models", &self.models)
            .field("timeout", &self.timeout)
            .finish()
    }
}

/// [`GenerationProvider`] for the OpenAI Images API. Shareable via
/// `Arc<dyn GenerationProvider>`; all methods take `&self`.
pub struct OpenAIImagesProvider {
    models: BTreeMap<String, OpenAIImageModel>,
    http: reqwest::Client,
    base_url: String,
    // Secret: excluded from Debug and from every log/error path.
    api_key: String,
    sink: Arc<dyn ImageSink>,
}

impl std::fmt::Debug for OpenAIImagesProvider {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OpenAIImagesProvider")
            .field("models", &self.models.keys().collect::<Vec<_>>())
            .field("base_url", &self.base_url)
            .field("api_key", &"<redacted>")
            .finish_non_exhaustive()
    }
}

impl OpenAIImagesProvider {
    /// Builds the provider. Fails when the HTTP client cannot be created
    /// (e.g. TLS backend unavailable) — before any network activity.
    pub fn new(config: OpenAIImagesConfig, sink: Arc<dyn ImageSink>) -> Result<Self, String> {
        let http = reqwest::Client::builder()
            .timeout(config.timeout)
            // Connect 阶段单独限时（严格小于整体超时，否则整体超时先触发，
            // 错误退化为 Request/TimedOut）：Windows 上对无监听端口的
            // connect 不是立即 RST 拒绝，而是静默丢包直到超时——那样的
            // 错误分类是请求超时而非连接错误，会被误判为“可能已送达”。
            // 独立的 connect_timeout 保证连接阶段失败（拒绝/超时）始终带
            // Connect 语义（is_connect），请求确定未送达，可安全重试。
            .connect_timeout(config.timeout / 2)
            // Loopback endpoints (self-hosted gateways, test servers) must
            // never be routed through an ambient system proxy: on hosts with
            // a system-wide proxy, reqwest's macOS proxy discovery would
            // otherwise intercept 127.0.0.1 requests and time out.
            .no_proxy()
            .build()
            .map_err(|err| format!("failed to build HTTP client for the images adapter: {err}"))?;
        let models: BTreeMap<String, OpenAIImageModel> = config
            .models
            .into_iter()
            .map(|model| (model.model_id.clone(), model))
            .collect();
        Ok(Self {
            models,
            http,
            base_url: config.base_url,
            api_key: config.api_key,
            sink,
        })
    }
}

/// Extracts `error.message` from an OpenAI-style error body, falling back to
/// the raw body (truncated).
fn extract_error_message(body: &str) -> String {
    let from_json = serde_json::from_str::<Value>(body).ok().and_then(|value| {
        value
            .get("error")
            .and_then(|error| error.get("message"))
            .and_then(Value::as_str)
            .map(str::to_string)
    });
    from_json.unwrap_or_else(|| body.to_string())
}

/// Truncates an error message to keep task records bounded.
fn truncate(message: String) -> String {
    if message.chars().count() <= MAX_ERROR_MESSAGE_CHARS {
        message
    } else {
        let mut cut: String = message.chars().take(MAX_ERROR_MESSAGE_CHARS).collect();
        cut.push('…');
        cut
    }
}

/// Maps the `output_format` extension parameter to a MIME type. The Images
/// API defaults to PNG; dall-e models only produce PNG.
fn mime_from_params(params: &BTreeMap<String, Value>) -> String {
    match params.get("output_format").and_then(Value::as_str) {
        Some("jpeg") => "image/jpeg".into(),
        Some("webp") => "image/webp".into(),
        _ => "image/png".into(),
    }
}

/// Validates provider extension parameters locally, before any network
/// activity. Unknown keys are rejected so typos fail fast instead of being
/// silently ignored by the provider.
fn validate_provider_params(params: &BTreeMap<String, Value>) -> Result<(), ValidationError> {
    fn check(name: &str, value: &Value) -> Result<(), String> {
        match name {
            "quality" | "style" | "background" | "moderation" | "user" => {
                if value.is_string() {
                    Ok(())
                } else {
                    Err(format!("must be a string, got {value}"))
                }
            }
            "output_format" => match value.as_str() {
                Some("png" | "jpeg" | "webp") => Ok(()),
                other => Err(format!("must be png/jpeg/webp, got {other:?}")),
            },
            "output_compression" => match value.as_i64() {
                Some(level) if (0..=100).contains(&level) => Ok(()),
                Some(level) => Err(format!("must be within 0..=100, got {level}")),
                None => Err(format!("must be an integer, got {value}")),
            },
            other => Err(format!(
                "unknown parameter '{other}' for the OpenAI images adapter"
            )),
        }
    }

    for (name, value) in params {
        check(name, value).map_err(|reason| ValidationError::ExtensionParameter {
            name: name.clone(),
            reason,
        })?;
    }
    Ok(())
}

/// Resolves the OpenAI `size` from the request parameters. Explicit
/// `resolution` wins; an `aspect_ratio` is mapped through
/// [`RATIO_TO_SIZE`]; conflicting declarations are rejected locally.
fn resolve_size(image: &ImageParameters) -> Result<Option<String>, ValidationError> {
    let mapped = image
        .aspect_ratio
        .as_ref()
        .map(|ratio| {
            RATIO_TO_SIZE
                .iter()
                .find(|(declared, _)| declared == ratio)
                .map(|(_, size)| size.to_string())
                .ok_or_else(|| {
                    ValidationError::Constraint(format!(
                        "aspect ratio '{ratio}' has no OpenAI size mapping; \
                         pass resolution with an explicit size instead"
                    ))
                })
        })
        .transpose()?;
    match (&mapped, &image.resolution) {
        (Some(mapped), Some(resolution)) if mapped != resolution => {
            Err(ValidationError::Constraint(format!(
                "aspect ratio maps to size '{mapped}' which conflicts with resolution '{resolution}'"
            )))
        }
        _ => Ok(image.resolution.clone().or(mapped)),
    }
}

/// Cap for a provider HTTP response body: base64 images for up to 10 outputs
/// can be large, but a misbehaving endpoint must not stream forever.
const MAX_RESPONSE_BYTES: usize = 64 * 1024 * 1024;

/// Stream a response body with a hard byte ceiling.
async fn read_body_capped(mut response: reqwest::Response, cap: usize) -> Result<Vec<u8>, String> {
    if let Some(len) = response.content_length() {
        if len as usize > cap {
            return Err(format!(
                "response body too large ({} MB > {} MB limit)",
                len / 1024 / 1024,
                cap / 1024 / 1024
            ));
        }
    }
    let mut body = Vec::new();
    while let Some(chunk) = response.chunk().await.map_err(|e| e.to_string())? {
        if body.len() + chunk.len() > cap {
            return Err(format!(
                "response body exceeds {} MB limit",
                cap / 1024 / 1024
            ));
        }
        body.extend_from_slice(&chunk);
    }
    Ok(body)
}

#[async_trait]
impl GenerationProvider for OpenAIImagesProvider {
    fn id(&self) -> &str {
        "openai-images"
    }

    fn descriptor(&self, model_id: &str) -> Option<ModelDescriptor> {
        self.models
            .get(model_id)
            .map(|model| model.descriptor.clone())
    }

    fn default_model(&self) -> Option<String> {
        if self.models.len() == 1 {
            self.models.keys().next().cloned()
        } else {
            None
        }
    }

    fn model_ids(&self) -> Vec<String> {
        self.models.keys().cloned().collect()
    }

    async fn submit(
        &self,
        request: &GenerationRequest,
        client_request_id: &str,
    ) -> Result<SubmitOutcome, GenerationError> {
        let Some(model) = self.models.get(&request.model_id) else {
            return Err(GenerationError::InvalidRequest(
                ValidationError::UnknownModel {
                    model_id: request.model_id.clone(),
                },
            ));
        };

        // Never trust the caller: re-validate against the declared
        // descriptor (also rejects non-empty inputs, which the generations
        // endpoint does not accept — descriptor declares max_input_images 0).
        let request = request
            .clone()
            .try_new(&model.descriptor)
            .map_err(GenerationError::from)?;
        let RequestParameters::Image { image } = &request.parameters else {
            return Err(rejected(
                "the OpenAI images adapter only serves image generation requests",
            ));
        };

        // Local pre-flight checks, all before any network activity.
        let prompt_chars = request.prompt.chars().count();
        if prompt_chars > model.max_prompt_chars {
            return Err(GenerationError::InvalidRequest(
                ValidationError::Constraint(format!(
                    "prompt length {prompt_chars} exceeds the declared maximum {} for model '{}'",
                    model.max_prompt_chars, request.model_id
                )),
            ));
        }
        validate_provider_params(&request.provider_params).map_err(GenerationError::from)?;
        let size = resolve_size(image).map_err(GenerationError::from)?;

        let mut body = json!({
            "model": request.model_id,
            "prompt": request.prompt,
            "n": image.count.max(1),
        });
        if let Some(size) = size {
            body["size"] = json!(size);
        }
        if model.sends_response_format {
            body["response_format"] = json!("b64_json");
        }
        for (name, value) in &request.provider_params {
            body[name.as_str()] = value.clone();
        }

        // The Images API has no idempotency mechanism; the descriptor
        // declares supports_idempotent_submit=false, so the client request
        // id is intentionally NOT forwarded. The caller keeps it in its
        // SubmittedRequestRecord for correlation and audit.
        let _ = client_request_id;

        let url = format!("{}/images/generations", self.base_url.trim_end_matches('/'));
        let response = match self
            .http
            .post(&url)
            .bearer_auth(&self.api_key)
            .json(&body)
            .send()
            .await
        {
            Ok(response) => response,
            Err(err) if err.is_connect() => {
                // Connection never established: the request was definitely
                // not delivered, so retrying cannot create a second task.
                return Err(GenerationError::ProviderUnavailable {
                    message: truncate(format!("connection to the images endpoint failed: {err}")),
                });
            }
            Err(err) => {
                // Timeout or mid-flight failure: the provider may have
                // accepted and billed the request. Keep the outcome
                // ambiguous instead of reporting a retryable failure.
                return Ok(SubmitOutcome::Unknown(submission_unknown(truncate(
                    format!("images request outcome is uncertain after transport failure: {err}"),
                ))));
            }
        };

        let status = response.status();
        if !status.is_success() {
            let body_bytes = read_body_capped(response, 1024 * 1024)
                .await
                .unwrap_or_default();
            let body_text = String::from_utf8_lossy(&body_bytes);
            let message = truncate(extract_error_message(&body_text));
            // Rate limits and outages are transient; other client errors are
            // definitive rejections of a well-formed request.
            return if status.as_u16() == 429 || status.is_server_error() {
                Err(GenerationError::ProviderUnavailable { message })
            } else {
                Err(GenerationError::ProviderRejected { message })
            };
        }

        let body_bytes = read_body_capped(response, MAX_RESPONSE_BYTES)
            .await
            .map_err(|err| {
                // The HTTP answer completed, so the generation succeeded
                // server-side; a retry would be a second paid task.
                GenerationError::ProviderRejected {
                    message: truncate(format!(
                        "response body could not be read after a successful status: {err}"
                    )),
                }
            })?;
        let body_text = String::from_utf8_lossy(&body_bytes);
        let payload: Value =
            serde_json::from_str(&body_text).map_err(|err| GenerationError::ProviderRejected {
                message: truncate(format!("malformed success response: {err}")),
            })?;

        let data = payload
            .get("data")
            .and_then(Value::as_array)
            .ok_or_else(|| rejected("malformed success response: missing 'data' array"))?;
        if data.is_empty() {
            return Err(rejected("provider returned an empty 'data' array"));
        }

        let mime_type = mime_from_params(&request.provider_params);
        let mut outputs: Vec<GenerationOutput> = Vec::with_capacity(data.len());
        let mut revised_prompt: Option<String> = None;

        for item in data {
            if revised_prompt.is_none() {
                if let Some(prompt) = item
                    .get("revised_prompt")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|prompt| !prompt.is_empty())
                {
                    revised_prompt = Some(prompt.to_string());
                }
            }
            let encoded = item
                .get("b64_json")
                .and_then(Value::as_str)
                .ok_or_else(|| rejected("data item is missing 'b64_json'"))?;
            let bytes = base64::engine::general_purpose::STANDARD
                .decode(encoded)
                .map_err(|err| rejected(format!("b64_json payload is not valid base64: {err}")))?;
            let byte_size = bytes.len() as u64;
            let asset_id = self.sink.persist(bytes, &mime_type).await.map_err(|err| {
                // Not ProviderUnavailable: the generation succeeded and the
                // correct recovery is storage-side, never a resubmit.
                GenerationError::ProviderRejected {
                    message: truncate(format!(
                        "generated image could not be persisted by the host asset sink; \
                         the generation itself succeeded and must not be silently retried: {err}"
                    )),
                }
            })?;
            outputs.push(GenerationOutput::Media {
                media: MediaRef::stored(asset_id, MediaKind::Image, mime_type.clone(), byte_size),
            });
        }

        // Order: the provider-side revised prompt accompanies the media, so
        // it is emitted as the leading text fragment.
        if let Some(text) = revised_prompt {
            outputs.insert(0, GenerationOutput::Text { text });
        }

        tracing::debug!(
            model = %request.model_id,
            outputs = outputs.len(),
            "openai images generation completed"
        );
        Ok(SubmitOutcome::Immediate { outputs })
    }

    async fn status(
        &self,
        handle: &crate::provider::ProviderTaskHandle,
    ) -> Result<ProviderObservation, GenerationError> {
        // Synchronous API: no remote task registry exists, so any handle is
        // unknown. Callers only hold handles from other providers or stale
        // records.
        Err(GenerationError::UnknownTask {
            handle: handle.0.clone(),
        })
    }

    async fn result(
        &self,
        handle: &crate::provider::ProviderTaskHandle,
    ) -> Result<Vec<GenerationOutput>, GenerationError> {
        Err(GenerationError::UnknownTask {
            handle: handle.0.clone(),
        })
    }

    async fn cancel(
        &self,
        handle: &crate::provider::ProviderTaskHandle,
    ) -> Result<CancelOutcome, GenerationError> {
        // Nothing is running remotely: a synchronous answer has already
        // finished (and billed) before the caller could hold a handle.
        // Unsupported is the protocol's explicit, non-error answer.
        let _ = handle;
        Ok(CancelOutcome::Unsupported)
    }
}

#[cfg(test)]
mod secret_tests {
    use super::*;

    // OpenAIImagesConfig must never leak the api key through Debug
    // (regression: a derived Debug printed the bearer token verbatim).
    #[test]
    fn config_debug_is_redacted() {
        let config = OpenAIImagesConfig::new(
            "sk-live-secret-value",
            vec![OpenAIImageModel::gpt_image_1()],
        );
        let rendered = format!("{config:?}");
        assert!(rendered.contains("<redacted>"), "debug output: {rendered}");
        assert!(!rendered.contains("sk-live-secret-value"));
    }
}
