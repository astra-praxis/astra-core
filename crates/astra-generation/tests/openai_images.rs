//! HTTP-level mock tests for the [`OpenAIImagesProvider`] adapter.
//!
//! Everything runs against the hand-rolled local HTTP server in
//! `tests/common/mod.rs` — no real gateway is contacted. Passing these tests
//! says nothing about real OpenAI compatibility.

mod common;

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use astra_generation::error::{GenerationError, ValidationError};
use astra_generation::media::{GenerationOutput, MediaLocation};
use astra_generation::openai_images::{
    ImageSink, OpenAIImageModel, OpenAIImagesConfig, OpenAIImagesProvider,
};
use astra_generation::provider::{
    CancelOutcome, GenerationProvider, ProviderTaskHandle, SubmitOutcome,
};
use astra_generation::request::{
    GenerationRequest, ImageParameters, InputResource, RequestParameters,
};
use astra_model::capability::OperationKind;

use common::{MockOpenAIImagesServer, ScriptedResponse};

/// 1x1 transparent PNG, identical fixture to the protocol request tests.
const PNG_1X1_B64: &str =
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";

/// In-memory sink recording every persist call for assertions.
#[derive(Default)]
struct MemorySink {
    items: Mutex<Vec<(String, Vec<u8>)>>,
}

impl MemorySink {
    fn len(&self) -> usize {
        self.items.lock().expect("sink items").len()
    }

    fn item(&self, index: usize) -> (String, Vec<u8>) {
        self.items.lock().expect("sink items")[index].clone()
    }
}

#[async_trait::async_trait]
impl ImageSink for MemorySink {
    async fn persist(&self, bytes: Vec<u8>, mime_type: &str) -> Result<String, String> {
        let mut items = self.items.lock().expect("sink items");
        items.push((mime_type.to_string(), bytes));
        Ok(format!("mem-{}", items.len() - 1))
    }
}

/// Sink that always fails, for exercising post-generation storage failures.
struct FailingSink;

#[async_trait::async_trait]
impl ImageSink for FailingSink {
    async fn persist(&self, _bytes: Vec<u8>, _mime_type: &str) -> Result<String, String> {
        Err("disk full (simulated)".into())
    }
}

fn png_bytes() -> Vec<u8> {
    use base64::Engine as _;
    base64::engine::general_purpose::STANDARD
        .decode(PNG_1X1_B64)
        .expect("valid test png")
}

fn success_body(count: usize, revised_prompt: Option<&str>) -> serde_json::Value {
    let data: Vec<serde_json::Value> = (0..count)
        .map(|index| {
            let mut item = serde_json::json!({ "b64_json": PNG_1X1_B64 });
            if index == 0 {
                if let Some(prompt) = revised_prompt {
                    item["revised_prompt"] = serde_json::json!(prompt);
                }
            }
            item
        })
        .collect();
    serde_json::json!({ "created": 1_700_000_000u64, "data": data })
}

fn provider_for(server: &MockOpenAIImagesServer, sink: Arc<dyn ImageSink>) -> OpenAIImagesProvider {
    OpenAIImagesProvider::new(
        OpenAIImagesConfig::new("test-secret-key", vec![OpenAIImageModel::gpt_image_1()])
            .with_base_url(&server.base_url)
            .with_timeout(Duration::from_millis(500)),
        sink,
    )
    .expect("provider builds")
}

fn image_request(model_id: &str) -> GenerationRequest {
    GenerationRequest {
        model_id: model_id.into(),
        operation: OperationKind::ImageGeneration,
        prompt: "a quiet harbor at dawn".into(),
        inputs: vec![],
        parameters: RequestParameters::Image {
            image: ImageParameters {
                count: 2,
                aspect_ratio: None,
                resolution: Some("1024x1024".into()),
            },
        },
        provider_params: BTreeMap::new(),
    }
}

#[tokio::test]
async fn submit_success_maps_b64_to_ordered_stored_outputs() {
    let server = MockOpenAIImagesServer::start();
    let sink = Arc::new(MemorySink::default());
    let provider = provider_for(&server, sink.clone());
    server.script_success(success_body(2, Some("a serene harbor painting")));

    let outcome = provider
        .submit(&image_request("gpt-image-1"), "client-1")
        .await
        .expect("submit succeeds");
    let SubmitOutcome::Immediate { outputs } = outcome else {
        panic!("expected immediate outcome");
    };

    // Leading revised prompt text, then the media in provider order.
    assert_eq!(outputs.len(), 3);
    let GenerationOutput::Text { text } = &outputs[0] else {
        panic!("expected leading text output");
    };
    assert_eq!(text, "a serene harbor painting");

    for (index, output) in outputs.iter().skip(1).enumerate() {
        let GenerationOutput::Media { media } = output else {
            panic!("expected media output at {index}");
        };
        assert_eq!(media.kind, astra_generation::MediaKind::Image);
        assert_eq!(media.mime_type, "image/png");
        assert_eq!(media.byte_size, png_bytes().len() as u64);
        assert_eq!(media.asset_id, format!("mem-{index}"));
        // b64 payloads are persisted through the sink, never carried inline:
        // the protocol only allows a Stored location here.
        assert!(matches!(media.location, MediaLocation::Stored { .. }));
        assert!(!media.needs_download());
        assert!(
            !media.needs_download(),
            "b64 payloads are persisted, not URLs"
        );
    }

    // The sink received the exact decoded bytes.
    assert_eq!(sink.len(), 2);
    let (mime, bytes) = sink.item(0);
    assert_eq!(mime, "image/png");
    assert_eq!(bytes, png_bytes());
}

#[tokio::test]
async fn submit_sends_expected_wire_shape_and_bearer_header() {
    let server = MockOpenAIImagesServer::start();
    let provider = provider_for(&server, Arc::new(MemorySink::default()));
    server.script_success(success_body(2, None));

    provider
        .submit(&image_request("gpt-image-1"), "client-2")
        .await
        .expect("submit succeeds");

    let requests = server.requests();
    assert_eq!(requests.len(), 1);
    let request = &requests[0];
    assert_eq!(request.method, "POST");
    assert_eq!(request.path, "/v1/images/generations");
    assert_eq!(
        request.authorization.as_deref(),
        Some("Bearer test-secret-key")
    );
    assert_eq!(request.body["model"], "gpt-image-1");
    assert_eq!(request.body["prompt"], "a quiet harbor at dawn");
    assert_eq!(request.body["n"], 2);
    assert_eq!(request.body["size"], "1024x1024");
    // gpt-image-1 rejects response_format; the model declaration omits it.
    assert!(request.body.get("response_format").is_none());
}

#[tokio::test]
async fn dall_e_models_request_b64_json_response_format() {
    let server = MockOpenAIImagesServer::start();
    let provider = OpenAIImagesProvider::new(
        OpenAIImagesConfig::new("test-secret-key", vec![OpenAIImageModel::dall_e_3()])
            .with_base_url(&server.base_url)
            .with_timeout(Duration::from_millis(500)),
        Arc::new(MemorySink::default()),
    )
    .expect("provider builds");
    server.script_success(success_body(1, None));

    let mut request = image_request("dall-e-3");
    if let RequestParameters::Image { image } = &mut request.parameters {
        image.count = 1;
        image.resolution = Some("1792x1024".into());
    }
    provider
        .submit(&request, "client-3")
        .await
        .expect("submit succeeds");

    let request = &server.requests()[0];
    assert_eq!(request.body["model"], "dall-e-3");
    assert_eq!(request.body["response_format"], "b64_json");
    assert_eq!(request.body["n"], 1);
    assert_eq!(request.body["size"], "1792x1024");
}

#[tokio::test]
async fn aspect_ratio_is_mapped_to_openai_size() {
    let server = MockOpenAIImagesServer::start();
    let provider = provider_for(&server, Arc::new(MemorySink::default()));
    server.script_success(success_body(1, None));

    let mut request = image_request("gpt-image-1");
    if let RequestParameters::Image { image } = &mut request.parameters {
        image.count = 1;
        image.aspect_ratio = Some("3:2".into());
        image.resolution = None;
    }
    provider
        .submit(&request, "client-4")
        .await
        .expect("submit succeeds");

    assert_eq!(server.requests()[0].body["size"], "1536x1024");
}

#[tokio::test]
async fn invalid_provider_params_are_rejected_before_any_network_call() {
    let server = MockOpenAIImagesServer::start();
    let provider = provider_for(&server, Arc::new(MemorySink::default()));

    let mut request = image_request("gpt-image-1");
    request
        .provider_params
        .insert("temperature".into(), serde_json::json!(0.7));
    let error = provider
        .submit(&request, "client-5")
        .await
        .expect_err("unknown extension parameter must be rejected");
    assert!(matches!(
        error,
        GenerationError::InvalidRequest(ValidationError::ExtensionParameter { name, .. })
            if name == "temperature"
    ));

    // Out-of-range value for a known parameter fails locally too.
    let mut request = image_request("gpt-image-1");
    request
        .provider_params
        .insert("output_compression".into(), serde_json::json!(200));
    assert!(matches!(
        provider.submit(&request, "client-6").await,
        Err(GenerationError::InvalidRequest(
            ValidationError::ExtensionParameter { .. }
        ))
    ));

    assert!(server.requests().is_empty(), "no network call may happen");
}

#[tokio::test]
async fn oversized_prompt_is_rejected_before_any_network_call() {
    let server = MockOpenAIImagesServer::start();
    let provider = provider_for(&server, Arc::new(MemorySink::default()));

    let mut request = image_request("gpt-image-1");
    request.prompt = "x".repeat(32_001);
    assert!(matches!(
        provider.submit(&request, "client-7").await,
        Err(GenerationError::InvalidRequest(
            ValidationError::Constraint(_)
        ))
    ));
    assert!(server.requests().is_empty());
}

#[tokio::test]
async fn undeclared_model_is_unknown_without_network() {
    let server = MockOpenAIImagesServer::start();
    // Provider serves only gpt-image-1.
    let provider = provider_for(&server, Arc::new(MemorySink::default()));

    assert!(provider.descriptor("dall-e-3").is_none());
    let error = provider
        .submit(&image_request("dall-e-3"), "client-8")
        .await
        .expect_err("unknown model must be rejected");
    assert!(matches!(
        error,
        GenerationError::InvalidRequest(ValidationError::UnknownModel { .. })
    ));
    assert!(server.requests().is_empty());
}

#[tokio::test]
async fn input_images_are_rejected_by_the_declared_descriptor() {
    let server = MockOpenAIImagesServer::start();
    let provider = provider_for(&server, Arc::new(MemorySink::default()));

    // The generations endpoint takes no reference images; the descriptor
    // declares max_input_images = Some(0) and request validation enforces it.
    let mut request = image_request("gpt-image-1");
    request.inputs = vec![InputResource::AssetId {
        asset_id: "asset-9".into(),
    }];
    assert!(matches!(
        provider.submit(&request, "client-9").await,
        Err(GenerationError::InvalidRequest(
            ValidationError::Constraint(_)
        ))
    ));
    assert!(server.requests().is_empty());
}

#[tokio::test]
async fn http_error_status_maps_by_class() {
    let server = MockOpenAIImagesServer::start();
    let provider = provider_for(&server, Arc::new(MemorySink::default()));
    server.script(vec![
        ScriptedResponse::Json(
            400,
            serde_json::json!({ "error": { "message": "invalid size", "type": "invalid_request_error" } }),
        ),
        ScriptedResponse::Json(
            429,
            serde_json::json!({ "error": { "message": "rate limited" } }),
        ),
        ScriptedResponse::Json(503, serde_json::json!({ "error": { "message": "upstream down" } })),
    ]);

    // Definitive rejection: not retryable.
    let error = provider
        .submit(&image_request("gpt-image-1"), "client-10")
        .await
        .expect_err("400 must reject");
    let GenerationError::ProviderRejected { message } = &error else {
        panic!("expected ProviderRejected, got {error:?}");
    };
    assert!(message.contains("invalid size"));
    assert!(!error.is_retryable());

    // Rate limit: transient.
    let error = provider
        .submit(&image_request("gpt-image-1"), "client-11")
        .await
        .expect_err("429 must map to unavailable");
    assert!(matches!(error, GenerationError::ProviderUnavailable { .. }));
    assert!(error.is_retryable());

    // Server error: transient.
    let error = provider
        .submit(&image_request("gpt-image-1"), "client-12")
        .await
        .expect_err("503 must map to unavailable");
    assert!(matches!(error, GenerationError::ProviderUnavailable { .. }));
    assert!(error.is_retryable());
}

#[tokio::test]
async fn submit_timeout_is_unknown_not_retryable() {
    let server = MockOpenAIImagesServer::start();
    let provider = provider_for(&server, Arc::new(MemorySink::default()));
    server.script(vec![ScriptedResponse::Stall(Duration::from_secs(2))]);

    // The provider may have accepted and billed the request, so the outcome
    // must stay ambiguous instead of collapsing into a retryable failure.
    let outcome = provider
        .submit(&image_request("gpt-image-1"), "client-13")
        .await
        .expect("timeout maps to Unknown, not Err");
    let SubmitOutcome::Unknown(unknown) = outcome else {
        panic!("expected unknown outcome");
    };
    assert!(!unknown.reason.is_empty());
}

#[tokio::test]
async fn connection_refusal_is_retryable_unavailable() {
    // Start a server, learn its port, then drop it so connections are
    // refused — the request was provably never delivered.
    let base_url = {
        let server = MockOpenAIImagesServer::start();
        server.base_url.clone()
    };
    let provider = OpenAIImagesProvider::new(
        OpenAIImagesConfig::new("test-secret-key", vec![OpenAIImageModel::gpt_image_1()])
            .with_base_url(base_url)
            .with_timeout(Duration::from_millis(500)),
        Arc::new(MemorySink::default()),
    )
    .expect("provider builds");

    let error = provider
        .submit(&image_request("gpt-image-1"), "client-14")
        .await
        .expect_err("refused connection maps to ProviderUnavailable");
    assert!(matches!(error, GenerationError::ProviderUnavailable { .. }));
    assert!(error.is_retryable());
}

#[tokio::test]
async fn malformed_success_responses_are_non_retryable() {
    let server = MockOpenAIImagesServer::start();
    let provider = provider_for(&server, Arc::new(MemorySink::default()));
    server.script(vec![
        ScriptedResponse::Json(200, serde_json::json!({ "unexpected": true })),
        ScriptedResponse::Json(
            200,
            serde_json::json!({ "data": [{ "b64_json": "not base64!!" }] }),
        ),
        ScriptedResponse::Json(200, serde_json::json!({ "data": [] })),
    ]);

    // Missing data array.
    assert!(matches!(
        provider
            .submit(&image_request("gpt-image-1"), "client-15")
            .await,
        Err(GenerationError::ProviderRejected { .. })
    ));
    // Un-decodable payload.
    assert!(matches!(
        provider
            .submit(&image_request("gpt-image-1"), "client-16")
            .await,
        Err(GenerationError::ProviderRejected { .. })
    ));
    // Empty data array.
    assert!(matches!(
        provider
            .submit(&image_request("gpt-image-1"), "client-17")
            .await,
        Err(GenerationError::ProviderRejected { .. })
    ));

    // All three attempts completed at the HTTP level; a retry would be a
    // second paid task, so none of these may look retryable.
    // (ProviderRejected.is_retryable is false by protocol definition.)
}

#[tokio::test]
async fn sink_failure_after_success_is_reported_not_silently_retryable() {
    let server = MockOpenAIImagesServer::start();
    let provider = provider_for(&server, Arc::new(FailingSink));
    server.script_success(success_body(1, None));

    let error = provider
        .submit(&image_request("gpt-image-1"), "client-18")
        .await
        .expect_err("sink failure must surface");
    let GenerationError::ProviderRejected { message } = &error else {
        panic!("expected non-retryable ProviderRejected, got {error:?}");
    };
    assert!(message.contains("asset sink"));
    assert!(!error.is_retryable());
}

#[tokio::test]
async fn synchronous_api_has_no_task_semantics() {
    let server = MockOpenAIImagesServer::start();
    let provider = provider_for(&server, Arc::new(MemorySink::default()));
    let handle = ProviderTaskHandle("never-issued".into());

    // No remote task registry exists: status/result report unknown task.
    assert!(matches!(
        provider.status(&handle).await,
        Err(GenerationError::UnknownTask { .. })
    ));
    assert!(matches!(
        provider.result(&handle).await,
        Err(GenerationError::UnknownTask { .. })
    ));
    // Cancel is explicitly Unsupported, not an error: a synchronous answer
    // has already finished (and billed) before a handle could be held.
    assert_eq!(
        provider.cancel(&handle).await.expect("cancel"),
        CancelOutcome::Unsupported
    );
    assert!(
        server.requests().is_empty(),
        "task calls must not hit the wire"
    );
}

#[test]
fn debug_output_never_contains_the_api_key() {
    let provider = OpenAIImagesProvider::new(
        OpenAIImagesConfig::new("test-secret-key", vec![OpenAIImageModel::gpt_image_1()]),
        Arc::new(MemorySink::default()),
    )
    .expect("provider builds");
    let debug = format!("{provider:?}");
    assert!(!debug.contains("test-secret-key"));
}

#[test]
fn descriptor_declares_sync_non_idempotent_semantics() {
    let provider = OpenAIImagesProvider::new(
        OpenAIImagesConfig::new("test-secret-key", vec![OpenAIImageModel::gpt_image_1()]),
        Arc::new(MemorySink::default()),
    )
    .expect("provider builds");

    let descriptor = provider
        .descriptor("gpt-image-1")
        .expect("descriptor for served model");
    descriptor.validate().expect("descriptor is consistent");
    let operation = descriptor
        .operation(OperationKind::ImageGeneration)
        .expect("image generation declared");
    let constraints = &operation.constraints;
    assert_eq!(constraints.max_input_images, Some(0));
    assert!(!constraints.supports_cancel);
    assert!(!constraints.supports_idempotent_submit);
    assert!(!constraints.supports_query_by_client_id);
    assert_eq!(provider.id(), "openai-images");
}
