//! Integration contract tests for the generation protocol, exercised through
//! the public crate API with the shared [`MockProvider`].
//!
//! These tests verify the semantics a TaskManager adapter will rely on:
//! ordered results, explicit submit/cancel outcomes, idempotent recovery, and
//! no provider-side side effects for invalid requests. Mock tests say nothing
//! about real vendor compatibility.

use std::collections::BTreeMap;

use astra_generation::error::{GenerationError, ValidationError};
use astra_generation::media::{GenerationOutput, MediaKind, MediaRef};
use astra_generation::mock::MockProvider;
use astra_generation::provider::{
    CancelOutcome, GenerationProvider, ProviderTaskHandle, SubmitOutcome, TaskPhase,
};
use astra_generation::request::{
    GenerationRequest, ImageParameters, RequestParameters, VideoParameters,
};
use astra_model::capability::{OperationConstraints, OperationKind};

fn image_constraints() -> OperationConstraints {
    OperationConstraints {
        max_input_images: Some(2),
        max_input_image_bytes: Some(4096),
        max_output_images: Some(4),
        aspect_ratios: Some(vec!["1:1".into(), "16:9".into()]),
        supports_cancel: true,
        supports_idempotent_submit: true,
        supports_query_by_client_id: true,
        ..Default::default()
    }
}

fn image_request(model_id: &str) -> GenerationRequest {
    GenerationRequest {
        model_id: model_id.into(),
        operation: OperationKind::ImageGeneration,
        prompt: "a green field under a blue sky".into(),
        inputs: vec![],
        parameters: RequestParameters::Image {
            image: ImageParameters {
                count: 3,
                aspect_ratio: Some("16:9".into()),
                resolution: None,
            },
        },
        provider_params: BTreeMap::new(),
    }
}

#[tokio::test]
async fn full_lifecycle_submit_status_result_preserves_provider_order() {
    let provider = MockProvider::new("mock-image", image_constraints());
    let outcome = provider
        .submit(&image_request("mock-image"), "client-1")
        .await
        .expect("submit");
    let SubmitOutcome::Accepted { handle } = outcome else {
        panic!("expected accepted outcome");
    };

    // Queued → Running → Completed, no fabricated progress in between.
    let observation = provider.status(&handle).await.expect("status");
    assert_eq!(observation.phase, TaskPhase::Queued);
    provider.start_task(&handle.0);
    let observation = provider.status(&handle).await.expect("status");
    assert_eq!(observation.phase, TaskPhase::Running);

    provider.complete_task(
        &handle.0,
        vec![
            GenerationOutput::Media {
                media: MediaRef::temporary_image(
                    "asset-0",
                    "https://mock.invalid/0?sig=secret",
                    "image/png",
                    10,
                    Some(16),
                    Some(9),
                ),
            },
            GenerationOutput::Text {
                text: "middle caption".into(),
            },
            GenerationOutput::Media {
                media: MediaRef::temporary_image(
                    "asset-2",
                    "https://mock.invalid/2?sig=secret",
                    "image/png",
                    12,
                    Some(16),
                    Some(9),
                ),
            },
        ],
    );

    let outputs = provider.result(&handle).await.expect("result");
    assert_eq!(outputs.len(), 3);
    assert_eq!(outputs[0].kind(), astra_generation::OutputKind::Media);
    assert_eq!(outputs[1].kind(), astra_generation::OutputKind::Text);
    assert_eq!(outputs[2].kind(), astra_generation::OutputKind::Media);
    // Text fragment position is preserved, not hoisted to the front.
    let GenerationOutput::Text { text } = &outputs[1] else {
        panic!("expected text in the middle");
    };
    assert_eq!(text, "middle caption");
}

#[tokio::test]
async fn ambiguous_submission_recovers_without_double_submit() {
    let provider =
        MockProvider::new("mock-image", image_constraints()).fail_submit_with_unknown(true);
    let request = image_request("mock-image");

    let outcome = provider.submit(&request, "client-7").await.expect("submit");
    let SubmitOutcome::Unknown(unknown) = outcome else {
        panic!("expected unknown submission outcome");
    };
    // The unknown outcome must be distinguishable from a rejection.
    assert!(!unknown.reason.is_empty());

    // Recovery path: same client request id returns the original task.
    let outcome = provider
        .submit(&request, "client-7")
        .await
        .expect("recover");
    let SubmitOutcome::Accepted { handle } = outcome else {
        panic!("expected idempotent recovery");
    };
    assert_eq!(handle.0, "mock-job-1");
}

#[tokio::test]
async fn invalid_requests_fail_validation_before_any_task_exists() {
    let provider = MockProvider::new("mock-image", image_constraints());

    // Unknown operation for this model.
    let mut request = image_request("mock-image");
    request.operation = OperationKind::VideoGeneration;
    assert!(matches!(
        provider.submit(&request, "c1").await,
        Err(GenerationError::InvalidRequest(
            ValidationError::UnsupportedOperation { .. }
        ))
    ));

    // Parameter outside the declared aspect-ratio set.
    let mut request = image_request("mock-image");
    if let RequestParameters::Image { image } = &mut request.parameters {
        image.aspect_ratio = Some("21:9".into());
    }
    assert!(matches!(
        provider.submit(&request, "c2").await,
        Err(GenerationError::InvalidRequest(
            ValidationError::Constraint(_)
        ))
    ));

    // No task was ever created provider-side.
    let status = provider
        .status(&ProviderTaskHandle("mock-job-1".into()))
        .await;
    assert!(matches!(status, Err(GenerationError::UnknownTask { .. })));
}

#[tokio::test]
async fn cancel_semantics_are_explicit_per_phase() {
    let provider = MockProvider::new("mock-image", image_constraints());

    // Queued task: cancel confirmed.
    let SubmitOutcome::Accepted { handle } = provider
        .submit(&image_request("mock-image"), "c-queued")
        .await
        .expect("submit")
    else {
        panic!("expected accepted");
    };
    assert_eq!(
        provider.cancel(&handle).await.expect("cancel"),
        CancelOutcome::Confirmed
    );
    // Terminal: provider reports Cancelled, not Failed.
    let observation = provider.status(&handle).await.expect("status");
    assert_eq!(observation.phase, TaskPhase::Cancelled);

    // Running task: cancel only requested until provider confirms.
    let SubmitOutcome::Accepted { handle } = provider
        .submit(&image_request("mock-image"), "c-running")
        .await
        .expect("submit")
    else {
        panic!("expected accepted");
    };
    provider.start_task(&handle.0);
    assert_eq!(
        provider.cancel(&handle).await.expect("cancel"),
        CancelOutcome::Requested
    );
    assert_eq!(
        provider.status(&handle).await.expect("status").phase,
        TaskPhase::Running
    );
    provider.confirm_cancel(&handle.0);
    assert_eq!(
        provider.status(&handle).await.expect("status").phase,
        TaskPhase::Cancelled
    );

    // Completed task: cancel rejected (already terminal).
    let SubmitOutcome::Accepted { handle } = provider
        .submit(&image_request("mock-image"), "c-done")
        .await
        .expect("submit")
    else {
        panic!("expected accepted");
    };
    provider.complete_task(&handle.0, vec![GenerationOutput::Text { text: "x".into() }]);
    assert!(matches!(
        provider.cancel(&handle).await,
        Err(GenerationError::CancelRejected { .. })
    ));

    // Provider without cancel support reports Unsupported, not an error.
    let mut constraints = image_constraints();
    constraints.supports_cancel = false;
    let provider = MockProvider::new("mock-image", constraints);
    let SubmitOutcome::Accepted { handle } = provider
        .submit(&image_request("mock-image"), "c-unsupported")
        .await
        .expect("submit")
    else {
        panic!("expected accepted");
    };
    assert_eq!(
        provider.cancel(&handle).await.expect("cancel"),
        CancelOutcome::Unsupported
    );
}

#[tokio::test]
async fn video_operations_declared_separately_and_remote_only() {
    let provider = MockProvider::new(
        "mock-video",
        OperationConstraints {
            max_output_videos: Some(1),
            video_durations_secs: Some(vec![4, 8]),
            supports_cancel: true,
            supports_idempotent_submit: true,
            supports_query_by_client_id: true,
            ..Default::default()
        },
    )
    .with_video_operation(OperationConstraints {
        max_output_videos: Some(1),
        video_durations_secs: Some(vec![4, 8]),
        aspect_ratios: Some(vec!["16:9".into()]),
        supports_cancel: true,
        supports_idempotent_submit: true,
        supports_query_by_client_id: true,
        ..Default::default()
    });

    let request = GenerationRequest {
        model_id: "mock-video".into(),
        operation: OperationKind::VideoGeneration,
        prompt: "waves at sunset".into(),
        inputs: vec![],
        parameters: RequestParameters::Video {
            video: VideoParameters {
                duration_secs: 4,
                aspect_ratio: Some("16:9".into()),
                resolution: None,
            },
        },
        provider_params: BTreeMap::new(),
    };
    let outcome = provider.submit(&request, "v-1").await.expect("submit");
    let SubmitOutcome::Accepted { handle } = outcome else {
        panic!("expected accepted remote task");
    };
    provider.complete_task(
        &handle.0,
        vec![GenerationOutput::Media {
            media: MediaRef::temporary_video(
                "vid-1",
                "https://mock.invalid/v?sig=secret",
                "video/mp4",
                4096,
                Some(1920),
                Some(1080),
                Some(4000),
            ),
        }],
    );
    let outputs = provider.result(&handle).await.expect("result");
    let GenerationOutput::Media { media } = &outputs[0] else {
        panic!("expected media output");
    };
    assert_eq!(media.kind, MediaKind::Video);
    assert_eq!(media.duration_ms, Some(4000));
    assert!(media.needs_download());
}

#[tokio::test]
async fn provider_extension_params_are_typed_but_adapter_checked() {
    let provider = MockProvider::new("mock-image", image_constraints());
    let mut request = image_request("mock-image");
    // Adapters own validation of extension parameters; the protocol only
    // carries them opaquely and deterministically ordered.
    request
        .provider_params
        .insert("style_hint".into(), serde_json::json!("watercolor"));
    let outcome = provider.submit(&request, "c-ext").await.expect("submit");
    assert!(outcome.is_accepted());
}

#[test]
fn descriptors_are_versioned_documents() {
    let provider = MockProvider::new("mock-image", image_constraints());
    let descriptor = provider
        .descriptor("mock-image")
        .expect("descriptor for served model");
    assert!(provider.descriptor("unknown-model").is_none());
    let json = serde_json::to_string_pretty(&descriptor).expect("serialize");
    // Versioned descriptor documents can be persisted and re-read.
    let back: astra_model::capability::ModelDescriptor =
        serde_json::from_str(&json).expect("deserialize");
    assert_eq!(back, descriptor);
}
