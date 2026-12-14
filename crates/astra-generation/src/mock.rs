//! Scriptable mock provider for protocol contract tests.
//!
//! The mock encodes the semantics every adapter must honor: deterministic
//! re-validation before submit, ambiguous submissions on dropped answers,
//! idempotent query-by-client-request-id recovery, ordered results, the three
//! cancel outcomes, and no fabricated progress.
//!
//! Real vendor compatibility is explicitly out of scope: passing the mock
//! contract tests says nothing about any real gateway.

use std::collections::BTreeMap;
use std::sync::Mutex;

use astra_model::capability::OperationConstraints;
use async_trait::async_trait;

use crate::error::{submission_unknown, GenerationError};
use crate::media::{GenerationOutput, MediaRef};
use crate::provider::{
    CancelOutcome, GenerationProvider, ProviderObservation, ProviderTaskHandle, SubmitOutcome,
    TaskPhase,
};
use crate::request::{GenerationRequest, RequestParameters};

/// Scriptable, thread-safe mock provider for contract tests.
#[derive(Debug)]
pub struct MockProvider {
    model_id: String,
    descriptor: astra_model::capability::ModelDescriptor,
    state: Mutex<MockState>,
    /// When true, `submit` registers the task provider-side but returns
    /// `Unknown`, simulating a lost answer after acceptance.
    fail_submit_with_unknown: bool,
}

#[derive(Debug, Default)]
struct MockState {
    /// Tasks keyed by remote handle.
    tasks: BTreeMap<String, MockTask>,
    /// Client request id → remote handle, used for idempotent recovery.
    by_client_id: BTreeMap<String, String>,
    next_id: u32,
}

#[derive(Debug, Clone)]
struct MockTask {
    phase: TaskPhase,
    outputs: Vec<GenerationOutput>,
    supports_cancel: bool,
}

impl MockProvider {
    /// Creates a mock serving a single model with an image generation
    /// operation declared under the given constraints.
    pub fn new(model_id: impl Into<String>, constraints: OperationConstraints) -> Self {
        let model_id = model_id.into();
        let descriptor = astra_model::capability::descriptor_with_operation(
            model_id.clone(),
            astra_model::capability::image_generation_operation(constraints.clone()),
        );
        Self {
            model_id,
            descriptor,
            state: Mutex::new(MockState::default()),
            fail_submit_with_unknown: false,
        }
    }

    /// Switches the declared operation to video generation (remote task).
    pub fn with_video_operation(mut self, constraints: OperationConstraints) -> Self {
        self.descriptor = astra_model::capability::descriptor_with_operation(
            self.model_id.clone(),
            astra_model::capability::video_generation_operation(constraints),
        );
        self
    }

    /// Makes subsequent submits return `Unknown` after registering the task.
    pub fn fail_submit_with_unknown(mut self, yes: bool) -> Self {
        self.fail_submit_with_unknown = yes;
        self
    }

    /// Simulates provider-side progress: moves a task to `Running`.
    pub fn start_task(&self, handle: &str) {
        self.lock()
            .tasks
            .get_mut(handle)
            .expect("known handle")
            .phase = TaskPhase::Running;
    }

    /// Simulates provider-side completion with the given outputs.
    pub fn complete_task(&self, handle: &str, outputs: Vec<GenerationOutput>) {
        let mut state = self.lock();
        let task = state.tasks.get_mut(handle).expect("known handle");
        task.phase = TaskPhase::Completed;
        task.outputs = outputs;
    }

    /// Simulates a provider-side terminal failure.
    pub fn fail_task(&self, handle: &str) {
        self.lock()
            .tasks
            .get_mut(handle)
            .expect("known handle")
            .phase = TaskPhase::Failed;
    }

    /// Simulates the provider confirming a previously *requested* cancel.
    pub fn confirm_cancel(&self, handle: &str) {
        self.lock()
            .tasks
            .get_mut(handle)
            .expect("known handle")
            .phase = TaskPhase::Cancelled;
    }

    /// Simulates retention expiry: the provider forgets the task.
    pub fn forget_task(&self, handle: &str) {
        self.lock().tasks.remove(handle);
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, MockState> {
        self.state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

#[async_trait]
impl GenerationProvider for MockProvider {
    fn id(&self) -> &str {
        "mock"
    }

    fn descriptor(&self, model_id: &str) -> Option<astra_model::capability::ModelDescriptor> {
        (model_id == self.model_id).then(|| self.descriptor.clone())
    }

    fn default_model(&self) -> Option<String> {
        Some(self.model_id.clone())
    }

    fn model_ids(&self) -> Vec<String> {
        vec![self.model_id.clone()]
    }

    async fn submit(
        &self,
        request: &GenerationRequest,
        client_request_id: &str,
    ) -> Result<SubmitOutcome, GenerationError> {
        // Re-validate like real adapters should: never trust the caller.
        let request = request
            .clone()
            .try_new(&self.descriptor)
            .map_err(GenerationError::from)?;

        let mut state = self.lock();
        // Idempotent replay: same client id → same task, never double-billed.
        if let Some(existing) = state.by_client_id.get(client_request_id) {
            return Ok(SubmitOutcome::Accepted {
                handle: ProviderTaskHandle(existing.clone()),
            });
        }

        state.next_id += 1;
        let handle = format!("mock-job-{}", state.next_id);
        let count = match &request.parameters {
            RequestParameters::Image { image } => image.count,
            RequestParameters::Video { .. } => 1,
        };
        let outputs: Vec<GenerationOutput> = (0..count)
            .map(|i| GenerationOutput::Media {
                media: MediaRef::temporary_image(
                    format!("{handle}-asset-{i}"),
                    format!("https://mock.invalid/{handle}/{i}?signature=secret"),
                    "image/png",
                    2048,
                    Some(1024),
                    Some(1024),
                ),
            })
            .collect();
        let supports_cancel = self
            .descriptor
            .operations
            .iter()
            .any(|op| op.constraints.supports_cancel);
        state.tasks.insert(
            handle.clone(),
            MockTask {
                phase: TaskPhase::Queued,
                outputs,
                supports_cancel,
            },
        );
        state
            .by_client_id
            .insert(client_request_id.to_string(), handle.clone());

        if self.fail_submit_with_unknown {
            // The task exists provider-side, but the answer was lost.
            return Ok(SubmitOutcome::Unknown(submission_unknown(
                "connection dropped after provider accepted the request",
            )));
        }
        Ok(SubmitOutcome::Accepted {
            handle: ProviderTaskHandle(handle),
        })
    }

    async fn status(
        &self,
        handle: &ProviderTaskHandle,
    ) -> Result<ProviderObservation, GenerationError> {
        let state = self.lock();
        let Some(task) = state.tasks.get(&handle.0) else {
            return Err(GenerationError::UnknownTask {
                handle: handle.0.clone(),
            });
        };
        Ok(ProviderObservation {
            phase: task.phase,
            failure_message: (task.phase == TaskPhase::Failed).then(|| "mock failure".to_string()),
        })
    }

    async fn result(
        &self,
        handle: &ProviderTaskHandle,
    ) -> Result<Vec<GenerationOutput>, GenerationError> {
        let state = self.lock();
        let Some(task) = state.tasks.get(&handle.0) else {
            return Err(GenerationError::UnknownTask {
                handle: handle.0.clone(),
            });
        };
        match task.phase {
            TaskPhase::Completed => Ok(task.outputs.clone()),
            _ => Err(GenerationError::ProviderRejected {
                message: format!("task {} is not completed yet", handle.0),
            }),
        }
    }

    async fn cancel(&self, handle: &ProviderTaskHandle) -> Result<CancelOutcome, GenerationError> {
        let mut state = self.lock();
        let Some(task) = state.tasks.get_mut(&handle.0) else {
            return Err(GenerationError::UnknownTask {
                handle: handle.0.clone(),
            });
        };
        if !task.supports_cancel {
            return Ok(CancelOutcome::Unsupported);
        }
        match task.phase {
            TaskPhase::Completed | TaskPhase::Failed | TaskPhase::Cancelled => {
                Err(GenerationError::CancelRejected {
                    message: format!("task {} already terminal", handle.0),
                })
            }
            TaskPhase::Queued => {
                task.phase = TaskPhase::Cancelled;
                Ok(CancelOutcome::Confirmed)
            }
            TaskPhase::Running => Ok(CancelOutcome::Requested),
            TaskPhase::NotFound => unreachable!("removed tasks are not in the map"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::error::ValidationError;
    use crate::media::MediaKind;
    use crate::request::{ImageParameters, VideoParameters};
    use astra_model::capability::OperationKind;

    fn image_constraints() -> OperationConstraints {
        OperationConstraints {
            max_input_images: Some(2),
            max_input_image_bytes: Some(4096),
            max_output_images: Some(4),
            aspect_ratios: Some(vec!["1:1".into()]),
            supports_cancel: true,
            supports_idempotent_submit: true,
            supports_query_by_client_id: true,
            ..Default::default()
        }
    }

    fn image_request() -> GenerationRequest {
        GenerationRequest {
            model_id: "mock-image".into(),
            operation: OperationKind::ImageGeneration,
            prompt: "test prompt".into(),
            inputs: vec![],
            parameters: RequestParameters::Image {
                image: ImageParameters {
                    count: 2,
                    aspect_ratio: Some("1:1".into()),
                    resolution: None,
                },
            },
            provider_params: BTreeMap::new(),
        }
    }

    fn video_request() -> GenerationRequest {
        GenerationRequest {
            model_id: "mock-video".into(),
            operation: OperationKind::VideoGeneration,
            prompt: "test prompt".into(),
            inputs: vec![],
            parameters: RequestParameters::Video {
                video: VideoParameters {
                    duration_secs: 4,
                    aspect_ratio: None,
                    resolution: None,
                },
            },
            provider_params: BTreeMap::new(),
        }
    }

    #[tokio::test]
    async fn submit_accepts_and_result_preserves_order() {
        let provider = MockProvider::new("mock-image", image_constraints());
        let outcome = provider
            .submit(&image_request(), "cr-1")
            .await
            .expect("submit");
        let SubmitOutcome::Accepted { handle } = outcome else {
            panic!("expected accepted");
        };
        provider.complete_task(
            &handle.0,
            vec![
                GenerationOutput::Text {
                    text: "caption".into(),
                },
                GenerationOutput::Media {
                    media: MediaRef::stored("a1", MediaKind::Image, "image/png", 1),
                },
            ],
        );
        let observation = provider.status(&handle).await.expect("status");
        assert_eq!(observation.phase, TaskPhase::Completed);
        let outputs = provider.result(&handle).await.expect("result");
        assert_eq!(outputs.len(), 2);
        assert_eq!(
            outputs[0],
            GenerationOutput::Text {
                text: "caption".into()
            }
        );
    }

    #[tokio::test]
    async fn unknown_submit_is_recoverable_by_client_request_id() {
        let provider =
            MockProvider::new("mock-image", image_constraints()).fail_submit_with_unknown(true);
        let outcome = provider
            .submit(&image_request(), "cr-42")
            .await
            .expect("submit");
        let SubmitOutcome::Unknown(unknown) = outcome else {
            panic!("expected unknown submission");
        };
        assert!(!unknown.reason.is_empty());

        // Recovery: same client id returns the original handle, never a
        // second (double-billed) task.
        let outcome = provider
            .submit(&image_request(), "cr-42")
            .await
            .expect("resubmit");
        let SubmitOutcome::Accepted { handle } = outcome else {
            panic!("expected recovery via client id");
        };
        assert_eq!(handle.0, "mock-job-1");
    }

    #[tokio::test]
    async fn invalid_request_is_rejected_without_provider_side_effects() {
        let provider = MockProvider::new("mock-image", image_constraints());
        let mut request = image_request();
        request.prompt = String::new();
        let err = provider.submit(&request, "cr-x").await.unwrap_err();
        assert!(matches!(
            err,
            GenerationError::InvalidRequest(ValidationError::Constraint(_))
        ));
        // Validation-only failure must not leave any provider-side task.
        let status = provider
            .status(&ProviderTaskHandle("mock-job-1".into()))
            .await;
        assert!(matches!(status, Err(GenerationError::UnknownTask { .. })));
    }

    #[tokio::test]
    async fn cancel_outcomes_follow_task_phase() {
        let provider = MockProvider::new("mock-image", image_constraints());

        // Queued → cancel confirmed.
        let SubmitOutcome::Accepted { handle } = provider
            .submit(&image_request(), "cr-1")
            .await
            .expect("submit")
        else {
            panic!("expected accepted");
        };
        assert_eq!(
            provider.cancel(&handle).await.expect("cancel"),
            CancelOutcome::Confirmed
        );

        // Running → cancel merely requested; stays running until confirmed.
        let SubmitOutcome::Accepted { handle } = provider
            .submit(&image_request(), "cr-2")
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
        let observation = provider.status(&handle).await.expect("status");
        assert_eq!(observation.phase, TaskPhase::Running);
        provider.confirm_cancel(&handle.0);
        let observation = provider.status(&handle).await.expect("status");
        assert_eq!(observation.phase, TaskPhase::Cancelled);

        // Unsupported when the descriptor says so.
        let mut constraints = image_constraints();
        constraints.supports_cancel = false;
        let provider = MockProvider::new("mock-image", constraints);
        let SubmitOutcome::Accepted { handle } = provider
            .submit(&image_request(), "cr-3")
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
    async fn result_before_completion_is_rejected() {
        let provider = MockProvider::new("mock-image", image_constraints());
        let SubmitOutcome::Accepted { handle } = provider
            .submit(&image_request(), "cr-1")
            .await
            .expect("submit")
        else {
            panic!("expected accepted");
        };
        let err = provider.result(&handle).await.unwrap_err();
        assert!(matches!(err, GenerationError::ProviderRejected { .. }));
        let err = provider
            .status(&ProviderTaskHandle("nope".into()))
            .await
            .unwrap_err();
        assert!(matches!(err, GenerationError::UnknownTask { .. }));
    }

    #[tokio::test]
    async fn video_operation_submits_remote_task_with_single_output() {
        let provider = MockProvider::new("mock-video", image_constraints()).with_video_operation(
            OperationConstraints {
                max_output_videos: Some(1),
                video_durations_secs: Some(vec![4, 8]),
                supports_cancel: true,
                ..Default::default()
            },
        );
        let outcome = provider
            .submit(&video_request(), "cr-v1")
            .await
            .expect("submit");
        let SubmitOutcome::Accepted { handle } = outcome else {
            panic!("expected accepted");
        };
        provider.complete_task(
            &handle.0,
            vec![GenerationOutput::Media {
                media: MediaRef::temporary_video(
                    "v-1",
                    "https://mock.invalid/v",
                    "video/mp4",
                    9999,
                    Some(1920),
                    Some(1080),
                    Some(4000),
                ),
            }],
        );
        let outputs = provider.result(&handle).await.expect("result");
        assert_eq!(outputs.len(), 1);
        let GenerationOutput::Media { media } = &outputs[0] else {
            panic!("expected media output");
        };
        assert_eq!(media.kind, MediaKind::Video);
        assert!(media.needs_download());
    }

    #[test]
    fn media_debug_never_leaks_signed_urls() {
        let media = MediaRef::temporary_image(
            "a",
            "https://mock.invalid/x?signature=secret",
            "image/png",
            1,
            None,
            None,
        );
        assert!(!format!("{media:?}").contains("secret"));
        assert!(!media.debug_safe().contains("secret"));
    }
}
