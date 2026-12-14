//! The `GenerationProvider` trait: submit / status / result / cancel with
//! explicit outcome semantics.
//!
//! Contract highlights (deliberate, tested by the mock contract tests):
//! - `submit` may return an inline result, a remote task handle, or leave the
//!   submission outcome *unknown* (e.g. network timeout after the provider
//!   may have accepted the request). An unknown outcome must never be
//!   collapsed into "failed" by callers: recovery is query-by-client-id when
//!   the descriptor allows it, otherwise the state stays ambiguous until an
//!   operator decides.
//! - `status` reports provider-side observation only. It never mutates task
//!   state; the TaskManager (astra-task, separate crate) adapts observations.
//! - `result` returns the ordered output collection for a terminal task.
//! - `cancel` distinguishes *confirmed* (provider stopped the task),
//!   *requested* (cancel was accepted but the task may still finish), and
//!   *unsupported*. Stopping local tracking does not stop remote billing.

use astra_model::capability::ModelDescriptor;
use async_trait::async_trait;
use serde::{Deserialize, Serialize};

use crate::error::{GenerationError, SubmissionUnknown};
use crate::media::GenerationOutput;
use crate::request::GenerationRequest;

/// Opaque provider-side task handle (e.g. a remote job id). Persisted by the
/// host as soon as it is received.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct ProviderTaskHandle(pub String);

impl std::fmt::Display for ProviderTaskHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

/// The result of a submit attempt.
#[derive(Debug, Clone, PartialEq)]
pub enum SubmitOutcome {
    /// The provider answered inline; the operation is already finished.
    Immediate {
        /// Ordered generation outputs.
        outputs: Vec<GenerationOutput>,
    },
    /// The provider accepted the task; poll `status` for progress.
    Accepted {
        /// Remote handle to poll.
        handle: ProviderTaskHandle,
    },
    /// The submission outcome is unknown (timeout or connection loss after
    /// the request may have been accepted). Callers must keep the persisted
    /// request record and resolve via client-request-id query when the
    /// descriptor supports it, or leave the state ambiguous.
    Unknown(SubmissionUnknown),
}

impl SubmitOutcome {
    /// True when the provider definitively accepted (immediately or remotely).
    pub fn is_accepted(&self) -> bool {
        matches!(
            self,
            SubmitOutcome::Immediate { .. } | SubmitOutcome::Accepted { .. }
        )
    }
}

/// Coarse provider-side task phase, as observed by `status`.
///
/// This is deliberately coarse: providers rarely expose real progress, and
/// the protocol refuses to fabricate percentages. Fine-grained states belong
/// to the TaskManager's task contract, not here.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskPhase {
    /// The provider has queued the task; nothing is running yet.
    Queued,
    /// The provider is executing the task.
    Running,
    /// The provider finished the task; `result` may be fetched.
    Completed,
    /// The provider reports the task failed terminally.
    Failed,
    /// The provider confirmed the task was cancelled.
    Cancelled,
    /// The provider cannot find the task (expired retention, wrong handle).
    NotFound,
}

/// What `status` observed for one task at one point in time.
#[derive(Debug, Clone, PartialEq)]
pub struct ProviderObservation {
    /// Coarse provider-side phase.
    pub phase: TaskPhase,
    /// Provider message for failures (or `None`). Must not contain secrets.
    pub failure_message: Option<String>,
}

impl ProviderObservation {
    /// Convenience constructor for a healthy observation.
    pub fn phase(phase: TaskPhase) -> Self {
        Self {
            phase,
            failure_message: None,
        }
    }

    /// Constructor for a failed observation with a provider message.
    pub fn failed(message: impl Into<String>) -> Self {
        Self {
            phase: TaskPhase::Failed,
            failure_message: Some(message.into()),
        }
    }

    /// True when the phase is terminal from the provider's point of view.
    pub fn is_terminal(&self) -> bool {
        matches!(
            self.phase,
            TaskPhase::Completed | TaskPhase::Failed | TaskPhase::Cancelled | TaskPhase::NotFound
        )
    }
}

/// What `cancel` achieved.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CancelOutcome {
    /// The provider confirmed the task will no longer run or bill further.
    Confirmed,
    /// The provider accepted the cancel request, but the task may still
    /// complete; keep polling status until a terminal phase.
    Requested,
    /// The provider cannot cancel this task (e.g. already running to
    /// completion). Local tracking may stop, but remote billing continues.
    Unsupported,
}

/// Adapter interface to one generation provider/model family.
///
/// Implemented by provider adapters (mock, image vendor, video vendor).
/// Adapters never write task storage and never emit task state events: they
/// only answer these four calls, and the TaskManager translates observations
/// into task states.
///
/// All methods take `&self`; adapters are expected to be shareable via
/// `Arc<dyn GenerationProvider>`.
#[async_trait]
pub trait GenerationProvider: Send + Sync {
    /// Stable identifier used in model bindings, e.g. `"mock"`.
    fn id(&self) -> &str;

    /// The capability descriptor for `model_id`, or `None` when the adapter
    /// does not serve that model. Descriptors come from versioned adapter
    /// declarations; adapters must never probe paid endpoints to discover
    /// capabilities.
    fn descriptor(&self, model_id: &str) -> Option<ModelDescriptor>;

    /// Default model id used when the caller omits `model_id` in a tool call
    /// (host configured exactly one model). `None` = the caller must name a
    /// model explicitly.
    fn default_model(&self) -> Option<String> {
        None
    }

    /// Model ids served by this adapter (used in validation errors so the
    /// model can pick a valid one instead of guessing).
    fn model_ids(&self) -> Vec<String> {
        Vec::new()
    }

    /// Submits a pre-validated request. Implementations may assume the
    /// request already passed [`GenerationRequest::try_new`], but should
    /// still validate provider extension parameters (`provider_params`)
    /// themselves.
    ///
    /// `client_request_id` is the caller's idempotency key; adapters must
    /// forward it when the declared constraints say the provider supports
    /// idempotent submission, and must not resubmit internally on timeouts.
    async fn submit(
        &self,
        request: &GenerationRequest,
        client_request_id: &str,
    ) -> Result<SubmitOutcome, GenerationError>;

    /// Observes the provider-side phase of a task. Idempotent and safe to
    /// poll repeatedly; must not create charges.
    async fn status(
        &self,
        handle: &ProviderTaskHandle,
    ) -> Result<ProviderObservation, GenerationError>;

    /// Fetches the ordered generation outputs of a completed task. Callers
    /// should only call this after a `Completed` observation; calling it for
    /// a non-terminal task is an adapter error (`UnknownTask` or rejection).
    async fn result(
        &self,
        handle: &ProviderTaskHandle,
    ) -> Result<Vec<GenerationOutput>, GenerationError>;

    /// Attempts to cancel a task. See [`CancelOutcome`] for the three
    /// possible outcomes; "unsupported" is a valid, reportable answer and
    /// not an error.
    async fn cancel(&self, handle: &ProviderTaskHandle) -> Result<CancelOutcome, GenerationError>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn observation_terminal_phases_are_exact() {
        assert!(ProviderObservation::phase(TaskPhase::Completed).is_terminal());
        assert!(ProviderObservation::failed("boom").is_terminal());
        assert!(ProviderObservation::phase(TaskPhase::NotFound).is_terminal());
        assert!(!ProviderObservation::phase(TaskPhase::Queued).is_terminal());
        assert!(!ProviderObservation::phase(TaskPhase::Running).is_terminal());
    }

    #[test]
    fn submit_outcome_acceptance_is_explicit() {
        let unknown = SubmitOutcome::Unknown(SubmissionUnknown {
            reason: "timeout".into(),
        });
        assert!(!unknown.is_accepted());
        let accepted = SubmitOutcome::Accepted {
            handle: ProviderTaskHandle("job-1".into()),
        };
        assert!(accepted.is_accepted());
    }
}
