//! Error taxonomy for the generation protocol.

use crate::provider::ProviderTaskHandle;
use crate::request::GenerationRequest;

/// Request-level validation failures, raised before anything is sent to a
/// provider. These are deterministic and safe to report to the caller without
/// side effects: no paid task can exist when a request fails validation.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum ValidationError {
    /// The model is not bound to a declared provider/model pair.
    #[error("no provider adapter declared for model '{model_id}'")]
    UnknownModel { model_id: String },
    /// The model descriptor does not declare the requested operation.
    #[error("model '{model_id}' does not declare operation '{operation}'")]
    UnsupportedOperation { model_id: String, operation: String },
    /// The request failed one of the descriptor's declared constraints.
    #[error("request violates declared constraint: {0}")]
    Constraint(String),
    /// Provider-specific extension parameters failed adapter validation.
    #[error("invalid provider extension parameter '{name}': {reason}")]
    ExtensionParameter { name: String, reason: String },
}

/// Failure to resolve an ambiguous submission (see [`SubmissionUnknown`]).
///
/// The protocol never fabricates a state for an ambiguous submission: the
/// caller keeps the request and its `client_request_id` persisted and retries
/// resolution later, or an operator decides. No code path may silently
/// resubmit, because the original request may have been accepted and billed.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
#[error("submission outcome is unknown and cannot be resolved right now: {reason}")]
pub struct SubmissionUnknown {
    /// Why resolution is not possible at this moment.
    pub reason: String,
}

/// Unified error for submit/status/result/cancel operations.
#[derive(Debug, Clone, PartialEq, thiserror::Error)]
pub enum GenerationError {
    /// The request was never sent; deterministic validation failure.
    #[error("invalid request: {0}")]
    InvalidRequest(#[from] ValidationError),
    /// The provider rejected a well-formed request (bad key, policy, quota).
    #[error("provider rejected the request: {message}")]
    ProviderRejected { message: String },
    /// The provider is temporarily unavailable; retry may succeed.
    #[error("provider temporarily unavailable: {message}")]
    ProviderUnavailable { message: String },
    /// A submitted task cannot currently be resolved (see
    /// [`SubmissionUnknown`]).
    #[error(transparent)]
    SubmissionUnknown(#[from] SubmissionUnknown),
    /// The referenced task handle is unknown to the provider.
    #[error("unknown provider task handle: {handle}")]
    UnknownTask { handle: String },
    /// Cancel cannot proceed (already terminal, or provider outage).
    #[error("cancel not accepted: {message}")]
    CancelRejected { message: String },
}

impl GenerationError {
    /// True when the error is transient and the same logical operation may be
    /// retried without creating a new paid task (status/result polling and
    /// provider outages). Never true for `ProviderRejected`, which the
    /// provider has already acted on.
    pub fn is_retryable(&self) -> bool {
        matches!(self, GenerationError::ProviderUnavailable { .. })
    }
}

/// Helper for adapters that reject a request before any network call.
pub fn rejected(message: impl Into<String>) -> GenerationError {
    GenerationError::ProviderRejected {
        message: message.into(),
    }
}

/// Helper marking that a submission timed out before the provider answered;
/// recovery (query by client request id) is the caller's decision.
pub fn submission_unknown(reason: impl Into<String>) -> SubmissionUnknown {
    SubmissionUnknown {
        reason: reason.into(),
    }
}

/// Context kept by the caller for every submitted task, so ambiguous
/// submissions can be resolved without resubmitting. This is the minimum the
/// host must persist before calling `submit`, and update as soon as a remote
/// handle arrives.
///
/// No `PartialEq`: embeds `GenerationRequest`, which contains `ImageContent`.
#[derive(Debug, Clone)]
pub struct SubmittedRequestRecord {
    /// The fully validated request that was (or may have been) submitted.
    pub request: GenerationRequest,
    /// Client-generated unique id, sent to the provider when it supports
    /// idempotent submission.
    pub client_request_id: String,
    /// Remote handle, persisted as soon as `submit` returns one; `None`
    /// between an ambiguous timeout and a successful resolution.
    pub remote_handle: Option<ProviderTaskHandle>,
}

impl SubmittedRequestRecord {
    /// Creates a record to persist *before* the first submit attempt.
    pub fn new(request: GenerationRequest, client_request_id: impl Into<String>) -> Self {
        Self {
            request,
            client_request_id: client_request_id.into(),
            remote_handle: None,
        }
    }
}
