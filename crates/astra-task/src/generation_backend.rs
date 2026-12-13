//! GenerationTaskBackend: adapts the astra-generation provider protocol
//! (`ProviderObservation` / `SubmitOutcome` / `CancelOutcome`) into task
//! states.
//!
//! Layering: astra-task depends on astra-generation, never the reverse —
//! the task manager adapts provider observations into task states. The
//! adapter never writes the store and never emits events (D2/D5); all task
//! state lives in the [`crate::TaskManager`].
//!
//! Key semantics implemented here:
//! - **Remote completion ≠ local availability**: on a
//!   `Completed` provider phase, every output asset is downloaded through
//!   the injected [`AssetStore`]. Only reliably stored artifacts let the
//!   task report `Completed`. A failed download reports `Waiting` and the
//!   next poll retries the download — the same generation is never
//!   resubmitted.
//! - **Ambiguous submissions**: `SubmitOutcome::Unknown` parks the task in
//!   `SubmissionUnknown`; resolution re-submits with the original client
//!   request id (idempotent), never blindly.
//! - **Cancel** maps the provider's confirmed/requested/unsupported
//!   distinction onto [`crate::backend::CancelOutcome`].

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use astra_error::{Error, Result};
use astra_generation::error::GenerationError;
use astra_generation::error::SubmittedRequestRecord;
use astra_generation::media::{GenerationOutput, MediaLocation, MediaRef};
use astra_generation::provider::{
    CancelOutcome as ProviderCancel, GenerationProvider, ProviderTaskHandle, SubmitOutcome,
    TaskPhase,
};
use async_trait::async_trait;
use tokio::sync::Mutex;

use crate::backend::{CancelOutcome, StartOutcome, TaskBackend};
use crate::task::{Task, TaskHandle, TaskResult, TaskSource, TaskStatus};

/// Host-injected asset persistence. Implementations own URL/redirect
/// validation, size and MIME checks, timeouts and authorization; this
/// adapter only sees [`MediaRef`] in and [`MediaRef`] out.
#[async_trait]
pub trait AssetStore: Send + Sync {
    /// Download and durably persist the referenced asset. Returns the
    /// `Stored` media reference. An error means "not persisted yet" — the
    /// same input is safe to retry and must not trigger regeneration.
    async fn persist(&self, media: &MediaRef) -> Result<MediaRef>;
}

/// [`TaskBackend`] adapter over one [`GenerationProvider`].
///
/// The host durably persists the validated request record
/// ([`SubmittedRequestRecord`]) *before* submission and registers it here;
/// `request_ref` on `TaskSource::Generation` is the record's
/// `client_request_id`. The adapter's request map is the in-memory mirror —
/// after a restart the host re-registers from its durable store.
pub struct GenerationTaskBackend {
    provider: Arc<dyn GenerationProvider>,
    assets: Arc<dyn AssetStore>,
    /// Validated request records keyed by client request id.
    requests: Mutex<HashMap<String, Arc<SubmittedRequestRecord>>>,
    /// Raw outputs awaiting persistence (inline `Immediate` submissions).
    pending: Mutex<HashMap<String, Vec<GenerationOutput>>>,
    /// Fully persisted outputs, keyed by external id. Presence of an entry
    /// is the adapter-side "reliably stored" marker for `Completed`.
    persisted: Mutex<HashMap<String, Vec<GenerationOutput>>>,
    /// External ids whose cancel was accepted but not yet confirmed; their
    /// status reports `Cancelling` while the provider still says Running.
    cancel_requested: Mutex<HashSet<String>>,
}

impl GenerationTaskBackend {
    /// Adapter over `provider`, persisting artifacts through `assets`.
    pub fn new(provider: Arc<dyn GenerationProvider>, assets: Arc<dyn AssetStore>) -> Self {
        Self {
            provider,
            assets,
            requests: Mutex::new(HashMap::new()),
            pending: Mutex::new(HashMap::new()),
            persisted: Mutex::new(HashMap::new()),
            cancel_requested: Mutex::new(HashSet::new()),
        }
    }

    /// Register the validated request record for `client_request_id`.
    /// Must happen before [`crate::TaskManager::start`] mints the task.
    pub async fn register_request(&self, record: SubmittedRequestRecord) {
        self.requests
            .lock()
            .await
            .insert(record.client_request_id.clone(), Arc::new(record));
    }

    fn request_ref(task: &Task) -> Result<String> {
        match &task.source {
            TaskSource::Generation { request_ref, .. } => Ok(request_ref.clone()),
            other => Err(Error::Other(format!(
                "generation backend: unsupported task source {other:?}"
            ))),
        }
    }

    fn is_immediate(external_id: &str) -> bool {
        external_id.starts_with("immediate:")
    }

    async fn record_for(&self, request_ref: &str) -> Result<Arc<SubmittedRequestRecord>> {
        self.requests
            .lock()
            .await
            .get(request_ref)
            .cloned()
            .ok_or_else(|| {
                Error::Other(format!(
                    "generation backend: no registered request record for '{request_ref}'"
                ))
            })
    }

    async fn submit(
        &self,
        record: &SubmittedRequestRecord,
    ) -> std::result::Result<SubmitOutcome, GenerationError> {
        self.provider
            .submit(&record.request, &record.client_request_id)
            .await
    }

    /// Turn a submit outcome into a handle. `Immediate` outputs are parked
    /// under a synthetic handle; the normal download-then-complete flow
    /// applies to them too.
    async fn handle_for(
        &self,
        request_ref: &str,
        outcome: SubmitOutcome,
    ) -> std::result::Result<TaskHandle, GenerationError> {
        let handle = match outcome {
            SubmitOutcome::Immediate { outputs } => {
                let external_id = format!("immediate:{request_ref}");
                self.pending
                    .lock()
                    .await
                    .insert(external_id.clone(), outputs);
                external_id
            }
            SubmitOutcome::Accepted { handle } => handle.0,
            SubmitOutcome::Unknown(unknown) => {
                return Err(GenerationError::SubmissionUnknown(unknown));
            }
        };
        Ok(TaskHandle {
            kind: self.kind().to_string(),
            external_id: handle,
        })
    }

    /// The Completed→locally-available gate: fetch the
    /// ordered outputs, download every asset still at a temporary URL, and
    /// only report `Completed` once everything is reliably stored. One
    /// failed download → `Waiting`; the next poll retries the download
    /// only — never a resubmission.
    async fn complete_when_persisted(
        &self,
        external_id: &str,
        remote: Option<&ProviderTaskHandle>,
    ) -> Result<TaskStatus> {
        if self.persisted.lock().await.contains_key(external_id) {
            return Ok(TaskStatus::Completed);
        }
        let outputs = match remote {
            Some(remote) => match self.provider.result(remote).await {
                Ok(outputs) => outputs,
                // Transient result-fetch failure: retry on the next poll.
                Err(e) if e.is_retryable() => return Ok(TaskStatus::Waiting),
                Err(e) => return Err(Error::Other(format!("generation result fetch failed: {e}"))),
            },
            None => self
                .pending
                .lock()
                .await
                .get(external_id)
                .cloned()
                .ok_or_else(|| {
                    Error::Other(format!(
                        "generation backend: no pending outputs for {external_id}"
                    ))
                })?,
        };
        let mut stored = Vec::with_capacity(outputs.len());
        for output in outputs {
            match output {
                GenerationOutput::Media { media } if media.needs_download() => {
                    match self.assets.persist(&media).await {
                        Ok(persisted) => stored.push(GenerationOutput::Media { media: persisted }),
                        Err(e) => {
                            tracing::warn!(
                                external = %external_id,
                                "generation asset download failed, will retry on next poll: {e}"
                            );
                            return Ok(TaskStatus::Waiting);
                        }
                    }
                }
                other => stored.push(other),
            }
        }
        self.pending.lock().await.remove(external_id);
        self.persisted
            .lock()
            .await
            .insert(external_id.to_string(), stored);
        Ok(TaskStatus::Completed)
    }
}

/// Bounded textual summary of ordered generation outputs. Truncation of
/// this text never affects the artifact references (they travel in
/// `TaskResult::artifacts`).
fn summarize(outputs: &[GenerationOutput]) -> String {
    let media = outputs
        .iter()
        .filter(|o| matches!(o, GenerationOutput::Media { .. }))
        .count();
    let texts: Vec<String> = outputs
        .iter()
        .filter_map(|o| match o {
            GenerationOutput::Text { text } => Some(text.clone()),
            GenerationOutput::Media { .. } => None,
        })
        .collect();
    format!(
        "generation completed: {media} media output(s), {} text fragment(s){}",
        texts.len(),
        if texts.is_empty() {
            String::new()
        } else {
            format!(": {}", texts.join(" | "))
        }
    )
}

#[async_trait]
impl TaskBackend for GenerationTaskBackend {
    fn kind(&self) -> &'static str {
        "generation"
    }

    async fn start(&self, task: &Task) -> Result<TaskHandle> {
        match self.start_outcome(task).await? {
            StartOutcome::Started(handle) => Ok(handle),
            StartOutcome::SubmissionUnknown { reason } => Err(Error::Other(format!(
                "generation submission outcome unknown: {reason}"
            ))),
        }
    }

    async fn start_outcome(&self, task: &Task) -> Result<StartOutcome> {
        let request_ref = Self::request_ref(task)?;
        let record = self.record_for(&request_ref).await?;
        match self.submit(&record).await {
            Ok(outcome) => {
                // Map the generation-level unknown onto the task-level
                // outcome — an ambiguous submission must never become a
                // start failure.
                match self.handle_for(&request_ref, outcome).await {
                    Ok(handle) => Ok(StartOutcome::Started(handle)),
                    Err(GenerationError::SubmissionUnknown(unknown)) => {
                        Ok(StartOutcome::SubmissionUnknown {
                            reason: unknown.reason,
                        })
                    }
                    Err(e) => Err(Error::Other(format!("generation submit failed: {e}"))),
                }
            }
            Err(e) => Err(Error::Other(format!("generation submit failed: {e}"))),
        }
    }

    async fn resolve(&self, task: &Task) -> Result<Option<TaskHandle>> {
        let request_ref = Self::request_ref(task)?;
        let record = self.record_for(&request_ref).await?;
        // Re-submit with the SAME client request id: idempotent recovery —
        // never a new paid task.
        match self.submit(&record).await {
            Ok(outcome) => match self.handle_for(&request_ref, outcome).await {
                Ok(handle) => Ok(Some(handle)),
                Err(GenerationError::SubmissionUnknown(_)) => Ok(None),
                Err(e) => Err(Error::Other(format!("generation submit failed: {e}"))),
            },
            // Transient provider outage: still unknown, keep waiting.
            Err(e) if e.is_retryable() => Ok(None),
            Err(e) => Err(Error::Other(format!(
                "generation submission was rejected: {e}"
            ))),
        }
    }

    async fn status(&self, handle: &TaskHandle) -> Result<TaskStatus> {
        let external_id = handle.external_id.as_str();
        if Self::is_immediate(external_id) {
            // Inline result: no remote phase; go straight to the local
            // persistence gate.
            return self.complete_when_persisted(external_id, None).await;
        }
        let remote = ProviderTaskHandle(external_id.to_string());
        let observation = match self.provider.status(&remote).await {
            Ok(observation) => observation,
            // Retention expiry / unknown handle is definitive: Expired.
            Err(GenerationError::UnknownTask { .. }) => return Ok(TaskStatus::Expired),
            // Transient transport failure: keep polling (D10 discipline —
            // never assume failure without provider evidence).
            Err(e) if e.is_retryable() => return Ok(TaskStatus::Running),
            Err(e) => return Err(Error::Other(format!("generation status failed: {e}"))),
        };
        match observation.phase {
            TaskPhase::Queued | TaskPhase::Running => {
                if self.cancel_requested.lock().await.contains(external_id) {
                    Ok(TaskStatus::Cancelling)
                } else {
                    Ok(TaskStatus::Running)
                }
            }
            TaskPhase::Failed => Ok(TaskStatus::Failed),
            TaskPhase::Cancelled => Ok(TaskStatus::Cancelled),
            TaskPhase::NotFound => Ok(TaskStatus::Expired),
            TaskPhase::Completed => {
                self.complete_when_persisted(external_id, Some(&remote))
                    .await
            }
        }
    }

    async fn result(&self, handle: &TaskHandle) -> Result<TaskResult> {
        let external_id = handle.external_id.as_str();
        if let Some(outputs) = self.persisted.lock().await.get(external_id) {
            return Ok(TaskResult::ok(summarize(outputs)).with_artifacts(outputs.clone()));
        }
        // Terminal without locally stored artifacts (Failed / Cancelled /
        // Expired): report the provider-side verdict as bounded text.
        if Self::is_immediate(external_id) {
            return Ok(TaskResult::failed(
                "generation outputs were not persisted; no result available",
            ));
        }
        let remote = ProviderTaskHandle(external_id.to_string());
        match self.provider.status(&remote).await {
            Ok(observation) => Ok(TaskResult::failed(
                observation.failure_message.unwrap_or_else(|| {
                    format!(
                        "generation task ended in provider phase {:?}",
                        observation.phase
                    )
                }),
            )),
            Err(GenerationError::UnknownTask { handle }) => Ok(TaskResult::failed(format!(
                "provider no longer knows task {handle} (expired retention or wrong handle)"
            ))),
            Err(e) => Ok(TaskResult::failed(format!(
                "generation provider unreachable: {e}"
            ))),
        }
    }

    async fn cancel_detailed(&self, handle: &TaskHandle) -> Result<CancelOutcome> {
        let external_id = handle.external_id.as_str();
        if Self::is_immediate(external_id) {
            // Nothing remote exists to stop.
            return Ok(CancelOutcome::Confirmed);
        }
        let remote = ProviderTaskHandle(external_id.to_string());
        match self.provider.cancel(&remote).await {
            Ok(ProviderCancel::Confirmed) => Ok(CancelOutcome::Confirmed),
            Ok(ProviderCancel::Requested) => {
                // Accepted but unconfirmed: remember it so `status` reports
                // Cancelling while the provider still runs the task.
                self.cancel_requested
                    .lock()
                    .await
                    .insert(external_id.to_string());
                Ok(CancelOutcome::Requested)
            }
            Ok(ProviderCancel::Unsupported) => Ok(CancelOutcome::Unsupported),
            // Already terminal provider-side: nothing to cancel. Report
            // Unsupported — the caller can fetch the result instead.
            Err(GenerationError::CancelRejected { .. }) => Ok(CancelOutcome::Unsupported),
            Err(e) => Err(Error::Other(format!("generation cancel failed: {e}"))),
        }
    }

    async fn cancel(&self, handle: &TaskHandle) -> Result<()> {
        self.cancel_detailed(handle).await.map(|_| ())
    }
}

/// Convenience: true when every media output of `outputs` is already
/// durably stored (used by hosts to double-check post-conditions).
pub fn all_outputs_stored(outputs: &[GenerationOutput]) -> bool {
    outputs.iter().all(|o| match o {
        GenerationOutput::Media { media } => matches!(media.location, MediaLocation::Stored { .. }),
        GenerationOutput::Text { .. } => true,
    })
}
