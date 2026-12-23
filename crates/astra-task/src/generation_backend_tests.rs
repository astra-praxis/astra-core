//! GenerationTaskBackend contract tests: observation mapping, ambiguous submission
//! recovery, download-retry-without-regeneration, cancel semantics, and
//! reliable-storage-before-Completed — all against the shared
//! [`astra_generation::MockProvider`]. Mock tests say nothing about real
//! vendor compatibility.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use astra_error::{Error, Result};
use astra_generation::error::SubmittedRequestRecord;
use astra_generation::media::{GenerationOutput, MediaLocation, MediaRef};
use astra_generation::mock::MockProvider;
use astra_generation::provider::{
    GenerationProvider, ProviderObservation, ProviderTaskHandle, SubmitOutcome,
};
use astra_generation::request::{GenerationRequest, ImageParameters, RequestParameters};
use astra_model::capability::{OperationConstraints, OperationKind};
use async_trait::async_trait;

use crate::backend::{CancelOutcome, StartOutcome, TaskBackend};
use crate::generation_backend::{AssetStore, GenerationTaskBackend};
use crate::manager::{StartRequest, TaskManager, DEFAULT_MAX_TASKS};
use crate::store::TaskStore;
use crate::task::{Task, TaskHandle, TaskResult, TaskSource, TaskStatus};

fn image_constraints() -> OperationConstraints {
    OperationConstraints {
        max_output_images: Some(4),
        aspect_ratios: Some(vec!["1:1".into()]),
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
                count: 2,
                aspect_ratio: Some("1:1".into()),
                resolution: None,
            },
        },
        provider_params: BTreeMap::new(),
    }
}

/// Wraps the mock to count submit calls: the retry discipline asserts that
/// downloads never trigger a resubmission and recovery reuses the same
/// client request id.
struct CountingProvider {
    inner: MockProvider,
    submits: AtomicUsize,
}

impl CountingProvider {
    fn new(inner: MockProvider) -> Self {
        Self {
            inner,
            submits: AtomicUsize::new(0),
        }
    }

    fn submit_count(&self) -> usize {
        self.submits.load(Ordering::SeqCst)
    }

    // Delegates to the mock's scriptable steps.
    fn inner_start_task(&self, handle: &str) {
        self.inner.start_task(handle);
    }

    fn complete(&self, handle: &str, outputs: Vec<GenerationOutput>) {
        self.inner.complete_task(handle, outputs);
    }

    fn confirm(&self, handle: &str) {
        self.inner.confirm_cancel(handle);
    }

    fn fail(&self, handle: &str) {
        self.inner.fail_task(handle);
    }

    fn forget(&self, handle: &str) {
        self.inner.forget_task(handle);
    }
}

#[async_trait]
impl GenerationProvider for CountingProvider {
    fn id(&self) -> &str {
        self.inner.id()
    }

    fn descriptor(&self, model_id: &str) -> Option<astra_model::capability::ModelDescriptor> {
        self.inner.descriptor(model_id)
    }

    async fn submit(
        &self,
        request: &GenerationRequest,
        client_request_id: &str,
    ) -> std::result::Result<SubmitOutcome, astra_generation::error::GenerationError> {
        self.submits.fetch_add(1, Ordering::SeqCst);
        self.inner.submit(request, client_request_id).await
    }

    async fn status(
        &self,
        handle: &ProviderTaskHandle,
    ) -> std::result::Result<ProviderObservation, astra_generation::error::GenerationError> {
        self.inner.status(handle).await
    }

    async fn result(
        &self,
        handle: &ProviderTaskHandle,
    ) -> std::result::Result<Vec<GenerationOutput>, astra_generation::error::GenerationError> {
        self.inner.result(handle).await
    }

    async fn cancel(
        &self,
        handle: &ProviderTaskHandle,
    ) -> std::result::Result<
        astra_generation::provider::CancelOutcome,
        astra_generation::error::GenerationError,
    > {
        self.inner.cancel(handle).await
    }
}

/// Scriptable asset store: fails the first `fail_first` persist calls, then
/// succeeds with a `stored:` asset id. Counts every attempt.
struct RetryStore {
    fail_first: AtomicUsize,
    attempts: AtomicUsize,
}

impl RetryStore {
    fn new(fail_first: usize) -> Self {
        Self {
            fail_first: AtomicUsize::new(fail_first),
            attempts: AtomicUsize::new(0),
        }
    }

    fn attempts(&self) -> usize {
        self.attempts.load(Ordering::SeqCst)
    }
}

#[async_trait]
impl AssetStore for RetryStore {
    async fn persist(&self, media: &MediaRef) -> Result<MediaRef> {
        self.attempts.fetch_add(1, Ordering::SeqCst);
        if self.fail_first.load(Ordering::SeqCst) > 0 {
            self.fail_first.fetch_sub(1, Ordering::SeqCst);
            return Err(Error::Other("download failed (simulated)".into()));
        }
        Ok(MediaRef::stored(
            format!("stored-{}", media.asset_id),
            media.kind,
            media.mime_type.clone(),
            media.byte_size,
        ))
    }
}

struct Fixture {
    mgr: Arc<TaskManager>,
    provider: Arc<CountingProvider>,
    store: Arc<RetryStore>,
    backend: Arc<GenerationTaskBackend>,
}

async fn setup(fail_submit_unknown: bool, store_fail_first: usize) -> Fixture {
    let provider = Arc::new(CountingProvider::new(
        MockProvider::new("mock-image", image_constraints())
            .fail_submit_with_unknown(fail_submit_unknown),
    ));
    let store = Arc::new(RetryStore::new(store_fail_first));
    let backend = Arc::new(GenerationTaskBackend::new(provider.clone(), store.clone()));
    let mgr = Arc::new(
        TaskManager::new(DEFAULT_MAX_TASKS, None)
            .with_backend(backend.clone() as Arc<dyn TaskBackend>),
    );
    Fixture {
        mgr,
        provider,
        store,
        backend,
    }
}

/// The Generation task source for a client request id.
fn generation_source(client_request_id: &str) -> TaskSource {
    TaskSource::Generation {
        session_id: "sess-1".into(),
        model_id: "mock-image".into(),
        operation: "image_generation".into(),
        request_ref: client_request_id.into(),
    }
}

/// Register the (host-persisted) request record on a backend.
async fn fx_register(backend: &GenerationTaskBackend, client_request_id: &str) {
    backend
        .register_request(SubmittedRequestRecord::new(
            image_request("mock-image"),
            client_request_id,
        ))
        .await;
}

/// Register the (host-persisted) request record and start the task through
/// the manager, the way the future generate_image tool will.
async fn start_generation(fx: &Fixture, client_request_id: &str) -> crate::manager::TaskView {
    fx_register(&fx.backend, client_request_id).await;
    fx.mgr
        .start(StartRequest {
            // Generation tasks may be user-initiated: an empty run_id means
            // no Run was involved (trace-only field).
            run_id: String::new(),
            source: generation_source(client_request_id),
        })
        .await
        .expect("start")
}

async fn wait_terminal(fx: &Fixture, id: &crate::task::TaskId, timeout_ms: u64) -> TaskStatus {
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_millis(timeout_ms);
    loop {
        let st = fx.mgr.refresh(id).await.expect("refresh");
        if st.is_terminal() {
            return st;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "task did not reach terminal state in time"
        );
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }
}

/// Full lifecycle: Queued → Running → provider Completed → download →
/// locally Completed, with ordered artifacts whose media are all Stored.
#[tokio::test]
async fn generation_lifecycle_completes_only_after_reliable_storage() {
    let fx = setup(false, 0).await;
    let view = start_generation(&fx, "client-full").await;
    assert_eq!(view.status, TaskStatus::Running);

    let handle = "mock-job-1".to_string(); // mock mints sequential ids
    fx.provider.inner_start_task(&handle);
    assert_eq!(
        fx.mgr.refresh(&view.id).await.expect("refresh"),
        TaskStatus::Running
    );

    // Provider completes with ordered outputs at temporary URLs.
    fx.provider.complete(
        &handle,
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
                    "asset-1",
                    "https://mock.invalid/1?sig=secret",
                    "image/png",
                    12,
                    Some(16),
                    Some(9),
                ),
            },
        ],
    );

    // Storage succeeds immediately → the same refresh lands Completed.
    assert_eq!(
        wait_terminal(&fx, &view.id, 2000).await,
        TaskStatus::Completed
    );

    let result = fx.mgr.result(&view.id).await.expect("result");
    assert!(result.ok);
    assert_eq!(result.artifacts.len(), 3, "ordered outputs preserved");
    // Text fragment stays in position 1; both media are stored now.
    assert!(matches!(
        &result.artifacts[1],
        GenerationOutput::Text { text } if text == "middle caption"
    ));
    for artifact in &result.artifacts {
        if let GenerationOutput::Media { media } = artifact {
            assert!(matches!(media.location, MediaLocation::Stored { .. }));
        }
    }
    assert!(result.text.contains("2 media output(s)"));
    assert!(!result.truncated);
}

/// A failed download keeps the task non-terminal (`Waiting`) and retries
/// the download only — the submit count stays at 1 (no regeneration, no
/// double billing), and completion happens only once everything is stored.
#[tokio::test]
async fn download_failure_retries_without_resubmitting() {
    let fx = setup(false, 2).await; // first two download attempts fail
    let view = start_generation(&fx, "client-retry").await;

    let handle = "mock-job-1";
    fx.provider.complete(
        handle,
        vec![GenerationOutput::Media {
            media: MediaRef::temporary_image(
                "asset-0",
                "https://mock.invalid/0?sig=secret",
                "image/png",
                10,
                Some(16),
                Some(9),
            ),
        }],
    );

    // Remote completed but downloads fail → Waiting, still exactly one submit.
    assert_eq!(
        fx.mgr.refresh(&view.id).await.expect("refresh"),
        TaskStatus::Waiting
    );
    assert_eq!(
        fx.mgr.refresh(&view.id).await.expect("refresh"),
        TaskStatus::Waiting
    );
    assert_eq!(
        fx.provider.submit_count(),
        1,
        "no resubmission on download retry"
    );
    assert_eq!(fx.store.attempts(), 2);

    // Third attempt succeeds → Completed with stored artifacts.
    assert_eq!(
        wait_terminal(&fx, &view.id, 2000).await,
        TaskStatus::Completed
    );
    assert_eq!(fx.provider.submit_count(), 1, "still no resubmission");
    assert_eq!(fx.store.attempts(), 3);
    let result = fx.mgr.result(&view.id).await.expect("result");
    assert!(matches!(
        &result.artifacts[0],
        GenerationOutput::Media { media }
            if matches!(media.location, MediaLocation::Stored { ref asset_id } if asset_id == "stored-asset-0")
    ));
}

/// An ambiguous submission parks in `SubmissionUnknown` (never Failed);
/// refresh resolves it idempotently — the second submit reuses the same
/// client request id, so the mock reports the SAME task (no double task).
#[tokio::test]
async fn ambiguous_submission_parks_unknown_then_resolves_idempotently() {
    let fx = setup(true, 0).await; // submit registers the task but loses the answer
    let view = start_generation(&fx, "client-ambiguous").await;

    // Parked, not failed; start returns Ok with the ambiguous status.
    assert_eq!(view.status, TaskStatus::SubmissionUnknown);
    assert_eq!(
        fx.mgr.status(&view.id).await.expect("status"),
        TaskStatus::SubmissionUnknown
    );

    // Resolution: idempotent re-submit with the same client id.
    assert_eq!(
        fx.mgr.refresh(&view.id).await.expect("refresh"),
        TaskStatus::Running
    );
    assert_eq!(
        fx.provider.submit_count(),
        2,
        "initial submit + one resolution"
    );
    // The handle came from the ORIGINAL task (mock-job-1), not a new one.
    let status = fx.mgr.refresh(&view.id).await.expect("refresh");
    assert_eq!(status, TaskStatus::Running);

    // Normal flow continues from the recovered handle.
    fx.provider.inner_start_task("mock-job-1");
    fx.provider.complete(
        "mock-job-1",
        vec![GenerationOutput::Media {
            media: MediaRef::temporary_image(
                "asset-0",
                "https://mock.invalid/0?sig=secret",
                "image/png",
                10,
                None,
                None,
            ),
        }],
    );
    assert_eq!(
        wait_terminal(&fx, &view.id, 2000).await,
        TaskStatus::Completed
    );
    assert_eq!(fx.provider.submit_count(), 2, "no further submits");
}

/// Cancelling an ambiguous submission stops local tracking (Cancelled) and
/// reports `Requested` — the remote state remains unknown and may still bill.
#[tokio::test]
async fn cancelling_an_ambiguous_submission_stops_local_tracking() {
    let fx = setup(true, 0).await;
    let view = start_generation(&fx, "client-cancel-unknown").await;
    assert_eq!(view.status, TaskStatus::SubmissionUnknown);

    let ack = fx.mgr.cancel(&view.id).await.expect("cancel");
    assert_eq!(ack, CancelOutcome::Requested);
    assert_eq!(
        fx.mgr.status(&view.id).await.expect("status"),
        TaskStatus::Cancelled
    );
    // Terminal absorbing: refresh is a no-op, second cancel rejects.
    assert_eq!(
        fx.mgr.refresh(&view.id).await.expect("refresh"),
        TaskStatus::Cancelled
    );
    assert!(fx.mgr.cancel(&view.id).await.is_err());
}

/// Queued cancel → provider Confirmed → local Cancelled with a failure-
/// flagged result; running cancel → Requested → local `Cancelling` until
/// the provider confirms; unsupported cancel → no transition at all.
#[tokio::test]
async fn cancel_outcomes_map_confirmed_requested_unsupported() {
    // --- queued: Confirmed.
    let fx = setup(false, 0).await;
    let view = start_generation(&fx, "c-queued").await;
    let ack = fx.mgr.cancel(&view.id).await.expect("cancel");
    assert_eq!(ack, CancelOutcome::Confirmed);
    assert_eq!(
        fx.mgr.status(&view.id).await.expect("status"),
        TaskStatus::Cancelled
    );
    let result = fx.mgr.result(&view.id).await.expect("result");
    assert!(!result.ok, "cancelled generation has no success result");

    // --- running: Requested, stays tracked in Cancelling until the
    // provider confirms; if the provider finished instead, Completed wins.
    let fx = setup(false, 0).await;
    let view = start_generation(&fx, "c-running").await;
    fx.provider.inner_start_task("mock-job-1");
    let ack = fx.mgr.cancel(&view.id).await.expect("cancel");
    assert_eq!(ack, CancelOutcome::Requested);
    assert_eq!(
        fx.mgr.status(&view.id).await.expect("status"),
        TaskStatus::Cancelling
    );
    // Provider still Running → refresh keeps Cancelling (no fabricated state).
    assert_eq!(
        fx.mgr.refresh(&view.id).await.expect("refresh"),
        TaskStatus::Cancelling
    );
    fx.provider.confirm("mock-job-1");
    assert_eq!(
        fx.mgr.refresh(&view.id).await.expect("refresh"),
        TaskStatus::Cancelled
    );

    // --- unsupported: no local transition; the task finishes normally.
    let provider = Arc::new(CountingProvider::new(MockProvider::new(
        "mock-image",
        OperationConstraints {
            supports_cancel: false,
            ..image_constraints()
        },
    )));
    let store = Arc::new(RetryStore::new(0));
    let backend = Arc::new(GenerationTaskBackend::new(provider.clone(), store.clone()));
    let mgr = Arc::new(
        TaskManager::new(DEFAULT_MAX_TASKS, None)
            .with_backend(backend.clone() as Arc<dyn TaskBackend>),
    );
    let fx = Fixture {
        mgr,
        provider,
        store,
        backend,
    };
    let view = start_generation(&fx, "c-unsupported").await;
    let ack = fx.mgr.cancel(&view.id).await.expect("cancel");
    assert_eq!(ack, CancelOutcome::Unsupported);
    assert_eq!(
        fx.mgr.status(&view.id).await.expect("status"),
        TaskStatus::Running,
        "unsupported cancel must not change the local status"
    );
    fx.provider.complete(
        "mock-job-1",
        vec![GenerationOutput::Media {
            media: MediaRef::temporary_image(
                "asset-0",
                "https://mock.invalid/0?sig=secret",
                "image/png",
                10,
                None,
                None,
            ),
        }],
    );
    assert_eq!(
        wait_terminal(&fx, &view.id, 2000).await,
        TaskStatus::Completed
    );
}

/// Provider-side failure maps to Failed with the provider message;
/// retention expiry (provider forgets the task) maps to Expired.
#[tokio::test]
async fn provider_failure_and_expiry_map_to_terminal_states() {
    let fx = setup(false, 0).await;
    let view = start_generation(&fx, "c-fail").await;
    fx.provider.fail("mock-job-1");
    assert_eq!(wait_terminal(&fx, &view.id, 2000).await, TaskStatus::Failed);
    let result = fx.mgr.result(&view.id).await.expect("result");
    assert!(!result.ok);
    assert_eq!(result.text, "mock failure");

    let fx = setup(false, 0).await;
    let view = start_generation(&fx, "c-expired").await;
    fx.provider.forget("mock-job-1");
    assert_eq!(
        wait_terminal(&fx, &view.id, 2000).await,
        TaskStatus::Expired
    );
    let result = fx.mgr.result(&view.id).await.expect("result");
    assert!(!result.ok);
    assert!(result.text.contains("no longer knows task"));
}

/// Restart restore: an ambiguous submission keeps its
/// `SubmissionUnknown` status across a restart — it must never collapse
/// into Failed — and refresh resolves it idempotently once the host
/// re-registers the persisted request record on the fresh backend.
#[tokio::test]
async fn restore_preserves_submission_unknown_then_resolves() {
    let store = Arc::new(crate::manager::tests::MemStore::default());
    // Shared provider: the recovery submit hits the SAME mock task via
    // client_request_id (idempotent — no second task, no second charge).
    let provider = Arc::new(CountingProvider::new(
        MockProvider::new("mock-image", image_constraints()).fail_submit_with_unknown(true),
    ));
    let store_assets = Arc::new(RetryStore::new(0));
    let backend = Arc::new(GenerationTaskBackend::new(
        provider.clone(),
        store_assets.clone(),
    ));
    let mgr = TaskManager::new(DEFAULT_MAX_TASKS, None)
        .with_store(store.clone())
        .with_backend(backend.clone() as Arc<dyn TaskBackend>);
    fx_register(&backend, "client-restore").await;
    let view = mgr
        .start(StartRequest {
            run_id: String::new(),
            source: generation_source("client-restore"),
        })
        .await
        .expect("start");
    assert_eq!(view.status, TaskStatus::SubmissionUnknown);
    crate::manager::tests::flush_store().await;

    // Host re-registers the durable request record on a fresh backend.
    let backend2 = Arc::new(GenerationTaskBackend::new(
        provider.clone(),
        store_assets.clone(),
    ));
    fx_register(&backend2, "client-restore").await;
    let restored = TaskManager::restore(DEFAULT_MAX_TASKS, None, store.clone())
        .await
        .expect("restore")
        .with_backend(backend2 as Arc<dyn TaskBackend>);
    assert_eq!(
        restored.status(&view.id).await.expect("status"),
        TaskStatus::SubmissionUnknown,
        "ambiguous submission survives the restart uncollapsed"
    );
    assert_eq!(
        restored.refresh(&view.id).await.expect("refresh"),
        TaskStatus::Running
    );

    // The recovered task tracks the ORIGINAL remote task to completion.
    provider.inner_start_task("mock-job-1");
    provider.complete(
        "mock-job-1",
        vec![GenerationOutput::Media {
            media: MediaRef::temporary_image(
                "asset-0",
                "https://mock.invalid/0?sig=secret",
                "image/png",
                10,
                None,
                None,
            ),
        }],
    );
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_millis(2000);
    loop {
        let st = restored.refresh(&view.id).await.expect("refresh");
        if st.is_terminal() {
            assert_eq!(st, TaskStatus::Completed);
            break;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "restored task did not complete in time"
        );
        tokio::time::sleep(std::time::Duration::from_millis(5)).await;
    }
    let result = restored.result(&view.id).await.expect("result");
    assert!(result.ok);
    assert_eq!(result.artifacts.len(), 1);
}

/// The manager records a `SubmissionUnknown` start outcome as a successful
/// start (Ok), and the `StartOutcome` default path still works for plain
/// backends: an unknown never reaches a plain backend's `start`.
#[tokio::test]
async fn start_outcome_default_keeps_plain_backends_unchanged() {
    struct PlainBackend;
    #[async_trait]
    impl TaskBackend for PlainBackend {
        fn kind(&self) -> &'static str {
            "internal"
        }
        async fn start(&self, _task: &Task) -> Result<TaskHandle> {
            Ok(TaskHandle {
                kind: "internal".into(),
                external_id: "plain".into(),
            })
        }
        async fn status(&self, _h: &TaskHandle) -> Result<TaskStatus> {
            Ok(TaskStatus::Completed)
        }
        async fn result(&self, _h: &TaskHandle) -> Result<TaskResult> {
            Ok(TaskResult::ok("plain done"))
        }
        async fn cancel(&self, _h: &TaskHandle) -> Result<()> {
            Ok(())
        }
    }
    let mgr = TaskManager::new(DEFAULT_MAX_TASKS, None).with_backend(Arc::new(PlainBackend));
    let view = mgr
        .start(StartRequest {
            run_id: "run_1".into(),
            source: TaskSource::Internal {
                name: "plain".into(),
            },
        })
        .await
        .expect("start");
    assert_eq!(view.status, TaskStatus::Running);
    assert_eq!(
        mgr.refresh(&view.id).await.expect("refresh"),
        TaskStatus::Completed
    );
    let _ = StartOutcome::Started(TaskHandle {
        kind: "internal".into(),
        external_id: "x".into(),
    }); // constructible; exhaustively matched in the manager
}

/// Minimal in-memory TaskStore for restart tests: same write-through
/// contract as the sqlite store, without a cross-crate dependency.
struct MemStore {
    records: tokio::sync::Mutex<Vec<crate::manager::TaskRecord>>,
}

impl MemStore {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            records: tokio::sync::Mutex::new(Vec::new()),
        })
    }
}

#[async_trait]
impl crate::store::TaskStore for MemStore {
    async fn save(&self, record: &crate::manager::TaskRecord) -> Result<()> {
        let mut records = self.records.lock().await;
        match records.iter_mut().find(|r| r.task.id.0 == record.task.id.0) {
            Some(slot) => *slot = record.clone(),
            None => records.push(record.clone()),
        }
        Ok(())
    }

    async fn get(&self, id: &crate::task::TaskId) -> Result<Option<crate::manager::TaskRecord>> {
        let records = self.records.lock().await;
        Ok(records.iter().find(|r| r.task.id.0 == id.0).cloned())
    }

    async fn load_all(&self) -> Result<Vec<crate::manager::TaskRecord>> {
        Ok(self.records.lock().await.clone())
    }
}

/// Restart recovery with a pending ambiguous submission: `SubmissionUnknown` is frozen across restore
/// — never collapsed into `Failed`, because the provider may have accepted
/// and billed the request — and the next `refresh` resolves it idempotently
/// against the ORIGINAL provider task via the persisted client request id,
/// without a duplicate paid generation.
#[tokio::test]
async fn submission_unknown_survives_restart_and_resolves_idempotently() {
    let store = MemStore::new();
    let provider = Arc::new(CountingProvider::new(
        MockProvider::new("mock-image", image_constraints()).fail_submit_with_unknown(true),
    ));
    let assets = Arc::new(RetryStore::new(0));
    let client_request_id = "client-restart-unknown";
    let record = SubmittedRequestRecord::new(image_request("mock-image"), client_request_id);

    // Session 1: submit (answer lost), park in SubmissionUnknown, persist,
    // then crash without resolving.
    let id = {
        let backend = Arc::new(GenerationTaskBackend::new(provider.clone(), assets.clone()));
        let mgr = TaskManager::new(DEFAULT_MAX_TASKS, None)
            .with_backend(backend.clone() as Arc<dyn TaskBackend>)
            .with_store(store.clone() as Arc<dyn crate::store::TaskStore>);
        backend.register_request(record.clone()).await;
        let view = mgr
            .start(StartRequest {
                run_id: String::new(),
                source: TaskSource::Generation {
                    session_id: "sess-1".into(),
                    model_id: "mock-image".into(),
                    operation: "image_generation".into(),
                    request_ref: client_request_id.into(),
                },
            })
            .await
            .expect("start");
        assert_eq!(view.status, TaskStatus::SubmissionUnknown);
        assert_eq!(provider.submit_count(), 1);
        view.id
        // mgr dropped here: fire-and-forget write-through, host crash.
    };

    // Wait for the writer to drain before "restarting" (same convergence
    // pattern as the sqlite store tests: in-memory pool shared via Arc).
    let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(2);
    loop {
        let n = store.load_all().await.expect("load").len();
        if n == 1 {
            break;
        }
        assert!(
            tokio::time::Instant::now() < deadline,
            "write-through did not converge: {n} records"
        );
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }

    // Session 2: a fresh backend (its request registry is empty after the
    // crash) gets the persisted request record re-registered by the host —
    // exactly what SubmittedRequestRecord exists for — and the manager
    // restores from the store.
    let backend2 = Arc::new(GenerationTaskBackend::new(provider.clone(), assets.clone()));
    backend2.register_request(record).await;
    let mgr2 = TaskManager::restore(DEFAULT_MAX_TASKS, None, store)
        .await
        .expect("restore")
        .with_backend(backend2.clone() as Arc<dyn TaskBackend>);

    // Frozen semantics: NOT Failed, despite being non-terminal at restart.
    assert_eq!(
        mgr2.status(&id).await.expect("status"),
        TaskStatus::SubmissionUnknown
    );

    // Resolution: one idempotent re-submit with the SAME client id. The
    // mock dedupes by client id, so this recovers mock-job-1 instead of
    // minting a second paid task.
    assert_eq!(
        mgr2.refresh(&id).await.expect("refresh"),
        TaskStatus::Running
    );
    assert_eq!(
        provider.submit_count(),
        2,
        "initial submit + exactly one idempotent resolution"
    );

    // The recovered handle is the ORIGINAL provider task; normal flow to
    // completion without any further submits.
    let fx = Fixture {
        mgr: Arc::new(mgr2),
        provider: provider.clone(),
        store: assets.clone(),
        backend: backend2,
    };
    fx.provider.inner_start_task("mock-job-1");
    fx.provider.complete(
        "mock-job-1",
        vec![GenerationOutput::Media {
            media: MediaRef::temporary_image(
                "asset-0",
                "https://mock.invalid/0?sig=secret",
                "image/png",
                10,
                None,
                None,
            ),
        }],
    );
    assert_eq!(wait_terminal(&fx, &id, 2000).await, TaskStatus::Completed);
    assert_eq!(
        provider.submit_count(),
        2,
        "no further submits after recovery"
    );
}
