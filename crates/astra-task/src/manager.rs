//! TaskManager: the single aggregation point for task lifecycle.
//!
//! Invariants frozen here:
//! - every status change goes through the transition table;
//! - `max_tasks` bounds in-flight records (bounded failure over silent pile-up);
//! - `result` is terminal-only and cached for `Completed` tasks;
//! - the manager holds all state — backends stay stateless.

use crate::backend::{CancelOutcome, StartOutcome, TaskBackend};
use crate::store::TaskStore;
use crate::task::{
    scope_visible, ScopeHandle, Task, TaskHandle, TaskId, TaskResult, TaskSource, TaskStatus,
};
use astra_error::{Error, Result};
use astra_events::RunEvent;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc::UnboundedSender;
use tokio::sync::Mutex;

/// Default in-flight bound; host config overrides in commit 3.
pub const DEFAULT_MAX_TASKS: usize = 256;

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// serde tag for a status in `task_status_changed` (must stay in sync with
/// astra-events' `task_status_changed` doc row).
fn task_status_tag(s: TaskStatus) -> &'static str {
    match s {
        TaskStatus::Created => "created",
        TaskStatus::Running => "running",
        TaskStatus::Waiting => "waiting",
        TaskStatus::SubmissionUnknown => "submission_unknown",
        TaskStatus::Cancelling => "cancelling",
        TaskStatus::Completed => "completed",
        TaskStatus::Failed => "failed",
        TaskStatus::Cancelled => "cancelled",
        TaskStatus::Expired => "expired",
    }
}

/// Human-readable task description for `task_created` (UI display).
fn describe_source(source: &TaskSource) -> String {
    match source {
        TaskSource::Mcp { server, tool } => format!("mcp:{server}.{tool}"),
        TaskSource::Shell { command } => command.clone(),
        TaskSource::Internal { name } => name.clone(),
        TaskSource::Subagent { parent_run_id } => {
            format!("subagent (parent run {parent_run_id})")
        }
        TaskSource::Generation {
            model_id,
            operation,
            request_ref,
            ..
        } => format!("generation {model_id}/{operation} (request {request_ref})"),
    }
}

/// Everything the manager persists per task. This struct is the persisted
/// shape (D5): the [`crate::store::TaskStore`] serializes it verbatim.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct TaskRecord {
    pub task: Task,
    /// Present from the moment `backend.start` succeeded.
    pub handle: Option<TaskHandle>,
    /// Cached terminal result (D4: `Completed` keeps its text).
    pub result: Option<TaskResult>,
}

/// Request to start one task (the manager mints id and timestamps).
#[derive(Debug, Clone)]
pub struct StartRequest {
    pub run_id: String,
    pub source: TaskSource,
}

/// Read-only view for hosts and future task tools.
#[derive(Debug, Clone)]
pub struct TaskView {
    pub id: TaskId,
    pub run_id: String,
    pub source: TaskSource,
    pub status: TaskStatus,
    /// Creation timestamp (UNIX ms) — host UI derives elapsed time from it.
    pub created_at_ms: u64,
    /// Backend-internal identifier of the live execution (D5 handle), when
    /// one has been minted. Lets hosts correlate a task with backend-owned
    /// state — e.g. a delegated child Run's id for subagent activity lookup.
    pub external_id: Option<String>,
}

impl TaskView {
    fn from_record(r: &TaskRecord) -> Self {
        Self {
            id: r.task.id.clone(),
            run_id: r.task.run_id.clone(),
            source: r.task.source.clone(),
            status: r.task.status,
            created_at_ms: r.task.created_at_ms,
            external_id: r.handle.as_ref().map(|h| h.external_id.clone()),
        }
    }
}

pub struct TaskManager {
    backends: HashMap<&'static str, Arc<dyn TaskBackend>>,
    tasks: Mutex<HashMap<TaskId, TaskRecord>>,
    max_tasks: usize,
    counter: AtomicU64,
    /// D2 single aggregation point: lifecycle events are emitted only here;
    /// hosts bridge the stream into their Run emitter (session/run envelope).
    /// `None` = silent operation (tests, hosts not yet wired).
    events: Option<UnboundedSender<RunEvent>>,
    /// D5 write-through: every mutation ships the full record snapshot to a
    /// dedicated single-consumer writer task (ordering preserved, no lock
    /// held across awaits, task operations never fail on store errors).
    /// `None` = memory-only (tests, hosts without persistence).
    store_tx: Option<UnboundedSender<TaskRecord>>,
    /// Host-bound ownership scope: stamped onto every created task and
    /// verified before any access (see [`ScopeHandle`]). Detached by
    /// default — no isolation until a host binds a scope.
    scope: ScopeHandle,
}

impl TaskManager {
    /// Empty manager; register backends with [`TaskManager::with_backend`].
    /// `events` — D2 sink: every lifecycle event (`task_created` /
    /// `task_status_changed`) is sent here by the manager and nowhere else;
    /// the host bridges it into its Run emitter with session/run envelope
    /// metadata.
    pub fn new(max_tasks: usize, events: Option<UnboundedSender<RunEvent>>) -> Self {
        Self {
            backends: HashMap::new(),
            tasks: Mutex::new(HashMap::new()),
            max_tasks,
            counter: AtomicU64::new(1),
            events,
            store_tx: None,
            scope: ScopeHandle::default(),
        }
    }

    /// Bind the ownership scope handle (host calls once at assembly; the
    /// handle is shared, so the host can update the active scope on user
    /// switch and all access checks follow). Unbound (default) = detached,
    /// no isolation.
    pub fn with_scope(mut self, scope: ScopeHandle) -> Self {
        self.scope = scope;
        self
    }

    /// Scope check at the access boundary: mismatched tasks report the same
    /// `NotFound` as missing ones (no existence leak). Called with the tasks
    /// map lock held; the inner scope lock is sync and uncontended.
    fn scoped_visible(&self, task_scope: &Option<String>) -> bool {
        scope_visible(&self.scope.current(), task_scope)
    }

    /// Builder-style backend registration; later registration of the same
    /// kind replaces the earlier one (host assembly order decides).
    pub fn with_backend(mut self, backend: Arc<dyn TaskBackend>) -> Self {
        self.backends.insert(backend.kind(), backend);
        self
    }

    /// Enable D5 write-through persistence. Spawns a dedicated writer task
    /// that consumes record snapshots in mutation order — must be called
    /// inside a tokio runtime.
    pub fn with_store(self, store: Arc<dyn TaskStore>) -> Self {
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<TaskRecord>();
        tokio::spawn(async move {
            while let Some(record) = rx.recv().await {
                if let Err(e) = store.save(&record).await {
                    tracing::warn!(task = %record.task.id.0, "astra-task: persist failed: {e}");
                }
            }
        });
        Self {
            store_tx: Some(tx),
            ..self
        }
    }

    /// Ship a record snapshot to the store writer (D5). Called with the map
    /// lock held so snapshots are ordered by mutation; fire-and-forget —
    /// persistence problems never fail task operations.
    fn persist(&self, tasks: &HashMap<TaskId, TaskRecord>, id: &TaskId) {
        if let Some(tx) = &self.store_tx {
            if let Some(record) = tasks.get(id) {
                let _ = tx.send(record.clone());
            }
        }
    }

    /// Restart recovery: load persisted
    /// records into memory. Terminal records are restored verbatim (results
    /// stay retrievable). Non-terminal tasks are marked `Failed` (the
    /// runtime restarted — child processes do not survive the host) with
    /// one frozen-semantics exception: `SubmissionUnknown` is **preserved**
    /// as-is — the provider may have accepted the request, and collapsing
    /// it into `Failed` is forbidden; the next
    /// `refresh` resolves it idempotently via the persisted client request
    /// id. The live set is bounded to the newest `max_tasks` records (D7);
    /// older history stays queryable in the store only.
    /// Must be called inside a tokio runtime.
    pub async fn restore(
        max_tasks: usize,
        events: Option<UnboundedSender<RunEvent>>,
        store: Arc<dyn TaskStore>,
    ) -> Result<Self> {
        let mgr = Self::new(max_tasks, events).with_store(store.clone());
        let mut records = store.load_all().await?;
        records.sort_by_key(|r| std::cmp::Reverse(r.task.updated_at_ms));
        let mut max_n: u64 = 0;
        {
            let mut tasks = mgr.tasks.lock().await;
            for mut rec in records {
                // D5 + v1.1: non-terminal tasks die with the runtime —
                // EXCEPT `SubmissionUnknown`, whose meaning must never
                // collapse into `Failed`: the request may have been accepted
                // and billed, and the persisted client request id keeps it
                // resolvable via refresh → TaskBackend::resolve.
                if !rec.task.status.is_terminal()
                    && rec.task.status != TaskStatus::SubmissionUnknown
                {
                    rec.task.status = TaskStatus::Failed;
                    rec.result = Some(TaskResult::failed("runtime restarted; task interrupted"));
                    rec.task.updated_at_ms = now_ms();
                }
                if let Some(n) = rec
                    .task
                    .id
                    .0
                    .strip_prefix("task_")
                    .and_then(|s| s.parse::<u64>().ok())
                {
                    max_n = max_n.max(n);
                }
                if tasks.len() >= max_tasks {
                    break;
                }
                let rec_id = rec.task.id.clone();
                tasks.insert(rec_id.clone(), rec);
                mgr.persist(&tasks, &rec_id);
            }
        }
        mgr.counter.store(max_n + 1, Ordering::Relaxed);
        Ok(mgr)
    }

    /// Accept a task, route to its backend, and move it to `Running` (or,
    /// for ambiguity-aware submissions, park it in `SubmissionUnknown`).
    ///
    /// Backend failure lands the task in `Failed` with the record kept —
    /// observability over silent drops — and the error is also returned.
    /// An unknown submission outcome  never collapses into
    /// `Failed`: the request may have been accepted and billed.
    pub async fn start(&self, req: StartRequest) -> Result<TaskView> {
        let kind = req.source.backend_kind();
        let backend = self.backends.get(kind).ok_or_else(|| {
            Error::Other(format!(
                "astra-task: no backend registered for kind '{kind}'"
            ))
        })?;

        let id = self.mint_record(req.run_id, req.source).await?;

        // backend.start runs outside the map lock: backends may be slow
        // (process spawn, network) and must not block status/list.
        let record = {
            let mut tasks = self.tasks.lock().await;
            tasks.get_mut(&id).expect("just inserted").clone()
        };
        match backend.start_outcome(&record.task).await {
            Ok(StartOutcome::Started(handle)) => {
                self.mark_running(id.clone(), handle).await?;
            }
            Ok(StartOutcome::SubmissionUnknown { reason }) => {
                // Park the task in
                // SubmissionUnknown; resolution goes through refresh →
                // TaskBackend::resolve. The record is kept (and persisted)
                // so the host can drive or inspect the recovery.
                self.apply(id.clone(), TaskStatus::SubmissionUnknown)
                    .await?;
                self.emit_created(&id).await;
                tracing::warn!(
                    task = %id.0,
                    "astra-task: submission outcome unknown, parked for resolution: {reason}"
                );
            }
            Err(e) => {
                // Created → Failed; keep the record for observability.
                let _ = self.apply(id.clone(), TaskStatus::Failed).await;
                let mut tasks = self.tasks.lock().await;
                if let Some(r) = tasks.get_mut(&id) {
                    r.result = Some(TaskResult::failed(format!("backend start failed: {e}")));
                }
                self.persist(&tasks, &id);
                tracing::warn!(task = %id.0, "astra-task: backend start failed: {e}");
                return Err(e);
            }
        }

        let tasks = self.tasks.lock().await;
        Ok(TaskView::from_record(tasks.get(&id).expect("present")))
    }

    /// Adopt an already-started backend execution into the manager.
    ///
    /// Same observable behavior as `start`'s success path (Running, handle,
    /// persist, `task_created`), minus the backend round trip. Every creation
    /// path is bounded by `max_tasks` (D7).
    pub async fn adopt(
        &self,
        run_id: String,
        source: TaskSource,
        handle: TaskHandle,
    ) -> Result<TaskView> {
        let id = self.mint_record(run_id, source).await?;
        self.mark_running(id.clone(), handle).await?;
        let tasks = self.tasks.lock().await;
        Ok(TaskView::from_record(tasks.get(&id).expect("present")))
    }

    /// Mint a task id, bound-check, and insert the `Created` record
    /// (persisting the snapshot). Shared by `start` and `adopt`.
    async fn mint_record(&self, run_id: String, source: TaskSource) -> Result<TaskId> {
        let n = self.counter.fetch_add(1, Ordering::Relaxed);
        let id = TaskId(format!("task_{n}"));
        let now = now_ms();
        let task = Task {
            id: id.clone(),
            run_id,
            source,
            status: TaskStatus::Created,
            created_at_ms: now,
            updated_at_ms: now,
            scope: self.scope.current(),
        };
        let mut tasks = self.tasks.lock().await;
        if tasks.len() >= self.max_tasks {
            return Err(Error::Other(format!(
                "astra-task: tracked tasks reached the limit of {}; refusing to create (bounded failure, D7)",
                self.max_tasks
            )));
        }
        tasks.insert(
            id.clone(),
            TaskRecord {
                task,
                handle: None,
                result: None,
            },
        );
        self.persist(&tasks, &id);
        Ok(id)
    }

    /// Created → Running, attach the live handle, persist, emit
    /// `task_created` (D2). Shared success tail of `start` and `adopt`.
    async fn mark_running(&self, id: TaskId, handle: TaskHandle) -> Result<()> {
        {
            let mut tasks = self.tasks.lock().await;
            let r = tasks
                .get_mut(&id)
                .ok_or_else(|| Error::NotFound(format!("task {}", id.0)))?;
            r.handle = Some(handle);
            self.persist(&tasks, &id);
        }
        self.apply(id.clone(), TaskStatus::Running).await?;
        self.emit_created(&id).await;
        Ok(())
    }

    /// D2: `task_created` describes the task for the host UI; description
    /// is human-readable (command / tool name / generation binding).
    async fn emit_created(&self, id: &TaskId) {
        let (kind, description) = {
            let tasks = self.tasks.lock().await;
            match tasks.get(id) {
                Some(r) => (
                    r.task.source.backend_kind(),
                    describe_source(&r.task.source),
                ),
                None => return,
            }
        };
        self.emit(RunEvent::TaskCreated {
            task_id: id.0.clone(),
            source: kind.into(),
            description,
        });
    }

    /// Current status without consulting the backend.
    pub async fn status(&self, id: &TaskId) -> Result<TaskStatus> {
        let tasks = self.tasks.lock().await;
        let r = tasks
            .get(id)
            .ok_or_else(|| Error::NotFound(format!("task {}", id.0)))?;
        if !self.scoped_visible(&r.task.scope) {
            return Err(Error::NotFound(format!("task {}", id.0)));
        }
        Ok(r.task.status)
    }

    /// Backend handle of a task without consulting the backend (scope-checked;
    /// `None` = unknown id or another scope's task). Lets hosts resolve an
    /// adopted handle's external id — e.g. shell tools mapping the unified
    /// `task_N` id back to the managed process.
    pub async fn handle(&self, id: &TaskId) -> Option<TaskHandle> {
        let tasks = self.tasks.lock().await;
        let r = tasks.get(id)?;
        if !self.scoped_visible(&r.task.scope) {
            return None;
        }
        r.handle.clone()
    }

    /// Poll the backend and apply whatever transition it reports.
    /// Terminal results seen here are cached (D4). Repeated `refresh` on a
    /// terminal task is a no-op (absorbing states, no backend round trip).
    ///
    /// For tasks parked in `SubmissionUnknown`  there is no
    /// handle; `refresh` is the resolution trigger: it calls
    /// [`TaskBackend::resolve`], which re-uses the persisted client request
    /// id.
    pub async fn refresh(&self, id: &TaskId) -> Result<TaskStatus> {
        let (task_snapshot, handle, status) = {
            let tasks = self.tasks.lock().await;
            let r = tasks
                .get(id)
                .ok_or_else(|| Error::NotFound(format!("task {}", id.0)))?;
            if !self.scoped_visible(&r.task.scope) {
                return Err(Error::NotFound(format!("task {}", id.0)));
            }
            (r.task.clone(), r.handle.clone(), r.task.status)
        };
        if status.is_terminal() {
            return Ok(status);
        }
        if status == TaskStatus::SubmissionUnknown {
            let backend = self.backend_for(id).await?;
            return match backend.resolve(&task_snapshot).await {
                Ok(Some(handle)) => {
                    {
                        let mut tasks = self.tasks.lock().await;
                        if let Some(r) = tasks.get_mut(id) {
                            r.handle = Some(handle);
                        }
                        self.persist(&tasks, id);
                    }
                    self.apply(id.clone(), TaskStatus::Running).await?;
                    self.status(id).await
                }
                Ok(None) => {
                    // Still unknown (transient provider outage): keep the
                    // ambiguous state until the next refresh.
                    Ok(TaskStatus::SubmissionUnknown)
                }
                Err(e) => {
                    // Definitive resolution failure (request rejected or
                    // invalid): cache the reason, then land Failed.
                    {
                        let mut tasks = self.tasks.lock().await;
                        if let Some(r) = tasks.get_mut(id) {
                            r.result = Some(TaskResult::failed(format!(
                                "submission resolution failed: {e}"
                            )));
                        }
                        self.persist(&tasks, id);
                    }
                    self.apply(id.clone(), TaskStatus::Failed).await?;
                    self.status(id).await
                }
            };
        }
        let handle = handle
            .ok_or_else(|| Error::Other(format!("astra-task: task {} has no handle yet", id.0)))?;
        let backend = self.backend_for(id).await?;
        let reported = backend.status(&handle).await?;
        if reported == status {
            return Ok(status);
        }
        // Terminal: fetch and cache the result BEFORE applying the
        // transition — apply emits `task_status_changed` and reads the
        // cached reason into the event's `error` field; caching after would
        // race the emit (D2).
        let terminal_result = if reported.is_terminal() {
            backend.result(&handle).await.ok()
        } else {
            None
        };
        if let Some(result) = &terminal_result {
            let mut tasks = self.tasks.lock().await;
            if let Some(r) = tasks.get_mut(id) {
                r.result = Some(result.clone());
            }
            self.persist(&tasks, id);
        }
        self.apply(id.clone(), reported).await?;
        self.status(id).await
    }

    /// Terminal-only result retrieval (D4). `Completed` results are cached;
    /// other terminals keep whatever the backend reported at transition time.
    pub async fn result(&self, id: &TaskId) -> Result<TaskResult> {
        let (handle, status, cached) = {
            let tasks = self.tasks.lock().await;
            let r = tasks
                .get(id)
                .ok_or_else(|| Error::NotFound(format!("task {}", id.0)))?;
            if !self.scoped_visible(&r.task.scope) {
                return Err(Error::NotFound(format!("task {}", id.0)));
            }
            (r.handle.clone(), r.task.status, r.result.clone())
        };
        if !status.is_terminal() {
            return Err(Error::Other(format!(
                "astra-task: task {} is not terminal ({}); result unavailable",
                id.0, "non-terminal"
            )));
        }
        if let Some(cached) = cached {
            return Ok(cached);
        }
        let handle = handle
            .ok_or_else(|| Error::Other(format!("astra-task: task {} has no handle", id.0)))?;
        let backend = self.backend_for(id).await?;
        let result = backend.result(&handle).await?;
        {
            let mut tasks = self.tasks.lock().await;
            if let Some(r) = tasks.get_mut(id) {
                r.result = Some(result.clone());
            }
            self.persist(&tasks, id);
        }
        Ok(result)
    }

    /// Cancel a non-terminal task.
    /// `task_cancel` is a side-effectful tool for the host's permission
    /// pipeline (D3); the manager itself is permission-free.
    ///
    /// Returns how the cancellation landed:
    /// - `Confirmed`: provider confirmed (or execution was local); the task
    ///   is `Cancelled` locally.
    /// - `Requested`: accepted but unconfirmed. With a live handle the task
    ///   moves to `Cancelling` and keeps being tracked; for ambiguous
    ///   submissions (no handle) local tracking stops via `Cancelled` while
    ///   the remote task, if any, may still exist and bill.
    /// - `Unsupported`: the provider cannot cancel; no local transition —
    ///   the task keeps running and the caller decides.
    pub async fn cancel(&self, id: &TaskId) -> Result<CancelOutcome> {
        let (handle, status) = {
            let tasks = self.tasks.lock().await;
            let r = tasks
                .get(id)
                .ok_or_else(|| Error::NotFound(format!("task {}", id.0)))?;
            if !self.scoped_visible(&r.task.scope) {
                return Err(Error::NotFound(format!("task {}", id.0)));
            }
            (r.handle.clone(), r.task.status)
        };
        if status.is_terminal() {
            return Err(Error::Other(format!(
                "astra-task: task {} is terminal ({status:?}); cannot cancel",
                id.0
            )));
        }
        if status == TaskStatus::SubmissionUnknown {
            // No handle: nothing can be sent to the provider. This is an
            // explicit local decision to stop tracking; the remote task (if
            // it exists) may still complete and bill.
            self.apply(id.clone(), TaskStatus::Cancelled).await?;
            tracing::warn!(
                task = %id.0,
                "astra-task: cancelled an ambiguous submission; remote state remains unknown"
            );
            return Ok(CancelOutcome::Requested);
        }
        match handle {
            None => {
                // Not started yet (Created): the transition table rejects
                // Created → Cancelled — keep surfacing that as an error.
                self.apply(id.clone(), TaskStatus::Cancelled).await?;
                Ok(CancelOutcome::Confirmed)
            }
            Some(handle) => {
                let backend = self.backend_for(id).await?;
                let outcome = backend.cancel_detailed(&handle).await?;
                match outcome {
                    CancelOutcome::Confirmed => {
                        self.apply(id.clone(), TaskStatus::Cancelled).await?;
                    }
                    CancelOutcome::Requested => {
                        self.apply(id.clone(), TaskStatus::Cancelling).await?;
                    }
                    // No transition: the caller decides (retry later, or
                    // let the task finish and fetch its result).
                    CancelOutcome::Unsupported => {}
                }
                Ok(outcome)
            }
        }
    }

    /// All tasks visible under the current scope, creation order (counter
    /// order) not guaranteed — callers sort by timestamps if they care.
    pub async fn list(&self) -> Vec<TaskView> {
        let tasks = self.tasks.lock().await;
        tasks
            .values()
            .filter(|r| self.scoped_visible(&r.task.scope))
            .map(TaskView::from_record)
            .collect()
    }

    /// D2: the only place lifecycle events are born. Fire-and-forget —
    /// a closed/slow sink never blocks or fails task operations.
    fn emit(&self, event: RunEvent) {
        if let Some(tx) = &self.events {
            let _ = tx.send(event);
        }
    }

    /// Apply the frozen transition table under the map lock. This is the
    /// only mutation path for `task.status`.
    async fn apply(&self, id: TaskId, to: TaskStatus) -> Result<TaskStatus> {
        let mut tasks = self.tasks.lock().await;
        let r = tasks
            .get_mut(&id)
            .ok_or_else(|| Error::NotFound(format!("task {}", id.0)))?;
        let next = r.task.status.transition(to).map_err(|illegal| {
            Error::Other(format!(
                "astra-task: illegal status transition {:?} → {illegal:?} (task {})",
                r.task.status, id.0
            ))
        })?;
        r.task.status = next;
        r.task.updated_at_ms = now_ms();
        // D2: every observed transition (not just manager-initiated ones)
        // becomes a `task_status_changed`; terminal failures carry the
        // cached reason when available.
        let error = if r.task.status == TaskStatus::Failed {
            r.result
                .as_ref()
                .map(|res| res.text.lines().next().unwrap_or_default().to_string())
        } else {
            None
        };
        self.emit(RunEvent::TaskStatusChanged {
            task_id: id.0.clone(),
            status: task_status_tag(r.task.status).into(),
            done: r.task.status.is_terminal(),
            error,
        });
        self.persist(&tasks, &id);
        Ok(next)
    }

    async fn backend_for(&self, id: &TaskId) -> Result<Arc<dyn TaskBackend>> {
        let kind = {
            let tasks = self.tasks.lock().await;
            let r = tasks
                .get(id)
                .ok_or_else(|| Error::NotFound(format!("task {}", id.0)))?;
            r.task.source.backend_kind()
        };
        self.backends.get(kind).cloned().ok_or_else(|| {
            Error::Other(format!(
                "astra-task: no backend registered for kind '{kind}'"
            ))
        })
    }
}

#[cfg(test)]
#[path = "manager_tests.rs"]
pub(crate) mod tests;
