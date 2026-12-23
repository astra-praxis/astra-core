//! TaskManager: the single aggregation point for task lifecycle.
//!
//! Invariants frozen here:
//! - every status change goes through the transition table;
//! - `max_tasks` bounds active (non-terminal) records (bounded failure over silent pile-up);
//! - `max_terminal_cache` bounds terminal records kept in memory; evicting a
//!   terminal record from memory never deletes it from `TaskStore`, and cache
//!   misses read through `TaskStore::get` without overwriting newer live state;
//! - `result` is terminal-only and cached for `Completed` tasks;
//! - the manager holds all state — backends stay stateless.

use crate::backend::{CancelOutcome, StartOutcome, TaskBackend};
use crate::store::TaskStore;
use crate::task::{
    scope_visible, ScopeHandle, Task, TaskHandle, TaskId, TaskResult, TaskSource, TaskStatus,
};
use astra_error::{Error, Result};
use astra_events::RunEvent;
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio::sync::mpsc::UnboundedSender;
use tokio::sync::{watch, Mutex};
use tokio_util::sync::CancellationToken;

/// Default active (non-terminal) task bound; host config overrides.
pub const DEFAULT_MAX_TASKS: usize = 256;

/// Default bounded in-memory cache size for terminal task records.
/// Evicted terminal records remain persisted in `TaskStore` and are served on
/// demand via read-through.
pub const DEFAULT_MAX_TERMINAL_CACHE: usize = 256;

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

#[derive(Default)]
struct TaskMapState {
    /// Non-terminal tasks, bounded by `max_tasks`.
    active: HashMap<TaskId, TaskRecord>,
    /// Bounded in-memory cache of terminal tasks, bounded by `max_terminal_cache`.
    terminal_cache: HashMap<TaskId, TaskRecord>,
    /// FIFO insertion order of `terminal_cache` keys (oldest at front).
    terminal_order: VecDeque<TaskId>,
}

impl TaskMapState {
    fn get(&self, id: &TaskId) -> Option<&TaskRecord> {
        self.active.get(id).or_else(|| self.terminal_cache.get(id))
    }

    fn get_mut(&mut self, id: &TaskId) -> Option<&mut TaskRecord> {
        if let Some(rec) = self.active.get_mut(id) {
            return Some(rec);
        }
        self.terminal_cache.get_mut(id)
    }

    /// Move or insert a terminal record into the bounded terminal cache.
    /// Returns any evicted records (including `record` itself when
    /// `max_terminal_cache == 0`) so the caller can ensure they are persisted
    /// to `TaskStore` without holding the map lock.
    fn insert_terminal(
        &mut self,
        record: TaskRecord,
        max_terminal_cache: usize,
    ) -> Vec<TaskRecord> {
        let id = record.task.id.clone();
        self.active.remove(&id);

        if max_terminal_cache == 0 {
            self.terminal_cache.remove(&id);
            self.terminal_order.retain(|existing| existing != &id);
            return vec![record];
        }

        match self.terminal_cache.entry(id.clone()) {
            std::collections::hash_map::Entry::Occupied(mut occupied) => {
                occupied.insert(record);
                return Vec::new();
            }
            std::collections::hash_map::Entry::Vacant(vacant) => {
                vacant.insert(record);
            }
        }
        self.terminal_order.push_back(id);

        let mut evicted = Vec::new();
        while self.terminal_cache.len() > max_terminal_cache {
            let Some(oldest_id) = self.terminal_order.pop_front() else {
                break;
            };
            if let Some(old_rec) = self.terminal_cache.remove(&oldest_id) {
                evicted.push(old_rec);
            }
        }
        evicted
    }
}

pub struct TaskManager {
    backends: HashMap<&'static str, Arc<dyn TaskBackend>>,
    tasks: Mutex<TaskMapState>,
    /// Maximum number of concurrent active (non-terminal) tasks.
    max_tasks: usize,
    /// Maximum number of terminal tasks cached in memory.
    max_terminal_cache: usize,
    counter: AtomicU64,
    /// D2 single aggregation point: lifecycle events are emitted only here;
    /// hosts bridge the stream into their Run emitter (session/run envelope).
    /// `None` = silent operation (tests, hosts not yet wired).
    events: Option<UnboundedSender<RunEvent>>,
    /// Direct store handle used for cache-miss read-through and synchronous
    /// flush before terminal cache eviction.
    store: Option<Arc<dyn TaskStore>>,
    /// D5 write-through: every mutation ships the full record snapshot to a
    /// dedicated single-consumer writer task (ordering preserved, no lock
    /// held across awaits, task operations never fail on store errors).
    /// `None` = memory-only (tests, hosts without persistence).
    store_tx: Option<UnboundedSender<TaskRecord>>,
    /// Host-bound ownership scope: stamped onto every created task and
    /// verified before any access (see [`ScopeHandle`]). Detached by
    /// default — no isolation until a host binds a scope.
    scope: ScopeHandle,
    /// Monotonically increasing version bumped on every status transition so
    /// `wait_terminal` waiters never miss notifications or steal wakeups
    /// from one another.
    state_version: watch::Sender<u64>,
}

impl TaskManager {
    /// Empty manager; register backends with [`TaskManager::with_backend`].
    /// `max_tasks` bounds active (non-terminal) tasks; terminal tasks live in
    /// a separate bounded cache (default [`DEFAULT_MAX_TERMINAL_CACHE`]).
    /// `events` — D2 sink: every lifecycle event (`task_created` /
    /// `task_status_changed`) is sent here by the manager and nowhere else;
    /// the host bridges it into its Run emitter with session/run envelope
    /// metadata.
    pub fn new(max_tasks: usize, events: Option<UnboundedSender<RunEvent>>) -> Self {
        let (state_version, _rx) = watch::channel(0u64);
        Self {
            backends: HashMap::new(),
            tasks: Mutex::new(TaskMapState::default()),
            max_tasks,
            max_terminal_cache: DEFAULT_MAX_TERMINAL_CACHE,
            counter: AtomicU64::new(1),
            events,
            store: None,
            store_tx: None,
            scope: ScopeHandle::default(),
            state_version,
        }
    }

    /// Configure the bounded in-memory cache size for terminal task records.
    /// Evicted terminal records remain persisted in `TaskStore` (when
    /// configured) and are served via read-through.
    pub fn with_max_terminal_cache(mut self, max_terminal_cache: usize) -> Self {
        self.max_terminal_cache = max_terminal_cache;
        self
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
    /// map lock held or on a loaded record; the inner scope lock is sync and
    /// uncontended.
    fn scoped_visible(&self, task_scope: &Option<String>) -> bool {
        scope_visible(&self.scope.current(), task_scope)
    }

    /// Builder-style backend registration; later registration of the same
    /// kind replaces the earlier one (host assembly order decides).
    pub fn with_backend(mut self, backend: Arc<dyn TaskBackend>) -> Self {
        self.backends.insert(backend.kind(), backend);
        self
    }

    /// Enable D5 write-through persistence and cache-miss read-through.
    /// Spawns a dedicated writer task that consumes record snapshots in
    /// mutation order — must be called inside a tokio runtime.
    pub fn with_store(self, store: Arc<dyn TaskStore>) -> Self {
        let writer_store = Arc::clone(&store);
        let (tx, mut rx) = tokio::sync::mpsc::unbounded_channel::<TaskRecord>();
        tokio::spawn(async move {
            while let Some(record) = rx.recv().await {
                if let Err(e) = writer_store.save(&record).await {
                    tracing::warn!(task = %record.task.id.0, "astra-task: persist failed: {e}");
                }
            }
        });
        Self {
            store: Some(store),
            store_tx: Some(tx),
            ..self
        }
    }

    /// Ship a record snapshot to the store writer (D5). Called with the map
    /// lock held so snapshots are ordered by mutation; fire-and-forget —
    /// persistence problems never fail task operations.
    fn persist(&self, state: &TaskMapState, id: &TaskId) {
        if let Some(tx) = &self.store_tx {
            if let Some(record) = state.get(id) {
                let _ = tx.send(record.clone());
            }
        }
    }

    /// Ensure evicted terminal records are durably written to `TaskStore`
    /// before returning so an immediate read-through cannot race the
    /// background write-through channel.
    async fn flush_evicted(&self, evicted: Vec<TaskRecord>) {
        let Some(store) = &self.store else {
            return;
        };
        for record in evicted {
            if let Err(e) = store.save(&record).await {
                tracing::warn!(
                    task = %record.task.id.0,
                    "astra-task: failed to flush evicted terminal record to store: {e}"
                );
            }
        }
    }

    /// Look up a record in memory (`active` then `terminal_cache`), falling
    /// back to `TaskStore::get` on cache miss.
    ///
    /// Semantics:
    /// - `Err(Error::Storage(_))` (or any store error) propagates as-is —
    ///   never conflated with `NotFound`.
    /// - `Ok(None)` from store (or no store configured) yields `Error::NotFound`.
    /// - On store hit, re-acquires the lock before backfilling `terminal_cache`
    ///   and refuses to overwrite if `active` or `terminal_cache` already
    ///   contains `id` (prevents stale read-through from clobbering concurrent
    ///   state updates).
    async fn load_record(&self, id: &TaskId) -> Result<TaskRecord> {
        {
            let state = self.tasks.lock().await;
            if let Some(rec) = state.get(id) {
                if !self.scoped_visible(&rec.task.scope) {
                    return Err(Error::NotFound(format!("task {}", id.0)));
                }
                return Ok(rec.clone());
            }
        }

        let Some(store) = &self.store else {
            return Err(Error::NotFound(format!("task {}", id.0)));
        };

        let Some(rec) = store.get(id).await? else {
            return Err(Error::NotFound(format!("task {}", id.0)));
        };

        if !self.scoped_visible(&rec.task.scope) {
            return Err(Error::NotFound(format!("task {}", id.0)));
        }

        let (resolved, evicted) = {
            let mut state = self.tasks.lock().await;
            if let Some(live) = state.active.get(id) {
                if !self.scoped_visible(&live.task.scope) {
                    return Err(Error::NotFound(format!("task {}", id.0)));
                }
                (live.clone(), Vec::new())
            } else if let Some(cached) = state.terminal_cache.get(id) {
                if !self.scoped_visible(&cached.task.scope) {
                    return Err(Error::NotFound(format!("task {}", id.0)));
                }
                (cached.clone(), Vec::new())
            } else if rec.task.status.is_terminal() && self.max_terminal_cache > 0 {
                let evicted = state.insert_terminal(rec.clone(), self.max_terminal_cache);
                (rec, evicted)
            } else {
                (rec, Vec::new())
            }
        };
        if !evicted.is_empty() {
            self.flush_evicted(evicted).await;
        }
        Ok(resolved)
    }

    /// Restart recovery: load persisted records into memory.
    /// Terminal records are restored verbatim (newest `max_terminal_cache`
    /// cached in memory; older terminal history stays in `TaskStore` and is
    /// served on demand via read-through). Non-terminal tasks are marked
    /// `Failed` (the runtime restarted — child processes do not survive the
    /// host) with one frozen-semantics exception: `SubmissionUnknown` is
    /// **preserved** as-is in the active set — the provider may have accepted
    /// the request, and collapsing it into `Failed` is forbidden; the next
    /// `refresh` resolves it idempotently via the persisted client request id.
    /// Must be called inside a tokio runtime.
    pub async fn restore(
        max_tasks: usize,
        events: Option<UnboundedSender<RunEvent>>,
        store: Arc<dyn TaskStore>,
    ) -> Result<Self> {
        let mgr = Self::new(max_tasks, events).with_store(store.clone());
        let snapshot = store.load_for_restore(mgr.max_terminal_cache).await?;

        // First mark interrupted non-terminal records Failed and persist the
        // updated snapshots to the store before populating the bounded caches.
        let mut preserved_active = Vec::new();
        let mut terminal_candidates = snapshot.recent_terminal;
        for mut rec in snapshot.non_terminal {
            if rec.task.status == TaskStatus::SubmissionUnknown {
                preserved_active.push(rec);
            } else {
                rec.task.status = TaskStatus::Failed;
                rec.result = Some(TaskResult::failed("runtime restarted; task interrupted"));
                rec.task.updated_at_ms = now_ms();
                store.save(&rec).await?;
                terminal_candidates.push(rec);
            }
        }

        // Keep newest `max_terminal_cache` terminal records (combining prior
        // terminals and newly-marked interrupted failures).
        terminal_candidates.sort_by_key(|r| std::cmp::Reverse(r.task.updated_at_ms));
        preserved_active.sort_by_key(|r| std::cmp::Reverse(r.task.updated_at_ms));

        {
            let mut state = mgr.tasks.lock().await;
            for rec in terminal_candidates.into_iter().take(mgr.max_terminal_cache) {
                let id = rec.task.id.clone();
                state.terminal_cache.insert(id.clone(), rec);
                // Records are sorted newest-first; push_front keeps oldest at
                // the front for FIFO eviction.
                state.terminal_order.push_front(id);
            }

            let mut dropped_unknown = 0usize;
            for rec in preserved_active {
                if state.active.len() < mgr.max_tasks {
                    state.active.insert(rec.task.id.clone(), rec);
                } else {
                    dropped_unknown += 1;
                }
            }
            if dropped_unknown > 0 {
                tracing::warn!(
                    dropped = dropped_unknown,
                    max_tasks = mgr.max_tasks,
                    "astra-task: restored SubmissionUnknown records exceeded max_tasks; \
                     excess records remain persisted in TaskStore and can still be queried/cancelled by id"
                );
            }
        }
        mgr.counter
            .store(snapshot.max_numeric_id + 1, Ordering::Relaxed);
        Ok(mgr)
    }

    /// Accept a task, route to its backend, and move it to `Running` (or,
    /// for ambiguity-aware submissions, park it in `SubmissionUnknown`).
    ///
    /// Backend failure lands the task in `Failed` with the record kept —
    /// observability over silent drops — and the error is also returned.
    /// An unknown submission outcome never collapses into `Failed`: the
    /// request may have been accepted and billed.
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
            let state = self.tasks.lock().await;
            state.active.get(&id).expect("just inserted").clone()
        };
        match backend.start_outcome(&record.task).await {
            Ok(StartOutcome::Started(handle)) => {
                self.mark_running(id.clone(), handle).await?;
            }
            Ok(StartOutcome::SubmissionUnknown { reason }) => {
                // Park the task in SubmissionUnknown; resolution goes through
                // refresh → TaskBackend::resolve. The record is kept (and
                // persisted) so the host can drive or inspect the recovery.
                self.apply(id.clone(), TaskStatus::SubmissionUnknown)
                    .await?;
                self.emit_created(&id).await;
                tracing::warn!(
                    task = %id.0,
                    "astra-task: submission outcome unknown, parked for resolution: {reason}"
                );
            }
            Err(e) => {
                // Attach failure reason BEFORE transitioning to terminal Failed
                // so the event, write-through, and any immediate eviction carry
                // the complete record.
                {
                    let mut state = self.tasks.lock().await;
                    if let Some(r) = state.get_mut(&id) {
                        r.result = Some(TaskResult::failed(format!("backend start failed: {e}")));
                    }
                    self.persist(&state, &id);
                }
                let _ = self.apply(id.clone(), TaskStatus::Failed).await;
                tracing::warn!(task = %id.0, "astra-task: backend start failed: {e}");
                return Err(e);
            }
        }

        let state = self.tasks.lock().await;
        Ok(TaskView::from_record(state.get(&id).expect("present")))
    }

    /// Adopt an already-started backend execution into the manager.
    ///
    /// Same observable behavior as `start`'s success path (Running, handle,
    /// persist, `task_created`), minus the backend round trip. Every creation
    /// path is bounded by `max_tasks` (active tasks only).
    pub async fn adopt(
        &self,
        run_id: String,
        source: TaskSource,
        handle: TaskHandle,
    ) -> Result<TaskView> {
        let id = self.mint_record(run_id, source).await?;
        self.mark_running(id.clone(), handle).await?;
        let state = self.tasks.lock().await;
        Ok(TaskView::from_record(state.get(&id).expect("present")))
    }

    /// Mint a task id, check the active-task bound, and insert the `Created`
    /// record (persisting the snapshot). Shared by `start` and `adopt`.
    async fn mint_record(&self, run_id: String, source: TaskSource) -> Result<TaskId> {
        let mut state = self.tasks.lock().await;
        if state.active.len() >= self.max_tasks {
            return Err(Error::Other(format!(
                "astra-task: active tasks reached the limit of {}; refusing to create (bounded failure, D7)",
                self.max_tasks
            )));
        }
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
        state.active.insert(
            id.clone(),
            TaskRecord {
                task,
                handle: None,
                result: None,
            },
        );
        self.persist(&state, &id);
        Ok(id)
    }

    /// Created → Running, attach the live handle, persist, emit
    /// `task_created` (D2). Shared success tail of `start` and `adopt`.
    async fn mark_running(&self, id: TaskId, handle: TaskHandle) -> Result<()> {
        {
            let mut state = self.tasks.lock().await;
            let r = state
                .active
                .get_mut(&id)
                .ok_or_else(|| Error::NotFound(format!("task {}", id.0)))?;
            r.handle = Some(handle);
            self.persist(&state, &id);
        }
        self.apply(id.clone(), TaskStatus::Running).await?;
        self.emit_created(&id).await;
        Ok(())
    }

    /// D2: `task_created` describes the task for the host UI; description
    /// is human-readable (command / tool name / generation binding).
    async fn emit_created(&self, id: &TaskId) {
        let (kind, description) = {
            let state = self.tasks.lock().await;
            match state.get(id) {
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

    /// Current status without consulting the backend (reads through `TaskStore`
    /// on terminal cache miss).
    pub async fn status(&self, id: &TaskId) -> Result<TaskStatus> {
        Ok(self.load_record(id).await?.task.status)
    }

    /// Wait until `id` reaches any terminal [`TaskStatus`], returning that status.
    ///
    /// Semantics:
    /// - Checks current state before blocking (including `TaskStore` read-through
    ///   for evicted terminal tasks); already-terminal tasks return immediately.
    /// - Subscribes to the internal version watch *before* reading state so
    ///   transitions cannot be missed and concurrent waiters never steal wakeups.
    /// - Cancelling `cancel` or hitting `timeout` aborts only this wait — the
    ///   underlying task keeps running untouched.
    /// - Unknown or out-of-scope tasks return `Err(Error::NotFound(_))`;
    ///   `TaskStore` errors propagate as-is.
    pub async fn wait_terminal(
        &self,
        id: &TaskId,
        timeout: Option<Duration>,
        cancel: Option<&CancellationToken>,
    ) -> Result<TaskStatus> {
        let mut rx = self.state_version.subscribe();
        let deadline = timeout.map(|d| tokio::time::Instant::now() + d);

        loop {
            let _ = rx.borrow_and_update();

            let rec = self.load_record(id).await?;
            if rec.task.status.is_terminal() {
                return Ok(rec.task.status);
            }

            tokio::select! {
                biased;
                _ = async {
                    match cancel {
                        Some(token) => token.cancelled().await,
                        None => std::future::pending::<()>().await,
                    }
                } => {
                    return Err(Error::Cancelled);
                }
                _ = async {
                    match deadline {
                        Some(d) => tokio::time::sleep_until(d).await,
                        None => std::future::pending::<()>().await,
                    }
                } => {
                    return Err(Error::Other(format!(
                        "astra-task: timed out waiting for task {} to reach terminal state",
                        id.0
                    )));
                }
                changed = rx.changed() => {
                    if changed.is_err() {
                        let rec = self.load_record(id).await?;
                        if rec.task.status.is_terminal() {
                            return Ok(rec.task.status);
                        }
                        return Err(Error::Other(format!(
                            "astra-task: state watch closed while waiting for task {}",
                            id.0
                        )));
                    }
                }
            }
        }
    }

    /// Wait until at least one task in `ids` reaches a terminal [`TaskStatus`],
    /// returning all currently-terminal `(TaskId, TaskStatus)` pairs in
    /// deduplicated input order.
    ///
    /// Semantics mirror [`TaskManager::wait_terminal`]:
    /// - Empty `ids` returns an error.
    /// - Subscribes to `state_version` before inspecting state (no missed wakeups).
    /// - Unknown or out-of-scope ids return `Err(Error::NotFound(_))`.
    /// - Cancelling `cancel` or hitting `timeout` aborts only this wait; the
    ///   underlying tasks keep running untouched.
    pub async fn wait_any(
        &self,
        ids: &[TaskId],
        timeout: Option<Duration>,
        cancel: Option<&CancellationToken>,
    ) -> Result<Vec<(TaskId, TaskStatus)>> {
        if ids.is_empty() {
            return Err(Error::Other(
                "astra-task: wait_any requires at least one task id".into(),
            ));
        }
        let mut unique_ids: Vec<TaskId> = Vec::with_capacity(ids.len());
        for id in ids {
            if !unique_ids.iter().any(|existing| existing == id) {
                unique_ids.push(id.clone());
            }
        }

        let mut rx = self.state_version.subscribe();
        let deadline = timeout.map(|d| tokio::time::Instant::now() + d);

        loop {
            let _ = rx.borrow_and_update();

            let mut terminal = Vec::new();
            for id in &unique_ids {
                let rec = self.load_record(id).await?;
                if rec.task.status.is_terminal() {
                    terminal.push((id.clone(), rec.task.status));
                }
            }
            if !terminal.is_empty() {
                return Ok(terminal);
            }

            tokio::select! {
                biased;
                _ = async {
                    match cancel {
                        Some(token) => token.cancelled().await,
                        None => std::future::pending::<()>().await,
                    }
                } => {
                    return Err(Error::Cancelled);
                }
                _ = async {
                    match deadline {
                        Some(d) => tokio::time::sleep_until(d).await,
                        None => std::future::pending::<()>().await,
                    }
                } => {
                    return Err(Error::Other(
                        "astra-task: timed out waiting for any task to reach terminal state".into(),
                    ));
                }
                changed = rx.changed() => {
                    if changed.is_err() {
                        let mut terminal = Vec::new();
                        for id in &unique_ids {
                            let rec = self.load_record(id).await?;
                            if rec.task.status.is_terminal() {
                                terminal.push((id.clone(), rec.task.status));
                            }
                        }
                        if !terminal.is_empty() {
                            return Ok(terminal);
                        }
                        return Err(Error::Other(
                            "astra-task: state watch closed while waiting for tasks".into(),
                        ));
                    }
                }
            }
        }
    }

    /// Wait until every task in `ids` reaches a terminal [`TaskStatus`],
    /// returning `(TaskId, TaskStatus)` pairs in deduplicated input order.
    ///
    /// Shares one `timeout` and `cancel` token across the entire set; aborting
    /// the wait leaves all underlying tasks untouched.
    pub async fn wait_all(
        &self,
        ids: &[TaskId],
        timeout: Option<Duration>,
        cancel: Option<&CancellationToken>,
    ) -> Result<Vec<(TaskId, TaskStatus)>> {
        if ids.is_empty() {
            return Err(Error::Other(
                "astra-task: wait_all requires at least one task id".into(),
            ));
        }
        let mut unique_ids: Vec<TaskId> = Vec::with_capacity(ids.len());
        for id in ids {
            if !unique_ids.iter().any(|existing| existing == id) {
                unique_ids.push(id.clone());
            }
        }

        let mut rx = self.state_version.subscribe();
        let deadline = timeout.map(|d| tokio::time::Instant::now() + d);

        loop {
            let _ = rx.borrow_and_update();

            let mut results = Vec::with_capacity(unique_ids.len());
            let mut all_terminal = true;
            for id in &unique_ids {
                let rec = self.load_record(id).await?;
                if !rec.task.status.is_terminal() {
                    all_terminal = false;
                }
                results.push((id.clone(), rec.task.status));
            }
            if all_terminal {
                return Ok(results);
            }

            tokio::select! {
                biased;
                _ = async {
                    match cancel {
                        Some(token) => token.cancelled().await,
                        None => std::future::pending::<()>().await,
                    }
                } => {
                    return Err(Error::Cancelled);
                }
                _ = async {
                    match deadline {
                        Some(d) => tokio::time::sleep_until(d).await,
                        None => std::future::pending::<()>().await,
                    }
                } => {
                    return Err(Error::Other(
                        "astra-task: timed out waiting for all tasks to reach terminal state".into(),
                    ));
                }
                changed = rx.changed() => {
                    if changed.is_err() {
                        let mut results = Vec::with_capacity(unique_ids.len());
                        let mut all_terminal = true;
                        for id in &unique_ids {
                            let rec = self.load_record(id).await?;
                            if !rec.task.status.is_terminal() {
                                all_terminal = false;
                            }
                            results.push((id.clone(), rec.task.status));
                        }
                        if all_terminal {
                            return Ok(results);
                        }
                        return Err(Error::Other(
                            "astra-task: state watch closed while waiting for tasks".into(),
                        ));
                    }
                }
            }
        }
    }

    /// Backend handle of a task without consulting the backend (scope-checked;
    /// `None` = unknown id or another scope's task). Lets hosts resolve an
    /// adopted handle's external id — e.g. shell tools mapping the unified
    /// `task_N` id back to the managed process.
    pub async fn handle(&self, id: &TaskId) -> Option<TaskHandle> {
        {
            let state = self.tasks.lock().await;
            if let Some(r) = state.get(id) {
                if !self.scoped_visible(&r.task.scope) {
                    return None;
                }
                return r.handle.clone();
            }
        }
        self.load_record(id).await.ok().and_then(|r| r.handle)
    }

    /// Poll the backend and apply whatever transition it reports.
    /// Terminal results seen here are cached (D4). Repeated `refresh` on a
    /// terminal task is a no-op (absorbing states, no backend round trip),
    /// including evicted terminal tasks read through from `TaskStore`.
    ///
    /// For tasks parked in `SubmissionUnknown` there is no handle; `refresh`
    /// is the resolution trigger: it calls [`TaskBackend::resolve`], which
    /// re-uses the persisted client request id.
    pub async fn refresh(&self, id: &TaskId) -> Result<TaskStatus> {
        let rec = self.load_record(id).await?;
        let status = rec.task.status;
        let (task_snapshot, handle) = (rec.task, rec.handle);
        if status.is_terminal() {
            return Ok(status);
        }
        if status == TaskStatus::SubmissionUnknown {
            let backend = self.backend_for_kind(task_snapshot.source.backend_kind())?;
            return match backend.resolve(&task_snapshot).await {
                Ok(Some(handle)) => {
                    {
                        let mut state = self.tasks.lock().await;
                        if let Some(r) = state.get_mut(id) {
                            r.handle = Some(handle);
                        }
                        self.persist(&state, id);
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
                        let mut state = self.tasks.lock().await;
                        if let Some(r) = state.get_mut(id) {
                            r.result = Some(TaskResult::failed(format!(
                                "submission resolution failed: {e}"
                            )));
                        }
                        self.persist(&state, id);
                    }
                    self.apply(id.clone(), TaskStatus::Failed).await?;
                    self.status(id).await
                }
            };
        }
        let handle = handle
            .ok_or_else(|| Error::Other(format!("astra-task: task {} has no handle yet", id.0)))?;
        let backend = self.backend_for_kind(task_snapshot.source.backend_kind())?;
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
            let mut state = self.tasks.lock().await;
            if let Some(r) = state.get_mut(id) {
                r.result = Some(result.clone());
            }
            self.persist(&state, id);
        }
        self.apply(id.clone(), reported).await?;
        self.status(id).await
    }

    /// Terminal-only result retrieval (D4). `Completed` results are cached
    /// and read through from `TaskStore` after terminal cache eviction; other
    /// terminals keep whatever the backend reported at transition time.
    pub async fn result(&self, id: &TaskId) -> Result<TaskResult> {
        let mut rec = self.load_record(id).await?;
        if !rec.task.status.is_terminal() {
            return Err(Error::Other(format!(
                "astra-task: task {} is not terminal ({}); result unavailable",
                id.0, "non-terminal"
            )));
        }
        if let Some(cached) = rec.result {
            return Ok(cached);
        }
        let handle = rec
            .handle
            .clone()
            .ok_or_else(|| Error::Other(format!("astra-task: task {} has no handle", id.0)))?;
        let backend = self.backend_for_kind(rec.task.source.backend_kind())?;
        let result = backend.result(&handle).await?;
        {
            let mut state = self.tasks.lock().await;
            if let Some(r) = state.get_mut(id) {
                r.result = Some(result.clone());
                self.persist(&state, id);
            } else if let Some(tx) = &self.store_tx {
                rec.result = Some(result.clone());
                let _ = tx.send(rec);
            }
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
        let rec = self.load_record(id).await?;
        let (handle, status) = (rec.handle, rec.task.status);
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
                let backend = self.backend_for_kind(rec.task.source.backend_kind())?;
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

    /// All in-memory tasks (active + cached terminal) visible under the current
    /// scope, order not guaranteed — callers sort by timestamps if they care.
    pub async fn list(&self) -> Vec<TaskView> {
        let state = self.tasks.lock().await;
        state
            .active
            .values()
            .chain(state.terminal_cache.values())
            .filter(|r| self.scoped_visible(&r.task.scope))
            .map(TaskView::from_record)
            .collect()
    }

    /// Current number of active (non-terminal) tasks in memory (diagnostics /
    /// tests).
    pub async fn active_len(&self) -> usize {
        self.tasks.lock().await.active.len()
    }

    /// Current number of terminal tasks cached in memory (diagnostics / tests).
    pub async fn terminal_cache_len(&self) -> usize {
        self.tasks.lock().await.terminal_cache.len()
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
        let (next, evicted, id_evicted) = {
            let mut state = self.tasks.lock().await;
            let r = state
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
            self.persist(&state, &id);

            let evicted = if next.is_terminal() {
                if let Some(record) = state.active.remove(&id) {
                    state.insert_terminal(record, self.max_terminal_cache)
                } else {
                    Vec::new()
                }
            } else {
                Vec::new()
            };
            let id_evicted = evicted.iter().any(|r| r.task.id == id);
            if !id_evicted {
                self.state_version.send_modify(|v| *v = v.wrapping_add(1));
            }
            (next, evicted, id_evicted)
        };
        if !evicted.is_empty() {
            self.flush_evicted(evicted).await;
            if id_evicted {
                self.state_version.send_modify(|v| *v = v.wrapping_add(1));
            }
        }
        Ok(next)
    }

    fn backend_for_kind(&self, kind: &str) -> Result<Arc<dyn TaskBackend>> {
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
