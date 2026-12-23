//! Subagent delegation: a controlled task-delegation
//! mechanism built on top of the existing Run runtime — not a multi-agent
//! framework. The parent Run's model decides to delegate by calling
//! `delegate_task`; a one-shot child Run executes with its own context,
//! budget and cancellation scope, and returns a bounded summary.
//!
//! Frozen invariants:
//! - the child Run's effective capabilities are a subset of the parent's:
//!   its registry is the captured parent base snapshot minus
//!   [`DELEGATE_TOOL_NAME`] (a construction property, not a convention);
//! - the [`ChildRunBackend`] holds execution truth (status / result / cancel
//!   token); the [`TaskManager`] mirrors it via its standard `refresh` path;
//! - there is exactly ONE completion path: the delegating awaiter writes the
//!   terminal status + result after `run::execute` returns;
//! - child Runs are adopt-then-execute: the manager record exists before the
//!   child starts, so a failed adoption leaves zero residue;
//! - timeout maps to `Cancelled` (the public state machine is never
//!   extended) with the timeout reason preserved in the result text.

use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::time::Duration;

use astra_error::{Error, Result};
use astra_model::{ChatMessage, MessageContent, ModelBackend, Role};
use astra_permission::texts::SharedTextPack;
use astra_permission::{PermissionPrecheck, RuleProvider, ToolPolicy};
use astra_task::backend::{CancelOutcome, TaskBackend};
use astra_task::task::{Task, TaskHandle, TaskId, TaskResult, TaskSource, TaskStatus};
use astra_task::TaskManager;
use astra_tools::manifest::{ToolCategory, ToolRisk};
use astra_tools::tool::{AgentTool, ToolContext, ToolOutput, ToolRegistry};
use async_trait::async_trait;
use serde_json::Value;
use tokio::sync::mpsc;
use tokio::sync::Mutex;
use tokio_util::sync::CancellationToken;

use crate::execution_record::ExecutionRecorder;
use crate::run::{self, RunConfig};
pub use crate::subagent_batch::{
    BatchDelegationItem, BatchDelegationOutcome, BatchDelegationRequest, BatchTaskOutcome,
    DelegateBatchTool, TaskGroupItemSnapshot, TaskGroupItemStatus, TaskGroupSnapshot,
    TaskGroupStatus, DEFAULT_BATCH_SUMMARY_BYTES, DEFAULT_MAX_BATCH_TASKS,
    DEFAULT_MAX_TERMINAL_GROUPS, DELEGATE_BATCH_TOOL_NAME,
};

/// TaskBackend kind and TaskSource routing key for delegated child Runs.
pub const SUBAGENT_BACKEND_KIND: &str = "subagent";

/// The delegation tool's registry name. Removed from every child registry —
/// the structural recursion guard (a child Run can never spawn grand-children).
pub const DELEGATE_TOOL_NAME: &str = "delegate_task";

/// Default `goal` size bound. The goal is the child's
/// only user message and must carry every fact it needs — CJK text costs 3
/// bytes/char, so the historic 4 KiB cap rejected well-formed detailed goals
/// (observed in production: a 4.6 KiB goal bounced, the model retried with a
/// lossy 3.3 KiB one). Hosts can tighten it via `with_goal_max_bytes`.
pub const MAX_GOAL_BYTES: usize = 16 * 1024;
/// `instructions` size bound.
pub const MAX_INSTRUCTIONS_BYTES: usize = 8 * 1024;
/// Summary bound for the text returned into the parent's context (the full
/// result stays retrievable through `task_result`, itself bounded by
/// `astra_task::MAX_RESULT_BYTES`).
pub const DEFAULT_SUMMARY_BYTES: usize = 16 * 1024;
/// Default wall-clock ceiling per delegation.
pub const DEFAULT_CHILD_TIMEOUT: Duration = Duration::from_secs(10 * 60);
/// Default bounded in-memory retention of mirrored terminal child Run cells
/// in [`ChildRunBackend`]. Active cells and unmirrored terminal cells are
/// never evicted.
pub const DEFAULT_MAX_TERMINAL_CELLS: usize = 256;

/// Byte cap for the tool-args preview retained in [`ChildActivity`]. The
/// runtime's own `args_summary` is already bounded; this is a defensive
/// second gate so a backend change can never balloon the snapshot.
const ACTIVITY_SUMMARY_MAX_BYTES: usize = 200;

/// [`RunStatus`] serde name (the spellings frontends already map).
fn run_status_name(status: crate::RunStatus) -> &'static str {
    match status {
        crate::RunStatus::Analyzing => "analyzing",
        crate::RunStatus::ExecutingTool => "executing_tool",
        crate::RunStatus::AwaitingPermission => "awaiting_permission",
        crate::RunStatus::Compacting => "compacting",
        crate::RunStatus::Finalizing => "finalizing",
    }
}

/// What the parent's model submits with one delegation.
/// Deliberately minimal: no model choice, no profile, no capabilities —
/// v1 keeps every extension point at the host assembly boundary.
#[derive(Debug, Clone)]
pub struct DelegationRequest {
    /// Self-contained child goal; becomes the child Run's only user message.
    /// The parent conversation is never forwarded — whatever facts the child
    /// needs must be stated here.
    pub goal: String,
    /// Execution constraints merged into the child system prompt.
    pub instructions: Option<String>,
    /// Requested turn budget; clamped to the coordinator's host-configured cap.
    pub max_turns: Option<u32>,
    /// Requested wall-clock ceiling; clamped to the coordinator cap and the
    /// parent Run's remaining deadline.
    pub timeout_secs: Option<u64>,
}

/// What the delegating tool call returns to the parent Run.
#[derive(Debug, Clone)]
pub struct DelegationOutcome {
    pub task_id: TaskId,
    /// The child Run's own id (minted by `RunConfig::new`); never the
    /// parent's. Trace linkage: `Task.run_id` records the parent.
    pub child_run_id: String,
    pub status: TaskStatus,
    pub ok: bool,
    /// Bounded final assistant text (see `result_max_bytes`).
    pub summary: String,
    pub truncated: bool,
}

/// Immediate handle returned by [`DelegationCoordinator::delegate_async`]
/// (Phase 4 non-blocking delegation). The child Run is already adopted into
/// [`TaskManager`] and executing (or queued for a delegation slot) in the
/// background.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DelegationHandle {
    pub task_id: TaskId,
    pub child_run_id: String,
    pub status: TaskStatus,
}

// ===== ChildRunBackend: execution truth for delegated child Runs =====

/// Lightweight live-activity snapshot for one delegated child Run (v1.5
/// observability). Child events remain swallowed by design; instead the delegating observer
/// retains only the latest meaningful step so hosts can answer "what is the
/// child doing right now" without a full event stream. Data-derived only —
/// no user-facing copy is minted here.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChildActivity {
    /// The child Run this snapshot belongs to (backend cell key).
    pub child_run_id: String,
    /// Parent session the delegation was issued from (host-side routing:
    /// lets a UI match the snapshot to the delegating conversation card).
    pub session_id: String,
    /// Latest [`RunStatus`] serde name ("analyzing" / "executing_tool" /
    /// "awaiting_permission" / ...). Frontends already map these names.
    pub status: String,
    /// Latest tool call as `"{tool_name} · {args_summary}"`; `None` until
    /// the child performs its first tool call (pure-text phases stay None).
    pub last_tool: Option<String>,
    /// `ToolContext.tool_call_id` of the delegating `delegate_task` call —
    /// the exact conversation card this child belongs to. Hosts match on it
    /// instead of the session id, which is ambiguous with parallel
    /// delegations (v1.6). `None` when the parent call had no id (tests).
    pub parent_tool_call_id: Option<String>,
    /// Wall clock of the last update (UNIX ms).
    pub updated_at_ms: u64,
}

pub(crate) fn unix_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

struct ChildRunState {
    status: Mutex<TaskStatus>,
    result: Mutex<Option<TaskResult>>,
    cancel: CancellationToken,
    /// Latest observed child activity (v1.5 observability, see ChildActivity).
    activity: Mutex<Option<ChildActivity>>,
}

#[derive(Default)]
struct ChildRunBackendState {
    cells: HashMap<String, Arc<ChildRunState>>,
    /// FIFO order of terminal cells confirmed mirrored into `TaskManager`.
    /// Only cells in this queue are eligible for bounded eviction; active
    /// cells and unmirrored terminal cells are never evicted.
    mirrored_terminal_order: VecDeque<String>,
}

/// Backend for the `"subagent"` kind. Holds the execution-truth cells for
/// delegated child Runs; the TaskManager mirrors terminal phases through its
/// `refresh` path.
///
/// Not `start`-able: the delegating coordinator starts the child Run itself
/// and hands the live handle over via `TaskManager::adopt`.
pub struct ChildRunBackend {
    state: Mutex<ChildRunBackendState>,
    max_terminal_cells: usize,
    pub(crate) groups: Mutex<crate::subagent_batch::TaskGroupStoreState>,
    pub(crate) max_terminal_groups: usize,
}

impl Default for ChildRunBackend {
    fn default() -> Self {
        Self::new()
    }
}

impl ChildRunBackend {
    pub fn new() -> Self {
        Self {
            state: Mutex::new(ChildRunBackendState::default()),
            max_terminal_cells: DEFAULT_MAX_TERMINAL_CELLS,
            groups: Mutex::new(crate::subagent_batch::TaskGroupStoreState::default()),
            max_terminal_groups: DEFAULT_MAX_TERMINAL_GROUPS,
        }
    }

    /// Bound how many mirrored terminal cells are retained in memory.
    /// Active cells and unmirrored terminal cells are never evicted.
    pub fn with_max_terminal_cells(mut self, max_terminal_cells: usize) -> Self {
        self.max_terminal_cells = max_terminal_cells;
        self
    }

    /// Bound how many terminal `TaskGroup` snapshots are retained in memory.
    /// Active (running) groups are never evicted.
    pub fn with_max_terminal_groups(mut self, max_terminal_groups: usize) -> Self {
        self.max_terminal_groups = max_terminal_groups;
        self
    }

    /// Current number of cells held in memory (diagnostics / tests).
    pub async fn cell_count(&self) -> usize {
        self.state.lock().await.cells.len()
    }

    /// Register the execution cell before the child Run starts. The cell starts `Running`; cancellation flows
    /// through the provided token.
    pub async fn register(&self, child_run_id: &str, cancel: CancellationToken) {
        self.state.lock().await.cells.insert(
            child_run_id.to_string(),
            Arc::new(ChildRunState {
                status: Mutex::new(TaskStatus::Running),
                result: Mutex::new(None),
                cancel,
                activity: Mutex::new(None),
            }),
        );
    }

    /// Drop a registration without terminal state — only used when adoption
    /// failed before execution started (zero-residue rejection path).
    pub async fn remove(&self, child_run_id: &str) {
        self.clear_activity(child_run_id).await;
        let mut guard = self.state.lock().await;
        guard.cells.remove(child_run_id);
        guard
            .mirrored_terminal_order
            .retain(|id| id != child_run_id);
    }

    /// THE single completion path: only the delegating awaiter
    /// writes the terminal phase, after `run::execute` returned. Absorbing —
    /// a second call never overwrites an observed terminal.
    pub async fn finish(&self, child_run_id: &str, status: TaskStatus, result: TaskResult) {
        self.clear_activity(child_run_id).await;
        let Some(cell) = self.state.lock().await.cells.get(child_run_id).cloned() else {
            return;
        };
        {
            let mut st = cell.status.lock().await;
            if st.is_terminal() {
                return;
            }
            *st = status;
        }
        *cell.result.lock().await = Some(result);
    }

    /// Mark a terminal cell as safely mirrored into `TaskManager` (and
    /// persisted when a `TaskStore` is configured), making it eligible for
    /// bounded FIFO eviction once the retained terminal count exceeds
    /// `max_terminal_cells`. Non-terminal or unknown cells are ignored.
    pub async fn mark_mirrored(&self, child_run_id: &str) {
        let cell = { self.state.lock().await.cells.get(child_run_id).cloned() };
        let Some(cell) = cell else {
            return;
        };
        if !cell.status.lock().await.is_terminal() {
            return;
        }

        let mut guard = self.state.lock().await;
        if !guard.cells.contains_key(child_run_id) {
            return;
        }
        if self.max_terminal_cells == 0 {
            guard.cells.remove(child_run_id);
            guard
                .mirrored_terminal_order
                .retain(|id| id != child_run_id);
            return;
        }
        if !guard
            .mirrored_terminal_order
            .iter()
            .any(|id| id == child_run_id)
        {
            guard
                .mirrored_terminal_order
                .push_back(child_run_id.to_string());
        }
        while guard.mirrored_terminal_order.len() > self.max_terminal_cells {
            if let Some(oldest_id) = guard.mirrored_terminal_order.pop_front() {
                guard.cells.remove(&oldest_id);
            }
        }
    }

    /// Execution-truth status (bypasses the manager mirror; used by tests and
    /// diagnostics to observe the backend directly).
    pub async fn exec_status(&self, child_run_id: &str) -> Result<TaskStatus> {
        let cell = self
            .state
            .lock()
            .await
            .cells
            .get(child_run_id)
            .cloned()
            .ok_or_else(|| Error::NotFound(format!("child run {child_run_id}")))?;
        let status = *cell.status.lock().await;
        Ok(status)
    }

    /// Record the latest child activity (observer-only: unknown cells are
    /// ignored so a late event after `remove` never recreates state).
    pub async fn set_activity(&self, child_run_id: &str, activity: ChildActivity) {
        if let Some(cell) = self.state.lock().await.cells.get(child_run_id).cloned() {
            *cell.activity.lock().await = Some(activity);
        }
    }

    /// Latest activity snapshot for one child Run (`None` = nothing observed
    /// yet or the cell is gone).
    pub async fn activity(&self, child_run_id: &str) -> Option<ChildActivity> {
        let cell = self.state.lock().await.cells.get(child_run_id).cloned()?;
        let snap = cell.activity.lock().await.clone();
        snap
    }

    /// Parent tool call ids currently observed on live cells (order not
    /// specified; cells without an activity snapshot report `None`). Tests
    /// and diagnostics surface for the v1.6 exact-card correlation chain.
    pub async fn live_parent_tool_call_ids(&self) -> Vec<Option<String>> {
        let cells: Vec<_> = self.state.lock().await.cells.values().cloned().collect();
        let mut out = Vec::with_capacity(cells.len());
        for cell in cells {
            let snap = cell.activity.lock().await.clone();
            out.push(snap.and_then(|a| a.parent_tool_call_id));
        }
        out
    }

    async fn clear_activity(&self, child_run_id: &str) {
        if let Some(cell) = self.state.lock().await.cells.get(child_run_id).cloned() {
            *cell.activity.lock().await = None;
        }
    }

    async fn cell(&self, handle: &TaskHandle) -> Result<Arc<ChildRunState>> {
        self.state
            .lock()
            .await
            .cells
            .get(&handle.external_id)
            .cloned()
            .ok_or_else(|| Error::NotFound(format!("child run {}", handle.external_id)))
    }
}

#[async_trait]
impl TaskBackend for ChildRunBackend {
    fn kind(&self) -> &'static str {
        SUBAGENT_BACKEND_KIND
    }

    async fn start(&self, _task: &Task) -> Result<TaskHandle> {
        Err(Error::Other(
            "subagent backend is adopt-only: the delegating coordinator starts the child Run and \
             adopts it"
                .into(),
        ))
    }

    async fn status(&self, handle: &TaskHandle) -> Result<TaskStatus> {
        let cell = self.cell(handle).await?;
        let status = *cell.status.lock().await;
        Ok(status)
    }

    async fn result(&self, handle: &TaskHandle) -> Result<TaskResult> {
        let cell = self.cell(handle).await?;
        let result = cell
            .result
            .lock()
            .await
            .clone()
            .ok_or_else(|| Error::Other("subagent result not ready yet".into()));
        result
    }

    async fn cancel(&self, handle: &TaskHandle) -> Result<()> {
        let cell = self.cell(handle).await?;
        let mut st = cell.status.lock().await;
        if st.is_terminal() {
            // Nothing to cancel; refresh mirrors the observed terminal phase.
            return Ok(());
        }
        *st = TaskStatus::Cancelling;
        cell.cancel.cancel();
        Ok(())
    }

    /// The child token is triggered but termination is asynchronous (the Run
    /// unwinds through its own cancel paths), so report `Requested` and let
    /// `refresh` mirror the observed terminal phase — "the observed phase
    /// wins" per the frozen transition table. An already-terminal cell maps
    /// to `Unsupported`: the manager must not transition, and the terminal
    /// result stays retrievable.
    async fn cancel_detailed(&self, handle: &TaskHandle) -> Result<CancelOutcome> {
        let cell = self.cell(handle).await?;
        if cell.status.lock().await.is_terminal() {
            return Ok(CancelOutcome::Unsupported);
        }
        let mut st = cell.status.lock().await;
        if st.is_terminal() {
            return Ok(CancelOutcome::Unsupported);
        }
        *st = TaskStatus::Cancelling;
        cell.cancel.cancel();
        Ok(CancelOutcome::Requested)
    }
}

// ===== DelegationCoordinator =====

/// Per-session delegation coordinator.
/// Responsibility boundary (frozen in the spec): validation + the concurrency
/// gate + child Run assembly live here; model/tool/policy sources are host
/// injections; task state belongs to the TaskManager; copy/UI to the host;
/// run-fact recording to the existing ExecutionRecorder (pass-through only).
pub struct DelegationCoordinator {
    /// Child Runs are attributed to the parent's session.
    pub(crate) session_id: String,
    /// Host-injected model. In the desktop host this is the parent Run's
    /// model instance; the injection point itself is the model-selection
    /// extension.
    backend: Arc<dyn ModelBackend>,
    /// Parent base registry snapshot captured at registration; the child
    /// registry is derived from it.
    registry: ToolRegistry,
    tasks: Arc<TaskManager>,
    pub(crate) child_backend: Arc<ChildRunBackend>,
    /// Parent policy snapshot — shared with the child (only ever tightened
    /// by the existing decision chain; never loosened by delegation).
    policy: ToolPolicy,
    rule_provider: Option<Arc<dyn RuleProvider>>,
    /// Optional host permission precheck (e.g. session-scoped allowlist or
    /// read-only shell precheck). Opt-in (default `None`); runs after the
    /// hardcoded security veto and before the rule table/bridge in child Runs.
    permission_precheck: Option<Arc<dyn PermissionPrecheck>>,
    texts: SharedTextPack,
    recorder: Option<Arc<dyn ExecutionRecorder>>,
    /// Host-injected child system prompt template (lives in the host's
    /// prompts; core never hardcodes "You are ..." — 架构铁律 5).
    prompt_template: String,
    max_turns: u32,
    child_timeout: Duration,
    result_max_bytes: usize,
    /// `goal` acceptance bound; defaults to [`MAX_GOAL_BYTES`], host-tunable.
    pub(crate) goal_max_bytes: usize,
    /// Optional host copy appended to the summary; `{task_id}` is replaced
    /// with the actual id (e.g. "Use task_result {task_id} to retrieve the
    /// full result."). Supplied localized by the host at wiring; None = no
    /// hint line.
    summary_hint: Option<String>,
    /// Configured per-coordinator concurrency limit (mirrors `delegation_slots`).
    pub(crate) max_concurrent_delegations: usize,
    /// Upper bound on tasks accepted in one `delegate_batch` call.
    pub(crate) max_batch_tasks: usize,
    /// Bounded delegation concurrency (v1.6): at most this many child Runs
    /// execute at once per coordinator scope (one coordinator per parent Run
    /// in the desktop host). Default 1 preserves the v1 single-flight
    /// behavior; the host raises it via [`with_max_concurrent_delegations`].
    delegation_slots: Arc<tokio::sync::Semaphore>,
    /// Optional host-wide delegation concurrency budget shared across sessions.
    /// When configured, each delegation acquires a per-coordinator slot first
    /// and then a global slot (fixed order prevents deadlock across sessions).
    global_delegation_slots: Option<Arc<tokio::sync::Semaphore>>,
}

impl DelegationCoordinator {
    pub fn new(
        session_id: impl Into<String>,
        backend: Arc<dyn ModelBackend>,
        registry: ToolRegistry,
        tasks: Arc<TaskManager>,
        child_backend: Arc<ChildRunBackend>,
    ) -> Self {
        Self {
            session_id: session_id.into(),
            backend,
            registry,
            tasks,
            child_backend,
            policy: ToolPolicy::default(),
            rule_provider: None,
            permission_precheck: None,
            texts: Arc::new(astra_permission::texts::TextPack::en()),
            recorder: None,
            prompt_template: String::new(),
            max_turns: crate::run::DEFAULT_MAX_TURNS,
            child_timeout: DEFAULT_CHILD_TIMEOUT,
            result_max_bytes: DEFAULT_SUMMARY_BYTES,
            goal_max_bytes: MAX_GOAL_BYTES,
            summary_hint: None,
            max_concurrent_delegations: 1,
            max_batch_tasks: DEFAULT_MAX_BATCH_TASKS,
            delegation_slots: Arc::new(tokio::sync::Semaphore::new(1)),
            global_delegation_slots: None,
        }
    }

    pub fn with_policy(mut self, policy: ToolPolicy) -> Self {
        self.policy = policy;
        self
    }

    pub fn with_rule_provider(mut self, rule_provider: Option<Arc<dyn RuleProvider>>) -> Self {
        self.rule_provider = rule_provider;
        self
    }

    /// Inherit an explicit host permission precheck (such as a session-scoped
    /// allowlist) into delegated child Runs. Default is `None`; hardcoded
    /// security vetoes in `run.rs` still run before any precheck.
    pub fn with_permission_precheck(
        mut self,
        permission_precheck: Option<Arc<dyn PermissionPrecheck>>,
    ) -> Self {
        self.permission_precheck = permission_precheck;
        self
    }

    pub fn with_texts(mut self, texts: SharedTextPack) -> Self {
        self.texts = texts;
        self
    }

    pub fn with_recorder(mut self, recorder: Option<Arc<dyn ExecutionRecorder>>) -> Self {
        self.recorder = recorder;
        self
    }

    pub fn with_prompt_template(mut self, template: impl Into<String>) -> Self {
        self.prompt_template = template.into();
        self
    }

    pub fn with_limits(
        mut self,
        max_turns: u32,
        child_timeout: Duration,
        result_max_bytes: usize,
    ) -> Self {
        self.max_turns = max_turns;
        self.child_timeout = child_timeout;
        self.result_max_bytes = result_max_bytes;
        self
    }

    /// Tighten (or raise) the `goal` acceptance bound. The default is
    /// [`MAX_GOAL_BYTES`]; only the host calls this, never the model.
    pub fn with_goal_max_bytes(mut self, goal_max_bytes: usize) -> Self {
        self.goal_max_bytes = goal_max_bytes;
        self
    }

    /// Set how many delegated child Runs may execute concurrently within
    /// this coordinator's scope. Zero is rejected (a zero-permit semaphore
    /// would deadlock every delegation); the default is 1 (v1 behavior).
    /// Only the host calls this, never the model.
    ///
    /// # Panics
    /// Panics when `max_concurrent` is 0.
    pub fn with_max_concurrent_delegations(mut self, max_concurrent: usize) -> Self {
        assert!(
            max_concurrent >= 1,
            "max_concurrent_delegations must be at least 1"
        );
        self.max_concurrent_delegations = max_concurrent;
        self.delegation_slots = Arc::new(tokio::sync::Semaphore::new(max_concurrent));
        self
    }

    /// Set the maximum number of subtasks allowed in a single `delegate_batch`
    /// call. Default is [`DEFAULT_MAX_BATCH_TASKS`]. Only the host calls this.
    ///
    /// # Panics
    /// Panics when `max_batch_tasks` is 0.
    pub fn with_max_batch_tasks(mut self, max_batch_tasks: usize) -> Self {
        assert!(max_batch_tasks >= 1, "max_batch_tasks must be at least 1");
        self.max_batch_tasks = max_batch_tasks;
        self
    }

    /// Free delegation slots right now (diagnostics / tests: leak detection
    /// after each terminal path — success, failure, timeout, cancellation).
    pub fn available_delegation_slots(&self) -> usize {
        self.delegation_slots.available_permits()
    }

    /// Attach a shared host-wide delegation semaphore so multiple sessions
    /// share one global concurrency budget while still honoring each
    /// coordinator's per-session cap (`with_max_concurrent_delegations`).
    /// Only the host calls this, never the model.
    pub fn with_global_delegation_slots(
        mut self,
        slots: Arc<tokio::sync::Semaphore>,
    ) -> Self {
        self.global_delegation_slots = Some(slots);
        self
    }

    /// Free global delegation slots right now, if a shared global budget is
    /// configured (diagnostics / tests: leak detection).
    pub fn available_global_delegation_slots(&self) -> Option<usize> {
        self.global_delegation_slots
            .as_ref()
            .map(|s| s.available_permits())
    }

    pub fn with_summary_hint(mut self, hint: impl Into<String>) -> Self {
        self.summary_hint = Some(hint.into());
        self
    }

    /// Names of the captured parent base registry.
    pub fn registry_names(&self) -> Vec<String> {
        self.registry.names()
    }

    /// Child registry: parent snapshot minus `delegate_task` and
    /// `delegate_batch` — the subset relation is a construction property,
    /// and removal of both delegation tools is the structural recursion guard.
    pub fn child_registry(&self) -> ToolRegistry {
        let mut child = self.registry.clone();
        child.unregister(DELEGATE_TOOL_NAME);
        child.unregister(DELEGATE_BATCH_TOOL_NAME);
        child
    }

    /// Pure child-Run assembly (unit-tested directly): clamps budgets, mints
    /// the child run_id, stamps the parent linkage. `parent_remaining` is the
    /// parent Run's remaining wall-clock (None = unbounded parent).
    pub(crate) fn build_child_config(
        &self,
        request: &DelegationRequest,
        parent_run_id: &str,
        parent_remaining: Option<Duration>,
    ) -> RunConfig {
        let mut config = RunConfig::new(&self.session_id, self.child_system_prompt(request));
        // Turn budget: requested value clamped to the host cap.
        config.max_turns = request
            .max_turns
            .unwrap_or(self.max_turns)
            .min(self.max_turns);
        // Wall clock: min(parent remaining, coordinator cap, request cap).
        let request_cap = request.timeout_secs.map(Duration::from_secs);
        config.max_runtime = Some(match (parent_remaining, request_cap) {
            (Some(p), Some(r)) => p.min(r).min(self.child_timeout),
            (Some(p), None) => p.min(self.child_timeout),
            (None, Some(r)) => r.min(self.child_timeout),
            (None, None) => self.child_timeout,
        });
        config.policy = self.policy.clone();
        config.rule_provider = self.rule_provider.clone();
        config.permission_precheck = self.permission_precheck.clone();
        config.texts = self.texts.clone();
        config.execution_recorder = self.recorder.clone();
        // Child Runs are ephemeral: no long-term memory, no plan, no steering,
        // no artifact registry, no Thread.
        config.memory = None;
        config.parent_run_id = Some(parent_run_id.to_string());
        config
    }

    fn child_system_prompt(&self, request: &DelegationRequest) -> String {
        match (self.prompt_template.is_empty(), &request.instructions) {
            (true, None) => String::new(),
            (true, Some(i)) => i.clone(),
            (false, None) => self.prompt_template.clone(),
            (false, Some(i)) => format!("{}\n\n{}", self.prompt_template, i),
        }
    }

    pub(crate) fn validate(&self, request: &DelegationRequest) -> Result<()> {
        if request.goal.trim().is_empty() {
            return Err(Error::Other("delegate_task: goal must not be empty".into()));
        }
        if request.goal.len() > self.goal_max_bytes {
            return Err(Error::Other(format!(
                "delegate_task: goal exceeds {} bytes ({} bytes given) — condense it to the \
                 essential facts; move file contents into `instructions` only if they fit",
                self.goal_max_bytes,
                request.goal.len()
            )));
        }
        if let Some(instructions) = &request.instructions {
            if instructions.len() > MAX_INSTRUCTIONS_BYTES {
                return Err(Error::Other(format!(
                    "delegate_task: instructions exceed {MAX_INSTRUCTIONS_BYTES} bytes"
                )));
            }
        }
        Ok(())
    }

    /// Submit and synchronously await one delegated child Run.
    ///
    /// `parent_run_id` is the delegating Run's id. Step 3 of the spec's
    /// implementation order threads it in from `ToolContext.run_id` (the
    /// field addition is already audited: one production construction site
    /// in `run.rs` plus mechanical test fixtures); tests pass it explicitly.
    pub async fn delegate(
        &self,
        request: DelegationRequest,
        ctx: &ToolContext,
        parent_run_id: &str,
    ) -> Result<DelegationOutcome> {
        self.delegate_internal(request, ctx, parent_run_id, None)
            .await
    }

    /// Submit one delegated child Run without blocking for its completion
    /// (Phase 4 dynamic collaboration).
    ///
    /// - Validates `request` and checks `ctx.cancelled` upfront (zero residue).
    /// - Registers the `ChildRunBackend` cell and adopts the task into
    ///   `TaskManager` synchronously before returning so `task_wait`,
    ///   `task_status`, `task_result`, and `task_cancel` see it immediately.
    /// - Spawns a background task that acquires `(session_slot, global_slot)`
    ///   in the same deadlock-free order as `delegate`, executes `run::execute`,
    ///   and mirrors the terminal state + result back into `TaskManager`.
    /// - Cancellation propagates both from `ctx.cancelled` (parent cancel,
    ///   deadline, or Run exit) and from `task_cancel(task_id)`.
    pub async fn delegate_async(
        self: &Arc<Self>,
        request: DelegationRequest,
        ctx: &ToolContext,
        parent_run_id: &str,
    ) -> Result<DelegationHandle> {
        self.validate(&request)?;
        if ctx.cancelled.is_cancelled() {
            return Err(Error::Cancelled);
        }

        let config = self.build_child_config(&request, parent_run_id, ctx.remaining_time());
        let child_run_id = config.run_id.clone();
        let child_registry = self.child_registry();
        let child_token = ctx.cancelled.child_token();

        self.child_backend
            .register(&child_run_id, child_token.clone())
            .await;
        let view = match self
            .tasks
            .adopt(
                parent_run_id.to_string(),
                TaskSource::Subagent {
                    parent_run_id: parent_run_id.to_string(),
                },
                TaskHandle {
                    kind: SUBAGENT_BACKEND_KIND.to_string(),
                    external_id: child_run_id.clone(),
                },
            )
            .await
        {
            Ok(view) => view,
            Err(e) => {
                self.child_backend.remove(&child_run_id).await;
                return Err(e);
            }
        };

        let coord = Arc::clone(self);
        let view_id = view.id.clone();
        let child_run_id_task = child_run_id.clone();
        let parent_run_id_owned = parent_run_id.to_string();
        let project_root = ctx.project_root.clone();
        let deadline = ctx.deadline;
        let parent_tool_call_id = ctx.tool_call_id.clone();
        let bridge = Arc::new(ChildPermissionBridge {
            inner: ctx.bridge.clone(),
            parent_run_id: parent_run_id_owned,
            child_run_id: child_run_id.clone(),
            parent_tool_call_id: parent_tool_call_id.clone(),
        });
        let messages = vec![ChatMessage {
            role: Role::User,
            content: vec![MessageContent::text(request.goal)],
        }];

        tokio::spawn(async move {
            let finish_and_mirror = |coord: &Arc<DelegationCoordinator>,
                                     child_run_id: &str,
                                     view_id: &TaskId,
                                     status: TaskStatus,
                                     task_result: TaskResult| {
                let coord = Arc::clone(coord);
                let child_run_id = child_run_id.to_string();
                let view_id = view_id.clone();
                async move {
                    coord
                        .child_backend
                        .finish(&child_run_id, status, task_result)
                        .await;
                    match coord.tasks.refresh(&view_id).await {
                        Ok(_) => {
                            coord.child_backend.mark_mirrored(&child_run_id).await;
                        }
                        Err(e) => {
                            tracing::warn!(
                                task = %view_id.0,
                                child_run = %child_run_id,
                                "astra-runtime: failed to mirror async delegation terminal phase: {e}"
                            );
                        }
                    }
                }
            };

            // Dual-layer concurrency gate (session -> global), honoring
            // child_token (covers both parent cancel/exit and task_cancel)
            // and parent deadline.
            let session_slot = tokio::select! {
                biased;
                _ = child_token.cancelled() => {
                    finish_and_mirror(
                        &coord,
                        &child_run_id_task,
                        &view_id,
                        TaskStatus::Cancelled,
                        TaskResult::failed("child run cancelled while queued for delegation slot"),
                    ).await;
                    return;
                }
                _ = async {
                    match deadline {
                        Some(dl) => tokio::time::sleep_until(dl).await,
                        None => std::future::pending::<()>().await,
                    }
                } => {
                    finish_and_mirror(
                        &coord,
                        &child_run_id_task,
                        &view_id,
                        TaskStatus::Cancelled,
                        TaskResult::failed("child run timed out waiting for delegation slot"),
                    ).await;
                    return;
                }
                slot = coord.delegation_slots.clone().acquire_owned() => match slot {
                    Ok(permit) => permit,
                    Err(_) => {
                        finish_and_mirror(
                            &coord,
                            &child_run_id_task,
                            &view_id,
                            TaskStatus::Failed,
                            TaskResult::failed("delegate_task: delegation semaphore closed"),
                        ).await;
                        return;
                    }
                }
            };

            let global_slot = if let Some(global) = &coord.global_delegation_slots {
                let permit = tokio::select! {
                    biased;
                    _ = child_token.cancelled() => {
                        finish_and_mirror(
                            &coord,
                            &child_run_id_task,
                            &view_id,
                            TaskStatus::Cancelled,
                            TaskResult::failed("child run cancelled while queued for global delegation slot"),
                        ).await;
                        return;
                    }
                    _ = async {
                        match deadline {
                            Some(dl) => tokio::time::sleep_until(dl).await,
                            None => std::future::pending::<()>().await,
                        }
                    } => {
                        finish_and_mirror(
                            &coord,
                            &child_run_id_task,
                            &view_id,
                            TaskStatus::Cancelled,
                            TaskResult::failed("child run timed out waiting for global delegation slot"),
                        ).await;
                        return;
                    }
                    slot = global.clone().acquire_owned() => match slot {
                        Ok(permit) => permit,
                        Err(_) => {
                            finish_and_mirror(
                                &coord,
                                &child_run_id_task,
                                &view_id,
                                TaskStatus::Failed,
                                TaskResult::failed("delegate_task: global delegation semaphore closed"),
                            ).await;
                            return;
                        }
                    }
                };
                Some(permit)
            } else {
                None
            };
            let _slots = (session_slot, global_slot);

            let (event_tx, mut event_rx) = mpsc::channel::<crate::Envelope>(256);
            {
                let observer_backend = Arc::clone(&coord.child_backend);
                let observer_session = coord.session_id.clone();
                let observer_child = child_run_id_task.clone();
                let observer_call = parent_tool_call_id;
                tokio::spawn(async move {
                    while let Some(env) = event_rx.recv().await {
                        let (status, last_tool) = match &env.event {
                            crate::RunEvent::StatusChanged { status } => {
                                (run_status_name(*status), None)
                            }
                            crate::RunEvent::ToolCallStarted {
                                tool_name,
                                args_summary,
                                ..
                            } => {
                                let mut summary = args_summary.as_str();
                                if summary.len() > ACTIVITY_SUMMARY_MAX_BYTES {
                                    while !summary.is_char_boundary(ACTIVITY_SUMMARY_MAX_BYTES) {
                                        summary = &summary[..summary.len() - 1];
                                    }
                                    summary = &summary[..ACTIVITY_SUMMARY_MAX_BYTES];
                                }
                                ("executing_tool", Some(format!("{tool_name} · {summary}")))
                            }
                            _ => continue,
                        };
                        let prev = observer_backend.activity(&observer_child).await;
                        observer_backend
                            .set_activity(
                                &observer_child,
                                ChildActivity {
                                    child_run_id: observer_child.clone(),
                                    session_id: observer_session.clone(),
                                    status: status.to_string(),
                                    last_tool: last_tool.or(prev.and_then(|p| p.last_tool)),
                                    parent_tool_call_id: observer_call.clone(),
                                    updated_at_ms: unix_ms(),
                                },
                            )
                            .await;
                    }
                });
            }

            let result = run::execute(
                Arc::clone(&coord.backend),
                child_registry,
                config,
                project_root,
                bridge,
                messages,
                event_tx,
                child_token,
            )
            .await;

            let (status, task_result) = match result {
                Ok(messages) => (
                    TaskStatus::Completed,
                    TaskResult::ok(last_assistant_text(&messages).unwrap_or_default()),
                ),
                Err(Error::Cancelled) => (
                    TaskStatus::Cancelled,
                    TaskResult::failed("child run cancelled".to_string()),
                ),
                Err(Error::RunDeadlineExceeded { max_runtime_secs }) => (
                    TaskStatus::Cancelled,
                    TaskResult::failed(format!("child run timed out after {max_runtime_secs}s")),
                ),
                Err(e) => (TaskStatus::Failed, TaskResult::failed(e.to_string())),
            };
            finish_and_mirror(&coord, &child_run_id_task, &view_id, status, task_result).await;
        });

        Ok(DelegationHandle {
            task_id: view.id,
            child_run_id,
            status: TaskStatus::Running,
        })
    }

    pub(crate) async fn delegate_internal(
        &self,
        request: DelegationRequest,
        ctx: &ToolContext,
        parent_run_id: &str,
        group_item: Option<(String, usize)>,
    ) -> Result<DelegationOutcome> {
        self.validate(&request)?;
        // Bounded-concurrency gate (v1.6 + Phase 1D dual-layer budget): queue
        // for a per-coordinator (session) slot first, then an optional host-
        // wide global slot. Fixed acquisition order (`session -> global`)
        // guarantees zero deadlock across sessions and ensures a single session
        // never holds more global slots than its own cap. Queue time is charged
        // to the parent's wall-clock budget, and a cancelled or timed-out
        // parent exits cleanly while releasing any acquired session slot via RAII.
        let session_slot = tokio::select! {
            biased;
            _ = ctx.cancelled.cancelled() => {
                return Err(Error::Cancelled);
            }
            _ = async {
                match ctx.remaining_time() {
                    Some(d) => tokio::time::sleep(d).await,
                    None => std::future::pending::<()>().await,
                }
            } => {
                return Err(Error::Other(
                    "delegate_task: no free delegation slot before the parent \
                     run's remaining time elapsed"
                        .into(),
                ));
            }
            slot = self.delegation_slots.clone().acquire_owned() => {
                slot.map_err(|_| Error::Other("delegate_task: delegation semaphore closed".into()))?
            }
        };
        let global_slot = if let Some(global) = &self.global_delegation_slots {
            let permit = tokio::select! {
                biased;
                _ = ctx.cancelled.cancelled() => {
                    return Err(Error::Cancelled);
                }
                _ = async {
                    match ctx.remaining_time() {
                        Some(d) => tokio::time::sleep(d).await,
                        None => std::future::pending::<()>().await,
                    }
                } => {
                    return Err(Error::Other(
                        "delegate_task: no free global delegation slot before the parent \
                         run's remaining time elapsed"
                            .into(),
                    ));
                }
                slot = global.clone().acquire_owned() => {
                    slot.map_err(|_| Error::Other("delegate_task: global delegation semaphore closed".into()))?
                }
            };
            Some(permit)
        } else {
            None
        };
        // Both permits live until the spawned child finishes (or an early
        // adoption error returns), releasing cleanly via RAII on every path.
        let _slots = (session_slot, global_slot);

        let config = self.build_child_config(&request, parent_run_id, ctx.remaining_time());
        let child_run_id = config.run_id.clone();
        let child_registry = self.child_registry();
        let child_token = ctx.cancelled.child_token();

        // Execution truth first, then the manager record, then the run:
        // a failed adoption removes the cell and leaves nothing behind.
        self.child_backend
            .register(&child_run_id, child_token.clone())
            .await;
        let view = match self
            .tasks
            .adopt(
                parent_run_id.to_string(),
                TaskSource::Subagent {
                    parent_run_id: parent_run_id.to_string(),
                },
                TaskHandle {
                    kind: SUBAGENT_BACKEND_KIND.to_string(),
                    external_id: child_run_id.clone(),
                },
            )
            .await
        {
            Ok(view) => view,
            Err(e) => {
                self.child_backend.remove(&child_run_id).await;
                return Err(e);
            }
        };
        if let Some((ref group_id, index)) = group_item {
            self.child_backend
                .mark_group_item_running(group_id, index, &view.id.0, &child_run_id)
                .await;
        }

        let messages = vec![ChatMessage {
            role: Role::User,
            content: vec![MessageContent::text(request.goal.clone())],
        }];

        // v1 keeps swallowing child events. The receiver is
        // no longer a pure drain: it folds the latest meaningful step into a
        // small activity snapshot on the backend cell so hosts can answer
        // "what is the child doing right now" via their task listing.
        let (event_tx, mut event_rx) = mpsc::channel::<crate::Envelope>(256);
        {
            let observer_backend = Arc::clone(&self.child_backend);
            let observer_session = self.session_id.clone();
            let observer_child = child_run_id.clone();
            let observer_call = ctx.tool_call_id.clone();
            tokio::spawn(async move {
                while let Some(env) = event_rx.recv().await {
                    let (status, last_tool) = match &env.event {
                        crate::RunEvent::StatusChanged { status } => {
                            (run_status_name(*status), None)
                        }
                        crate::RunEvent::ToolCallStarted {
                            tool_name,
                            args_summary,
                            ..
                        } => {
                            let mut summary = args_summary.as_str();
                            if summary.len() > ACTIVITY_SUMMARY_MAX_BYTES {
                                // Char-boundary-safe cut; the tail is debug
                                // preview only.
                                while !summary.is_char_boundary(ACTIVITY_SUMMARY_MAX_BYTES) {
                                    summary = &summary[..summary.len() - 1];
                                }
                                summary = &summary[..ACTIVITY_SUMMARY_MAX_BYTES];
                            }
                            ("executing_tool", Some(format!("{tool_name} · {summary}")))
                        }
                        _ => continue,
                    };
                    let prev = observer_backend.activity(&observer_child).await;
                    observer_backend
                        .set_activity(
                            &observer_child,
                            ChildActivity {
                                child_run_id: observer_child.clone(),
                                session_id: observer_session.clone(),
                                status: status.to_string(),
                                last_tool: last_tool.or(prev.and_then(|p| p.last_tool)),
                                parent_tool_call_id: observer_call.clone(),
                                updated_at_ms: unix_ms(),
                            },
                        )
                        .await;
                }
            });
        }

        // Run the child and its terminal close-out (backend.finish + manager.refresh)
        // inside an owned task so that if the delegating tool future is aborted
        // (e.g. parent Run cancel or deadline), the child still observes
        // cancellation, finishes cleanly, mirrors Cancelled into TaskManager,
        // and releases the delegation slot only after stopping.
        struct ChildCancelGuard {
            token: CancellationToken,
            armed: bool,
        }
        impl Drop for ChildCancelGuard {
            fn drop(&mut self) {
                if self.armed {
                    self.token.cancel();
                }
            }
        }
        let mut cancel_guard = ChildCancelGuard {
            token: child_token.clone(),
            armed: true,
        };
        let backend = self.backend.clone();
        let project_root = ctx.project_root.clone();
        let bridge = Arc::new(ChildPermissionBridge {
            inner: ctx.bridge.clone(),
            parent_run_id: parent_run_id.to_string(),
            child_run_id: child_run_id.clone(),
            parent_tool_call_id: ctx.tool_call_id.clone(),
        });
        let child_backend = Arc::clone(&self.child_backend);
        let tasks = Arc::clone(&self.tasks);
        let child_run_id_task = child_run_id.clone();
        let view_id = view.id.clone();
        let child_task = tokio::spawn(async move {
            let _slots = _slots;
            let result = run::execute(
                backend,
                child_registry,
                config,
                project_root,
                bridge,
                messages,
                event_tx,
                child_token,
            )
            .await;

            // Single completion path: map the outcome to the terminal phase.
            // Timeout maps to Cancelled (public state machine never extended);
            // the reason is preserved in the result text.
            let (status, task_result) = match result {
                Ok(messages) => (
                    TaskStatus::Completed,
                    TaskResult::ok(last_assistant_text(&messages).unwrap_or_default()),
                ),
                Err(Error::Cancelled) => (
                    TaskStatus::Cancelled,
                    TaskResult::failed("child run cancelled".to_string()),
                ),
                Err(Error::RunDeadlineExceeded { max_runtime_secs }) => (
                    TaskStatus::Cancelled,
                    TaskResult::failed(format!("child run timed out after {max_runtime_secs}s")),
                ),
                Err(e) => (TaskStatus::Failed, TaskResult::failed(e.to_string())),
            };
            child_backend
                .finish(&child_run_id_task, status, task_result.clone())
                .await;

            // 把终态镜像回 TaskManager（backend = 真相，manager = 镜像，走标准
            // refresh 路径）。不镜像的话 manager 里的记录永远停在 Running，
            // 宿主 agent_tasks_running（只列 running）会一直把它算作运行中，
            // 前端执行时间胶囊在子任务结束后仍然继续走秒。
            match tasks.refresh(&view_id).await {
                Ok(_) => {
                    // Only mark the cell eligible for bounded eviction AFTER
                    // TaskManager has mirrored the terminal status and cached/
                    // persisted the result.
                    child_backend.mark_mirrored(&child_run_id_task).await;
                }
                Err(e) => {
                    tracing::warn!(
                        task = %view_id.0,
                        child_run = %child_run_id_task,
                        "astra-runtime: failed to mirror delegation terminal phase into TaskManager: {e}"
                    );
                }
            }
            (status, task_result)
        });

        let (status, task_result) = match child_task.await {
            Ok(pair) => {
                cancel_guard.armed = false;
                pair
            }
            Err(join_err) => {
                cancel_guard.armed = false;
                let err_msg = format!("child run task failed: {join_err}");
                let task_result = TaskResult::failed(err_msg);
                self.child_backend
                    .finish(&child_run_id, TaskStatus::Failed, task_result.clone())
                    .await;
                let _ = self.tasks.refresh(&view.id).await;
                (TaskStatus::Failed, task_result)
            }
        };

        let (summary, truncated) = truncate_utf8(&task_result.text, self.result_max_bytes);
        let mut summary = summary;
        if let Some(hint) = &self.summary_hint {
            summary.push_str(&hint.replace("{task_id}", &view.id.0));
        }

        Ok(DelegationOutcome {
            task_id: view.id,
            child_run_id,
            status,
            ok: status == TaskStatus::Completed,
            summary,
            truncated,
        })
    }
}

/// Last assistant text of a finished Run: the child's final answer.
fn last_assistant_text(messages: &[ChatMessage]) -> Option<String> {
    messages.iter().rev().find_map(|m| {
        if !matches!(m.role, Role::Assistant) {
            return None;
        }
        let text = m
            .content
            .iter()
            .filter_map(|c| match c {
                MessageContent::Text { text } => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("");
        Some(text)
    })
}

/// Byte-bounded truncation on a UTF-8 char boundary, with a visible marker —
/// mirroring `TaskResult`'s discipline (the model sees that output existed).
pub(crate) fn truncate_utf8(text: &str, max_bytes: usize) -> (String, bool) {
    if text.len() <= max_bytes {
        return (text.to_string(), false);
    }
    let mut cut = max_bytes;
    while !text.is_char_boundary(cut) {
        cut -= 1;
    }
    (
        format!(
            "{}\n…[truncated, original length {} bytes]",
            &text[..cut],
            text.len()
        ),
        true,
    )
}

// ===== DelegateTaskTool: the model-facing delegation surface =====

/// Bridges a delegated child Run's permission requests to the parent's host
/// bridge while preserving call identity and origin semantics.
///
/// - Loop-level confirms from the child carry `PermissionOrigin::ChildRun`
///   (preserving `tool_call_id` rather than blanking it) so the host bridge
///   knows to emit a visible prompt *and* still honor inherited Session/Project
///   grants.
/// - Mid-execution in-tool confirms (`PermissionOrigin::InTool`, e.g. paid
///   generation) keep `InTool` intact so they stay `Once`-only and are never
///   confused with ordinary child tool approvals.
/// - Parent/child Run and `delegate_task` call correlation are stamped on
///   every forwarded request.
struct ChildPermissionBridge {
    inner: Arc<dyn astra_permission::PermissionBridge>,
    parent_run_id: String,
    child_run_id: String,
    parent_tool_call_id: Option<String>,
}

#[async_trait]
impl astra_permission::PermissionBridge for ChildPermissionBridge {
    async fn request(
        &self,
        mut req: astra_permission::PermissionRequest,
    ) -> astra_permission::Decision {
        if req.origin == astra_permission::PermissionOrigin::TopLevelRun {
            req.origin = astra_permission::PermissionOrigin::ChildRun;
        }
        req.correlation
            .run_id
            .get_or_insert_with(|| self.child_run_id.clone());
        req.correlation.parent_run_id = Some(self.parent_run_id.clone());
        if req.correlation.parent_tool_call_id.is_none() {
            req.correlation.parent_tool_call_id = self.parent_tool_call_id.clone();
        }
        self.inner.request(req).await
    }
}

/// The single orchestration tool. Submits one delegation
/// and synchronously awaits the child Run; the summary lands in the parent's
/// context while the full result stays retrievable via `task_result`.
///
/// The tool itself carries no authority: every call goes through the normal
/// permission pipeline (host policy maps it to Confirm), and the parent run
/// identity comes from `ToolContext.run_id` — never from tool arguments.
pub struct DelegateTaskTool {
    coordinator: Arc<DelegationCoordinator>,
}

impl DelegateTaskTool {
    pub fn new(coordinator: Arc<DelegationCoordinator>) -> Self {
        Self { coordinator }
    }
}

#[async_trait::async_trait]
impl AgentTool for DelegateTaskTool {
    fn name(&self) -> &str {
        DELEGATE_TOOL_NAME
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::External
    }

    fn risk(&self) -> ToolRisk {
        ToolRisk::High
    }

    fn description(&self) -> &str {
        "Delegate one self-contained subtask to a fresh child agent run. By \
         default (background=false) this waits synchronously for the child's \
         bounded final answer (full result stays queryable via task_result). \
         Set background=true for dynamic collaboration: starts the child run \
         in the background and returns its task_id immediately so you can \
         coordinate multiple probes with task_wait (mode='any' or 'all'), \
         inspect results, spawn follow-up tasks, retry, or abandon unneeded \
         subtasks with task_cancel. The child gets its own context and cannot \
         spawn further delegations. The goal must contain every fact the child \
         needs — the current conversation is NOT forwarded."
    }

    fn parameters_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "required": ["goal"],
            "properties": {
                "goal": {
                    "type": "string",
                    "description": format!(
                        "Self-contained subtask goal. Must include all facts, \
                         file paths and constraints the child needs (max {} KB)",
                        self.coordinator.goal_max_bytes / 1024
                    )
                },
                "instructions": {
                    "type": "string",
                    "description": "Optional execution constraints for the child \
                                    (style, boundaries, what to avoid; max 8 KB)"
                },
                "max_turns": {
                    "type": "integer",
                    "description": format!(
                        "Optional turn budget request (default {default}; clamped \
                         to the host cap; a child that fails with 'reached max \
                         turns' needs a higher budget or a smaller goal)",
                        default = crate::run::DEFAULT_MAX_TURNS
                    )
                },
                "timeout_secs": {
                    "type": "integer",
                    "description": "Optional wall-clock ceiling in seconds \
                                    (clamped to the host cap and the parent \
                                    run's remaining time)"
                },
                "background": {
                    "type": "boolean",
                    "description": "When true, start the child run in the \
                                    background and return its task_id immediately \
                                    without blocking (use task_wait / task_status / \
                                    task_result / task_cancel to manage it). \
                                    Default false (synchronous)."
                }
            }
        })
    }

    async fn call(&self, args: Value, ctx: &ToolContext) -> Result<ToolOutput> {
        let parent_run_id = ctx.run_id.clone().ok_or_else(|| {
            Error::tool(
                DELEGATE_TOOL_NAME,
                "no run context: delegation requires an active Run (standalone \
                 tool calls cannot delegate)",
            )
        })?;
        let goal = args
            .get("goal")
            .and_then(|v| v.as_str())
            .ok_or_else(|| Error::tool(DELEGATE_TOOL_NAME, "missing goal (string)"))?;
        let background = args
            .get("background")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);
        let request = DelegationRequest {
            goal: goal.to_string(),
            instructions: args
                .get("instructions")
                .and_then(|v| v.as_str())
                .map(str::to_string),
            max_turns: args
                .get("max_turns")
                .and_then(|v| v.as_u64())
                .map(|v| v as u32),
            timeout_secs: args.get("timeout_secs").and_then(|v| v.as_u64()),
        };

        if background {
            let handle = self
                .coordinator
                .delegate_async(request, ctx, &parent_run_id)
                .await?;
            let message = format!(
                "subtask {} (run {}): running in background\n\
                 Use task_wait to wait for completion, task_status to inspect progress, \
                 task_result to fetch the final output, or task_cancel to abandon it.",
                handle.task_id.0, handle.child_run_id
            );
            return Ok(crate::tool::ToolOutput::from(message));
        }

        let outcome = self
            .coordinator
            .delegate(request, ctx, &parent_run_id)
            .await?;

        let status = match outcome.status {
            TaskStatus::Completed => "completed".to_string(),
            TaskStatus::Failed => "failed".to_string(),
            TaskStatus::Cancelled => "cancelled".to_string(),
            other => format!("{other:?}"),
        };
        let message = format!(
            "subtask {} (run {}): {}\n{}",
            outcome.task_id.0, outcome.child_run_id, status, outcome.summary
        );
        // Two-layer semantics: delegation invocation errors (bad args, missing
        // run context, permission denied, slot queue timeout/cancel, adoption
        // failure) return Err → ToolCallFailed + is_error=true. Once a child
        // Run actually launched and settled to a terminal status (completed /
        // failed / cancelled), the delegation tool call itself succeeded and
        // reports the structured child status via Ok(ToolOutput), preventing
        // models from misreading a failed subtask as a broken tool invocation.
        Ok(crate::tool::ToolOutput::from(message))
    }
}

#[cfg(test)]
mod activity_tests {
    use super::*;

    #[tokio::test]
    async fn activity_round_trip_and_unknown_cell_is_ignored() {
        let backend = ChildRunBackend::new();
        backend.register("child-1", CancellationToken::new()).await;

        assert!(backend.activity("child-1").await.is_none());

        backend
            .set_activity(
                "child-1",
                ChildActivity {
                    child_run_id: "child-1".into(),
                    session_id: "sess-1".into(),
                    status: "analyzing".into(),
                    last_tool: None,
                    parent_tool_call_id: None,
                    updated_at_ms: 1,
                },
            )
            .await;
        backend
            .set_activity(
                "child-1",
                ChildActivity {
                    child_run_id: "child-1".into(),
                    session_id: "sess-1".into(),
                    status: "executing_tool".into(),
                    last_tool: Some("shell_execute · cargo check".into()),
                    parent_tool_call_id: None,
                    updated_at_ms: 2,
                },
            )
            .await;

        let snap = backend.activity("child-1").await.expect("activity kept");
        assert_eq!(snap.status, "executing_tool");
        assert_eq!(
            snap.last_tool.as_deref(),
            Some("shell_execute · cargo check")
        );
        assert_eq!(snap.session_id, "sess-1");

        // Late event for a removed cell must not resurrect state.
        backend.remove("child-1").await;
        backend
            .set_activity(
                "child-1",
                ChildActivity {
                    child_run_id: "child-1".into(),
                    session_id: "sess-1".into(),
                    status: "finalizing".into(),
                    last_tool: None,
                    parent_tool_call_id: None,
                    updated_at_ms: 3,
                },
            )
            .await;
        assert!(backend.activity("child-1").await.is_none());
    }

    #[tokio::test]
    async fn finish_clears_activity() {
        let backend = ChildRunBackend::new();
        backend.register("child-2", CancellationToken::new()).await;
        backend
            .set_activity(
                "child-2",
                ChildActivity {
                    child_run_id: "child-2".into(),
                    session_id: "sess-2".into(),
                    status: "executing_tool".into(),
                    last_tool: Some("read_file · src/main.rs".into()),
                    parent_tool_call_id: None,
                    updated_at_ms: 1,
                },
            )
            .await;

        backend
            .finish("child-2", TaskStatus::Completed, TaskResult::ok("done"))
            .await;
        assert!(backend.activity("child-2").await.is_none());
        // Terminal truth is preserved.
        assert_eq!(
            backend.exec_status("child-2").await.unwrap(),
            TaskStatus::Completed
        );
    }

    #[test]
    fn run_status_names_match_serde_spellings() {
        assert_eq!(run_status_name(crate::RunStatus::Analyzing), "analyzing");
        assert_eq!(
            run_status_name(crate::RunStatus::ExecutingTool),
            "executing_tool"
        );
        assert_eq!(
            run_status_name(crate::RunStatus::AwaitingPermission),
            "awaiting_permission"
        );
        assert_eq!(run_status_name(crate::RunStatus::Compacting), "compacting");
        assert_eq!(run_status_name(crate::RunStatus::Finalizing), "finalizing");
    }
}
