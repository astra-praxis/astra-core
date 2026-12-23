//! Bounded parallel & dependency-aware batch delegation (`delegate_batch`) and
//! live `TaskGroup` tracking (Phase 2: Parallel Task Coordination; Phase 3:
//! Dependency Task Coordination).
//!
//! Design invariants:
//! - Every subtask in a batch runs through the exact same `DelegationCoordinator`
//!   pipeline as `delegate_task` (validation, dual-layer session+global slots,
//!   `ChildPermissionBridge`, `TaskManager::adopt`, `ChildActivity`, mirroring).
//! - Bounded concurrency with immediate slot refill ("完成即补位"): as soon as
//!   any running subtask finishes, the next ready subtask starts immediately
//!   without waiting for slower siblings.
//! - Lightweight dependency coordination (Phase 3): items may declare optional
//!   `id`, `depends_on`, and `allow_partial_deps`. Upfront validation rejects
//!   duplicate ids, unknown targets, self-dependencies, and cycles with zero
//!   residue. When all upstream dependencies settle, bounded upstream results
//!   (carrying `id`, `label`, `task_id`, `status`, and bounded summary) are
//!   injected into the downstream item's goal so downstream agents can cite
//!   upstream evidence and query full outputs via `task_result`.
//! - Partial-failure tolerant by default (`fail_fast = false`): one failed or
//!   cancelled subtask records its terminal status without aborting independent
//!   siblings. Downstream dependents with `allow_partial_deps = false` (default)
//!   are skipped as `Cancelled` and cascade to their own dependents; setting
//!   `allow_partial_deps = true` lets a downstream synthesis task run with
//!   partial upstream results and failure notices. Setting `fail_fast = true`
//!   cancels the batch's shared child token on first non-completed outcome while
//!   leaving the parent Run alive.
//! - Recursion guard: `DELEGATE_BATCH_TOOL_NAME` is stripped from every child
//!   registry alongside `DELEGATE_TOOL_NAME`.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;

use astra_error::{Error, Result};
use astra_task::task::{TaskId, TaskStatus};
use astra_tools::manifest::{ToolCategory, ToolRisk};
use astra_tools::tool::{AgentTool, ToolContext, ToolOutput};
use serde::Serialize;
use serde_json::Value;
use tokio::task::JoinSet;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use crate::subagent::{
    truncate_utf8, unix_ms, ChildRunBackend, DelegationCoordinator, DelegationRequest,
};

/// Registry name for batch parallel delegation. Removed from every child
/// registry alongside [`crate::subagent::DELEGATE_TOOL_NAME`].
pub const DELEGATE_BATCH_TOOL_NAME: &str = "delegate_batch";

/// Default upper bound on tasks accepted in a single `delegate_batch` call.
pub const DEFAULT_MAX_BATCH_TASKS: usize = 32;

/// Default bounded in-memory retention of terminal `TaskGroup` records in
/// [`ChildRunBackend`]. Active groups are never evicted.
pub const DEFAULT_MAX_TERMINAL_GROUPS: usize = 64;

/// Total byte ceiling for the aggregated text returned by `delegate_batch`
/// into the parent Run's context. Full per-subtask outputs remain retrievable
/// via `task_result` using each item's `task_id`.
pub const DEFAULT_BATCH_SUMMARY_BYTES: usize = 32 * 1024;

/// Byte cap for each item's `summary_preview` stored in `TaskGroupItemSnapshot`.
const GROUP_ITEM_PREVIEW_MAX_BYTES: usize = 240;

/// Byte cap for auto-derived item labels when the caller omits `label`.
const AUTO_LABEL_MAX_BYTES: usize = 64;

/// Overall status of a `TaskGroup`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskGroupStatus {
    Running,
    Completed,
    PartialFailed,
    Failed,
    Cancelled,
}

impl TaskGroupStatus {
    pub fn is_terminal(self) -> bool {
        !matches!(self, Self::Running)
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Running => "running",
            Self::Completed => "completed",
            Self::PartialFailed => "partial_failed",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
        }
    }
}

/// Lifecycle status of one item inside a `TaskGroup`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskGroupItemStatus {
    Queued,
    Running,
    Completed,
    Failed,
    Cancelled,
}

/// Point-in-time snapshot of one subtask inside a [`TaskGroupSnapshot`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct TaskGroupItemSnapshot {
    pub index: usize,
    pub id: String,
    pub label: String,
    pub status: TaskGroupItemStatus,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub depends_on: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub task_id: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub child_run_id: Option<String>,
    /// Live [`crate::RunStatus`] serde name while the item is running.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub activity_status: Option<String>,
    /// Live latest tool call (`"{tool} · {args}"`) while the item is running.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub last_tool: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub summary_preview: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    pub updated_at_ms: u64,
}

/// Live or terminal snapshot of a delegation batch (`TaskGroup`).
/// Designed to power both runtime diagnostics and the lightweight Task Group UI.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct TaskGroupSnapshot {
    pub group_id: String,
    pub session_id: String,
    pub parent_run_id: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parent_tool_call_id: Option<String>,
    pub goal: String,
    pub status: TaskGroupStatus,
    pub total: usize,
    pub completed: usize,
    pub running: usize,
    pub queued: usize,
    pub failed: usize,
    pub cancelled: usize,
    pub created_at_ms: u64,
    pub updated_at_ms: u64,
    pub items: Vec<TaskGroupItemSnapshot>,
}

/// One item in a [`BatchDelegationRequest`].
#[derive(Debug, Clone)]
pub struct BatchDelegationItem {
    /// Optional stable identifier within this batch so downstream items can
    /// reference it in `depends_on`. Auto-assigned as `"task_{index}"` when
    /// omitted or blank. Must be unique within the batch.
    pub id: Option<String>,
    /// Optional concise label for progress views and aggregated output.
    /// Auto-derived from `request.goal` when omitted or blank.
    pub label: Option<String>,
    pub request: DelegationRequest,
    /// Optional upstream item `id`s within this batch that must settle before
    /// this item starts. Their bounded results are automatically prepended to
    /// this item's goal.
    pub depends_on: Vec<String>,
    /// When `false` (default), any non-completed upstream dependency causes
    /// this item to be skipped as `Cancelled` (and cascades to its dependents).
    /// When `true`, this item runs with partial upstream results + failure notes.
    pub allow_partial_deps: bool,
}

impl BatchDelegationItem {
    /// Construct an independent batch item with no dependencies.
    pub fn new(request: DelegationRequest) -> Self {
        Self {
            id: None,
            label: None,
            request,
            depends_on: Vec::new(),
            allow_partial_deps: false,
        }
    }
}

/// Parameters for [`DelegationCoordinator::delegate_batch`].
#[derive(Debug, Clone)]
pub struct BatchDelegationRequest {
    /// Optional overall objective for this batch (shown in TaskGroup snapshots).
    pub goal: Option<String>,
    pub tasks: Vec<BatchDelegationItem>,
    /// Requested concurrency bound; clamped to `1..=coordinator.max_concurrent_delegations`.
    pub max_concurrency: Option<usize>,
    /// When `false` (default), failed/cancelled items do not abort independent
    /// siblings. When `true`, the first non-completed item cancels remaining
    /// queued/running items.
    pub fail_fast: bool,
}

/// Terminal outcome of one subtask in a batch.
#[derive(Debug, Clone)]
pub struct BatchTaskOutcome {
    pub index: usize,
    pub id: String,
    pub label: String,
    pub task_id: Option<TaskId>,
    pub child_run_id: Option<String>,
    pub status: TaskStatus,
    pub ok: bool,
    pub summary: String,
    pub truncated: bool,
    pub error: Option<String>,
}

/// Aggregated outcome returned by [`DelegationCoordinator::delegate_batch`].
#[derive(Debug, Clone)]
pub struct BatchDelegationOutcome {
    pub group_id: String,
    pub goal: String,
    pub status: TaskGroupStatus,
    pub total: usize,
    pub completed: usize,
    pub failed: usize,
    pub cancelled: usize,
    /// Outcomes in the original submission order (`0..total`).
    pub items: Vec<BatchTaskOutcome>,
}

// ===== Internal TaskGroup storage held by ChildRunBackend =====

pub(crate) struct TaskGroupItemState {
    pub(crate) index: usize,
    pub(crate) id: String,
    pub(crate) label: String,
    pub(crate) depends_on: Vec<String>,
    pub(crate) status: TaskGroupItemStatus,
    pub(crate) task_id: Option<String>,
    pub(crate) child_run_id: Option<String>,
    pub(crate) summary_preview: Option<String>,
    pub(crate) error: Option<String>,
    pub(crate) updated_at_ms: u64,
}

pub(crate) struct TaskGroupState {
    pub(crate) group_id: String,
    pub(crate) session_id: String,
    pub(crate) parent_run_id: String,
    pub(crate) parent_tool_call_id: Option<String>,
    pub(crate) goal: String,
    pub(crate) status: TaskGroupStatus,
    pub(crate) created_at_ms: u64,
    pub(crate) updated_at_ms: u64,
    pub(crate) items: Vec<TaskGroupItemState>,
}

#[derive(Default)]
pub(crate) struct TaskGroupStoreState {
    pub(crate) groups: HashMap<String, TaskGroupState>,
    /// Creation order (oldest → newest) for deterministic listing.
    pub(crate) order: VecDeque<String>,
    /// FIFO order of terminal groups eligible for bounded eviction.
    pub(crate) terminal_order: VecDeque<String>,
}

impl TaskGroupState {
    pub(crate) fn to_snapshot_without_activity(&self) -> TaskGroupSnapshot {
        let mut completed = 0usize;
        let mut running = 0usize;
        let mut queued = 0usize;
        let mut failed = 0usize;
        let mut cancelled = 0usize;

        let items = self
            .items
            .iter()
            .map(|item| {
                match item.status {
                    TaskGroupItemStatus::Queued => queued += 1,
                    TaskGroupItemStatus::Running => running += 1,
                    TaskGroupItemStatus::Completed => completed += 1,
                    TaskGroupItemStatus::Failed => failed += 1,
                    TaskGroupItemStatus::Cancelled => cancelled += 1,
                }
                TaskGroupItemSnapshot {
                    index: item.index,
                    id: item.id.clone(),
                    label: item.label.clone(),
                    status: item.status,
                    depends_on: item.depends_on.clone(),
                    task_id: item.task_id.clone(),
                    child_run_id: item.child_run_id.clone(),
                    activity_status: None,
                    last_tool: None,
                    summary_preview: item.summary_preview.clone(),
                    error: item.error.clone(),
                    updated_at_ms: item.updated_at_ms,
                }
            })
            .collect();

        TaskGroupSnapshot {
            group_id: self.group_id.clone(),
            session_id: self.session_id.clone(),
            parent_run_id: self.parent_run_id.clone(),
            parent_tool_call_id: self.parent_tool_call_id.clone(),
            goal: self.goal.clone(),
            status: self.status,
            total: self.items.len(),
            completed,
            running,
            queued,
            failed,
            cancelled,
            created_at_ms: self.created_at_ms,
            updated_at_ms: self.updated_at_ms,
            items,
        }
    }
}

impl ChildRunBackend {
    pub(crate) async fn create_task_group(
        &self,
        group_id: String,
        session_id: String,
        parent_run_id: String,
        parent_tool_call_id: Option<String>,
        goal: String,
        item_descriptors: Vec<(String, String, Vec<String>)>,
    ) {
        let now = unix_ms();
        let items = item_descriptors
            .into_iter()
            .enumerate()
            .map(|(index, (id, label, depends_on))| TaskGroupItemState {
                index,
                id,
                label,
                depends_on,
                status: TaskGroupItemStatus::Queued,
                task_id: None,
                child_run_id: None,
                summary_preview: None,
                error: None,
                updated_at_ms: now,
            })
            .collect();
        let mut guard = self.groups.lock().await;
        guard.order.push_back(group_id.clone());
        guard.groups.insert(
            group_id.clone(),
            TaskGroupState {
                group_id,
                session_id,
                parent_run_id,
                parent_tool_call_id,
                goal,
                status: TaskGroupStatus::Running,
                created_at_ms: now,
                updated_at_ms: now,
                items,
            },
        );
    }

    pub(crate) async fn mark_group_item_running(
        &self,
        group_id: &str,
        index: usize,
        task_id: &str,
        child_run_id: &str,
    ) {
        let now = unix_ms();
        let mut guard = self.groups.lock().await;
        if let Some(group) = guard.groups.get_mut(group_id) {
            if let Some(item) = group.items.get_mut(index) {
                item.status = TaskGroupItemStatus::Running;
                item.task_id = Some(task_id.to_string());
                item.child_run_id = Some(child_run_id.to_string());
                item.updated_at_ms = now;
            }
            group.updated_at_ms = now;
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) async fn finish_group_item(
        &self,
        group_id: &str,
        index: usize,
        status: TaskStatus,
        task_id: Option<&str>,
        child_run_id: Option<&str>,
        summary: &str,
        error: Option<&str>,
    ) {
        let now = unix_ms();
        let item_status = match status {
            TaskStatus::Completed => TaskGroupItemStatus::Completed,
            TaskStatus::Cancelled => TaskGroupItemStatus::Cancelled,
            _ => TaskGroupItemStatus::Failed,
        };
        let preview = if summary.trim().is_empty() {
            None
        } else {
            let (p, _) = truncate_utf8(summary.trim(), GROUP_ITEM_PREVIEW_MAX_BYTES);
            Some(p)
        };
        let mut guard = self.groups.lock().await;
        if let Some(group) = guard.groups.get_mut(group_id) {
            if let Some(item) = group.items.get_mut(index) {
                item.status = item_status;
                if let Some(tid) = task_id {
                    item.task_id = Some(tid.to_string());
                }
                if let Some(cid) = child_run_id {
                    item.child_run_id = Some(cid.to_string());
                }
                item.summary_preview = preview;
                item.error = error.map(str::to_string);
                item.updated_at_ms = now;
            }
            group.updated_at_ms = now;
        }
    }

    pub(crate) async fn finish_task_group(&self, group_id: &str, status: TaskGroupStatus) {
        let now = unix_ms();
        let mut guard = self.groups.lock().await;
        if let Some(group) = guard.groups.get_mut(group_id) {
            group.status = status;
            group.updated_at_ms = now;
        } else {
            return;
        }
        if !guard.terminal_order.iter().any(|id| id == group_id) {
            guard.terminal_order.push_back(group_id.to_string());
        }
        while guard.terminal_order.len() > self.max_terminal_groups {
            if let Some(oldest) = guard.terminal_order.pop_front() {
                guard.groups.remove(&oldest);
                guard.order.retain(|id| id != &oldest);
            }
        }
    }

    /// Snapshot one `TaskGroup` by id, enriching running items with live
    /// [`crate::subagent::ChildActivity`] without holding nested locks.
    pub async fn task_group(&self, group_id: &str) -> Option<TaskGroupSnapshot> {
        let mut snap = {
            let guard = self.groups.lock().await;
            guard.groups.get(group_id)?.to_snapshot_without_activity()
        };
        self.enrich_group_snapshot(&mut snap).await;
        Some(snap)
    }

    /// Snapshot all tracked `TaskGroup`s (optionally filtered by `session_id`),
    /// ordered newest-first.
    pub async fn task_groups(&self, session_id: Option<&str>) -> Vec<TaskGroupSnapshot> {
        let mut snaps: Vec<TaskGroupSnapshot> = {
            let guard = self.groups.lock().await;
            guard
                .order
                .iter()
                .rev()
                .filter_map(|id| guard.groups.get(id))
                .filter(|g| session_id.map_or(true, |sid| g.session_id == sid))
                .map(TaskGroupState::to_snapshot_without_activity)
                .collect()
        };
        for snap in &mut snaps {
            self.enrich_group_snapshot(snap).await;
        }
        snaps
    }

    async fn enrich_group_snapshot(&self, snap: &mut TaskGroupSnapshot) {
        if snap.status.is_terminal() {
            return;
        }
        for item in &mut snap.items {
            if item.status == TaskGroupItemStatus::Running {
                if let Some(child_run_id) = &item.child_run_id {
                    if let Some(act) = self.activity(child_run_id).await {
                        item.activity_status = Some(act.status);
                        item.last_tool = act.last_tool;
                        item.updated_at_ms = item.updated_at_ms.max(act.updated_at_ms);
                    }
                }
            }
        }
    }
}

fn derive_item_label(label: Option<&str>, goal: &str, index: usize) -> String {
    if let Some(raw) = label.map(str::trim).filter(|s| !s.is_empty()) {
        return raw.to_string();
    }
    let first_line = goal
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .unwrap_or("");
    if first_line.is_empty() {
        return format!("Task {}", index + 1);
    }
    if first_line.len() <= AUTO_LABEL_MAX_BYTES {
        return first_line.to_string();
    }
    let mut cut = AUTO_LABEL_MAX_BYTES;
    while !first_line.is_char_boundary(cut) {
        cut -= 1;
    }
    format!("{}…", &first_line[..cut])
}

fn task_status_label(status: TaskStatus) -> &'static str {
    match status {
        TaskStatus::Completed => "completed",
        TaskStatus::Cancelled => "cancelled",
        TaskStatus::Failed => "failed",
        _ => "other",
    }
}

fn compute_group_status(
    total: usize,
    completed: usize,
    failed: usize,
    cancelled: usize,
) -> TaskGroupStatus {
    if completed == total {
        TaskGroupStatus::Completed
    } else if completed > 0 {
        TaskGroupStatus::PartialFailed
    } else if cancelled > 0 && failed == 0 {
        TaskGroupStatus::Cancelled
    } else {
        TaskGroupStatus::Failed
    }
}

/// Hard-clip a string to at most `max_bytes` on a UTF-8 char boundary.
fn clip_utf8_exact(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut cut = max_bytes;
    while cut > 0 && !s.is_char_boundary(cut) {
        cut -= 1;
    }
    &s[..cut]
}

struct ResolvedBatchItem {
    id: String,
    label: String,
    request: DelegationRequest,
    dep_indices: Vec<usize>,
    dep_ids: Vec<String>,
    allow_partial_deps: bool,
}

/// Build a downstream item's `DelegationRequest` by prepending bounded
/// `[Upstream Results]` from its settled dependencies, strictly respecting
/// `goal_max_bytes` so `DelegationCoordinator::validate` always passes.
fn build_augmented_request(
    base: &DelegationRequest,
    dep_indices: &[usize],
    outcomes: &[Option<BatchTaskOutcome>],
    goal_max_bytes: usize,
) -> DelegationRequest {
    if dep_indices.is_empty() {
        return base.clone();
    }

    const HEADER: &str = "[Upstream Results]\n";
    const SEPARATOR: &str = "\n[Task Goal]\n";
    let fixed_overhead = HEADER.len() + SEPARATOR.len() + base.goal.len();
    if fixed_overhead >= goal_max_bytes {
        // Original goal alone consumes the full budget; keep it intact.
        return base.clone();
    }

    let upstream_budget = goal_max_bytes - fixed_overhead;
    let per_dep_budget = upstream_budget / dep_indices.len().max(1);

    let mut upstream_section = String::with_capacity(upstream_budget.min(4096));
    for &dep_idx in dep_indices {
        let Some(dep_out) = outcomes.get(dep_idx).and_then(|o| o.as_ref()) else {
            continue;
        };
        let task_id_str = dep_out
            .task_id
            .as_ref()
            .map(|t| t.0.as_str())
            .unwrap_or("none");
        let entry_header = format!(
            "### {} (id={}, status={}, task_id={})\n",
            dep_out.label,
            dep_out.id,
            task_status_label(dep_out.status),
            task_id_str
        );
        let entry_footer = "\n";

        let remaining_total = upstream_budget.saturating_sub(upstream_section.len());
        let slice_cap = per_dep_budget.min(remaining_total);
        if slice_cap <= entry_header.len() + entry_footer.len() {
            // Fit at least the metadata line if room allows, else stop adding.
            if remaining_total >= entry_header.len() {
                upstream_section.push_str(&entry_header);
            }
            break;
        }
        let body_cap = slice_cap - entry_header.len() - entry_footer.len();
        let body_raw = if dep_out.summary.len() <= body_cap {
            dep_out.summary.clone()
        } else {
            let marker = "\n…[truncated; query full output via task_result]";
            if body_cap > marker.len() {
                let text_cap = body_cap - marker.len();
                format!("{}{}", clip_utf8_exact(&dep_out.summary, text_cap), marker)
            } else {
                clip_utf8_exact(&dep_out.summary, body_cap).to_string()
            }
        };
        upstream_section.push_str(&entry_header);
        upstream_section.push_str(&body_raw);
        upstream_section.push_str(entry_footer);
    }

    let augmented_goal = if upstream_section.is_empty() {
        base.goal.clone()
    } else {
        let candidate = format!("{HEADER}{upstream_section}{SEPARATOR}{}", base.goal);
        if candidate.len() <= goal_max_bytes {
            candidate
        } else {
            // Defensive fallback: preserve the original goal untouched.
            let max_prefix = goal_max_bytes.saturating_sub(HEADER.len() + SEPARATOR.len() + base.goal.len());
            let clipped = clip_utf8_exact(&upstream_section, max_prefix);
            format!("{HEADER}{clipped}{SEPARATOR}{}", base.goal)
        }
    };

    DelegationRequest {
        goal: augmented_goal,
        instructions: base.instructions.clone(),
        max_turns: base.max_turns,
        timeout_secs: base.timeout_secs,
    }
}

// ===== DelegationCoordinator::delegate_batch =====

impl DelegationCoordinator {
    /// Execute a batch of independent or dependency-linked subtasks with
    /// bounded concurrency and immediate slot refill on completion ("完成即补位").
    ///
    /// - Validates the entire batch upfront (empty, over cap, invalid subtask
    ///   goal/instructions, duplicate ids, unknown `depends_on` targets, self
    ///   dependencies, and cycles) with zero residue.
    /// - Caps batch concurrency to `1..=self.max_concurrent_delegations`; each
    ///   subtask still acquires the coordinator's session + global slots.
    /// - Items with `depends_on` wait until all referenced upstream items settle,
    ///   then receive bounded `[Upstream Results]` prepended to their goal.
    /// - By default (`allow_partial_deps = false`), if any upstream dependency
    ///   fails or is cancelled, dependent items are skipped (`Cancelled`) without
    ///   spawning a child Run, cascading to downstream dependents. When
    ///   `allow_partial_deps = true`, the downstream item runs with partial
    ///   upstream results and failure notices.
    /// - By default (`fail_fast = false`), partial failures do not cancel
    ///   independent siblings; when `fail_fast = true`, the first non-completed
    ///   item cancels remaining queued/running items via a batch-local token.
    /// - Parent cancellation (`ctx.cancelled`) propagates to all running and
    ///   queued subtasks with zero slot leaks.
    pub async fn delegate_batch(
        self: &Arc<Self>,
        request: BatchDelegationRequest,
        ctx: &ToolContext,
        parent_run_id: &str,
    ) -> Result<BatchDelegationOutcome> {
        if request.tasks.is_empty() {
            return Err(Error::Other(
                "delegate_batch: tasks must not be empty".into(),
            ));
        }
        if request.tasks.len() > self.max_batch_tasks {
            return Err(Error::Other(format!(
                "delegate_batch: batch size {} exceeds max_batch_tasks ({})",
                request.tasks.len(),
                self.max_batch_tasks
            )));
        }
        for (i, item) in request.tasks.iter().enumerate() {
            self.validate(&item.request)
                .map_err(|e| Error::Other(format!("delegate_batch: task[{i}] invalid: {e}")))?;
        }

        let total = request.tasks.len();

        // 1) Resolve unique item ids.
        let mut id_to_index: HashMap<String, usize> = HashMap::with_capacity(total);
        let mut resolved_ids: Vec<String> = Vec::with_capacity(total);
        for (i, item) in request.tasks.iter().enumerate() {
            let id = item
                .id
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .unwrap_or_else(|| format!("task_{i}"));
            if id_to_index.insert(id.clone(), i).is_some() {
                return Err(Error::Other(format!(
                    "delegate_batch: duplicate task id '{id}'"
                )));
            }
            resolved_ids.push(id);
        }

        // 2) Resolve and validate `depends_on` edges.
        let mut resolved_items: Vec<Option<ResolvedBatchItem>> = Vec::with_capacity(total);
        let mut dependents: Vec<Vec<usize>> = vec![Vec::new(); total];
        let mut in_degree: Vec<usize> = vec![0; total];
        let mut item_descriptors: Vec<(String, String, Vec<String>)> = Vec::with_capacity(total);

        for (index, item) in request.tasks.into_iter().enumerate() {
            let id = resolved_ids[index].clone();
            let label = derive_item_label(item.label.as_deref(), &item.request.goal, index);
            let mut dep_indices: Vec<usize> = Vec::with_capacity(item.depends_on.len());
            let mut dep_ids: Vec<String> = Vec::with_capacity(item.depends_on.len());
            let mut seen_deps: HashSet<usize> = HashSet::new();

            for raw_dep in item.depends_on {
                let dep_id = raw_dep.trim();
                if dep_id.is_empty() {
                    return Err(Error::Other(format!(
                        "delegate_batch: task '{id}' has an empty entry in depends_on"
                    )));
                }
                let Some(&dep_idx) = id_to_index.get(dep_id) else {
                    return Err(Error::Other(format!(
                        "delegate_batch: task '{id}' depends on unknown id '{dep_id}'"
                    )));
                };
                if dep_idx == index {
                    return Err(Error::Other(format!(
                        "delegate_batch: task '{id}' cannot depend on itself"
                    )));
                }
                if seen_deps.insert(dep_idx) {
                    dep_indices.push(dep_idx);
                    dep_ids.push(dep_id.to_string());
                    dependents[dep_idx].push(index);
                }
            }
            in_degree[index] = dep_indices.len();
            item_descriptors.push((id.clone(), label.clone(), dep_ids.clone()));
            resolved_items.push(Some(ResolvedBatchItem {
                id,
                label,
                request: item.request,
                dep_indices,
                dep_ids,
                allow_partial_deps: item.allow_partial_deps,
            }));
        }

        // 3) Cycle detection via Kahn's topological pass (zero residue on error).
        {
            let mut kahn_in = in_degree.clone();
            let mut kahn_q: VecDeque<usize> = kahn_in
                .iter()
                .enumerate()
                .filter_map(|(i, &deg)| (deg == 0).then_some(i))
                .collect();
            let mut visited = 0usize;
            while let Some(u) = kahn_q.pop_front() {
                visited += 1;
                for &v in &dependents[u] {
                    kahn_in[v] -= 1;
                    if kahn_in[v] == 0 {
                        kahn_q.push_back(v);
                    }
                }
            }
            if visited < total {
                return Err(Error::Other(
                    "delegate_batch: dependency cycle detected".into(),
                ));
            }
        }

        if ctx.cancelled.is_cancelled() {
            return Err(Error::Cancelled);
        }

        let concurrency = request
            .max_concurrency
            .unwrap_or(self.max_concurrent_delegations)
            .clamp(1, self.max_concurrent_delegations)
            .min(total);
        let group_id = format!("grp_{}", Uuid::new_v4().simple());
        let batch_goal = request
            .goal
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .unwrap_or_else(|| format!("Batch of {total} subtasks"));

        self.child_backend
            .create_task_group(
                group_id.clone(),
                self.session_id.clone(),
                parent_run_id.to_string(),
                ctx.tool_call_id.clone(),
                batch_goal.clone(),
                item_descriptors,
            )
            .await;

        let batch_token = ctx.cancelled.child_token();

        // Guard ensures that if the delegate_batch future itself is aborted
        // (e.g. parent Run deadline), all children observe cancellation immediately.
        struct BatchCancelGuard {
            token: CancellationToken,
            armed: bool,
        }
        impl Drop for BatchCancelGuard {
            fn drop(&mut self) {
                if self.armed {
                    self.token.cancel();
                }
            }
        }
        let mut cancel_guard = BatchCancelGuard {
            token: batch_token.clone(),
            armed: true,
        };

        let mut remaining_deps = in_degree;
        let mut ready_queue: VecDeque<usize> = remaining_deps
            .iter()
            .enumerate()
            .filter_map(|(i, &deg)| (deg == 0).then_some(i))
            .collect();
        let mut outcomes: Vec<Option<BatchTaskOutcome>> = vec![None; total];
        let mut join_set: JoinSet<(usize, BatchTaskOutcome)> = JoinSet::new();

        let spawn_item = |join_set: &mut JoinSet<(usize, BatchTaskOutcome)>,
                          coord: Arc<DelegationCoordinator>,
                          group_id: String,
                          parent_run_id: String,
                          item_ctx: ToolContext,
                          index: usize,
                          id: String,
                          label: String,
                          req: DelegationRequest| {
            join_set.spawn(async move {
                let res = coord
                    .delegate_internal(
                        req,
                        &item_ctx,
                        &parent_run_id,
                        Some((group_id.clone(), index)),
                    )
                    .await;
                let outcome = match res {
                    Ok(out) => {
                        let error = if out.ok {
                            None
                        } else {
                            Some(out.summary.clone())
                        };
                        BatchTaskOutcome {
                            index,
                            id,
                            label,
                            task_id: Some(out.task_id),
                            child_run_id: Some(out.child_run_id),
                            status: out.status,
                            ok: out.ok,
                            summary: out.summary,
                            truncated: out.truncated,
                            error,
                        }
                    }
                    Err(Error::Cancelled) => BatchTaskOutcome {
                        index,
                        id,
                        label,
                        task_id: None,
                        child_run_id: None,
                        status: TaskStatus::Cancelled,
                        ok: false,
                        summary: "subtask cancelled before start".to_string(),
                        truncated: false,
                        error: Some("subtask cancelled before start".to_string()),
                    },
                    Err(e) => {
                        let msg = e.to_string();
                        BatchTaskOutcome {
                            index,
                            id,
                            label,
                            task_id: None,
                            child_run_id: None,
                            status: TaskStatus::Failed,
                            ok: false,
                            summary: msg.clone(),
                            truncated: false,
                            error: Some(msg),
                        }
                    }
                };
                coord
                    .child_backend
                    .finish_group_item(
                        &group_id,
                        index,
                        outcome.status,
                        outcome.task_id.as_ref().map(|t| t.0.as_str()),
                        outcome.child_run_id.as_deref(),
                        &outcome.summary,
                        outcome.error.as_deref(),
                    )
                    .await;
                (index, outcome)
            });
        };

        let make_item_ctx = || ToolContext {
            project_root: ctx.project_root.clone(),
            bridge: ctx.bridge.clone(),
            cancelled: batch_token.clone(),
            deadline: ctx.deadline,
            run_id: ctx.run_id.clone(),
            tool_call_id: ctx.tool_call_id.clone(),
        };

        // Prime up to `concurrency` ready items (all have 0 dependencies).
        while join_set.len() < concurrency {
            let Some(index) = ready_queue.pop_front() else {
                break;
            };
            if let Some(spec) = resolved_items[index].take() {
                spawn_item(
                    &mut join_set,
                    Arc::clone(self),
                    group_id.clone(),
                    parent_run_id.to_string(),
                    make_item_ctx(),
                    index,
                    spec.id,
                    spec.label,
                    spec.request,
                );
            }
        }

        // Dependency-aware execution loop with immediate slot refill ("完成即补位").
        let mut fail_fast_triggered = false;
        while let Some(joined) = join_set.join_next().await {
            let mut propagation_queue: VecDeque<usize> = VecDeque::new();
            match joined {
                Ok((index, outcome)) => {
                    let item_ok = outcome.ok;
                    outcomes[index] = Some(outcome);
                    propagation_queue.push_back(index);
                    if request.fail_fast && !item_ok && !fail_fast_triggered {
                        fail_fast_triggered = true;
                        batch_token.cancel();
                    }
                }
                Err(join_err) => {
                    if request.fail_fast && !fail_fast_triggered {
                        fail_fast_triggered = true;
                        batch_token.cancel();
                    }
                    tracing::warn!(
                        group = %group_id,
                        "astra-runtime: batch subtask join error: {join_err}"
                    );
                }
            }

            // Propagate settled items to downstream dependents (unlocking ready
            // items or cascade-skipping blocked dependents on upstream failure).
            while let Some(done_idx) = propagation_queue.pop_front() {
                for &child_idx in &dependents[done_idx] {
                    if remaining_deps[child_idx] == 0 {
                        continue;
                    }
                    remaining_deps[child_idx] -= 1;
                    if remaining_deps[child_idx] > 0 || outcomes[child_idx].is_some() {
                        continue;
                    }

                    if batch_token.is_cancelled() {
                        if let Some(spec) = resolved_items[child_idx].take() {
                            let reason = if fail_fast_triggered {
                                "skipped due to fail_fast after sibling failure"
                            } else {
                                "cancelled before start"
                            };
                            self.child_backend
                                .finish_group_item(
                                    &group_id,
                                    child_idx,
                                    TaskStatus::Cancelled,
                                    None,
                                    None,
                                    reason,
                                    Some(reason),
                                )
                                .await;
                            outcomes[child_idx] = Some(BatchTaskOutcome {
                                index: child_idx,
                                id: spec.id,
                                label: spec.label,
                                task_id: None,
                                child_run_id: None,
                                status: TaskStatus::Cancelled,
                                ok: false,
                                summary: reason.to_string(),
                                truncated: false,
                                error: Some(reason.to_string()),
                            });
                            propagation_queue.push_back(child_idx);
                        }
                        continue;
                    }

                    let should_skip_reason = resolved_items[child_idx].as_ref().and_then(|spec| {
                        if spec.allow_partial_deps {
                            return None;
                        }
                        for &u_idx in &spec.dep_indices {
                            if let Some(u_out) = outcomes[u_idx].as_ref() {
                                if !u_out.ok {
                                    return Some(format!(
                                        "skipped: upstream dependency '{}' ({}) did not complete",
                                        u_out.id,
                                        task_status_label(u_out.status)
                                    ));
                                }
                            }
                        }
                        None
                    });

                    if let Some(reason) = should_skip_reason {
                        if let Some(spec) = resolved_items[child_idx].take() {
                            self.child_backend
                                .finish_group_item(
                                    &group_id,
                                    child_idx,
                                    TaskStatus::Cancelled,
                                    None,
                                    None,
                                    &reason,
                                    Some(&reason),
                                )
                                .await;
                            outcomes[child_idx] = Some(BatchTaskOutcome {
                                index: child_idx,
                                id: spec.id,
                                label: spec.label,
                                task_id: None,
                                child_run_id: None,
                                status: TaskStatus::Cancelled,
                                ok: false,
                                summary: reason.clone(),
                                truncated: false,
                                error: Some(reason),
                            });
                            propagation_queue.push_back(child_idx);
                        }
                    } else {
                        ready_queue.push_back(child_idx);
                    }
                }
            }

            if batch_token.is_cancelled() {
                let reason = if fail_fast_triggered {
                    "skipped due to fail_fast after sibling failure"
                } else {
                    "cancelled before start"
                };
                while let Some(index) = ready_queue.pop_front() {
                    if let Some(spec) = resolved_items[index].take() {
                        self.child_backend
                            .finish_group_item(
                                &group_id,
                                index,
                                TaskStatus::Cancelled,
                                None,
                                None,
                                reason,
                                Some(reason),
                            )
                            .await;
                        outcomes[index] = Some(BatchTaskOutcome {
                            index,
                            id: spec.id,
                            label: spec.label,
                            task_id: None,
                            child_run_id: None,
                            status: TaskStatus::Cancelled,
                            ok: false,
                            summary: reason.to_string(),
                            truncated: false,
                            error: Some(reason.to_string()),
                        });
                    }
                }
            } else {
                // Refill any free slots immediately from `ready_queue`.
                while join_set.len() < concurrency {
                    let Some(index) = ready_queue.pop_front() else {
                        break;
                    };
                    if let Some(spec) = resolved_items[index].take() {
                        let augmented_req = build_augmented_request(
                            &spec.request,
                            &spec.dep_indices,
                            &outcomes,
                            self.goal_max_bytes,
                        );
                        let _ = spec.dep_ids;
                        spawn_item(
                            &mut join_set,
                            Arc::clone(self),
                            group_id.clone(),
                            parent_run_id.to_string(),
                            make_item_ctx(),
                            index,
                            spec.id,
                            spec.label,
                            augmented_req,
                        );
                    }
                }
            }
        }

        // Sweep any remaining unsettled items (e.g. blocked downstream items
        // after a parent cancel or fail_fast).
        let sweep_reason = if fail_fast_triggered {
            "skipped due to fail_fast after sibling failure"
        } else if batch_token.is_cancelled() {
            "cancelled before start"
        } else {
            "subtask terminated unexpectedly"
        };
        let sweep_status = if fail_fast_triggered || batch_token.is_cancelled() {
            TaskStatus::Cancelled
        } else {
            TaskStatus::Failed
        };
        for index in 0..total {
            if outcomes[index].is_none() {
                let (id, label) = match resolved_items[index].take() {
                    Some(spec) => (spec.id, spec.label),
                    None => (resolved_ids[index].clone(), format!("Task {}", index + 1)),
                };
                self.child_backend
                    .finish_group_item(
                        &group_id,
                        index,
                        sweep_status,
                        None,
                        None,
                        sweep_reason,
                        Some(sweep_reason),
                    )
                    .await;
                outcomes[index] = Some(BatchTaskOutcome {
                    index,
                    id,
                    label,
                    task_id: None,
                    child_run_id: None,
                    status: sweep_status,
                    ok: false,
                    summary: sweep_reason.to_string(),
                    truncated: false,
                    error: Some(sweep_reason.to_string()),
                });
            }
        }

        cancel_guard.armed = false;

        let mut completed = 0usize;
        let mut failed = 0usize;
        let mut cancelled = 0usize;
        let items: Vec<BatchTaskOutcome> = outcomes
            .into_iter()
            .enumerate()
            .map(|(index, maybe)| {
                let outcome = maybe.unwrap_or_else(|| BatchTaskOutcome {
                    index,
                    id: resolved_ids[index].clone(),
                    label: format!("Task {}", index + 1),
                    task_id: None,
                    child_run_id: None,
                    status: TaskStatus::Failed,
                    ok: false,
                    summary: "subtask terminated unexpectedly".to_string(),
                    truncated: false,
                    error: Some("subtask terminated unexpectedly".to_string()),
                });
                match outcome.status {
                    TaskStatus::Completed => completed += 1,
                    TaskStatus::Cancelled => cancelled += 1,
                    _ => failed += 1,
                }
                outcome
            })
            .collect();

        let status = compute_group_status(total, completed, failed, cancelled);
        self.child_backend.finish_task_group(&group_id, status).await;

        Ok(BatchDelegationOutcome {
            group_id,
            goal: batch_goal,
            status,
            total,
            completed,
            failed,
            cancelled,
            items,
        })
    }
}

// ===== DelegateBatchTool: model-facing parallel & dependency batch tool =====

/// Batch delegation tool (`delegate_batch`). Runs multiple independent or
/// dependency-linked subtasks with bounded concurrency, immediate slot refill,
/// and automatic upstream result injection into downstream tasks.
pub struct DelegateBatchTool {
    coordinator: Arc<DelegationCoordinator>,
}

impl DelegateBatchTool {
    pub fn new(coordinator: Arc<DelegationCoordinator>) -> Self {
        Self { coordinator }
    }
}

#[async_trait::async_trait]
impl AgentTool for DelegateBatchTool {
    fn name(&self) -> &str {
        DELEGATE_BATCH_TOOL_NAME
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::External
    }

    fn risk(&self) -> ToolRisk {
        ToolRisk::High
    }

    fn description(&self) -> &str {
        "Delegate a batch of subtasks to fresh child agent runs with bounded \
         concurrency, immediate slot refill (as soon as one subtask finishes, \
         the next ready subtask starts), and optional task dependencies. Each \
         child gets its own isolated context and cannot spawn further \
         delegations. Use this both for independent parallel work (e.g. \
         analyzing several modules or projects in parallel) and for fan-in or \
         sequential workflows (e.g. auditing Runtime, Memory, and Storage in \
         parallel, then running a synthesis task with depends_on referencing \
         their ids). When depends_on is specified, bounded upstream results \
         (including task_id and status) are automatically injected into the \
         downstream task's goal. By default, failed upstream dependencies skip \
         downstream tasks unless allow_partial_deps=true, and independent \
         siblings continue unless fail_fast=true. Returns a structured summary \
         with each item's id and task_id (full per-task outputs remain \
         queryable via task_result)."
    }

    fn parameters_schema(&self) -> Value {
        serde_json::json!({
            "type": "object",
            "required": ["tasks"],
            "properties": {
                "goal": {
                    "type": "string",
                    "description": "Optional overall goal/title describing this batch of subtasks"
                },
                "tasks": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": self.coordinator.max_batch_tasks,
                    "description": format!(
                        "List of subtasks to execute (1..={})",
                        self.coordinator.max_batch_tasks
                    ),
                    "items": {
                        "type": "object",
                        "required": ["goal"],
                        "properties": {
                            "id": {
                                "type": "string",
                                "description": "Optional unique identifier within this batch so downstream tasks can reference it in depends_on (defaults to task_0, task_1, ...)"
                            },
                            "label": {
                                "type": "string",
                                "description": "Optional short title for this subtask (shown in progress views)"
                            },
                            "goal": {
                                "type": "string",
                                "description": format!(
                                    "Self-contained subtask goal with all required facts and paths (max {} KB)",
                                    self.coordinator.goal_max_bytes / 1024
                                )
                            },
                            "instructions": {
                                "type": "string",
                                "description": "Optional execution constraints for this subtask (max 8 KB)"
                            },
                            "depends_on": {
                                "type": "array",
                                "items": { "type": "string" },
                                "description": "Optional list of upstream task ids in this batch that must finish before this task starts; their bounded results are prepended to this task's goal"
                            },
                            "allow_partial_deps": {
                                "type": "boolean",
                                "description": "When true, run this task even if some upstream dependencies failed/cancelled (default false: skip this task if any dependency did not complete)"
                            },
                            "max_turns": {
                                "type": "integer",
                                "description": "Optional turn budget for this subtask (clamped to host cap)"
                            },
                            "timeout_secs": {
                                "type": "integer",
                                "description": "Optional wall-clock timeout in seconds (clamped to host cap)"
                            }
                        }
                    }
                },
                "max_concurrency": {
                    "type": "integer",
                    "description": format!(
                        "Optional concurrency limit for this batch (clamped to 1..={})",
                        self.coordinator.max_concurrent_delegations
                    )
                },
                "fail_fast": {
                    "type": "boolean",
                    "description": "When true, cancel remaining queued/running subtasks on the first failure (default false)"
                }
            }
        })
    }

    async fn call(&self, args: Value, ctx: &ToolContext) -> Result<ToolOutput> {
        let parent_run_id = ctx.run_id.clone().ok_or_else(|| {
            Error::tool(
                DELEGATE_BATCH_TOOL_NAME,
                "no run context: batch delegation requires an active Run",
            )
        })?;
        let raw_tasks = args
            .get("tasks")
            .and_then(|v| v.as_array())
            .ok_or_else(|| Error::tool(DELEGATE_BATCH_TOOL_NAME, "missing tasks (array)"))?;
        if raw_tasks.is_empty() {
            return Err(Error::tool(
                DELEGATE_BATCH_TOOL_NAME,
                "tasks array must not be empty",
            ));
        }

        let mut tasks = Vec::with_capacity(raw_tasks.len());
        for (i, entry) in raw_tasks.iter().enumerate() {
            let goal = entry
                .get("goal")
                .and_then(|v| v.as_str())
                .ok_or_else(|| {
                    Error::tool(
                        DELEGATE_BATCH_TOOL_NAME,
                        format!("tasks[{i}]: missing goal (string)"),
                    )
                })?;
            let depends_on = match entry.get("depends_on") {
                None | Some(Value::Null) => Vec::new(),
                Some(Value::Array(arr)) => {
                    let mut deps = Vec::with_capacity(arr.len());
                    for (j, dep) in arr.iter().enumerate() {
                        let s = dep.as_str().ok_or_else(|| {
                            Error::tool(
                                DELEGATE_BATCH_TOOL_NAME,
                                format!("tasks[{i}].depends_on[{j}]: expected string"),
                            )
                        })?;
                        deps.push(s.to_string());
                    }
                    deps
                }
                Some(_) => {
                    return Err(Error::tool(
                        DELEGATE_BATCH_TOOL_NAME,
                        format!("tasks[{i}].depends_on: expected array of strings"),
                    ));
                }
            };
            tasks.push(BatchDelegationItem {
                id: entry
                    .get("id")
                    .and_then(|v| v.as_str())
                    .map(str::to_string),
                label: entry
                    .get("label")
                    .and_then(|v| v.as_str())
                    .map(str::to_string),
                request: DelegationRequest {
                    goal: goal.to_string(),
                    instructions: entry
                        .get("instructions")
                        .and_then(|v| v.as_str())
                        .map(str::to_string),
                    max_turns: entry
                        .get("max_turns")
                        .and_then(|v| v.as_u64())
                        .map(|v| v as u32),
                    timeout_secs: entry.get("timeout_secs").and_then(|v| v.as_u64()),
                },
                depends_on,
                allow_partial_deps: entry
                    .get("allow_partial_deps")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false),
            });
        }

        let request = BatchDelegationRequest {
            goal: args
                .get("goal")
                .and_then(|v| v.as_str())
                .map(str::to_string),
            tasks,
            max_concurrency: args
                .get("max_concurrency")
                .and_then(|v| v.as_u64())
                .map(|v| v as usize),
            fail_fast: args
                .get("fail_fast")
                .and_then(|v| v.as_bool())
                .unwrap_or(false),
        };

        let outcome = self
            .coordinator
            .delegate_batch(request, ctx, &parent_run_id)
            .await?;

        Ok(ToolOutput::from(format_batch_outcome(&outcome)))
    }
}

fn format_batch_outcome(outcome: &BatchDelegationOutcome) -> String {
    let mut out = format!(
        "batch {} ({}): {}/{} completed, {} failed, {} cancelled\n",
        outcome.group_id,
        outcome.status.as_str(),
        outcome.completed,
        outcome.total,
        outcome.failed,
        outcome.cancelled
    );
    let per_item_cap = (DEFAULT_BATCH_SUMMARY_BYTES / outcome.total.max(1)).clamp(512, 4096);
    for item in &outcome.items {
        let status_str = task_status_label(item.status);
        let id_str = item
            .task_id
            .as_ref()
            .map(|t| format!("task {}", t.0))
            .unwrap_or_else(|| "not started".to_string());
        let (snippet, _) = truncate_utf8(&item.summary, per_item_cap);
        out.push_str(&format!(
            "\n[{}/{}] {} [id={}] — {} ({})\n{}\n",
            item.index + 1,
            outcome.total,
            item.label,
            item.id,
            status_str,
            id_str,
            snippet
        ));
    }
    let (bounded, _) = truncate_utf8(&out, DEFAULT_BATCH_SUMMARY_BYTES);
    bounded
}
