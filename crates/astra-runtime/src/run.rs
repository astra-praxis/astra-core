//! Run: one task execution. Custom Agent Loop.
//!
//! Loop (each turn):
//!   streaming model request → text deltas emitted as events → completed tool
//!   calls assembled from the stream →
//!   static permission decision → Allow executes directly / Confirm suspends
//!   via PermissionBridge awaiting approval / Deny returns an error →
//!   tool results appended to the message sequence → next turn, until no tool
//!   calls remain or cancel/budget exhaustion.
//!
//! Race rules (finalized in review):
//! - After cancellation, no new model requests or tool calls are started
//! - Cancel and approval at the same time: cancel wins (guaranteed by select!)
//! - An old Run is cancelled before a new Run starts (Thread layer's job)
//! - A permission request is bound to a specific tool_call_id; approval does
//!   not extend to other calls

use futures::StreamExt;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::{mpsc, watch};
use tokio_util::sync::CancellationToken;

use astra_error::{Error, Result};
use astra_events::{Envelope, RunEvent, RunStatus};
use astra_model::{ChatMessage, MessageContent, ModelBackend, ModelRequest, Role};
use astra_permission::texts::{SharedTextPack, TextPack};
use astra_permission::{
    decide, decide_rules, security_veto_with, Decision, PermissionBridge, PermissionRule,
    PolicyContext, ToolPolicy,
};
use astra_tools::tool::{AgentTool, ToolCall, ToolContext, ToolOutput, ToolRegistry};

pub(crate) use crate::outcome::classify_terminal;
pub use crate::outcome::{BudgetLimit, CancelReason, RunOutcome};

/// Idle timeout between streaming deltas within a turn (not a whole-run budget; guards against a hung model endpoint)
pub(crate) const STREAM_IDLE_TIMEOUT: Duration = Duration::from_secs(120);
/// Default max-turn budget (one of the caps against infinite tool loops; overridable via ThreadConfig)
pub const DEFAULT_MAX_TURNS: u32 = 50;
/// Capacity of the per-Run event channel created by `Thread::send_stream`.
/// Matches the 4096 used by hosts/tests that create their own channel; a Run
/// emits far fewer events than this, so admission never blocks on backpressure.
pub const EVENT_CHANNEL_CAPACITY: usize = 4096;
/// Default tool-call budget for a single Run (bounds executions per turn, which
/// max_turns alone cannot; None disables the cap)
pub const DEFAULT_MAX_TOOL_CALLS: u32 = 200;
/// Upper bound of tool executions processed concurrently within one turn
/// (approved calls only; preparation and event emission stay sequential so
/// the envelope sequence remains monotone)
pub const MAX_CONCURRENT_TOOL_CALLS: usize = 8;
/// Auto-continuation budget after a truncated model response (output token
/// cap / mid-tool-call cut-off). A safety limit against pathological
/// truncate-continue loops; each continuation also consumes a turn of the
/// max_turns budget.
const MAX_TRUNCATION_CONTINUATIONS: u32 = 3;
/// Model-facing tool output cap (characters): the model sees a prefix with a
/// truncation notice, the ToolCallCompleted event carries the full raw output
/// for the UI (dual view). ~2 万字符 ≈ 5-7k tokens.
pub const MODEL_TOOL_OUTPUT_CAP: usize = 20_000;

/// Per-call outcome slot for one turn's tool batch. Results are backfilled
/// into the message sequence in call order after the concurrent drain
/// (backends require tool_result entries to follow tool_use order).
enum ToolOutcome {
    /// Resolved without an execution future (unregistered / denied / invalid args)
    Resolved { content: String, is_error: bool },
    /// Approved and dispatched, awaiting its execution future
    Dispatched,
    /// Finished: final content (is_error marks model-facing failures) plus any
    /// validated inline images
    Completed {
        content: String,
        is_error: bool,
        images: Vec<astra_model::ImageContent>,
    },
}

pub(crate) use crate::context_compaction::{
    can_compact, compact_context_from, effective_compact_threshold, estimate_fixed_request_tokens,
    estimated_request_tokens,
};
#[cfg(test)]
pub(crate) use crate::context_compaction::{estimate_tokens, should_compact};
pub use crate::context_compaction::{DEFAULT_AUTO_COMPACT_RATIO, DEFAULT_AUTO_COMPACT_TOKENS};

pub use crate::context_view::RETAINED_USER_BYTE_BUDGET;
pub(crate) use crate::context_view::{
    micro_compact_view, model_request_view_from, request_view, select_image_view,
    select_image_view_owned, view_has_images,
};
#[cfg(test)]
pub(crate) use crate::context_view::{model_request_view, truncate_messages_text};

pub(crate) use crate::project_rules::load_project_rules;
pub use crate::project_rules::PROJECT_RULES_MAX_BYTES;

/// Default upper bound of recalled memory entries injected per Run
pub const DEFAULT_MEMORY_RECALL_LIMIT: usize = 5;

/// 增量持久化钩子（Phase 3.3）：run_loop 每追加一条中间消息（tool_use /
/// tool_result / 截断通知）后调用一次，宿主 Thread 局借此把消息在 Run
/// 进行中即写入 store——进程意外退出最多丢最后一段流式文本，而不是整个
/// Run。最终回复不经过钩子：它仍由 Run 结束后的 write-through 统一落盘，
/// 保持「过期 Run 的最终回复可被丢弃」的不变量（stale-pop）。
/// 调用方保证按序串行调用；失败语义由钩子实现方内部处理（不阻塞 Run）。
pub type MessageFlushHook =
    std::sync::Arc<dyn Fn(ChatMessage) -> futures::future::BoxFuture<'static, ()> + Send + Sync>;

pub struct RunConfig {
    pub session_id: String,
    pub run_id: String,
    pub system_prompt: String,
    pub temperature: Option<f32>,
    pub max_tokens: Option<u32>,
    pub max_turns: u32,
    /// Tool-call budget: caps the number of tool executions this Run may
    /// actually perform (permission-denied / unregistered calls do not
    /// consume it). None = unlimited.
    pub max_tool_calls: Option<u32>,
    /// Whole-run wall-clock budget. When set, the Run enforces a deadline
    /// shared by the model stream, every tool execution and every downstream
    /// operation (`ToolContext.deadline`). None = unlimited.
    pub max_runtime: Option<std::time::Duration>,
    /// Context auto-compaction threshold (estimated tokens); None = disabled.
    /// The default value scales with the backend's declared context window;
    /// any other explicit value is a fixed threshold.
    pub auto_compact_tokens: Option<u64>,
    /// Fraction of the model's real context window used when
    /// `auto_compact_tokens` is left at its default value. Clamped to
    /// 0.1..=0.95 (`DEFAULT_AUTO_COMPACT_RATIO` = 0.78).
    pub auto_compact_ratio: f32,
    pub policy: ToolPolicy,
    /// External permission rule source (Phase 2): merged with `policy` for the
    /// decision, taking the strictest (a provider may only tighten, never loosen).
    /// None = ToolPolicy only.
    pub rule_provider: Option<std::sync::Arc<dyn astra_permission::RuleProvider>>,
    /// Optional host precheck: runs after the hardcoded veto and before the
    /// rule table. `Some(Allow/Deny)` decides immediately; `None` falls
    /// through. Used for session-scoped allowlists and strictly read-only
    /// shell commands without emitting a confirmation card first.
    pub permission_precheck: Option<Arc<dyn astra_permission::PermissionPrecheck>>,
    /// Copy template pack (user-visible copy in model context and frontend events; defaults to English)
    pub texts: SharedTextPack,
    /// Shared plan state (1.5 Plan wiring): holds the same Arc as
    /// astra_tools::UpdatePlanTool; the Run loop watches for version changes
    /// and broadcasts PlanUpdated. None = this Run has no plan.
    pub plan_tracker: Option<std::sync::Arc<astra_tools::plan_tools::PlanTracker>>,
    /// Active skill injected into the system prompt.
    /// `None` = run without a skill; the system prompt stays byte-identical.
    pub active_skill: Option<astra_skill::Skill>,
    /// Steering queue (Zed-style mid-run user input): the host Thread queues
    /// user messages into the ACTIVE run; run_loop drains them at turn
    /// boundaries, so they join the conversation without cancelling it.
    /// `None` = no steering for this Run.
    pub steering: Option<Arc<std::sync::Mutex<mpsc::Receiver<ChatMessage>>>>,
    /// Artifact registry: artifacts from
    /// successful tool calls are recorded here after `ToolCallCompleted`.
    /// `None` = artifacts stay ephemeral (event-only, unchanged behavior).
    pub artifact_registry: Option<std::sync::Arc<dyn crate::artifact_registry::ArtifactRegistry>>,
    /// Owning thread id for artifact attribution; `None` = artifacts are not
    /// recorded even when a registry is present.
    pub thread_id: Option<String>,
    /// Thinking config passthrough (the host may toggle it per session; None fields are omitted from the request body)
    pub thinking: astra_model::ThinkingConfig,
    /// Execution Record sink: when set,
    /// hooks into the existing event production points and produces a bounded,
    /// redacted per-run record. None = recording disabled (default, zero
    /// overhead). Record failures never block the Run (panics are caught and
    /// downgraded to warn).
    pub execution_recorder: Option<std::sync::Arc<dyn crate::execution_record::ExecutionRecorder>>,
    /// Long-term memory capability (memory wiring): when set, the Run recalls
    /// entries relevant to the latest user input before the first model
    /// request and appends a REMEMBERED CONTEXT section to the system prompt.
    /// Recall failures degrade to no memory (warn log, Run continues).
    /// Memory I/O never touches the permission chain (memory.rs D7).
    pub memory: Option<std::sync::Arc<dyn crate::memory::MemoryProvider>>,
    /// Upper bound of entries recalled per Run (context-budget guard).
    pub memory_recall_limit: usize,
    /// Parent Run linkage for delegated child Runs: set
    /// only by the delegation coordinator; None = a normal top-level Run.
    /// Forwarded into execution records when a consumer exists (step 3 of
    /// the spec's implementation order).
    pub parent_run_id: Option<String>,
    /// Incremental message persistence hook (see [`MessageFlushHook`]);
    /// None = run-end-only write-through (default; child Runs, CLI, serve).
    pub message_flush: Option<MessageFlushHook>,
}

impl RunConfig {
    pub fn new(session_id: impl Into<String>, system_prompt: impl Into<String>) -> Self {
        Self {
            session_id: session_id.into(),
            run_id: format!("run_{}", uuid::Uuid::new_v4()),
            system_prompt: system_prompt.into(),
            temperature: None,
            max_tokens: None,
            max_turns: DEFAULT_MAX_TURNS,
            max_tool_calls: Some(DEFAULT_MAX_TOOL_CALLS),
            max_runtime: None,
            auto_compact_tokens: Some(DEFAULT_AUTO_COMPACT_TOKENS),
            auto_compact_ratio: DEFAULT_AUTO_COMPACT_RATIO,
            policy: ToolPolicy::default(),
            rule_provider: None,
            permission_precheck: None,
            texts: Arc::new(TextPack::en()),
            plan_tracker: None,
            active_skill: None,
            steering: None,
            artifact_registry: None,
            thread_id: None,
            thinking: astra_model::ThinkingConfig::default(),
            execution_recorder: None,
            memory: None,
            memory_recall_limit: DEFAULT_MEMORY_RECALL_LIMIT,
            parent_run_id: None,
            message_flush: None,
        }
    }
}

/// Internal run tail: the full message sequence plus the raw result. Mapped
/// to the public [`RunOutcome`] by `classify_terminal` at the run-task tail.
pub(crate) struct RunResult {
    pub messages: Vec<ChatMessage>,
    pub result: Result<()>,
}

/// Run handle: held by the frontend/Thread, used to cancel and to await the
/// Run's terminal outcome.
///
/// The handle is `Clone` and commonly held by several parties (host UI,
/// Thread, test harnesses). The outcome is therefore a per-Run `watch`
/// channel — the same single-writer pattern as `ThreadState` — so every
/// holder can await or poll the terminal value independently, including
/// latecomers after the Run has settled.
#[derive(Clone)]
pub struct RunHandle {
    token: CancellationToken,
    outcome_rx: watch::Receiver<Option<RunOutcome>>,
}

impl RunHandle {
    pub(crate) fn new(
        token: CancellationToken,
        outcome_rx: watch::Receiver<Option<RunOutcome>>,
    ) -> Self {
        Self { token, outcome_rx }
    }

    /// Handle for a Run that never started (admission rejected, e.g. the
    /// thread was deleted): already-cancelled token and immediately
    /// terminal `Cancelled` outcome.
    pub(crate) fn rejected() -> Self {
        let token = CancellationToken::new();
        token.cancel();
        let (_tx, rx) = watch::channel(Some(RunOutcome::Cancelled {
            reason: CancelReason::UserRequested,
        }));
        Self {
            token,
            outcome_rx: rx,
        }
    }

    pub fn cancel(&self) {
        self.token.cancel();
    }

    pub fn is_cancelled(&self) -> bool {
        self.token.is_cancelled()
    }

    /// Subscribe to the outcome watch (multi-consumer). `borrow` yields
    /// `None` while the Run is in flight, `Some(outcome)` once settled.
    pub fn outcome_rx(&self) -> watch::Receiver<Option<RunOutcome>> {
        self.outcome_rx.clone()
    }

    /// Wait for the Run's terminal outcome.
    ///
    /// Safe to call from any number of tasks, any number of times: latecomers
    /// receive the settled value immediately. The terminal value is written
    /// as the LAST action of the run task — observing it implies the event
    /// stream closed, the history was merged and write-through executed.
    /// Judge success via this method, never by inferring from the event
    /// stream closing.
    pub async fn outcome(&self) -> RunOutcome {
        let mut rx = self.outcome_rx.clone();
        let waited = rx.wait_for(|outcome| outcome.is_some()).await;
        match waited {
            // The sender is only dropped after the terminal value is written
            // (or via the panic guard, which also writes first), so `Err`
            // here means a contract violation — reported, never panicked on.
            Ok(outcome) => outcome
                .clone()
                .expect("watch value checked Some by wait_for"),
            Err(_) => RunOutcome::Failed {
                error: Error::Other("outcome channel closed before settling".into()),
            },
        }
    }

    /// Non-blocking settled check (true once the Run has a terminal outcome).
    pub fn is_finished(&self) -> bool {
        self.outcome_rx.borrow().is_some()
    }
}

/// Pull-style event stream of one Run, created by [`Thread::send_stream`]
/// (`thread.rs`) or by hosts that hand their own channel to `send`.
///
/// The stream is single-consumer (`mpsc::Receiver` is not cloneable): exactly
/// one task may drain a Run's events. Hosts needing a multi-subscriber
/// fan-out must forward from their own `mpsc::Sender` instead.
pub struct RunEventStream {
    rx: mpsc::Receiver<Envelope>,
}

impl RunEventStream {
    pub(crate) fn new(rx: mpsc::Receiver<Envelope>) -> Self {
        Self { rx }
    }

    /// Receive the next event, or `None` once the Run's stream is closed.
    ///
    /// A closed stream means the run tail has fully settled: history merged
    /// and write-through executed. It does NOT mean the Run succeeded — judge
    /// success via [`RunHandle::outcome`], never by inferring from stream
    /// closure.
    pub async fn next_event(&mut self) -> Option<Envelope> {
        self.rx.recv().await
    }

    /// Underlying receiver, for hosts that need the raw `mpsc` endpoint
    /// (e.g. `select!` over several streams).
    pub fn into_receiver(self) -> mpsc::Receiver<Envelope> {
        self.rx
    }
}

/// Execute one Run.
///
/// - `messages`: the full message sequence entering the Run (the user input
///   for this turn is already last). After the Run finishes, the complete
///   sequence with assistant replies/tool calls/tool results appended is
///   returned.
/// - Events are emitted via `event_tx` (the Envelope carries session_id /
///   run_id / sequence).
/// - `cancel`: cancellation token; at the Thread layer an old Run is
///   cancelled before a new Run starts.
#[allow(clippy::too_many_arguments)]
pub async fn execute(
    backend: Arc<dyn ModelBackend>,
    registry: ToolRegistry,
    config: RunConfig,
    project_root: Option<PathBuf>,
    bridge: Arc<dyn PermissionBridge>,
    messages: Vec<ChatMessage>,
    event_tx: mpsc::Sender<Envelope>,
    cancel: CancellationToken,
) -> Result<Vec<ChatMessage>> {
    let outcome = execute_outcome(
        backend,
        registry,
        config,
        project_root,
        bridge,
        messages,
        event_tx,
        cancel,
    )
    .await;
    outcome.result.map(|()| outcome.messages)
}

#[allow(clippy::too_many_arguments)]
pub(crate) async fn execute_outcome(
    backend: Arc<dyn ModelBackend>,
    registry: ToolRegistry,
    mut config: RunConfig,
    project_root: Option<PathBuf>,
    bridge: Arc<dyn PermissionBridge>,
    mut messages: Vec<ChatMessage>,
    event_tx: mpsc::Sender<Envelope>,
    cancel: CancellationToken,
) -> RunResult {
    let initial_len = messages.len();
    // Whole-run wall-clock deadline (None = unlimited); shared with every tool
    // via ToolContext so long-running operations can honor the same budget
    let deadline: Option<tokio::time::Instant> =
        config.max_runtime.map(|d| tokio::time::Instant::now() + d);
    // Run-scoped cancellation token derived from the caller's `cancel` token.
    // Cancelling this on exit ensures any background delegated child Runs
    // spawned during this Run unwind cleanly when the parent Run finishes
    // (whether via completion, failure, deadline, or cancel), without
    // cancelling the caller's outer token or long-lived shell_background tasks.
    let run_scope_cancel = cancel.child_token();
    struct RunScopeCancelGuard(CancellationToken);
    impl Drop for RunScopeCancelGuard {
        fn drop(&mut self) {
            self.0.cancel();
        }
    }
    let _run_scope_guard = RunScopeCancelGuard(run_scope_cancel.clone());
    let ctx = ToolContext {
        project_root,
        bridge,
        cancelled: run_scope_cancel.clone(),
        deadline,
        run_id: Some(config.run_id.clone()),
        tool_call_id: None,
    };

    tracing::info!(
        session_id = %config.session_id,
        run_id = %config.run_id,
        turns = messages.len(),
        tools = registry.names().len(),
        "Run started"
    );

    // Execution Record v1: a minimal run
    // record hooked into the existing event production points. Recording is
    // best-effort: a sink panic is caught and downgraded to warn, never
    // blocking the Run. With a None sink (default) no session exists and
    // recording costs nothing.
    let mut record_session = crate::execution_record::RecordSession::start(&config);

    // ===== Capability guard (1.6): non-empty registry but the backend declares
    // no tool-call support → fail fast =====
    // Avoids burning the turn budget spinning after sending tool schemas to a
    // model without tool_call capability.
    if !registry.names().is_empty() && !backend.capabilities().tool_call {
        let msg = config.texts.tool_call_unsupported();
        let sequence: u64 = 1;
        let _ = event_tx
            .send(RunEvent::RunFailed { error: msg.clone() }.with_meta(
                &config.session_id,
                &config.run_id,
                sequence,
            ))
            .await;
        tracing::warn!(
            session_id = %config.session_id,
            run_id = %config.run_id,
            "backend does not support tool calling; Run refuses to start"
        );
        if let Some(session) = record_session {
            let rejected: Result<()> = Err(Error::Other(msg.clone()));
            session.finish(&rejected);
        }
        return RunResult {
            messages,
            result: Err(Error::Other(msg)),
        };
    }

    // ===== Skill guard (Skill v1): drop activation when declared tool
    // requirements are not registered. The run proceeds without the skill.
    if let Some(skill) = &config.active_skill {
        let names = registry.names();
        let missing: Vec<&str> = skill
            .required_tools
            .iter()
            .map(String::as_str)
            .filter(|t| !names.iter().any(|n| n == t))
            .collect();
        if !missing.is_empty() {
            tracing::warn!(
                session_id = %config.session_id,
                run_id = %config.run_id,
                skill = %skill.id,
                ?missing,
                "skill tool requirements not met, running without skill"
            );
            config.active_skill = None;
        }
    }

    let result = run_loop(
        backend.as_ref(),
        &registry,
        &config,
        &mut messages,
        &event_tx,
        &ctx,
        &run_scope_cancel,
        deadline,
        record_session.as_mut(),
    )
    .await;

    if matches!(&result, Err(Error::RunDeadlineExceeded { .. })) {
        // Preserve contract: deadline expiry also signals the caller's outer token.
        cancel.cancel();
    }

    if matches!(&result, Err(Error::Cancelled)) {
        // Close every admitted tool call without claiming its side effects did not occur.
        let mut missing = Vec::new();
        for message in &messages[initial_len..] {
            for content in &message.content {
                match content {
                    MessageContent::ToolUse { call } => missing.push(call.id.clone()),
                    MessageContent::ToolResult { call_id, .. } => {
                        missing.retain(|id| id != call_id)
                    }
                    _ => {}
                }
            }
        }
        for id in missing {
            push_tool_result(&mut messages, &id, Error::Cancelled.to_string(), true);
            flush_last(&config, &messages).await;
        }
    }
    match &result {
        Ok(()) => {
            tracing::info!(session_id = %config.session_id, run_id = %config.run_id, "Run completed")
        }
        Err(e) => {
            tracing::warn!(session_id = %config.session_id, run_id = %config.run_id, error = %e, "Run failed")
        }
    }
    if let Some(session) = record_session {
        session.finish(&result);
    }
    RunResult { messages, result }
}

#[allow(clippy::too_many_arguments)]
async fn run_loop(
    backend: &dyn ModelBackend,
    registry: &ToolRegistry,
    config: &RunConfig,
    messages: &mut Vec<ChatMessage>,
    event_tx: &mpsc::Sender<Envelope>,
    ctx: &ToolContext,
    cancel: &CancellationToken,
    deadline: Option<tokio::time::Instant>,
    mut record: Option<&mut crate::execution_record::RecordSession>,
) -> Result<()> {
    let mut sequence: u64 = 0;
    macro_rules! emit {
        ($event:expr) => {{
            sequence += 1;
            let _ = event_tx
                .send($event.with_meta(&config.session_id, &config.run_id, sequence))
                .await;
        }};
    }

    // Deadline expiry emits RunFailed once and returns the structured error;
    // cancellation always wins when both fire together (checked first below)
    macro_rules! deadline_check {
        () => {
            if let Some(dl) = deadline {
                if tokio::time::Instant::now() >= dl {
                    cancel.cancel();
                    let secs = config.max_runtime.map(|d| d.as_secs()).unwrap_or(0);
                    let e = Error::RunDeadlineExceeded {
                        max_runtime_secs: secs,
                    };
                    emit!(RunEvent::RunFailed {
                        error: config.texts.run_deadline_exceeded(secs)
                    });
                    return Err(e);
                }
            }
        };
    }

    emit!(RunEvent::StatusChanged {
        status: RunStatus::Analyzing
    });

    // After a compaction failure this Run stops retrying (the next turn would
    // re-trigger the check; avoid requesting a summary again every turn)
    let mut compaction_disabled = false;

    // Tool-call budget: counts only real executions (permission-denied and
    // unregistered calls do not consume it); see RunConfig::max_tool_calls
    let mut tool_calls_executed: u32 = 0;
    // Auto-continuations already spent on truncated responses (see
    // MAX_TRUNCATION_CONTINUATIONS)
    let mut truncation_continuations: u32 = 0;

    // ===== 1.5 Plan wiring: watch PlanTracker version changes, broadcast PlanUpdated =====
    // A host-seeded plan (e.g. Thread restore) is broadcast before the first
    // tool call; afterwards, each successful update_plan tool submission is
    // detected and broadcast at the tail of the tool loop.
    let mut seen_plan_version: u64 = 0;
    if let Some(tracker) = &config.plan_tracker {
        let v = tracker.version();
        if v > 0 {
            seen_plan_version = v;
            emit!(RunEvent::PlanUpdated {
                plan: tracker.plan()
            });
        }
    }

    // Skill v1 + project rules + memory wiring: final system prompt (base +
    // optional PROJECT RULES + ACTIVE SKILL + REMEMBERED CONTEXT sections),
    // shared by every model request and the compaction request. Project rules
    // and memory recall happen once per Run (before the first turn).
    let mut system_prompt = config.system_prompt.clone();
    if let Some(section) = load_project_rules(ctx.project_root.as_deref(), &config.texts).await {
        system_prompt.push_str(&section);
    }
    system_prompt.push_str(&skill_section(config));
    if let Some(section) = recall_memory_section(config, messages).await {
        system_prompt.push_str(&section);
    }

    // Dynamic compaction threshold: a backend-declared context window scales
    // the default threshold; an explicit non-default value stays fixed.
    let compact_threshold = effective_compact_threshold(config, backend);

    // Tool definitions are immutable for the lifetime of a Run (`&ToolRegistry`),
    // so build/sort them once outside the turn loop and reuse both for the
    // fixed request token budget and every turn's ModelRequest.
    let tool_defs = registry.definitions();
    let fixed_request_tokens = estimate_fixed_request_tokens(&system_prompt, &tool_defs);

    // Pre-build the immutable ToolPolicy compatibility rules once per Run.
    // Dynamic RuleProvider rules are still queried live per tool call so
    // mid-batch revocations or MCP snapshot updates take effect immediately.
    let policy_rules: Vec<PermissionRule> = Vec::from(&config.policy);

    for turn in 0..config.max_turns {
        if cancel.is_cancelled() {
            emit!(RunEvent::RunCancelled);
            return Err(Error::Cancelled);
        }
        deadline_check!();

        // ===== Steering (Zed-style): user messages queued mid-run join the
        // conversation at the turn boundary, before the next model request.
        // They ride the normal outcome path back into the shared history, so
        // ordering and write-through stay correct. Best-effort: a message
        // queued after the final turn's request is dropped (logged host-side).
        if let Some(rx) = &config.steering {
            let queued: Vec<ChatMessage> = {
                let mut rx = rx.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
                std::iter::from_fn(|| rx.try_recv().ok()).collect()
            };
            if !queued.is_empty() {
                tracing::info!(
                    session_id = %config.session_id,
                    run_id = %config.run_id,
                    steered = queued.len(),
                    "steering messages drained at turn boundary"
                );
                for msg in queued {
                    messages.push(msg);
                    flush_last(config, messages).await;
                }
            }
        }

        // Build the trimmed view once per turn and reuse it across image
        // validation, compaction check, and model request assembly unless
        // compaction appends a new Compaction message.
        let base_view = request_view(messages);

        // Validate before either completion or compaction; never silently lose
        // images. The per-request budget is enforced by selection (user images
        // first, tool images newest-first, view-only — history is untouched);
        // genuine overflows that selection cannot fix (more user uploads than
        // the whole budget) still fail loudly here.
        let image_validation = if view_has_images(&base_view) {
            let selected = select_image_view(&base_view);
            astra_model::image::validate_images(&selected, backend.capabilities().vision)
        } else {
            astra_model::image::validate_images(&base_view, backend.capabilities().vision)
        };
        if let Err(error) = image_validation {
            emit!(RunEvent::RunFailed {
                error: error.to_string()
            });
            return Err(error);
        }

        // ===== 0. Context auto-compaction & ephemeral request view =====
        // Authoritative `messages` / `base_view` stay strictly separate from the
        // ephemeral `request_messages` sent to the model. When the full request
        // estimate (system + tools + messages + framing) hits `threshold`, try
        // zero-cost micro-compaction first and re-estimate with the exact same
        // estimator; only invoke full LLM compaction if still over threshold.
        let request_messages = if let Some(threshold) = compact_threshold {
            let base_est = estimated_request_tokens(fixed_request_tokens, &base_view);
            if base_est >= threshold && !compaction_disabled && can_compact(messages) {
                let micro_view = micro_compact_view(base_view, &config.texts);
                let micro_est = estimated_request_tokens(fixed_request_tokens, &micro_view);
                if micro_est < threshold {
                    tracing::debug!(
                        session_id = %config.session_id,
                        run_id = %config.run_id,
                        before_tokens = base_est,
                        after_tokens = micro_est,
                        threshold,
                        "micro-compaction brought request under threshold; skipping full LLM compaction"
                    );
                    micro_view
                } else {
                    emit!(RunEvent::StatusChanged {
                        status: RunStatus::Compacting
                    });
                    let post_view = match compact_context_from(
                        backend,
                        config,
                        &system_prompt,
                        messages,
                        micro_view,
                        cancel,
                        deadline,
                    )
                    .await
                    {
                        Ok(summary_len) => {
                            flush_last(config, messages).await;
                            tracing::info!(
                                session_id = %config.session_id,
                                run_id = %config.run_id,
                                summary_len,
                                "context compaction completed"
                            );
                            emit!(RunEvent::CompactionCompleted);
                            let next_base = request_view(messages);
                            let next_est =
                                estimated_request_tokens(fixed_request_tokens, &next_base);
                            model_request_view_from(
                                next_base,
                                &config.texts,
                                Some(threshold),
                                Some(next_est),
                            )
                        }
                        Err(Error::Cancelled) => {
                            emit!(RunEvent::RunCancelled);
                            return Err(Error::Cancelled);
                        }
                        Err(Error::RunDeadlineExceeded { max_runtime_secs }) => {
                            cancel.cancel();
                            emit!(RunEvent::RunFailed {
                                error: config.texts.run_deadline_exceeded(max_runtime_secs)
                            });
                            return Err(Error::RunDeadlineExceeded { max_runtime_secs });
                        }
                        Err(e) => {
                            tracing::warn!(
                                session_id = %config.session_id,
                                run_id = %config.run_id,
                                error = %e,
                                "context compaction failed (no more retries this Run; continuing with the original context)"
                            );
                            compaction_disabled = true;
                            micro_compact_view(request_view(messages), &config.texts)
                        }
                    };
                    emit!(RunEvent::StatusChanged {
                        status: RunStatus::Analyzing
                    });
                    post_view
                }
            } else {
                model_request_view_from(base_view, &config.texts, Some(threshold), Some(base_est))
            }
        } else {
            base_view
        };

        // ===== 1. Streaming model request (sent against the ephemeral request view) =====
        let model_request_started = std::time::Instant::now();
        let request = ModelRequest {
            system: system_prompt.clone(),
            messages: select_image_view_owned(request_messages),
            tools: tool_defs.clone(),
            temperature: config.temperature,
            max_tokens: config.max_tokens,
            thinking: config.thinking.clone(),
        };
        let mut stream = tokio::select! {
            biased;
            _ = cancel.cancelled() => {
                emit!(RunEvent::RunCancelled);
                return Err(Error::Cancelled);
            }
            _ = async {
                match deadline {
                    Some(dl) => tokio::time::sleep_until(dl).await,
                    None => std::future::pending::<()>().await,
                }
            } => {
                cancel.cancel();
                let secs = config.max_runtime.map(|d| d.as_secs()).unwrap_or(0);
                emit!(RunEvent::RunFailed {
                    error: config.texts.run_deadline_exceeded(secs)
                });
                return Err(Error::RunDeadlineExceeded { max_runtime_secs: secs });
            }
            s = backend.stream_completion(request) => match s {
                Ok(s) => {
                    tracing::debug!(session_id = %config.session_id, run_id = %config.run_id, turn = turn, "model stream established");
                    s
                }
                Err(e) => {
                    tracing::warn!(session_id = %config.session_id, run_id = %config.run_id, turn = turn, error = %e, "model request failed");
                    emit!(RunEvent::RunFailed {
                        error: e.to_string()
                    });
                    return Err(e);
                }
            },
        };

        // ===== 2. Consume deltas: text goes straight to events; tool calls are aggregated and handled together =====
        let mut turn_text = String::new();
        let mut pending_calls: Vec<ToolCall> = vec![];
        // Truncation signal from this turn's stream (Delta::Truncated): the
        // response was cut off (length cap and/or incomplete tool-call args)
        let mut turn_truncated: Option<usize> = None;
        // Usage returned by this turn's model request (final include_usage chunk; None = gateway did not report usage)
        let mut turn_usage: Option<astra_model::TokenUsage> = None;

        loop {
            let item = tokio::select! {
                biased;
                _ = cancel.cancelled() => {
                    // dropping the stream aborts the underlying connection (verified by probe)
                    emit!(RunEvent::RunCancelled);
                    return Err(Error::Cancelled);
                }
                _ = async {
                    match deadline {
                        Some(dl) => tokio::time::sleep_until(dl).await,
                        None => std::future::pending::<()>().await,
                    }
                } => {
                    cancel.cancel();
                    let secs = config.max_runtime.map(|d| d.as_secs()).unwrap_or(0);
                    emit!(RunEvent::RunFailed {
                        error: config.texts.run_deadline_exceeded(secs)
                    });
                    return Err(Error::RunDeadlineExceeded { max_runtime_secs: secs });
                }
                item = tokio::time::timeout(STREAM_IDLE_TIMEOUT, stream.next()) => {
                    match item {
                        Err(_) => {
                            let e = Error::BudgetExceeded {
                                budget_secs: STREAM_IDLE_TIMEOUT.as_secs(),
                            };
                            emit!(RunEvent::RunFailed {
                                error: config.texts.budget_exceeded(STREAM_IDLE_TIMEOUT.as_secs())
                            });
                            return Err(e);
                        }
                        Ok(None) => break,
                        Ok(Some(v)) => match v {
                            Ok(v) => v,
                            Err(e) => {
                                emit!(RunEvent::RunFailed {
                                    error: e.to_string()
                                });
                                return Err(e);
                            }
                        },
                    }
                }
            };

            match item {
                astra_model::Delta::Text { text } => {
                    turn_text.push_str(&text);
                    emit!(RunEvent::MessageDelta { text });
                }
                astra_model::Delta::Reasoning { text } => {
                    // Surface thinking output (modeled on Zed's thinking block); models without reasoning never emit this event
                    emit!(RunEvent::ThinkingDelta { text });
                }
                astra_model::Delta::ToolCallStart { id, name } => {
                    // Arguments start streaming (first fragment carries id+name); an empty fragment marks the first frame
                    emit!(RunEvent::ToolCallArgsDelta {
                        tool_call_id: id,
                        tool_name: name,
                        fragment: String::new(),
                    });
                }
                astra_model::Delta::ToolCallArgsDelta { id, name, fragment } => {
                    emit!(RunEvent::ToolCallArgsDelta {
                        tool_call_id: id,
                        tool_name: name,
                        fragment,
                    });
                }
                astra_model::Delta::ToolCalls { calls } => {
                    pending_calls.extend(calls);
                }
                astra_model::Delta::Truncated {
                    incomplete_tool_calls,
                } => {
                    turn_truncated = Some(incomplete_tool_calls);
                }
                astra_model::Delta::Usage { usage } => {
                    turn_usage = Some(usage);
                }
                astra_model::Delta::TurnEnd => {
                    // Single-stream ended; whether to continue is decided by pending_calls
                }
            }
        }

        // ===== 2.5 Usage event: emitted once after each model request that reported real usage.
        // All fields come from the gateway as-is; missing fields stay None (no estimation, no backfill).
        // Execution Record: model duration (request established → stream end) hooks in at the same point as usage.
        if let Some(rec) = record.as_deref_mut() {
            rec.note_model_request(model_request_started.elapsed(), turn_usage.as_ref());
        }
        if let Some(usage) = turn_usage {
            emit!(RunEvent::UsageUpdated {
                input_tokens: usage.prompt_tokens,
                output_tokens: usage.completion_tokens,
                total_tokens: usage.total_tokens,
                max_tokens: compact_threshold,
                cache_creation_input_tokens: usage.cache_creation_input_tokens,
                cache_read_input_tokens: usage.cache_read_input_tokens,
            });
        }

        // ===== 3. No tool calls → this Run ends (unless truncated → auto-continue) =====
        if pending_calls.is_empty() {
            if let Some(incomplete) = turn_truncated {
                if truncation_continuations < MAX_TRUNCATION_CONTINUATIONS {
                    truncation_continuations += 1;
                    tracing::warn!(
                        session_id = %config.session_id,
                        run_id = %config.run_id,
                        turn = turn,
                        incomplete_tool_calls = incomplete,
                        "model response truncated (output cap); auto-continuing"
                    );
                    if !turn_text.is_empty() {
                        messages.push(ChatMessage {
                            role: Role::Assistant,
                            content: vec![MessageContent::Text {
                                text: turn_text.clone(),
                            }],
                        });
                        flush_last(config, messages).await;
                    }
                    messages.push(ChatMessage {
                        role: Role::User,
                        content: vec![MessageContent::text(
                            config.texts.truncated_continue(incomplete),
                        )],
                    });
                    flush_last(config, messages).await;
                    emit!(RunEvent::StatusChanged {
                        status: RunStatus::Analyzing
                    });
                    continue;
                }
                tracing::warn!(
                    session_id = %config.session_id,
                    run_id = %config.run_id,
                    "truncation continuation budget exhausted; ending the Run"
                );
            }
            messages.push(ChatMessage {
                role: Role::Assistant,
                content: vec![MessageContent::Text {
                    text: turn_text.clone(),
                }],
            });
            emit!(RunEvent::RunCompleted {
                final_text: turn_text
            });
            return Ok(());
        }

        // ===== 4. Tool calls present: assistant message (text + tool_use blocks) appended to the sequence =====
        let mut assistant_content = vec![];
        if !turn_text.is_empty() {
            assistant_content.push(MessageContent::Text {
                text: turn_text.clone(),
            });
        }
        for call in &pending_calls {
            assistant_content.push(MessageContent::ToolUse { call: call.clone() });
        }
        messages.push(ChatMessage {
            role: Role::Assistant,
            content: assistant_content,
        });
        flush_last(config, messages).await;

        // ===== 5. Tool execution (three permission outcomes) =====
        // Preparation (registry lookup, security veto, permission decision,
        // budgets) is sequential because approvals are interactive; approved
        // executions then run concurrently, bounded by a semaphore. Events are
        // only ever emitted from this task so the envelope sequence stays
        // monotone, and tool results are backfilled in call order below
        // (backends require tool_result entries to follow tool_use order).
        // On cancellation mid-batch we stop dispatching instead of returning:
        // already-dispatched executions keep their results, unanswered calls
        // are closed by the execute wrapper after run_loop returns
        // Cancelled.
        let mut outcomes: Vec<ToolOutcome> = Vec::with_capacity(pending_calls.len());
        // Spawned tasks (not lazily-polled futures): an approved call starts
        // executing at dispatch time, so a result already finished before a
        // later permission wait or cancellation is kept, not aborted.
        let mut exec_tasks: tokio::task::JoinSet<(usize, std::result::Result<ToolOutput, Error>)> =
            tokio::task::JoinSet::new();
        let permits = Arc::new(tokio::sync::Semaphore::new(MAX_CONCURRENT_TOOL_CALLS));

        'batch: for (call_ix, call) in pending_calls.iter().enumerate() {
            if cancel.is_cancelled() {
                break 'batch;
            }

            // Execution Record: every tool path (unregistered/denied/succeeded/failed) registers its start first
            if let Some(rec) = record.as_deref_mut() {
                rec.note_tool_started(&call.id, &call.name);
            }

            let tool = match registry.get(&call.name) {
                Some(t) => t,
                None => {
                    // Unregistered tool: the error goes back to the model; the Run is not interrupted
                    let msg = config.texts.unregistered_tool(&call.name);
                    emit!(RunEvent::ToolCallFailed {
                        tool_call_id: call.id.clone(),
                        tool_name: call.name.clone(),
                        error: msg.clone(),
                    });
                    if let Some(rec) = record.as_deref_mut() {
                        rec.note_tool_finished(&call.id, false, None, Some(&msg), &[]);
                    }
                    outcomes.push(ToolOutcome::Resolved {
                        content: msg,
                        is_error: true,
                    });
                    continue;
                }
            };

            let args_summary = summarize_args(&call.arguments);
            emit!(RunEvent::ToolCallStarted {
                tool_call_id: call.id.clone(),
                tool_name: call.name.clone(),
                args_summary: args_summary.clone(),
                args: Some(cap_args(&call.arguments, &config.texts)),
            });

            // 5.1 Permission decision chain (Phase 2): hardcoded safety rules →
            // merged rule table → ToolPolicy default. A veto hit means Deny
            // (cannot be overridden by manual authorization) and no confirmation
            // request is emitted.
            let veto = security_veto_with(&call.name, &call.arguments, &config.texts);
            if let Some(reason) = &veto {
                tracing::warn!(
                    session_id = %config.session_id,
                    run_id = %config.run_id,
                    tool = %call.name,
                    reason = %reason,
                    "hardcoded security veto: call blocked before approval"
                );
            }
            let decision = match veto {
                Some(_) => Decision::Deny,
                None => {
                    // Host precheck (session allowlist / readonly shell). The
                    // hardcoded veto above always wins; only Allow/Deny are
                    // accepted here, Confirm falls through to the rule table.
                    let prechecked = match &config.permission_precheck {
                        Some(precheck) => {
                            precheck
                                .precheck(&call.name, &call.arguments, ctx.project_root.as_deref())
                                .await
                        }
                        None => None,
                    };
                    match prechecked {
                        Some(Decision::Allow) => Decision::Allow,
                        Some(Decision::Deny) => Decision::Deny,
                        Some(Decision::Confirm) | None => {
                            // Rule table = provider rules + ToolPolicy compatibility rules,
                            // merged to the strictest; no rule matched → fall back to the
                            // ToolPolicy default (Deny for unknown tools).
                            // Provider rules stay live per call so mid-batch revocations
                            // take effect immediately.
                            let matched = match &config.rule_provider {
                                Some(provider) => {
                                    let mut rules = provider.rules(&PolicyContext::default()).await;
                                    rules.extend_from_slice(&policy_rules);
                                    decide_rules(&rules, &call.name, &call.arguments)
                                }
                                None => decide_rules(&policy_rules, &call.name, &call.arguments),
                            };
                            matched.unwrap_or_else(|| decide(&config.policy, &call.name))
                        }
                    }
                }
            };
            let approved = match decision {
                Decision::Allow => true,
                Decision::Deny => false,
                Decision::Confirm => {
                    // 5.2 Runtime approval: suspend awaiting the user; cancellation takes precedence
                    emit!(RunEvent::StatusChanged {
                        status: RunStatus::AwaitingPermission,
                    });
                    emit!(RunEvent::PermissionRequested {
                        tool_call_id: call.id.clone(),
                        tool_name: call.name.clone(),
                        summary: args_summary.clone(),
                    });

                    let req = astra_permission::PermissionRequest {
                        tool_call_id: call.id.clone(),
                        tool_name: call.name.clone(),
                        summary: args_summary,
                        arguments: call.arguments.clone(),
                        origin: if config.parent_run_id.is_some() {
                            astra_permission::PermissionOrigin::ChildRun
                        } else {
                            astra_permission::PermissionOrigin::TopLevelRun
                        },
                        correlation: astra_permission::PermissionCorrelation {
                            run_id: Some(config.run_id.clone()),
                            parent_run_id: config.parent_run_id.clone(),
                            parent_tool_call_id: None,
                        },
                    };
                    let d = tokio::select! {
                        biased;
                        _ = cancel.cancelled() => break 'batch,
                        _ = async {
                            match deadline {
                                Some(dl) => tokio::time::sleep_until(dl).await,
                                None => std::future::pending::<()>().await,
                            }
                        } => {
                            cancel.cancel();
                            exec_tasks.abort_all();
                            let secs = config.max_runtime.map(|d| d.as_secs()).unwrap_or(0);
                            emit!(RunEvent::RunFailed {
                                error: config.texts.run_deadline_exceeded(secs)
                            });
                            return Err(Error::RunDeadlineExceeded {
                                max_runtime_secs: secs,
                            });
                        }
                        d = ctx.bridge.request(req) => d,
                    };
                    tracing::info!(
                        session_id = %config.session_id,
                        run_id = %config.run_id,
                        tool = %call.name,
                        decision = ?d,
                        "permission decision"
                    );
                    emit!(RunEvent::PermissionDecided {
                        tool_call_id: call.id.clone(),
                        decision: d,
                    });
                    d == Decision::Allow
                }
            };

            if !approved {
                // veto rejections carry a specific reason; policy and user rejections reuse the existing copy
                let msg = match (&veto, decision) {
                    (Some(reason), _) => reason.clone(),
                    (None, Decision::Deny) => config.texts.policy_denied(&call.name),
                    (None, _) => config.texts.user_denied(),
                };
                emit!(RunEvent::ToolCallFailed {
                    tool_call_id: call.id.clone(),
                    tool_name: call.name.clone(),
                    error: msg.clone(),
                });
                if let Some(rec) = record.as_deref_mut() {
                    rec.note_tool_finished(&call.id, false, None, Some(&msg), &[]);
                }
                outcomes.push(ToolOutcome::Resolved {
                    content: msg,
                    is_error: true,
                });
                continue;
            }

            if cancel.is_cancelled() {
                break 'batch;
            }
            deadline_check!();

            // 5.2.1 Tool-call budget check: cancellation takes precedence, so
            // the limit is evaluated only after the cancel check. The counter
            // increments BEFORE execution so a call can never slip past the
            // limit; denied/unregistered calls never reach this point.
            if let Some(limit) = config.max_tool_calls {
                if tool_calls_executed >= limit {
                    let e = Error::MaxToolCallsExceeded {
                        max_tool_calls: limit,
                    };
                    emit!(RunEvent::RunFailed {
                        error: config.texts.max_tool_calls_exceeded(limit)
                    });
                    return Err(e);
                }
                tool_calls_executed += 1;
            }

            // 5.3 Execution preparation: validate args up front, then dispatch
            // the call for concurrent execution below (errors go back to the
            // model without interrupting the Run). Runtime-enforced external
            // budget: a hung tool is aborted at the run deadline even if it
            // never checks ctx (the tool remains free to observe
            // ctx.cancelled/deadline and exit earlier on its own); cancellation
            // is enforced inside execute_tool_isolated (cancel outranks the
            // deadline).
            match astra_permission::validate_args_with(
                &tool.parameters_schema(),
                &call.arguments,
                &config.texts,
            ) {
                Err(e) => {
                    let msg = e.to_string();
                    emit!(RunEvent::ToolCallFailed {
                        tool_call_id: call.id.clone(),
                        tool_name: call.name.clone(),
                        error: msg.clone(),
                    });
                    if let Some(rec) = record.as_deref_mut() {
                        rec.note_tool_finished(&call.id, false, None, Some(&msg), &[]);
                    }
                    outcomes.push(ToolOutcome::Resolved {
                        content: msg,
                        is_error: true,
                    });
                }
                Ok(()) => {
                    outcomes.push(ToolOutcome::Dispatched);
                    let args = call.arguments.clone();
                    let tool = tool.clone();
                    // Per-call identity: the Run-level ctx has no tool_call_id;
                    // each dispatched call gets its own so fan-out tools
                    // (delegate_task) can report the originating call back to
                    // the host for exact card correlation.
                    let mut ctx = ctx.clone();
                    ctx.tool_call_id = Some(call.id.clone());
                    let texts = config.texts.clone();
                    let cancel = cancel.clone();
                    let permits = permits.clone();
                    exec_tasks.spawn(async move {
                        let _permit = permits
                            .acquire_owned()
                            .await
                            .expect("tool semaphore never closed");
                        (
                            call_ix,
                            execute_tool_isolated(tool, args, ctx, texts, cancel).await,
                        )
                    });
                }
            }
        }

        // ===== 5.4 Concurrent execution drain =====
        if !exec_tasks.is_empty() {
            emit!(RunEvent::StatusChanged {
                status: RunStatus::ExecutingTool,
            });
            loop {
                let completed = tokio::select! {
                    biased;
                    // Completions outrank the cancel token: a finished result
                    // must not be dropped (each spawned task self-terminates
                    // via execute_tool_isolated once the token fires, so the
                    // drain always ends without a cancel arm here).
                    completed = exec_tasks.join_next() => match completed {
                        Some(Ok(item)) => item,
                        // The wrapper task itself never panics (isolated
                        // execution catches tool panics); treat defensively.
                        Some(Err(join_error)) => {
                            tracing::warn!(error = %join_error, "tool task wrapper failed");
                            continue;
                        }
                        None => break,
                    },
                    _ = async {
                        match deadline {
                            Some(dl) => tokio::time::sleep_until(dl).await,
                            None => std::future::pending::<()>().await,
                        }
                    } => {
                        // Explicitly cancel in-flight tools and delegated child
                        // runs before returning the deadline error so child
                        // tasks observe cancellation and close cleanly.
                        cancel.cancel();
                        exec_tasks.abort_all();
                        let secs = config.max_runtime.map(|d| d.as_secs()).unwrap_or(0);
                        emit!(RunEvent::RunFailed {
                            error: config.texts.run_deadline_exceeded(secs)
                        });
                        return Err(Error::RunDeadlineExceeded {
                            max_runtime_secs: secs,
                        });
                    }
                };

                let (call_ix, result) = completed;
                let call = &pending_calls[call_ix];

                // Vision gate + budget-aware acceptance (MULTIMODAL.md §4/D8):
                // images are attached only while the per-request budget
                // allows; user uploads keep priority. An over-budget inline
                // never invalidates the tool result — the surplus is dropped
                // from the attachment, reported in the output text, and stays
                // available as artifacts. Outputs completed earlier in this
                // batch count toward the same budget.
                let exec_result = result.and_then(|mut output| {
                    if !output.images.is_empty() {
                        let mut view = request_view(messages);
                        for earlier_ix in 0..call_ix {
                            if let ToolOutcome::Completed {
                                images,
                                is_error: false,
                                ..
                            } = &outcomes[earlier_ix]
                            {
                                if images.is_empty() {
                                    continue;
                                }
                                view.push(ChatMessage {
                                    role: Role::User,
                                    content: images
                                        .iter()
                                        .cloned()
                                        .map(|image| MessageContent::ToolImage {
                                            call_id: pending_calls[earlier_ix].id.clone(),
                                            image,
                                        })
                                        .collect(),
                                });
                            }
                        }
                        // This output is the newest ToolImage block: selection
                        // priority hands it the remaining budget first, so the
                        // kept count is decided by user uploads alone.
                        let user_images: usize = view
                            .iter()
                            .map(|m| {
                                m.content
                                    .iter()
                                    .filter(|p| matches!(p, MessageContent::Image { .. }))
                                    .count()
                            })
                            .sum();
                        let budget =
                            astra_model::image::MAX_IMAGES_PER_REQUEST.saturating_sub(user_images);
                        let kept = output.images.len().min(budget);
                        if kept < output.images.len() {
                            let rejected = output.images.len() - kept;
                            output.images.truncate(kept);
                            output.content.push_str(&format!(
                                "\n{rejected} image(s) not attached to this reply: \
                                 per-request image budget exhausted (user-provided \
                                 images keep priority); the images remain available \
                                 as artifacts — load one on demand with read_file"
                            ));
                        }
                        if kept > 0 {
                            view.push(ChatMessage {
                                role: Role::User,
                                content: output
                                    .images
                                    .iter()
                                    .cloned()
                                    .map(|image| MessageContent::ToolImage {
                                        call_id: call.id.clone(),
                                        image,
                                    })
                                    .collect(),
                            });
                        }
                        astra_model::image::validate_images(
                            &select_image_view(&view),
                            backend.capabilities().vision,
                        )
                        .map_err(|e| Error::tool(&call.name, e.to_string()))?;
                    }
                    Ok(output)
                });
                match exec_result {
                    Ok(output) => {
                        tracing::debug!(
                            session_id = %config.session_id,
                            run_id = %config.run_id,
                            tool = %call.name,
                            "tool execution succeeded"
                        );
                        let ToolOutput {
                            content,
                            images,
                            artifacts,
                        } = output;
                        let artifact_ids: Vec<String> =
                            artifacts.iter().map(|a| a.id.clone()).collect();
                        let result_summary = summarize_text(&content, 200);
                        // Dual view: the model gets the capped content, the UI
                        // event carries the full raw output when truncated
                        let (model_content, raw_output) = split_model_view(&content, &config.texts);
                        emit!(RunEvent::ToolCallCompleted {
                            tool_call_id: call.id.clone(),
                            tool_name: call.name.clone(),
                            result_summary: result_summary.clone(),
                            artifacts: artifacts.clone(),
                            raw_output,
                        });
                        if let Some(rec) = record.as_deref_mut() {
                            rec.note_tool_finished(
                                &call.id,
                                true,
                                Some(&result_summary),
                                None,
                                &artifact_ids,
                            );
                        }
                        // Phase 4.1: best-effort metadata
                        // recording after the event; a failing registry degrades
                        // to warn and never breaks the Run.
                        if let (Some(reg), Some(tid)) =
                            (&config.artifact_registry, &config.thread_id)
                        {
                            for artifact in artifacts {
                                if let Err(e) = reg.record(tid, artifact).await {
                                    tracing::warn!(
                                        thread_id = %tid,
                                        tool = %call.name,
                                        error = %e,
                                        "artifact registry write failed, skipping"
                                    );
                                }
                            }
                        }
                        outcomes[call_ix] = ToolOutcome::Completed {
                            content: model_content,
                            is_error: false,
                            images,
                        };
                    }
                    Err(e) => {
                        let msg = e.to_string();
                        tracing::warn!(
                            session_id = %config.session_id,
                            run_id = %config.run_id,
                            tool = %call.name,
                            error = %msg,
                            "tool execution failed"
                        );
                        emit!(RunEvent::ToolCallFailed {
                            tool_call_id: call.id.clone(),
                            tool_name: call.name.clone(),
                            error: msg.clone(),
                        });
                        if let Some(rec) = record.as_deref_mut() {
                            rec.note_tool_finished(&call.id, false, None, Some(&msg), &[]);
                        }
                        outcomes[call_ix] = ToolOutcome::Completed {
                            content: msg,
                            is_error: true,
                            images: Vec::new(),
                        };
                    }
                }
            }
        }

        // ===== 5.5 Backfill tool results in call order =====
        for (call, outcome) in pending_calls.iter().zip(outcomes) {
            match outcome {
                ToolOutcome::Resolved { content, is_error } => {
                    push_tool_result(messages, &call.id, content, is_error);
                }
                ToolOutcome::Completed {
                    content,
                    is_error,
                    images,
                } => {
                    push_tool_result(messages, &call.id, content, is_error);
                    if let Some(message) = messages.last_mut() {
                        message.content.extend(images.into_iter().map(|image| {
                            MessageContent::ToolImage {
                                call_id: call.id.clone(),
                                image,
                            }
                        }));
                    }
                }
                ToolOutcome::Dispatched => {
                    unreachable!("all dispatched executions completed before backfill")
                }
            }
            // Per-message incremental persistence: the pushed tool result is
            // complete here (images already extended in the Completed arm).
            flush_last(config, messages).await;
        }

        // ===== 5.6 Truncated turn with complete calls: the incomplete tool
        // call was dropped at assembly time, so the model must be told —
        // otherwise it assumes the call was issued and waits for a result
        // that will never come. Notice rides the normal user-role channel.
        if let Some(incomplete) = turn_truncated {
            if truncation_continuations < MAX_TRUNCATION_CONTINUATIONS {
                truncation_continuations += 1;
                tracing::warn!(
                    session_id = %config.session_id,
                    run_id = %config.run_id,
                    turn = turn,
                    incomplete_tool_calls = incomplete,
                    "model response truncated mid tool-call batch; notice appended"
                );
                messages.push(ChatMessage {
                    role: Role::User,
                    content: vec![MessageContent::text(
                        config.texts.truncated_continue(incomplete),
                    )],
                });
                flush_last(config, messages).await;
            }
        }

        // PlanTracker version changed (an update_plan submission just landed) → broadcast PlanUpdated
        if let Some(tracker) = &config.plan_tracker {
            let v = tracker.version();
            if v != seen_plan_version {
                seen_plan_version = v;
                emit!(RunEvent::PlanUpdated {
                    plan: tracker.plan()
                });
            }
        }
        // Continue the loop: messages already contain tool results; back to the top of the loop
        emit!(RunEvent::StatusChanged {
            status: RunStatus::Analyzing
        });
    }

    let e = Error::MaxTurnsExceeded {
        max_turns: config.max_turns,
    };
    emit!(RunEvent::RunFailed {
        error: config.texts.max_turns_exceeded(config.max_turns)
    });
    Err(e)
}

fn push_tool_result(
    messages: &mut Vec<ChatMessage>,
    call_id: &str,
    content: String,
    is_error: bool,
) {
    messages.push(ChatMessage {
        role: Role::User,
        content: vec![MessageContent::ToolResult {
            call_id: call_id.to_string(),
            content,
            is_error,
        }],
    });
}

/// Incremental persistence (Phase 3.3): fire the config's message_flush hook
/// for the most recently appended message. Sequential in the run task, so
/// store order matches memory order. Fire-and-forget semantics live in the
/// hook (failures never block the Run).
async fn flush_last(config: &RunConfig, messages: &[ChatMessage]) {
    if let (Some(hook), Some(last)) = (&config.message_flush, messages.last()) {
        hook(last.clone()).await;
    }
}

#[cfg(test)]
#[path = "run_image_tests.rs"]
mod image_tests;

/// ACTIVE SKILL section. The `ACTIVE SKILL`
/// marker is a protocol constant (like event names), not localized prose;
/// skill content itself is user data and never goes through TextPack. Empty
/// string when no skill is active, keeping the prompt byte-identical.
fn skill_section(config: &RunConfig) -> String {
    match &config.active_skill {
        None => String::new(),
        Some(skill) => format!(
            "\n\n---\nACTIVE SKILL: {}\n\n{}\n\n{}\n---",
            skill.name, skill.description, skill.instructions
        ),
    }
}

/// Recall long-term memories relevant to the latest user input and render the
/// REMEMBERED CONTEXT section (memory wiring). Returns None — and the system
/// prompt stays byte-identical — when no provider is injected, the run has no
/// user text, recall returns no hits, or recall fails (degrade: memory never
/// blocks a Run, same philosophy as compaction). Search is scope-less: core
/// has no scope info, the provider ranks across all scopes (memory.rs D4).
async fn recall_memory_section(config: &RunConfig, messages: &[ChatMessage]) -> Option<String> {
    let Some(provider) = config.memory.as_ref() else {
        tracing::debug!(
            session_id = %config.session_id,
            run_id = %config.run_id,
            "memory recall skipped: no provider injected (memory-off)"
        );
        return None;
    };
    let user_text = messages.iter().rev().find_map(|m| {
        if m.role != Role::User {
            return None;
        }
        m.content.iter().find_map(|c| match c {
            MessageContent::Text { text } if !text.trim().is_empty() => Some(text.clone()),
            _ => None,
        })
    });
    let Some(user_text) = user_text else {
        tracing::debug!(
            session_id = %config.session_id,
            run_id = %config.run_id,
            "memory recall skipped: no non-empty user text"
        );
        return None;
    };
    let hits = match provider
        .search(&user_text, None, config.memory_recall_limit)
        .await
    {
        Ok(hits) if !hits.is_empty() => hits,
        Ok(_) => {
            tracing::debug!(
                session_id = %config.session_id,
                run_id = %config.run_id,
                query = %user_text,
                "memory recall returned no hits"
            );
            return None;
        }
        Err(error) => {
            tracing::warn!(
                session_id = %config.session_id,
                run_id = %config.run_id,
                %error,
                "memory recall failed (continuing without memory)"
            );
            return None;
        }
    };
    tracing::debug!(
        session_id = %config.session_id,
        run_id = %config.run_id,
        query = %user_text,
        hits = hits.len(),
        "memory recall hits injected into system prompt"
    );
    let entries = hits
        .iter()
        .map(|hit| config.texts.memory_entry_line(&hit.content))
        .collect::<Vec<_>>()
        .join("\n");
    Some(config.texts.memory_section(&entries))
}

/// Execute a tool inside an isolated task so a panic cannot kill the run
/// loop (G-2). Panics and task aborts are converted into
/// tool errors and returned to the model like any other tool failure.
///
/// External cancellation guarantee: a tool that never checks `ctx.cancelled`
/// is still aborted when the run token fires (cancellation outranks the run
/// deadline). The isolated task is aborted so a hung tool cannot leak past
/// the cancelled run; a tool observing the token and exiting gracefully on
/// its own is unaffected — its own error surfaces as a normal tool failure.
async fn execute_tool_isolated(
    tool: Arc<dyn AgentTool>,
    args: serde_json::Value,
    ctx: ToolContext,
    texts: SharedTextPack,
    cancelled: CancellationToken,
) -> Result<ToolOutput> {
    struct AbortOnDrop(Option<tokio::task::AbortHandle>);
    impl Drop for AbortOnDrop {
        fn drop(&mut self) {
            if let Some(handle) = self.0.take() {
                handle.abort();
            }
        }
    }

    let name = tool.name().to_string();
    let mut handle = tokio::spawn(async move { tool.call(args, &ctx).await });
    // Dropping a Tokio JoinHandle detaches the inner task instead of aborting
    // it. Guard with AbortOnDrop so aborting this wrapper (e.g. on Run
    // deadline via JoinSet::abort_all) always aborts a hung tool task.
    let mut abort_guard = AbortOnDrop(Some(handle.abort_handle()));
    let result = tokio::select! {
        biased;
        _ = cancelled.cancelled() => {
            // The tool may have completed in the same poll cycle the token
            // fired (e.g. it cancels the run itself after finishing its
            // effect): a finished result outranks the cancel signal so the
            // effect is not silently dropped. Only a genuinely hung tool is
            // aborted from the outside.
            if handle.is_finished() {
                abort_guard.0.take();
                match handle.await {
                    Ok(result) => result,
                    Err(join_error) => {
                        let detail = if join_error.is_panic() {
                            panic_message(join_error.into_panic())
                        } else {
                            String::from("tool task aborted")
                        };
                        tracing::warn!(tool = %name, detail = %detail, "tool panicked; run loop unaffected");
                        Err(Error::tool(&name, texts.tool_panic(&name, &detail)))
                    }
                }
            } else {
                abort_guard.0.take();
                handle.abort();
                tracing::info!(tool = %name, "tool aborted by run cancellation");
                Err(Error::Cancelled)
            }
        }
        joined = &mut handle => {
            abort_guard.0.take();
            match joined {
                Ok(result) => result,
                Err(join_error) => {
                    let detail = if join_error.is_panic() {
                        panic_message(join_error.into_panic())
                    } else {
                        String::from("tool task aborted")
                    };
                    tracing::warn!(tool = %name, detail = %detail, "tool panicked; run loop unaffected");
                    Err(Error::tool(&name, texts.tool_panic(&name, &detail)))
                }
            }
        }
    };
    result
}

/// Extract a human-readable message from a panic payload.
fn panic_message(payload: Box<dyn std::any::Any + Send>) -> String {
    if let Some(s) = payload.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = payload.downcast_ref::<String>() {
        s.clone()
    } else {
        String::from("unknown panic payload")
    }
}

/// Cap for a single argument string value (truncated and marked beyond it, so large file contents cannot blow up the event stream/frontend)
const ARGS_VALUE_CAP: usize = 20_000;

/// Full argument snapshot: string values are truncated when too long. Lets the frontend render written file content / full command previews.
fn cap_args(args: &serde_json::Value, texts: &TextPack) -> serde_json::Value {
    match args {
        serde_json::Value::Object(map) => {
            let mut out = serde_json::Map::with_capacity(map.len());
            for (k, v) in map {
                let capped = match v {
                    serde_json::Value::String(s) => match s.char_indices().nth(ARGS_VALUE_CAP) {
                        Some((byte_ix, _)) => {
                            let suffix = texts.arg_value_truncated();
                            let mut buf = String::with_capacity(byte_ix + suffix.len());
                            buf.push_str(&s[..byte_ix]);
                            buf.push_str(suffix);
                            serde_json::Value::String(buf)
                        }
                        None => serde_json::Value::String(s.clone()),
                    },
                    other => other.clone(),
                };
                out.insert(k.clone(), capped);
            }
            serde_json::Value::Object(out)
        }
        other => other.clone(),
    }
}

fn summarize_args(args: &serde_json::Value) -> String {
    match args {
        serde_json::Value::Object(map) => map
            .iter()
            .map(|(k, v)| match v {
                serde_json::Value::String(s) => format!("{k}={}", summarize_text(s, 60)),
                other => format!("{k}={}", summarize_text(&other.to_string(), 60)),
            })
            .collect::<Vec<_>>()
            .join(", "),
        other => summarize_text(&other.to_string(), 120),
    }
}

/// Dual view of a tool output: the model-facing content is capped at
/// `MODEL_TOOL_OUTPUT_CAP` characters with a truncation notice, while the
/// returned raw text keeps the full output for the UI. `None` raw = not
/// truncated (the model view already is the full output).
fn split_model_view(content: &str, texts: &TextPack) -> (String, Option<String>) {
    let mut total = 0usize;
    let mut cut_byte = None;
    for (byte_ix, _) in content.char_indices() {
        if total == MODEL_TOOL_OUTPUT_CAP {
            cut_byte = Some(byte_ix);
        }
        total += 1;
    }
    let Some(byte_ix) = cut_byte else {
        return (content.to_string(), None);
    };
    let notice = texts.tool_output_truncated(MODEL_TOOL_OUTPUT_CAP, total);
    let mut view = String::with_capacity(byte_ix + notice.len());
    view.push_str(&content[..byte_ix]);
    view.push_str(&notice);
    (view, Some(content.to_string()))
}

fn summarize_text(text: &str, max: usize) -> String {
    let trimmed = text.trim();
    match trimmed.char_indices().nth(max) {
        Some((byte_ix, _)) => format!("{}…", &trimmed[..byte_ix]),
        None => trimmed.to_string(),
    }
}

#[cfg(test)]
#[path = "run_tests.rs"]
mod tests;
