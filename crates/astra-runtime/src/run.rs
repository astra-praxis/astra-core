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
use std::collections::HashMap;
use std::path::{Path, PathBuf};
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
const STREAM_IDLE_TIMEOUT: Duration = Duration::from_secs(120);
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

/// Default context auto-compaction threshold (estimated tokens; modeled on Zed: estimate-triggered when server-side usage is unreliable).
/// When the backend declares a real context window, this default value is
/// scaled by [`DEFAULT_AUTO_COMPACT_RATIO`] instead of being used literally;
/// an explicit non-default `auto_compact_tokens` remains a hard threshold.
pub const DEFAULT_AUTO_COMPACT_TOKENS: u64 = 60_000;
/// Fraction of the model's real context window at which global compaction is
/// triggered (75%~80% is the safe range: enough headroom for the summary
/// response and the next tool batch).
pub const DEFAULT_AUTO_COMPACT_RATIO: f32 = 0.78;
/// Micro-compaction keeps the last N tool results verbatim; older large
/// read/search tool outputs are folded into one-line hints (zero model cost).
/// Counting tool results (rather than user messages) also covers a single
/// user request that runs many tool rounds.
const MICRO_COMPACT_KEEP_TOOL_RESULTS: usize = 6;
/// Only fold tool outputs at least this large (characters); small results are
/// already cheap and may carry high-signal details.
const MICRO_COMPACT_MIN_BYTES: usize = 2_000;
/// Micro-compaction starts once estimated context reaches this fraction of the
/// compaction threshold; below it the conversation is small enough that
/// preserving old tool output is worth more than the token savings.
const MICRO_COMPACT_TRIGGER_RATIO: f64 = 0.5;
/// Tool outputs eligible for micro-compaction (read/search results that the
/// model can cheaply re-fetch with a fresh call).
const MICRO_COMPACT_TOOLS: &[&str] = &[
    "read_file",
    "search_files",
    "find_path",
    "list_files",
    "extract_document",
];
/// Cap for AGENTS.md + .astra/rules/*.md injected into the system prompt.
pub const PROJECT_RULES_MAX_BYTES: usize = 32 * 1024;
/// Default upper bound of recalled memory entries injected per Run
pub const DEFAULT_MEMORY_RECALL_LIMIT: usize = 5;
/// Byte budget of verbatim user messages retained before the compaction point (~20k tokens; mirrors Zed's 80KB heuristic)
pub const RETAINED_USER_BYTE_BUDGET: usize = 80_000;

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
    let ctx = ToolContext {
        project_root,
        bridge,
        cancelled: cancel.clone(),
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
        &cancel,
        deadline,
        record_session.as_mut(),
    )
    .await;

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
                messages.extend(queued);
            }
        }

        // Validate before either completion or compaction; never silently lose
        // images. The per-request budget is enforced by selection (user images
        // first, tool images newest-first, view-only — history is untouched);
        // genuine overflows that selection cannot fix (more user uploads than
        // the whole budget) still fail loudly here.
        if let Err(error) = astra_model::image::validate_images(
            &select_image_view(&request_view(messages)),
            backend.capabilities().vision,
        ) {
            emit!(RunEvent::RunFailed {
                error: error.to_string()
            });
            return Err(error);
        }

        // ===== 0. Context auto-compaction (modeled on Zed: checked at the top of every turn; can also fire between tool turns) =====
        if let Some(threshold) = compact_threshold {
            if !compaction_disabled && should_compact(messages, threshold) {
                emit!(RunEvent::StatusChanged {
                    status: RunStatus::Compacting
                });
                match compact_context(backend, config, &system_prompt, messages, cancel).await {
                    Ok(summary_len) => {
                        tracing::info!(
                            session_id = %config.session_id,
                            run_id = %config.run_id,
                            summary_len,
                            "context compaction completed"
                        );
                        emit!(RunEvent::CompactionCompleted);
                    }
                    Err(Error::Cancelled) => {
                        emit!(RunEvent::RunCancelled);
                        return Err(Error::Cancelled);
                    }
                    Err(e) => {
                        tracing::warn!(
                            session_id = %config.session_id,
                            run_id = %config.run_id,
                            error = %e,
                            "context compaction failed (no more retries this Run; continuing with the original context)"
                        );
                        compaction_disabled = true;
                    }
                }
                emit!(RunEvent::StatusChanged {
                    status: RunStatus::Analyzing
                });
            }
        }

        // ===== 1. Streaming model request (sent against the trimmed post-compaction view) =====
        let model_request_started = std::time::Instant::now();
        let request = ModelRequest {
            system: system_prompt.clone(),
            messages: select_image_view(&model_request_view(
                messages,
                &config.texts,
                compact_threshold,
            )),
            tools: registry.definitions(),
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

            emit!(RunEvent::ToolCallStarted {
                tool_call_id: call.id.clone(),
                tool_name: call.name.clone(),
                args_summary: summarize_args(&call.arguments),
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
                            // ToolPolicy default (Deny for unknown tools)
                            let mut rules: Vec<PermissionRule> = Vec::new();
                            if let Some(provider) = &config.rule_provider {
                                rules.extend(provider.rules(&PolicyContext::default()).await);
                            }
                            rules.extend(Vec::from(&config.policy));
                            decide_rules(&rules, &call.name, &call.arguments)
                                .unwrap_or_else(|| decide(&config.policy, &call.name))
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
                        summary: summarize_args(&call.arguments),
                    });

                    let req = astra_permission::PermissionRequest {
                        tool_call_id: call.id.clone(),
                        tool_name: call.name.clone(),
                        summary: summarize_args(&call.arguments),
                        arguments: call.arguments.clone(),
                    };
                    let d = tokio::select! {
                        biased;
                        _ = cancel.cancelled() => break 'batch,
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

// ===== Context auto-compaction (modeled on the compact series in Zed agent's thread.rs) =====

/// The compaction prompt comes from the TextPack (texts.compaction_prompt) and
/// can be replaced via host injection.
/// Estimate the token count of a message sequence: CJK chars ≈ 1 token per
/// char, other content ≈ 1 token per 4 bytes.
/// Model-side usage is unreliable (often missing from local llama.cpp), so the
/// same estimator is used end to end; predictability is preferred.
fn estimate_tokens(messages: &[ChatMessage]) -> u64 {
    fn is_cjk(c: char) -> bool {
        matches!(c as u32,
            0x3000..=0x303F // CJK punctuation
            | 0x3400..=0x4DBF // CJK Extension A
            | 0x4E00..=0x9FFF // CJK Unified Ideographs
            | 0xF900..=0xFAFF // Compatibility Ideographs
            | 0xFF00..=0xFFEF) // Fullwidth Forms
    }

    let text_of = |c: &MessageContent| -> String {
        match c {
            MessageContent::Text { text } => text.clone(),
            MessageContent::ToolResult { content, .. } => content.clone(),
            MessageContent::ToolUse { call } => call.arguments.to_string(),
            MessageContent::Image { .. } | MessageContent::ToolImage { .. } => String::new(),
        }
    };

    let mut image_tokens: u64 = 0;
    let mut cjk: u64 = 0;
    let mut other_bytes: u64 = 0;
    for m in messages {
        for c in &m.content {
            if let MessageContent::Image { image } | MessageContent::ToolImage { image, .. } = c {
                image_tokens += image.estimated_tokens();
            }
            for ch in text_of(c).chars() {
                if is_cjk(ch) {
                    cjk += 1;
                } else {
                    other_bytes += ch.len_utf8() as u64;
                }
            }
        }
    }
    image_tokens + cjk + other_bytes.div_ceil(4)
}

/// Index of the last compaction summary message
fn last_compaction_ix(messages: &[ChatMessage]) -> Option<usize> {
    messages.iter().rposition(|m| m.role == Role::Compaction)
}

/// Trimmed view sent to the model: no compaction point → full history;
/// otherwise → verbatim recent user messages retained within the budget +
/// the compaction summary + everything after the compaction point (aligned
/// with Zed's extend_request_history_until)
pub(crate) fn request_view(messages: &[ChatMessage]) -> Vec<ChatMessage> {
    let Some(ix) = last_compaction_ix(messages) else {
        return messages.to_vec();
    };
    let mut view = retained_user_messages_before(messages, ix);
    view.extend_from_slice(&messages[ix..]);
    view
}

/// Per-request image budget selection (MULTIMODAL.md §2 "budget retention").
///
/// Three layers, three rules: the persistent history is never modified, the
/// model request view is selected within [`astra_model::image::
/// MAX_IMAGES_PER_REQUEST`], and artifacts (held outside this function) stay
/// complete. Selection priority: user uploads (`MessageContent::Image`) are
/// always kept; the remaining budget is filled with `ToolImage` content
/// newest-first (a fresh on-demand read outranks older generated images),
/// keeping the front blocks of a partially-kept message so inline order
/// matches what the producing tool reported.
///
/// The function is idempotent and view-only: an already-selected view passes
/// through unchanged. Genuine overflows selection cannot fix (more user
/// uploads than the whole budget) are left in place for `validate_images` to
/// reject loudly — never silently stripped.
pub(crate) fn select_image_view(view: &[ChatMessage]) -> Vec<ChatMessage> {
    let user_images: usize = view
        .iter()
        .map(|m| {
            m.content
                .iter()
                .filter(|p| matches!(p, MessageContent::Image { .. }))
                .count()
        })
        .sum();
    let mut remaining = astra_model::image::MAX_IMAGES_PER_REQUEST.saturating_sub(user_images);

    // Pass 1 (newest-first): decide how many ToolImage blocks each message keeps.
    let mut keep = vec![0usize; view.len()];
    for (ix, message) in view.iter().enumerate().rev() {
        if remaining == 0 {
            break;
        }
        let tool_images = message
            .content
            .iter()
            .filter(|p| matches!(p, MessageContent::ToolImage { .. }))
            .count();
        if tool_images == 0 {
            continue;
        }
        let kept = tool_images.min(remaining);
        keep[ix] = kept;
        remaining -= kept;
    }

    // Pass 2: rebuild only the messages whose ToolImage blocks were trimmed.
    let mut out = Vec::with_capacity(view.len());
    for (ix, message) in view.iter().enumerate() {
        let tool_images = message
            .content
            .iter()
            .filter(|p| matches!(p, MessageContent::ToolImage { .. }))
            .count();
        if tool_images == 0 || keep[ix] == tool_images {
            out.push(message.clone());
            continue;
        }
        let mut kept = keep[ix];
        let content: Vec<MessageContent> = message
            .content
            .iter()
            .filter(|p| match p {
                MessageContent::ToolImage { .. } => {
                    if kept > 0 {
                        kept -= 1;
                        true
                    } else {
                        false
                    }
                }
                _ => true,
            })
            .cloned()
            .collect();
        // A message that lost every image and has nothing else left is
        // omitted entirely; tool results always survive (D8).
        if !content.is_empty() {
            out.push(ChatMessage {
                role: message.role,
                content,
            });
        }
    }
    out
}

/// Model-facing view: the trimmed history plus zero-cost micro-compaction.
/// Once the conversation reaches half of the compaction budget, large
/// `read_file`/`search_files` outputs older than the last few tool turns are
/// folded into one-line hints. This buys context headroom before the model
/// summary runs (which costs a model request).
fn model_request_view(
    messages: &[ChatMessage],
    texts: &TextPack,
    compact_threshold: Option<u64>,
) -> Vec<ChatMessage> {
    let view = request_view(messages);
    let Some(threshold) = compact_threshold else {
        return view;
    };
    let trigger = (threshold as f64 * MICRO_COMPACT_TRIGGER_RATIO) as u64;
    if estimate_tokens(&view) < trigger {
        return view;
    }
    micro_compact_view(view, texts)
}

/// Fold stale, large read/search tool outputs into one-line hints. The
/// persistent history is untouched; only this model request's view changes.
fn micro_compact_view(mut view: Vec<ChatMessage>, texts: &TextPack) -> Vec<ChatMessage> {
    // Cutoff = the Nth most recent tool result. Results before it are stale
    // enough to fold; recent results stay verbatim regardless of how many user
    // messages the task contains.
    let mut results_seen = 0usize;
    let mut cutoff = 0usize;
    for (ix, message) in view.iter().enumerate().rev() {
        if message
            .content
            .iter()
            .any(|part| matches!(part, MessageContent::ToolResult { .. }))
        {
            results_seen += 1;
            if results_seen >= MICRO_COMPACT_KEEP_TOOL_RESULTS {
                cutoff = ix;
                break;
            }
        }
    }
    if results_seen < MICRO_COMPACT_KEEP_TOOL_RESULTS {
        return view;
    }

    // tool_call_id -> tool name, so a result can be classified without
    // guessing from its content.
    let mut tool_names: HashMap<String, String> = HashMap::new();
    for message in &view {
        for part in &message.content {
            if let MessageContent::ToolUse { call } = part {
                tool_names.insert(call.id.clone(), call.name.clone());
            }
        }
    }

    for message in &mut view[..cutoff] {
        for part in &mut message.content {
            let MessageContent::ToolResult {
                call_id,
                content,
                is_error,
            } = part
            else {
                continue;
            };
            if *is_error || content.len() < MICRO_COMPACT_MIN_BYTES {
                continue;
            }
            let Some(name) = tool_names.get(call_id) else {
                continue;
            };
            if !MICRO_COMPACT_TOOLS.contains(&name.as_str()) {
                continue;
            }
            let chars = content.chars().count();
            *content = texts.micro_compacted_output(name, chars);
        }
    }
    view
}

/// Text-bearing user messages before the compaction point, retained
/// newest-first within a byte budget
fn retained_user_messages_before(
    messages: &[ChatMessage],
    compaction_ix: usize,
) -> Vec<ChatMessage> {
    fn text_bytes(m: &ChatMessage) -> usize {
        m.content
            .iter()
            .map(|c| match c {
                MessageContent::Text { text } => text.len(),
                _ => 0,
            })
            .sum()
    }
    let mut remaining = RETAINED_USER_BYTE_BUDGET;
    let mut retained = Vec::new();
    for m in messages[..compaction_ix].iter().rev() {
        if m.role != Role::User {
            continue;
        }
        // Keep only user inputs that contain text; pure tool_result messages
        // belong to completed turns and go into the summary
        let bytes = text_bytes(m);
        if bytes == 0 {
            continue;
        }
        if bytes <= remaining {
            remaining -= bytes;
            // Older user and tool images are represented by the summary in the model
            // view, but remain intact in the append-only persistent history.
            let mut text_only = m.clone();
            text_only
                .content
                .retain(|c| matches!(c, MessageContent::Text { .. }));
            retained.push(text_only);
        } else {
            if remaining > 0 {
                let mut text_only = m.clone();
                text_only
                    .content
                    .retain(|c| matches!(c, MessageContent::Text { .. }));
                let mut truncated = truncate_messages_text(&text_only, remaining);
                truncated.content.truncate(1); // truncation keeps only the first text block
                if text_bytes(&truncated) > 0 {
                    retained.push(truncated);
                }
            }
            break;
        }
    }
    retained.reverse();
    retained
}

/// Truncate text blocks in the message to max_bytes (fallback for keeping recent verbatim content within budget)
fn truncate_messages_text(m: &ChatMessage, max_bytes: usize) -> ChatMessage {
    let mut out = m.clone();
    for c in &mut out.content {
        if let MessageContent::Text { text } = c {
            if text.len() > max_bytes {
                let mut end = max_bytes;
                while end > 0 && !text.is_char_boundary(end) {
                    end -= 1;
                }
                *text = text[..end].to_string();
            }
        }
    }
    out
}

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

/// Load project-level agent rules from `AGENTS.md` and `.astra/rules/*.md`
/// (sorted by filename) and render the PROJECT RULES section. Returns `None`
/// when no rule file exists or the project root is unbound, so hosts without
/// project rules see a byte-identical prompt. Read failures degrade with a
/// warning — rules never block a Run. The total injected size is capped at
/// [`PROJECT_RULES_MAX_BYTES`] to protect the context budget.
async fn load_project_rules(project_root: Option<&Path>, texts: &TextPack) -> Option<String> {
    let root = project_root?;
    let mut files: Vec<PathBuf> = Vec::new();
    let agents = root.join("AGENTS.md");
    if agents.is_file() {
        files.push(agents);
    }
    let rules_dir = root.join(".astra").join("rules");
    if let Ok(mut entries) = tokio::fs::read_dir(&rules_dir).await {
        let mut rule_files = Vec::new();
        while let Ok(Some(entry)) = entries.next_entry().await {
            let path = entry.path();
            let is_md = path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("md"));
            if is_md
                && entry
                    .file_type()
                    .await
                    .map(|t| t.is_file())
                    .unwrap_or(false)
            {
                rule_files.push(path);
            }
        }
        rule_files.sort();
        files.extend(rule_files);
    }
    if files.is_empty() {
        return None;
    }

    let mut section = String::from(
        "\n\n---\nPROJECT RULES (from AGENTS.md and .astra/rules/*.md; follow these unless the user overrides them)\n",
    );
    let mut budget = PROJECT_RULES_MAX_BYTES;
    let mut truncated = false;
    for path in files {
        if budget == 0 {
            truncated = true;
            break;
        }
        match tokio::fs::read_to_string(&path).await {
            Ok(content) => {
                let content = content.trim();
                if content.is_empty() {
                    continue;
                }
                let name = path
                    .strip_prefix(root)
                    .unwrap_or(&path)
                    .display()
                    .to_string();
                let header = format!("\n## {name}\n");
                let header_len = header.len();
                if header_len >= budget {
                    truncated = true;
                    break;
                }
                section.push_str(&header);
                budget -= header_len;
                let bytes = content.len();
                if bytes < budget {
                    section.push_str(content);
                    section.push('\n');
                    budget -= bytes + 1;
                } else {
                    let mut end = budget;
                    while end > 0 && !content.is_char_boundary(end) {
                        end -= 1;
                    }
                    section.push_str(&content[..end]);
                    section.push('\n');
                    truncated = true;
                    break;
                }
            }
            Err(e) => {
                tracing::warn!(path = %path.display(), error = %e, "failed to read project rule file; skipping");
            }
        }
    }
    if truncated {
        section.push_str(&texts.project_rules_truncated(PROJECT_RULES_MAX_BYTES));
        section.push('\n');
    }
    section.push_str("---");
    Some(section)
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
    let name = tool.name().to_string();
    let mut handle = tokio::spawn(async move { tool.call(args, &ctx).await });
    let result = tokio::select! {
        biased;
        _ = cancelled.cancelled() => {
            // The tool may have completed in the same poll cycle the token
            // fired (e.g. it cancels the run itself after finishing its
            // effect): a finished result outranks the cancel signal so the
            // effect is not silently dropped. Only a genuinely hung tool is
            // aborted from the outside.
            if handle.is_finished() {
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
                handle.abort();
                tracing::info!(tool = %name, "tool aborted by run cancellation");
                Err(Error::Cancelled)
            }
        }
        joined = &mut handle => match joined {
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
        },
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

/// Effective compaction threshold: an explicit non-default
/// `auto_compact_tokens` is a hard threshold; the default value scales with
/// the backend's declared context window (75%~80% is the safe range), falling
/// back to the default when the backend reports no window.
fn effective_compact_threshold(config: &RunConfig, backend: &dyn ModelBackend) -> Option<u64> {
    let configured = config.auto_compact_tokens?;
    if configured != DEFAULT_AUTO_COMPACT_TOKENS {
        return Some(configured.max(1));
    }
    let Some(context_tokens) = backend.capabilities().context_tokens else {
        return Some(configured);
    };
    let ratio = if config.auto_compact_ratio.is_finite() {
        config.auto_compact_ratio.clamp(0.1, 0.95)
    } else {
        DEFAULT_AUTO_COMPACT_RATIO
    };
    Some(
        (f64::from(context_tokens) * f64::from(ratio))
            .round()
            .max(1.0) as u64,
    )
}

/// Whether compaction is needed: over threshold, enough content, and not compacted just now (prevents a compaction loop)
fn should_compact(messages: &[ChatMessage], threshold: u64) -> bool {
    if messages.len() < 3 {
        return false;
    }
    if matches!(messages.last().map(|m| m.role), Some(Role::Compaction)) {
        return false;
    }
    estimate_tokens(&request_view(messages)) >= threshold
}

/// Produce a summary and append a Compaction message to the end of the
/// history (original messages are not deleted; trimming happens when the
/// request is assembled). Returns the summary byte length; cancellation
/// propagates Cancelled; an empty summary counts as failure.
async fn compact_context(
    backend: &dyn ModelBackend,
    config: &RunConfig,
    system_prompt: &str,
    messages: &mut Vec<ChatMessage>,
    cancel: &CancellationToken,
) -> Result<usize> {
    // The summary request also benefits from micro-compaction: stale large
    // tool outputs are folded to hints before they reach the summarizer,
    // keeping the compaction request inside the model's context window.
    // Budget-selected like any model request, so an image-heavy history
    // cannot make every compaction attempt fail at the provider's
    // per-request validation.
    let mut req_messages =
        micro_compact_view(select_image_view(&request_view(messages)), &config.texts);
    req_messages.push(ChatMessage {
        role: Role::User,
        content: vec![MessageContent::text(
            config.texts.compaction_prompt.as_str(),
        )],
    });
    let request = ModelRequest {
        system: system_prompt.to_string(),
        messages: req_messages,
        tools: vec![],
        temperature: config.temperature,
        max_tokens: config.max_tokens,
        thinking: config.thinking.clone(),
    };

    let mut stream = tokio::select! {
        _ = cancel.cancelled() => return Err(Error::Cancelled),
        s = backend.stream_completion(request) => s?,
    };

    let mut summary = String::new();
    loop {
        let item = tokio::select! {
            _ = cancel.cancelled() => return Err(Error::Cancelled),
            item = tokio::time::timeout(STREAM_IDLE_TIMEOUT, stream.next()) => match item {
                Err(_) => {
                    return Err(Error::BudgetExceeded {
                        budget_secs: STREAM_IDLE_TIMEOUT.as_secs(),
                    });
                }
                Ok(None) => break,
                Ok(Some(v)) => v?,
            },
        };
        if let astra_model::Delta::Text { text } = item {
            summary.push_str(&text);
        }
    }

    if summary.trim().is_empty() {
        return Err(Error::CompactionFailed(config.texts.compaction_empty()));
    }
    let len = summary.len();
    messages.push(ChatMessage {
        role: Role::Compaction,
        content: vec![MessageContent::Text { text: summary }],
    });
    Ok(len)
}

/// Cap for a single argument string value (truncated and marked beyond it, so large file contents cannot blow up the event stream/frontend)
const ARGS_VALUE_CAP: usize = 20_000;

/// Full argument snapshot: string values are truncated when too long. Lets the frontend render written file content / full command previews.
fn cap_args(args: &serde_json::Value, texts: &TextPack) -> serde_json::Value {
    match args {
        serde_json::Value::Object(map) => {
            let mut out = serde_json::Map::new();
            for (k, v) in map {
                let capped = match v {
                    serde_json::Value::String(s) if s.chars().count() > ARGS_VALUE_CAP => {
                        let t: String = s.chars().take(ARGS_VALUE_CAP).collect();
                        serde_json::Value::String(format!("{t}{}", texts.arg_value_truncated()))
                    }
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
            .map(|(k, v)| {
                let v_str = match v {
                    serde_json::Value::String(s) => s.clone(),
                    other => other.to_string(),
                };
                format!("{k}={}", summarize_text(&v_str, 60))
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
    let total = content.chars().count();
    if total <= MODEL_TOOL_OUTPUT_CAP {
        return (content.to_string(), None);
    }
    let cut: String = content.chars().take(MODEL_TOOL_OUTPUT_CAP).collect();
    let mut view = cut;
    view.push_str(&texts.tool_output_truncated(MODEL_TOOL_OUTPUT_CAP, total));
    (view, Some(content.to_string()))
}

fn summarize_text(text: &str, max: usize) -> String {
    let trimmed = text.trim();
    if trimmed.chars().count() <= max {
        trimmed.to_string()
    } else {
        let cut: String = trimmed.chars().take(max).collect();
        format!("{cut}…")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn summarize_args_flat_object() {
        let args = serde_json::json!({"path": "docs/report.md", "n": 3});
        let s = summarize_args(&args);
        assert!(s.contains("path=docs/report.md"));
        assert!(s.contains("n=3"));
    }

    #[test]
    fn summarize_text_truncates() {
        let long = "a".repeat(300);
        let s = summarize_text(&long, 100);
        assert!(s.ends_with('…'));
        assert!(s.chars().count() <= 101);
    }

    // ===== Run loop integration tests (MockBackend, no network) =====
    mod loop_tests {
        use super::super::*;
        use crate::test_support::*;
        use astra_model::{Delta, DeltaStream};
        use astra_tools::tool::ToolRegistry as R;
        use async_trait::async_trait;
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::Mutex;

        fn policy_all_deny() -> ToolPolicy {
            ToolPolicy {
                allowed_readonly: vec![],
                confirm_tools: vec![],
            }
        }

        // ===== Phase 2: RuleProvider decision chain =====

        /// Test provider with a fixed rule table
        struct StaticProvider(Vec<astra_permission::PermissionRule>);

        #[async_trait]
        impl astra_permission::RuleProvider for StaticProvider {
            async fn rules(
                &self,
                _ctx: &astra_permission::PolicyContext,
            ) -> Vec<astra_permission::PermissionRule> {
                self.0.clone()
            }
        }

        fn tool_call_args(id: &str, name: &str, args: serde_json::Value) -> Delta {
            Delta::ToolCalls {
                calls: vec![ToolCall {
                    id: id.to_string(),
                    call_id: None,
                    name: name.to_string(),
                    arguments: args,
                }],
            }
        }

        #[tokio::test]
        async fn provider_path_deny_rule_blocks_without_confirm() {
            // write_file defaults to Confirm and the bridge would allow, but the
            // provider's path Deny rule hits → rejected outright, no
            // PermissionRequested emitted, tool not executed
            let log = Arc::new(Mutex::new(Vec::new()));
            let backend = Arc::new(MockBackend::new(vec![
                vec![tool_call_args(
                    "t1",
                    "write_file",
                    serde_json::json!({"path": "secret/key.txt"}),
                )],
                text_turn("已改用其他路径"),
            ]));
            let mut config = text_config("s1", "", ToolPolicy::default());
            config.rule_provider = Some(Arc::new(StaticProvider(vec![
                astra_permission::PermissionRule::for_path(
                    "write_file",
                    "secret/**",
                    Decision::Deny,
                ),
            ])));
            let (result, events) = run_execute(
                backend,
                R::new().register(EchoTool::ok("write_file", "ok", log.clone())),
                config,
                None,
                allow_bridge(),
                vec![user_msg("写")],
            )
            .await;
            assert!(result.is_ok());
            assert!(
                !events
                    .iter()
                    .any(|e| matches!(&e.event, RunEvent::PermissionRequested { .. })),
                "命中 Deny 规则不应发确认请求"
            );
            assert!(events.iter().any(|e| matches!(
                &e.event,
                RunEvent::ToolCallFailed { tool_call_id, tool_name, .. }
                    if tool_call_id == "t1" && tool_name == "write_file"
            )));
            assert!(
                log.lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .is_empty(),
                "工具不应被执行"
            );
        }

        #[tokio::test]
        async fn provider_rules_cannot_loosen_policy() {
            // write_file defaults to Confirm; a provider Allow rule cannot loosen it →
            // the confirmation dialog still applies, and execution proceeds after approval
            let log = Arc::new(Mutex::new(Vec::new()));
            let backend = Arc::new(MockBackend::new(vec![
                vec![tool_call_delta("t1", "write_file")],
                text_turn("完成"),
            ]));
            let mut config = text_config("s1", "", ToolPolicy::default());
            config.rule_provider = Some(Arc::new(StaticProvider(vec![
                astra_permission::PermissionRule::for_tool("write_file", Decision::Allow),
            ])));
            let (result, events) = run_execute(
                backend,
                R::new().register(EchoTool::ok("write_file", "ok", log.clone())),
                config,
                None,
                allow_bridge(),
                vec![user_msg("写")],
            )
            .await;
            assert!(result.is_ok());
            assert!(
                events
                    .iter()
                    .any(|e| matches!(&e.event, RunEvent::PermissionRequested { tool_call_id, .. } if tool_call_id == "t1")),
                "provider Allow 不能放宽 Confirm，仍应发确认请求"
            );
            assert!(events.iter().any(|e| matches!(
                &e.event,
                RunEvent::ToolCallCompleted { tool_call_id, .. } if tool_call_id == "t1"
            )));
            assert_eq!(
                log.lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .len(),
                1
            );
        }

        #[tokio::test]
        async fn security_veto_blocks_before_approval_request() {
            // The host puts shell_execute in allowed_readonly (theoretically a direct
            // Allow), but the hardcoded safety rule veto takes precedence → Deny,
            // and no confirmation request is emitted; the rejection reason is the
            // veto's specific copy, not the generic policy copy
            let log = Arc::new(Mutex::new(Vec::new()));
            let policy = ToolPolicy {
                allowed_readonly: vec!["shell_execute".into()],
                confirm_tools: vec![],
            };
            let backend = Arc::new(MockBackend::new(vec![
                vec![tool_call_args(
                    "t1",
                    "shell_execute",
                    serde_json::json!({"command": "rm -rf /"}),
                )],
                text_turn("已处理"),
            ]));
            let (result, events) = run_execute(
                backend,
                R::new().register(EchoTool::ok("shell_execute", "ran", log.clone())),
                text_config("s1", "", policy),
                None,
                allow_bridge(),
                vec![user_msg("清理")],
            )
            .await;
            assert!(result.is_ok());
            assert!(
                !events
                    .iter()
                    .any(|e| matches!(&e.event, RunEvent::PermissionRequested { .. })),
                "veto 命中不应发确认请求"
            );
            assert!(events.iter().any(|e| matches!(
                &e.event,
                RunEvent::ToolCallFailed { error, .. } if error.contains("Blocked by a built-in safety rule")
            )));
            assert!(
                log.lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .is_empty(),
                "工具不应被执行"
            );
        }

        struct FixedPrecheck(Decision);

        #[async_trait]
        impl astra_permission::PermissionPrecheck for FixedPrecheck {
            async fn precheck(
                &self,
                _tool_name: &str,
                _arguments: &serde_json::Value,
                _project_root: Option<&std::path::Path>,
            ) -> Option<Decision> {
                Some(self.0)
            }
        }

        #[tokio::test]
        async fn precheck_allow_executes_without_permission_event() {
            let log = Arc::new(Mutex::new(Vec::new()));
            let backend = Arc::new(MockBackend::new(vec![
                vec![tool_call_args(
                    "t1",
                    "shell_execute",
                    serde_json::json!({"command": "git status", "path": "."}),
                )],
                text_turn("完成"),
            ]));
            let mut config = text_config("s1", "", policy_all_deny());
            config.permission_precheck = Some(Arc::new(FixedPrecheck(Decision::Allow)));

            let (result, events) = run_execute(
                backend,
                R::new().register(EchoTool::ok("shell_execute", "ran", log.clone())),
                config,
                None,
                deny_bridge(),
                vec![user_msg("查看状态")],
            )
            .await;

            assert!(result.is_ok());
            assert_eq!(
                log.lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .len(),
                1,
                "precheck Allow 应直接执行"
            );
            assert!(
                !events
                    .iter()
                    .any(|e| matches!(&e.event, RunEvent::PermissionRequested { .. })),
                "precheck 放行不应发确认请求"
            );
        }

        #[tokio::test]
        async fn precheck_deny_blocks_without_permission_event() {
            let log = Arc::new(Mutex::new(Vec::new()));
            let backend = Arc::new(MockBackend::new(vec![
                vec![tool_call_delta("t1", "shell_execute")],
                text_turn("已跳过"),
            ]));
            let mut config = text_config("s1", "", policy_all_deny());
            config.permission_precheck = Some(Arc::new(FixedPrecheck(Decision::Deny)));

            let (result, events) = run_execute(
                backend,
                R::new().register(EchoTool::ok("shell_execute", "ran", log.clone())),
                config,
                None,
                allow_bridge(),
                vec![user_msg("执行")],
            )
            .await;

            assert!(result.is_ok());
            assert!(
                log.lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .is_empty(),
                "precheck Deny 不应执行工具"
            );
            assert!(
                !events
                    .iter()
                    .any(|e| matches!(&e.event, RunEvent::PermissionRequested { .. })),
                "precheck 拒绝不应发确认请求"
            );
            assert!(events.iter().any(|e| matches!(
                &e.event,
                RunEvent::ToolCallFailed { tool_call_id, .. } if tool_call_id == "t1"
            )));
        }

        #[tokio::test]
        async fn hardcoded_veto_wins_over_precheck_allow() {
            let log = Arc::new(Mutex::new(Vec::new()));
            let backend = Arc::new(MockBackend::new(vec![
                vec![tool_call_args(
                    "t1",
                    "shell_execute",
                    serde_json::json!({"command": "rm -rf /"}),
                )],
                text_turn("已拒绝"),
            ]));
            let mut config = text_config("s1", "", policy_all_deny());
            config.permission_precheck = Some(Arc::new(FixedPrecheck(Decision::Allow)));

            let (result, events) = run_execute(
                backend,
                R::new().register(EchoTool::ok("shell_execute", "ran", log.clone())),
                config,
                None,
                allow_bridge(),
                vec![user_msg("清理")],
            )
            .await;

            assert!(result.is_ok());
            assert!(
                log.lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .is_empty(),
                "veto 必须优先于 precheck"
            );
            assert!(events.iter().any(|e| matches!(
                &e.event,
                RunEvent::ToolCallFailed { error, .. } if error.contains("Blocked by a built-in safety rule")
            )));
        }

        #[tokio::test]
        async fn provider_no_match_falls_back_to_policy() {
            // The provider rules only cover read_file; write_file matches no rule →
            // falls back to the ToolPolicy default (Confirm) → confirmation request
            // emitted, executed after approval
            let log = Arc::new(Mutex::new(Vec::new()));
            let backend = Arc::new(MockBackend::new(vec![
                vec![tool_call_delta("t1", "write_file")],
                text_turn("完成"),
            ]));
            let mut config = text_config("s1", "", ToolPolicy::default());
            config.rule_provider = Some(Arc::new(StaticProvider(vec![
                astra_permission::PermissionRule::for_path("read_file", "docs/**", Decision::Deny),
            ])));
            let (result, events) = run_execute(
                backend,
                R::new().register(EchoTool::ok("write_file", "ok", log.clone())),
                config,
                None,
                allow_bridge(),
                vec![user_msg("写")],
            )
            .await;
            assert!(result.is_ok());
            assert!(
                events
                    .iter()
                    .any(|e| matches!(&e.event, RunEvent::PermissionRequested { tool_call_id, .. } if tool_call_id == "t1")),
                "未命中 provider 规则应回退 ToolPolicy 默认（Confirm）"
            );
            assert!(events.iter().any(|e| matches!(
                &e.event,
                RunEvent::ToolCallCompleted { tool_call_id, .. } if tool_call_id == "t1"
            )));
            assert_eq!(
                log.lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .len(),
                1
            );
        }

        #[tokio::test]
        async fn sequence_starts_at_one_and_monotonically_increases() {
            // Contract: sequence is 1-based, strictly increasing, no gaps,
            // and event_id matches the derived format.
            let backend = Arc::new(MockBackend::new(vec![text_turn("ok")]));
            let (result, events) = run_execute(
                backend,
                R::new(),
                text_config("s1", "", policy_all_deny()),
                None,
                deny_bridge(),
                vec![user_msg("hi")],
            )
            .await;
            assert!(result.is_ok());
            assert!(!events.is_empty());
            for (i, env) in events.iter().enumerate() {
                assert_eq!(env.sequence, (i + 1) as u64, "sequence 必须 1 起严格递增");
                assert_eq!(env.event_id, format!("evt_{}_{}", env.run_id, env.sequence));
            }
            let ids: std::collections::HashSet<_> =
                events.iter().map(|e| e.event_id.clone()).collect();
            assert_eq!(ids.len(), events.len(), "event_id 不得重复");
        }

        #[tokio::test]
        async fn text_only_run_completes_with_events() {
            let backend = Arc::new(MockBackend::new(vec![text_turn("你好，世界")]));
            let (result, events) = run_execute(
                backend,
                R::new(),
                text_config("s1", "系统提示", policy_all_deny()),
                None,
                deny_bridge(),
                vec![user_msg("打个招呼")],
            )
            .await;

            let messages = result.expect("应成功");
            assert_eq!(messages.len(), 2);
            assert!(matches!(&messages[0].role, Role::User));
            assert!(matches!(&messages[1].role, Role::Assistant));
            assert_eq!(messages[1].content.len(), 1);
            match &messages[1].content[0] {
                MessageContent::Text { text } => assert_eq!(text, "你好，世界"),
                other => panic!("预期文本块，实际: {other:?}"),
            }

            // Event order: status → text delta → completion
            assert_sequence_contiguous(&events);
            assert!(
                matches!(
                    events[0].event,
                    RunEvent::StatusChanged {
                        status: RunStatus::Analyzing
                    }
                ),
                "首个事件应为 Analyzing，实际: {:?}",
                events[0].event
            );
            assert!(events.iter().any(
                |e| matches!(&e.event, RunEvent::MessageDelta { text } if text == "你好，世界")
            ));
            assert!(events.iter().any(|e| matches!(
                &e.event,
                RunEvent::RunCompleted { final_text } if final_text == "你好，世界"
            )));
        }

        // ===== Truncation auto-continue (finish_reason=length / cut-off tool args) =====

        fn truncated_text_turn(partial: &str) -> Vec<Delta> {
            vec![
                Delta::Text {
                    text: partial.to_string(),
                },
                Delta::Truncated {
                    incomplete_tool_calls: 0,
                },
                Delta::TurnEnd,
            ]
        }

        #[tokio::test]
        async fn truncated_text_response_auto_continues_to_completion() {
            // Turn 1: text cut off by the output cap; turn 2: the model
            // finishes after the continuation notice. The Run must complete
            // normally instead of silently ending as a truncated success.
            let backend = Arc::new(MockBackend::new(vec![
                truncated_text_turn("写到一半"),
                text_turn("后半段补完了"),
            ]));
            let (result, events) = run_execute(
                backend.clone(),
                R::new(),
                text_config("s1", "", policy_all_deny()),
                None,
                deny_bridge(),
                vec![user_msg("写文档")],
            )
            .await;
            let messages = result.expect("run should complete after auto-continue");
            assert_eq!(
                backend.call_count.load(Ordering::SeqCst),
                2,
                "exactly one continuation request"
            );
            // messages: user → assistant(partial) → user(notice) → assistant(final)
            assert_eq!(messages.len(), 4);
            assert!(matches!(&messages[2].role, Role::User));
            let notice = match &messages[2].content[0] {
                MessageContent::Text { text } => text.clone(),
                other => panic!("expected notice text block, got {other:?}"),
            };
            assert!(
                notice.contains("0"),
                "notice carries the dropped-call count"
            );
            assert!(
                events.iter().all(
                    |e| !matches!(&e.event, RunEvent::RunCompleted { final_text } if final_text == "写到一半"),
                ),
                "the truncated partial text must not be the final output"
            );
            assert!(events.iter().any(|e| matches!(
                &e.event,
                RunEvent::RunCompleted { final_text } if final_text == "后半段补完了"
            )));
        }

        #[tokio::test]
        async fn truncated_tool_call_args_continue_then_tool_executes() {
            // Turn 1: a write_file call cut off mid-arguments (never surfaces
            // as ToolCalls, only Truncated with the dropped count); turn 2: the
            // model re-issues it complete; turn 3: final text.
            let log = Arc::new(Mutex::new(Vec::new()));
            let backend = Arc::new(MockBackend::new(vec![
                vec![
                    Delta::ToolCallStart {
                        id: "t1".into(),
                        name: "read_file".into(),
                    },
                    Delta::ToolCallArgsDelta {
                        id: "t1".into(),
                        name: "read_file".into(),
                        fragment: "{\"path\":".into(),
                    },
                    Delta::Truncated {
                        incomplete_tool_calls: 1,
                    },
                    Delta::TurnEnd,
                ],
                vec![tool_call_delta("t2", "read_file")],
                text_turn("拆开写完了"),
            ]));
            let (result, events) = run_execute(
                backend.clone(),
                R::new().register(EchoTool::ok("read_file", "内容", log.clone())),
                text_config("s1", "", ToolPolicy::default()),
                None,
                deny_bridge(),
                vec![user_msg("读")],
            )
            .await;
            result.expect("run should complete after auto-continue");
            assert_eq!(
                log.lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .len(),
                1,
                "re-issued tool call must execute"
            );
            assert_eq!(backend.call_count.load(Ordering::SeqCst), 3);
            assert!(events.iter().any(|e| matches!(
                &e.event,
                RunEvent::ToolCallCompleted { tool_call_id, .. } if tool_call_id == "t2"
            )));
        }

        #[tokio::test]
        async fn truncation_continuation_budget_ends_run() {
            // MAX_TRUNCATION_CONTINUATIONS continuations, then the Run ends
            // instead of looping forever. 1 + N turns total, last one still
            // truncated → RunCompleted with the partial text.
            let turns = (0..=crate::run::MAX_TRUNCATION_CONTINUATIONS)
                .map(|_| truncated_text_turn("截断"))
                .collect::<Vec<_>>();
            let backend = Arc::new(MockBackend::new(turns));
            let (result, events) = run_execute(
                backend.clone(),
                R::new(),
                text_config("s1", "", policy_all_deny()),
                None,
                deny_bridge(),
                vec![user_msg("写")],
            )
            .await;
            result.expect("budget-exhausted run must still end as completed, not hang");
            assert_eq!(
                backend.call_count.load(Ordering::SeqCst),
                (crate::run::MAX_TRUNCATION_CONTINUATIONS + 1) as usize,
                "one request per continuation plus the final truncated turn"
            );
            assert!(events
                .iter()
                .any(|e| matches!(&e.event, RunEvent::RunCompleted { .. })));
        }

        #[tokio::test]
        async fn tool_loop_executes_and_returns_final_text() {
            let log = Arc::new(Mutex::new(Vec::new()));
            let tool = EchoTool::ok("read_file", "文件内容", log.clone());
            let backend = Arc::new(MockBackend::new(vec![
                vec![tool_call_delta("t1", "read_file")],
                text_turn("搞定了"),
            ]));
            let registry = R::new().register(tool);

            let (result, events) = run_execute(
                backend,
                registry,
                text_config("s1", "", ToolPolicy::default()),
                None,
                deny_bridge(),
                vec![user_msg("读取")],
            )
            .await;

            let messages = result.expect("应成功");
            assert_eq!(
                messages.len(),
                4,
                "user → assistant(tool_use) → user(tool_result) → assistant(text)"
            );
            assert!(matches!(
                &messages[1].content[0],
                MessageContent::ToolUse { .. }
            ));
            match &messages[2].content[0] {
                MessageContent::ToolResult {
                    call_id,
                    content,
                    is_error,
                } => {
                    assert_eq!(call_id, "t1");
                    assert_eq!(content, "文件内容");
                    assert!(!*is_error);
                }
                other => panic!("预期 tool_result，实际: {other:?}"),
            }
            assert!(matches!(
                &messages[3].content[0],
                MessageContent::Text { text } if text == "搞定了"
            ));

            // The tool did execute
            assert_eq!(
                log.lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .len(),
                1
            );

            // Event order: started before completed, final RunCompleted
            assert_sequence_contiguous(&events);
            let started_idx = events
                .iter()
                .position(|e| matches!(&e.event, RunEvent::ToolCallStarted { tool_call_id, .. } if tool_call_id == "t1"))
                .expect("应有 ToolCallStarted");
            let completed_idx = events
                .iter()
                .position(|e| matches!(&e.event, RunEvent::ToolCallCompleted { tool_call_id, .. } if tool_call_id == "t1"))
                .expect("应有 ToolCallCompleted");
            assert!(started_idx < completed_idx);
            assert!(events.iter().any(|e| matches!(
                &e.event,
                RunEvent::RunCompleted { final_text } if final_text == "搞定了"
            )));
        }

        // ===== Dual view: model sees capped output, UI event carries the full raw text =====

        #[tokio::test]
        async fn tool_output_dual_view_truncates_for_model_keeps_raw_for_ui() {
            let long = "x".repeat(crate::run::MODEL_TOOL_OUTPUT_CAP + 500);
            let backend = Arc::new(MockBackend::new(vec![
                vec![tool_call_delta("t1", "read_file")],
                text_turn("done"),
            ]));
            let (result, events) = run_execute(
                backend,
                R::new().register(EchoTool::ok(
                    "read_file",
                    &long,
                    Arc::new(Mutex::new(vec![])),
                )),
                text_config("s1", "", ToolPolicy::default()),
                None,
                allow_bridge(),
                vec![user_msg("read")],
            )
            .await;
            let messages = result.expect("run ok");

            // Model view: capped content with the truncation notice
            match &messages[2].content[0] {
                MessageContent::ToolResult {
                    content,
                    is_error: false,
                    ..
                } => {
                    let total = content.chars().count();
                    assert!(
                        total < long.chars().count(),
                        "model view must be shorter than raw"
                    );
                    assert!(
                        content.contains("已截断") || content.contains("truncated"),
                        "model view should carry the truncation notice"
                    );
                }
                other => panic!("预期 tool_result，实际: {other:?}"),
            }

            // UI view: ToolCallCompleted carries the full raw output
            let completed = events
                .iter()
                .find_map(|e| match &e.event {
                    RunEvent::ToolCallCompleted {
                        raw_output,
                        tool_call_id,
                        ..
                    } if tool_call_id == "t1" => raw_output.clone(),
                    _ => None,
                })
                .expect("completed event should carry raw_output");
            assert_eq!(completed.chars().count(), long.chars().count());
            assert_eq!(completed, long);
        }

        #[tokio::test]
        async fn short_tool_output_has_no_raw_output_field() {
            let backend = Arc::new(MockBackend::new(vec![
                vec![tool_call_delta("t1", "read_file")],
                text_turn("done"),
            ]));
            let (_, events) = run_execute(
                backend,
                R::new().register(EchoTool::ok(
                    "read_file",
                    "短输出",
                    Arc::new(Mutex::new(vec![])),
                )),
                text_config("s1", "", ToolPolicy::default()),
                None,
                allow_bridge(),
                vec![user_msg("read")],
            )
            .await;
            let json = serde_json::to_string(&events).unwrap();
            assert!(
                !json.contains("raw_output"),
                "未截断的输出不应携带 raw_output 字段"
            );
        }

        // ===== 1.5 Plan wiring =====

        fn update_plan_call(id: &str, steps: serde_json::Value) -> Delta {
            Delta::ToolCalls {
                calls: vec![astra_model::ToolCall {
                    id: id.to_string(),
                    call_id: None,
                    name: "update_plan".into(),
                    arguments: serde_json::json!({ "steps": steps }),
                }],
            }
        }

        #[tokio::test]
        async fn plan_updates_are_emitted_on_update_plan_tool_call() {
            let tracker = std::sync::Arc::new(astra_tools::plan_tools::PlanTracker::new());
            let plan_tool = astra_tools::plan_tools::UpdatePlanTool::new(tracker.clone());
            let log = Arc::new(Mutex::new(Vec::new()));
            let registry = R::new().register(plan_tool).register(EchoTool::ok(
                "read_file",
                "内容",
                log.clone(),
            ));

            let backend = Arc::new(MockBackend::new(vec![
                vec![update_plan_call(
                    "t1",
                    serde_json::json!([
                        {"id": "s1", "title": "解析需求", "state": "in_progress"},
                        {"id": "s2", "title": "生成文档", "state": "pending"}
                    ]),
                )],
                vec![tool_call_delta("t2", "read_file")],
                vec![Delta::Text {
                    text: "完成".into(),
                }],
            ]));

            let mut config = text_config("s1", "", ToolPolicy::default());
            config.plan_tracker = Some(tracker.clone());

            let (result, events) = run_execute(
                backend,
                registry,
                config,
                None,
                allow_bridge(),
                vec![user_msg("做计划然后读文件")],
            )
            .await;
            result.expect("应成功");

            // read_file does not touch the tracker → exactly 1 PlanUpdated, with the right content
            let plans: Vec<&astra_events::Plan> = events
                .iter()
                .filter_map(|e| match &e.event {
                    RunEvent::PlanUpdated { plan } => Some(plan),
                    _ => None,
                })
                .collect();
            assert_eq!(plans.len(), 1, "只有 update_plan 触发广播");
            assert_eq!(plans[0].steps.len(), 2);
            assert_eq!(
                plans[0].state_of("s1"),
                Some(astra_events::PlanStepState::InProgress)
            );

            // plan_updated comes before the subsequent work tool's started (the user sees progress before the tool)
            let plan_idx = events
                .iter()
                .position(|e| matches!(&e.event, RunEvent::PlanUpdated { .. }))
                .unwrap();
            let work_started_idx = events
                .iter()
                .position(|e| matches!(&e.event, RunEvent::ToolCallStarted { tool_call_id, .. } if tool_call_id == "t2"))
                .unwrap();
            assert!(
                plan_idx < work_started_idx,
                "plan_updated 应先于后续工具的 tool_call_started"
            );

            assert_sequence_contiguous(&events);
            assert!(events
                .iter()
                .any(|e| matches!(&e.event, RunEvent::RunCompleted { .. })));
        }

        #[tokio::test]
        async fn plan_invalid_transition_returns_error_to_model_and_run_continues() {
            let tracker = std::sync::Arc::new(astra_tools::plan_tools::PlanTracker::new());
            let plan_tool = astra_tools::plan_tools::UpdatePlanTool::new(tracker.clone());
            let registry = R::new().register(plan_tool);

            let backend = Arc::new(MockBackend::new(vec![
                // First establish a legal state (new steps can only be pending/in_progress) and advance to completed
                vec![update_plan_call(
                    "t1",
                    serde_json::json!([{"id": "s1", "title": "A", "state": "in_progress"}]),
                )],
                vec![update_plan_call(
                    "t1b",
                    serde_json::json!([{"id": "s1", "title": "A", "state": "completed"}]),
                )],
                // completed → pending: rejected as forward-only
                vec![update_plan_call(
                    "t2",
                    serde_json::json!([{"id": "s1", "title": "A", "state": "pending"}]),
                )],
                vec![Delta::Text {
                    text: "收到，继续".into(),
                }],
            ]));

            let mut config = text_config("s1", "", ToolPolicy::default());
            config.plan_tracker = Some(tracker.clone());

            let (result, events) = run_execute(
                backend,
                registry,
                config,
                None,
                allow_bridge(),
                vec![user_msg("推进计划")],
            )
            .await;
            result.expect("工具错误不中断 Run");

            // The invalid transition comes back to the model as a tool error
            assert!(events.iter().any(|e| matches!(
                &e.event,
                RunEvent::ToolCallFailed { tool_name, error, .. }
                    if tool_name == "update_plan" && error.contains("forward-only")
            )));
            // Failed validations do not broadcast; the two legal submissions each produce one PlanUpdated
            assert_eq!(
                events
                    .iter()
                    .filter(|e| matches!(&e.event, RunEvent::PlanUpdated { .. }))
                    .count(),
                2
            );
            assert_eq!(tracker.version(), 2, "失败提交不递增版本");
            assert!(events
                .iter()
                .any(|e| matches!(&e.event, RunEvent::RunCompleted { .. })));
        }

        // ===== Skill v1 injection =====

        fn test_skill(id: &str, name: &str, required_tools: &[&str]) -> astra_skill::Skill {
            astra_skill::Skill {
                id: id.to_string(),
                version: "1".into(),
                name: name.to_string(),
                description: "测试技能描述".into(),
                instructions: "你是标书专家。先分析招标要求。".into(),
                triggers: vec![],
                required_tools: required_tools.iter().map(|s| s.to_string()).collect(),
                resources: vec![],
            }
        }

        // ===== Memory wiring (recall injection into the system prompt) =====

        /// Fake provider: records every (query, limit) pair and answers from a
        /// fixed script; `fail = true` turns every search into an error.
        struct FakeMemory {
            hits: Vec<String>,
            fail: bool,
            queries: std::sync::Mutex<Vec<(String, Option<crate::memory::MemoryScope>, usize)>>,
        }

        impl FakeMemory {
            fn new(hits: Vec<String>) -> Self {
                Self {
                    hits,
                    fail: false,
                    queries: std::sync::Mutex::new(Vec::new()),
                }
            }

            fn failing() -> Self {
                Self::new(Vec::new()).with_fail()
            }

            fn with_fail(mut self) -> Self {
                self.fail = true;
                self
            }

            fn queries(&self) -> Vec<(String, Option<crate::memory::MemoryScope>, usize)> {
                self.queries
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .clone()
            }
        }

        #[async_trait]
        impl crate::memory::MemoryProvider for FakeMemory {
            async fn store(
                &self,
                mut entry: crate::memory::MemoryEntry,
            ) -> Result<crate::memory::MemoryEntry> {
                entry.id = "stored".into();
                Ok(entry)
            }

            async fn search(
                &self,
                query: &str,
                scope: Option<crate::memory::MemoryScope>,
                limit: usize,
            ) -> Result<Vec<crate::memory::MemoryEntry>> {
                self.queries
                    .lock()
                    .unwrap()
                    .push((query.to_owned(), scope, limit));
                if self.fail {
                    return Err(Error::Storage("recall backend down".into()));
                }
                Ok(self
                    .hits
                    .iter()
                    .take(limit)
                    .map(|content| crate::memory::MemoryEntry {
                        id: format!("m-{}", content.len()),
                        scope: crate::memory::MemoryScope::User,
                        content: content.clone(),
                        created_at: 0,
                        metadata: serde_json::Map::new(),
                    })
                    .collect())
            }
        }

        #[tokio::test]
        async fn memory_hits_are_injected_into_system_prompt() {
            let backend = Arc::new(SystemCaptureBackend::new(vec![text_turn("好的")]));
            let mut config = text_config("s1", "你是通用助手", policy_all_deny());
            let memory = Arc::new(FakeMemory::new(vec![
                "用户偏好深色主题".to_string(),
                "项目使用 Tauri".to_string(),
            ]));
            config.memory = Some(memory.clone());

            let (result, _) = run_execute(
                backend.clone(),
                R::new(),
                config,
                None,
                deny_bridge(),
                vec![user_msg("帮我配一下主题")],
            )
            .await;
            result.expect("run ok");

            // Search keyed on the latest user input, scope-less, default limit.
            let queries = memory.queries();
            assert_eq!(queries.len(), 1);
            assert_eq!(queries[0].0, "帮我配一下主题");
            assert_eq!(queries[0].1, None);
            assert_eq!(queries[0].2, DEFAULT_MEMORY_RECALL_LIMIT);

            let systems = backend
                .systems
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .clone();
            assert!(!systems.is_empty());
            for system in &systems {
                assert!(system.starts_with("你是通用助手"), "原 system prompt 在前");
                assert!(system.contains("REMEMBERED CONTEXT"));
                assert!(system.contains("- 用户偏好深色主题"));
                assert!(system.contains("- 项目使用 Tauri"));
            }
        }

        #[tokio::test]
        async fn memory_recall_limit_is_respected() {
            let backend = Arc::new(SystemCaptureBackend::new(vec![text_turn("好的")]));
            let mut config = text_config("s1", "你是通用助手", policy_all_deny());
            let memory = Arc::new(FakeMemory::new(vec![
                "一".into(),
                "二".into(),
                "三".into(),
                "四".into(),
            ]));
            config.memory = Some(memory.clone());
            config.memory_recall_limit = 2;

            let (result, _) = run_execute(
                backend.clone(),
                R::new(),
                config,
                None,
                deny_bridge(),
                vec![user_msg("hi")],
            )
            .await;
            result.expect("run ok");

            assert_eq!(memory.queries()[0].2, 2);
            let systems = backend
                .systems
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .clone();
            for system in &systems {
                assert!(system.contains("- 一"));
                assert!(system.contains("- 二"));
                assert!(!system.contains("- 三"), "limit 2 → 只注入两条");
            }
        }

        #[tokio::test]
        async fn no_memory_hits_keep_prompt_byte_identical() {
            let backend = Arc::new(SystemCaptureBackend::new(vec![text_turn("好的")]));
            let mut config = text_config("s1", "你是通用助手", policy_all_deny());
            let expected = config.system_prompt.clone();
            config.memory = Some(Arc::new(FakeMemory::new(vec![])));

            let (result, _) = run_execute(
                backend.clone(),
                R::new(),
                config,
                None,
                deny_bridge(),
                vec![user_msg("hi")],
            )
            .await;
            result.expect("run ok");

            let systems = backend
                .systems
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .clone();
            assert!(!systems.is_empty());
            for system in &systems {
                assert_eq!(*system, expected, "无命中 → 不加 section，逐字节一致");
            }
        }

        #[tokio::test]
        async fn memory_recall_failure_degrades_to_no_memory() {
            let backend = Arc::new(SystemCaptureBackend::new(vec![text_turn("好的")]));
            let mut config = text_config("s1", "你是通用助手", policy_all_deny());
            let expected = config.system_prompt.clone();
            config.memory = Some(Arc::new(FakeMemory::failing()));

            let (result, _) = run_execute(
                backend.clone(),
                R::new(),
                config,
                None,
                deny_bridge(),
                vec![user_msg("hi")],
            )
            .await;
            // Degrade path: the Run completes normally without memory.
            result.expect("run ok despite recall failure");

            let systems = backend
                .systems
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .clone();
            for system in &systems {
                assert_eq!(*system, expected, "recall 失败 → 降级无记忆");
            }
        }

        #[tokio::test]
        async fn skill_and_memory_sections_coexist_in_order() {
            let backend = Arc::new(SystemCaptureBackend::new(vec![text_turn("好的")]));
            let mut config = text_config("s1", "你是通用助手", policy_all_deny());
            config.active_skill = Some(test_skill("bid-writer", "投标文件助手", &[]));
            config.memory = Some(Arc::new(FakeMemory::new(vec![
                "用户偏好深色主题".to_string()
            ])));

            let (result, _) = run_execute(
                backend.clone(),
                R::new(),
                config,
                None,
                deny_bridge(),
                vec![user_msg("写标书")],
            )
            .await;
            result.expect("run ok");

            let systems = backend
                .systems
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .clone();
            for system in &systems {
                let skill = system.find("ACTIVE SKILL").expect("skill section");
                let memory = system.find("REMEMBERED CONTEXT").expect("memory section");
                assert!(skill < memory, "skill 在前，memory 追加在后");
            }
        }

        // ===== Skill v1 injection =====

        #[tokio::test]
        async fn active_skill_is_appended_to_system_prompt() {
            let backend = Arc::new(SystemCaptureBackend::new(vec![text_turn("好的")]));
            let mut config = text_config("s1", "你是通用助手", policy_all_deny());
            config.active_skill = Some(test_skill("bid-writer", "投标文件助手", &[]));

            let (result, _) = run_execute(
                backend.clone(),
                R::new(),
                config,
                None,
                deny_bridge(),
                vec![user_msg("写标书")],
            )
            .await;
            result.expect("run ok");

            let systems = backend
                .systems
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .clone();
            assert!(!systems.is_empty());
            for system in &systems {
                assert!(system.starts_with("你是通用助手"), "原 system prompt 在前");
                assert!(system.contains("ACTIVE SKILL: 投标文件助手"));
                assert!(system.contains("你是标书专家。先分析招标要求。"));
            }
        }

        #[tokio::test]
        async fn skill_with_missing_tools_is_not_activated() {
            let backend = Arc::new(SystemCaptureBackend::new(vec![text_turn("好的")]));
            let mut config = text_config("s1", "你是通用助手", policy_all_deny());
            config.active_skill = Some(test_skill("pdf-only", "PDF 技能", &["pdf_reader"]));
            let expected = config.system_prompt.clone();

            let (result, _) = run_execute(
                backend.clone(),
                R::new(), // empty registry: pdf_reader not registered
                config,
                None,
                deny_bridge(),
                vec![user_msg("hi")],
            )
            .await;
            result.expect("run ok");

            let systems = backend
                .systems
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .clone();
            assert!(!systems.is_empty());
            for system in &systems {
                assert_eq!(
                    *system, expected,
                    "依赖不满足 → 本次 Run 无技能，逐字节一致"
                );
            }
        }

        #[tokio::test]
        async fn skill_with_all_requirements_met_is_activated() {
            let log = Arc::new(Mutex::new(Vec::new()));
            let tool = EchoTool::ok("read_file", "内容", log);
            let backend = Arc::new(SystemCaptureBackend::new(vec![text_turn("好的")]));
            let mut config = text_config("s1", "", policy_all_deny());
            config.active_skill = Some(test_skill("r", "R", &["read_file"]));

            let (result, _) = run_execute(
                backend.clone(),
                R::new().register(tool),
                config,
                None,
                deny_bridge(),
                vec![user_msg("hi")],
            )
            .await;
            result.expect("run ok");

            let systems = backend
                .systems
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .clone();
            assert!(
                systems.iter().all(|s| s.contains("ACTIVE SKILL: R")),
                "依赖齐全 → 技能激活"
            );
        }

        #[tokio::test]
        async fn skill_e2e_load_resolve_inject() {
            // Capability closure: real directory → SkillRegistry::load →
            // resolve(keyword) → RunConfig.active_skill → system prompt
            let dir = std::env::temp_dir()
                .join(format!("astra-runtime-skill-e2e-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            let skill_dir = dir.join("bid-writer");
            std::fs::create_dir_all(&skill_dir).unwrap();
            std::fs::write(
                skill_dir.join("SKILL.md"),
                "---\nname: 投标文件助手\ndescription: 自动生成投标文件\n---\n\n你是标书专家。先分析招标要求。",
            )
            .unwrap();
            std::fs::write(
                skill_dir.join("skill.yaml"),
                "id: bid-writer\nversion: \"1\"\ntriggers:\n  keywords:\n    - 招标\n    - 投标\nrequirements:\n  tools:\n    - read_file\n",
            )
            .unwrap();

            let out = astra_skill::SkillRegistry::load(&dir);
            assert!(out.warnings.is_empty(), "warnings: {:?}", out.warnings);
            let hit = out
                .registry
                .resolve("帮我制作一个投标文件")
                .expect("关键词应命中")
                .clone();

            let log = Arc::new(Mutex::new(Vec::new()));
            let tool = EchoTool::ok("read_file", "内容", log);
            let backend = Arc::new(SystemCaptureBackend::new(vec![text_turn("好的")]));
            let mut config = text_config("s1", "你是通用助手", ToolPolicy::default());
            config.active_skill = Some(hit);

            let (result, _) = run_execute(
                backend.clone(),
                R::new().register(tool),
                config,
                None,
                deny_bridge(),
                vec![user_msg("帮我制作一个投标文件")],
            )
            .await;
            result.expect("run ok");

            let systems = backend
                .systems
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .clone();
            assert!(!systems.is_empty());
            for system in &systems {
                assert!(system.starts_with("你是通用助手"));
                assert!(system.contains("ACTIVE SKILL: 投标文件助手"));
                assert!(system.contains("你是标书专家。先分析招标要求。"));
            }

            // No-hit input → resolve returns None, the caller does not set active_skill
            assert!(out.registry.resolve("今天天气怎么样").is_none());
            std::fs::remove_dir_all(&dir).unwrap();
        }

        // ===== G-2: panic isolation + bad-args path =====

        #[tokio::test]
        async fn tool_panic_is_isolated_and_error_returned_to_model() {
            // bomb is not in the default whitelist; it needs an explicit allow to reach the panic point
            let policy = ToolPolicy {
                allowed_readonly: vec!["bomb".into()],
                confirm_tools: vec![],
            };
            let backend = Arc::new(MockBackend::new(vec![
                vec![tool_call_delta("t1", "bomb")],
                text_turn("已处理错误，继续"),
            ]));
            let registry = R::new().register(PanicTool::new("bomb"));

            let (result, events) = run_execute(
                backend,
                registry,
                text_config("s1", "", policy),
                None,
                deny_bridge(),
                vec![user_msg("触发 panic")],
            )
            .await;

            // The Run is not punched through: the second turn completes normally
            let messages = result.expect("panic 不应击穿 Run");
            assert!(events.iter().any(|e| matches!(
                &e.event,
                RunEvent::ToolCallFailed { tool_name, error, .. }
                    if tool_name == "bomb" && error.contains("boom: bomb")
            )));
            assert!(events
                .iter()
                .any(|e| matches!(&e.event, RunEvent::RunCompleted { .. })));

            // The panic message goes back to the model as a tool error (the last tool result is_error)
            let tool_result = messages
                .iter()
                .find_map(|m| match &m.content[0] {
                    MessageContent::ToolResult {
                        content, is_error, ..
                    } if *is_error => Some(content.clone()),
                    _ => None,
                })
                .expect("应有 is_error 工具结果");
            assert!(tool_result.contains("boom: bomb"), "{tool_result}");
        }

        /// The schema does not constrain the inner structure (no required): bad
        /// arguments reach the tool interior, where the tool must fail gracefully
        /// instead of panicking (G-2 bad-JSON path)
        struct LooseSchemaTool;

        #[async_trait]
        impl astra_tools::tool::AgentTool for LooseSchemaTool {
            fn name(&self) -> &str {
                "read_file"
            }
            fn description(&self) -> &str {
                "宽松 schema 测试工具"
            }
            fn parameters_schema(&self) -> serde_json::Value {
                serde_json::json!({
                    "type": "object",
                    "properties": { "path": { "type": "string" } }
                }) // no required: type errors/missing args both pass schema validation
            }
            fn category(&self) -> astra_tools::ToolCategory {
                astra_tools::ToolCategory::Filesystem
            }
            fn risk(&self) -> astra_tools::ToolRisk {
                astra_tools::ToolRisk::Low
            }
            async fn call(
                &self,
                args: serde_json::Value,
                _ctx: &ToolContext,
            ) -> astra_error::Result<astra_tools::tool::ToolOutput> {
                // A real tool's internal defense: bad args → Err back to the model, no panic
                let path = args
                    .get("path")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| astra_error::Error::tool("read_file", "缺少 path 参数"))?;
                Ok(astra_tools::tool::ToolOutput::from(format!("内容 {path}")))
            }
        }

        #[tokio::test]
        async fn tool_bad_json_args_fail_but_run_continues() {
            // Bad JSON reaches the tool directly: validate_args only checks required presence,
            // {"path":123} (type error) passes schema validation into the tool interior,
            // the tool returns Err → error back to the model → Run continues (no crash)
            let bad_call = Delta::ToolCalls {
                calls: vec![ToolCall {
                    id: "t1".into(),
                    call_id: None,
                    name: "read_file".into(),
                    arguments: serde_json::json!({ "path": 123 }),
                }],
            };
            let backend = Arc::new(MockBackend::new(vec![
                vec![bad_call],
                text_turn("已处理坏参数，继续"),
            ]));
            let registry = R::new().register(LooseSchemaTool);

            let (result, events) = run_execute(
                backend,
                registry,
                text_config("s1", "", ToolPolicy::default()),
                None,
                deny_bridge(),
                vec![user_msg("读取")],
            )
            .await;

            let messages = result.expect("坏参数不应击穿 Run");
            assert!(events.iter().any(|e| matches!(
                &e.event,
                RunEvent::ToolCallFailed { tool_name, error, .. }
                    if tool_name == "read_file" && error.contains("缺少 path 参数")
            )));
            assert!(events
                .iter()
                .any(|e| matches!(&e.event, RunEvent::RunCompleted { .. })));

            let tool_result = messages
                .iter()
                .find_map(|m| match &m.content[0] {
                    MessageContent::ToolResult {
                        content, is_error, ..
                    } if *is_error => Some(content.clone()),
                    _ => None,
                })
                .expect("应有 is_error 工具结果");
            assert!(tool_result.contains("缺少 path 参数"), "{tool_result}");
        }

        // ===== 1.6 ModelCapability guard =====

        /// Backend with default capability declaration (tool_call=false): a counter verifies it is never called
        struct NoToolBackend {
            calls: std::sync::atomic::AtomicUsize,
        }

        #[async_trait]
        impl ModelBackend for NoToolBackend {
            async fn stream_completion(&self, _req: ModelRequest) -> Result<DeltaStream> {
                self.calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                Ok(Box::pin(futures::stream::empty::<Result<Delta>>()))
            }
        }

        #[tokio::test]
        async fn run_rejects_tools_when_backend_lacks_tool_call_capability() {
            let log = Arc::new(Mutex::new(Vec::new()));
            let registry = R::new().register(EchoTool::ok("read_file", "x", log));
            let backend = Arc::new(NoToolBackend {
                calls: std::sync::atomic::AtomicUsize::new(0),
            });

            let (tx, mut rx) = tokio::sync::mpsc::channel(4096);
            let result = execute(
                backend.clone(),
                registry,
                text_config("s1", "", ToolPolicy::default()),
                None,
                allow_bridge(),
                vec![user_msg("读文件")],
                tx,
                tokio_util::sync::CancellationToken::new(),
            )
            .await;

            assert!(result.is_err(), "无 tool_call 能力应拒绝启动");
            assert_eq!(
                backend.calls.load(std::sync::atomic::Ordering::SeqCst),
                0,
                "守卫应快速失败，不发起模型请求"
            );
            let mut events = Vec::new();
            while let Some(env) = rx.recv().await {
                events.push(env);
            }
            assert!(
                events.iter().any(|e| matches!(&e.event, RunEvent::RunFailed { error } if error.contains("does not support tool calling"))),
                "应有 RunFailed 事件且错误可读"
            );
        }

        #[tokio::test]
        async fn unregistered_tool_fails_but_run_continues() {
            let backend = Arc::new(MockBackend::new(vec![
                vec![tool_call_delta("t1", "不存在工具")],
                text_turn("收到错误"),
            ]));
            let registry = R::new(); // empty: no call is registered

            let (result, events) = run_execute(
                backend,
                registry,
                text_config("s1", "", policy_all_deny()),
                None,
                deny_bridge(),
                vec![user_msg("调用")],
            )
            .await;

            let messages = result.expect("Run 不应中断");
            assert_eq!(messages.len(), 4);
            match &messages[2].content[0] {
                MessageContent::ToolResult {
                    is_error, content, ..
                } => {
                    assert!(*is_error);
                    assert!(content.contains("Unregistered tool"));
                }
                other => panic!("预期 tool_result，实际: {other:?}"),
            }
            assert!(events.iter().any(|e| matches!(
                &e.event,
                RunEvent::ToolCallFailed { tool_name, .. } if tool_name == "不存在工具"
            )));
        }

        #[tokio::test]
        async fn tool_error_is_returned_to_model_not_abort_run() {
            let log = Arc::new(Mutex::new(Vec::new()));
            let tool = EchoTool::failing("read_file", "磁盘故障", log.clone());
            let backend = Arc::new(MockBackend::new(vec![
                vec![tool_call_delta("t1", "read_file")],
                text_turn("已处理错误"),
            ]));

            let (result, events) = run_execute(
                backend,
                R::new().register(tool),
                text_config("s1", "", ToolPolicy::default()),
                None,
                deny_bridge(),
                vec![user_msg("读取")],
            )
            .await;

            assert!(result.is_ok(), "工具失败不中断 Run");
            let messages = result.unwrap();
            match &messages[2].content[0] {
                MessageContent::ToolResult {
                    content, is_error, ..
                } => {
                    assert!(*is_error);
                    assert!(content.contains("磁盘故障"), "错误文本应回传模型");
                }
                other => panic!("预期 tool_result，实际: {other:?}"),
            }
            assert!(events.iter().any(|e| matches!(
                &e.event,
                RunEvent::ToolCallFailed { error, .. } if error.contains("磁盘故障")
            )));
        }

        #[tokio::test]
        async fn deny_policy_blocks_execution_without_confirm() {
            let log = Arc::new(Mutex::new(Vec::new()));
            let tool = EchoTool::ok("write_file", "不应执行", log.clone());
            let backend = Arc::new(MockBackend::new(vec![
                vec![tool_call_delta("t1", "write_file")],
                text_turn("好"),
            ]));

            let (result, events) = run_execute(
                backend,
                R::new().register(tool),
                text_config("s1", "", policy_all_deny()),
                None,
                deny_bridge(),
                vec![user_msg("写")],
            )
            .await;

            assert!(result.is_ok());
            // The tool never executed
            assert!(
                log.lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .is_empty(),
                "Deny 策略下不应执行"
            );
            // The failure event carries the policy-denial copy, and no PermissionRequested was emitted
            assert!(events.iter().any(|e| matches!(
                &e.event,
                RunEvent::ToolCallFailed { error, .. } if error.contains("denied by the safety policy")
            )));
            assert!(!events
                .iter()
                .any(|e| matches!(&e.event, RunEvent::PermissionRequested { .. })));
        }

        #[tokio::test]
        async fn confirm_allow_executes_tool() {
            let log = Arc::new(Mutex::new(Vec::new()));
            let tool = EchoTool::ok("write_file", "已写入", log.clone());
            let backend = Arc::new(MockBackend::new(vec![
                vec![tool_call_delta("t1", "write_file")],
                text_turn("完成"),
            ]));

            let (result, events) = run_execute(
                backend,
                R::new().register(tool),
                text_config("s1", "", ToolPolicy::default()), // write_file = Confirm
                None,
                allow_bridge(),
                vec![user_msg("写")],
            )
            .await;

            assert!(result.is_ok());
            assert_eq!(
                log.lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .len(),
                1,
                "批准后应执行"
            );
            // The confirmation flow events are complete: requested → decided(allow) → completed
            let requested_idx = events
                .iter()
                .position(|e| matches!(&e.event, RunEvent::PermissionRequested { tool_call_id, .. } if tool_call_id == "t1"))
                .expect("应有 PermissionRequested");
            let decided_idx = events
                .iter()
                .position(|e| {
                    matches!(
                        &e.event,
                        RunEvent::PermissionDecided {
                            decision: Decision::Allow,
                            ..
                        }
                    )
                })
                .expect("应有 PermissionDecided(Allow)");
            let completed_idx = events
                .iter()
                .position(|e| matches!(&e.event, RunEvent::ToolCallCompleted { tool_call_id, .. } if tool_call_id == "t1"))
                .expect("应有 ToolCallCompleted");
            assert!(requested_idx < decided_idx && decided_idx < completed_idx);
        }

        #[tokio::test]
        async fn confirm_deny_blocks_execution() {
            let log = Arc::new(Mutex::new(Vec::new()));
            let tool = EchoTool::ok("write_file", "不应执行", log.clone());
            let backend = Arc::new(MockBackend::new(vec![
                vec![tool_call_delta("t1", "write_file")],
                text_turn("好"),
            ]));

            let (result, events) = run_execute(
                backend,
                R::new().register(tool),
                text_config("s1", "", ToolPolicy::default()),
                None,
                deny_bridge(),
                vec![user_msg("写")],
            )
            .await;

            assert!(result.is_ok());
            assert!(
                log.lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .is_empty(),
                "用户拒绝后不应执行"
            );
            assert!(events.iter().any(|e| matches!(
                &e.event,
                RunEvent::ToolCallFailed { error, .. } if error.contains("user denied authorization")
            )));
            assert!(events.iter().any(|e| matches!(
                &e.event,
                RunEvent::PermissionDecided {
                    decision: Decision::Deny,
                    ..
                }
            )));
        }

        #[tokio::test]
        async fn cancelled_before_start_never_calls_backend() {
            let backend = Arc::new(MockBackend::new(vec![text_turn("不应到达")]));
            let token = tokio_util::sync::CancellationToken::new();
            token.cancel();

            let (result, events) = run_execute_with_cancel(
                backend,
                R::new(),
                text_config("s1", "", policy_all_deny()),
                None,
                deny_bridge(),
                vec![user_msg("你好")],
                token,
            )
            .await;

            assert!(matches!(result, Err(Error::Cancelled)));
            assert!(
                events
                    .iter()
                    .any(|e| matches!(&e.event, RunEvent::RunCancelled)),
                "应有 RunCancelled 事件"
            );
        }

        #[tokio::test]
        async fn cancel_mid_stream_stops_and_emits_event() {
            let backend: Arc<dyn ModelBackend> = Arc::new(HangingBackend);
            let token = tokio_util::sync::CancellationToken::new();
            let config = text_config("s1", "", policy_all_deny());
            let messages = vec![user_msg("写长文")];

            let (tx, mut rx) = mpsc::channel(1024);
            let runner = tokio::spawn(execute(
                backend,
                R::new(),
                config,
                None,
                deny_bridge(),
                messages,
                tx,
                token.clone(),
            ));

            // Wait for the first delta event (HangingBackend emits 1 text delta then hangs)
            wait_until(
                || {
                    rx.try_recv()
                        .ok()
                        .map(|e| matches!(e.event, RunEvent::MessageDelta { .. }))
                        .unwrap_or(false)
                },
                "等待首个文本增量",
            )
            .await;
            token.cancel();

            let result = runner.await.unwrap();
            assert!(matches!(result, Err(Error::Cancelled)));
            // Drain remaining events to confirm RunCancelled
            let mut cancelled = false;
            while let Some(e) = rx.recv().await {
                if matches!(e.event, RunEvent::RunCancelled) {
                    cancelled = true;
                }
            }
            assert!(cancelled, "取消后应有 RunCancelled 终态事件");
        }

        #[tokio::test]
        async fn budget_exceeded_after_max_turns() {
            // Every turn returns a tool call → MaxTurnsExceeded after max_turns (explicit config, not the default)
            let log = Arc::new(Mutex::new(Vec::new()));
            let tool = EchoTool::ok("read_file", "ok", log.clone());
            let turn = vec![tool_call_delta("t", "read_file")];
            let backend = Arc::new(MockBackend::new(vec![turn; 30]));

            let mut cfg = text_config("s1", "", ToolPolicy::default());
            cfg.max_turns = 20;

            let (result, events) = run_execute(
                backend,
                R::new().register(tool),
                cfg,
                None,
                deny_bridge(),
                vec![user_msg("循环")],
            )
            .await;

            match &result {
                Err(Error::MaxTurnsExceeded { max_turns }) => {
                    assert_eq!(*max_turns, 20);
                }
                other => panic!("预期 MaxTurnsExceeded，实际: {other:?}"),
            }
            assert_eq!(
                log.lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .len(),
                20,
                "应恰好跑满 max_turns 轮"
            );
            assert!(events
                .iter()
                .any(|e| matches!(&e.event, RunEvent::RunFailed { .. })));
        }

        #[tokio::test]
        async fn envelopes_carry_session_and_run_ids() {
            let backend = Arc::new(MockBackend::new(vec![text_turn("ok")]));
            let (result, events) = run_execute(
                backend,
                R::new(),
                text_config("sess-x", "", policy_all_deny()),
                None,
                deny_bridge(),
                vec![user_msg("hi")],
            )
            .await;
            assert!(result.is_ok());
            for env in &events {
                assert_eq!(env.session_id, "sess-x");
                assert!(
                    env.run_id.starts_with("run_"),
                    "run_id 形如 run_*: {}",
                    env.run_id
                );
            }
            // run_id is consistent within one Run
            let run_ids: std::collections::HashSet<_> =
                events.iter().map(|e| e.run_id.clone()).collect();
            assert_eq!(run_ids.len(), 1);
        }

        // ===== Image budget acceptance (MULTIMODAL.md §4/D8) =====

        /// Stub tool returning `images` inline pixel.png images.
        struct ImageTool {
            images: usize,
        }

        #[async_trait]
        impl AgentTool for ImageTool {
            fn name(&self) -> &str {
                "img_tool"
            }
            fn category(&self) -> astra_tools::manifest::ToolCategory {
                astra_tools::manifest::ToolCategory::Shell
            }
            fn risk(&self) -> astra_tools::manifest::ToolRisk {
                astra_tools::manifest::ToolRisk::Low
            }
            fn description(&self) -> &str {
                "test tool returning inline images"
            }
            fn parameters_schema(&self) -> serde_json::Value {
                serde_json::json!({ "type": "object" })
            }
            async fn call(
                &self,
                _args: serde_json::Value,
                _ctx: &ToolContext,
            ) -> Result<ToolOutput> {
                let pixel = astra_model::ImageContent::from_png(
                    include_bytes!("../../../tests/fixtures/pixel.png"),
                    1,
                    1,
                )
                .unwrap();
                Ok(ToolOutput {
                    content: "images ready".into(),
                    artifacts: vec![],
                    images: vec![pixel; self.images],
                })
            }
        }

        /// MockBackend with vision declared (image tests need it).
        struct VisionBackend(MockBackend);

        #[async_trait]
        impl ModelBackend for VisionBackend {
            fn capabilities(&self) -> astra_model::ModelCapability {
                astra_model::ModelCapability {
                    tool_call: true,
                    vision: true,
                    ..Default::default()
                }
            }
            async fn stream_completion(&self, req: ModelRequest) -> Result<DeltaStream> {
                self.0.stream_completion(req).await
            }
        }

        fn user_images_msg(text: &str, images: usize) -> ChatMessage {
            let pixel = astra_model::ImageContent::from_png(
                include_bytes!("../../../tests/fixtures/pixel.png"),
                1,
                1,
            )
            .unwrap();
            ChatMessage {
                role: Role::User,
                content: std::iter::once(MessageContent::text(text))
                    .chain((0..images).map(|_| MessageContent::Image {
                        image: pixel.clone(),
                    }))
                    .collect(),
            }
        }

        fn tool_image_count(messages: &[ChatMessage]) -> usize {
            messages
                .iter()
                .map(|m| {
                    m.content
                        .iter()
                        .filter(|p| matches!(p, MessageContent::ToolImage { .. }))
                        .count()
                })
                .sum()
        }

        fn image_policy() -> ToolPolicy {
            let mut policy = ToolPolicy::default();
            policy.allowed_readonly.push("img_tool".into());
            policy
        }

        #[tokio::test]
        async fn overbudget_tool_images_never_fail_the_tool_and_stay_reported() {
            // User already carries 4 images (whole budget): the tool's images
            // are not attached, the tool result stays successful, and the text
            // reports the rejection explicitly. Artifacts are unaffected.
            let backend = Arc::new(VisionBackend(MockBackend::new(vec![
                vec![tool_call_delta("t1", "img_tool")],
                text_turn("收到"),
            ])));
            let (result, events) = run_execute(
                backend,
                R::new().register(ImageTool { images: 4 }),
                text_config("s1", "", image_policy()),
                None,
                allow_bridge(),
                vec![user_images_msg("看看这些", 4)],
            )
            .await;

            let messages =
                result.expect("run must succeed: over-budget inline must not fail the tool");
            let tool_message = &messages[2];
            let attached = tool_message
                .content
                .iter()
                .filter(|p| matches!(p, MessageContent::ToolImage { .. }))
                .count();
            assert_eq!(attached, 0, "nothing fits the budget; nothing attached");
            let notice = tool_message
                .content
                .iter()
                .find_map(|p| match p {
                    MessageContent::ToolResult { content, .. } => Some(content.clone()),
                    _ => None,
                })
                .expect("tool result present");
            assert!(
                notice.contains("not attached to this reply"),
                "explicit rejection notice: {notice}"
            );
            assert!(notice.contains("user-provided images keep priority"));
            // The turn completes normally with a final answer.
            assert!(events.iter().any(|e| matches!(
                &e.event,
                RunEvent::ToolCallCompleted { tool_name, .. } if tool_name == "img_tool"
            )));
            assert!(!events
                .iter()
                .any(|e| matches!(&e.event, RunEvent::ToolCallFailed { .. })));
        }

        #[tokio::test]
        async fn fresh_on_demand_images_enter_context_despite_full_history_budget() {
            // Turn 1 attaches 4 images. Turn 2's on-demand tool call returns 4
            // more: history keeps every persisted ToolImage (R7), while each
            // request view stays within budget — the oldest history images
            // yield in the view only (select_image_view), never in storage.
            let backend = Arc::new(VisionBackend(MockBackend::new(vec![
                vec![tool_call_delta("t1", "img_tool")],
                vec![tool_call_delta("t2", "img_tool")],
                text_turn("按需加载完成"),
            ])));
            let (result, events) = run_execute(
                backend,
                R::new().register(ImageTool { images: 4 }),
                text_config("s1", "", image_policy()),
                None,
                allow_bridge(),
                vec![user_msg("生成")],
            )
            .await;

            let messages = result.expect("run succeeds");
            assert_eq!(
                tool_image_count(&messages),
                8,
                "history keeps every persisted ToolImage (4 + 4 on demand)"
            );
            assert!(events
                .iter()
                .all(|e| !matches!(&e.event, RunEvent::ToolCallFailed { .. })));
        }

        #[tokio::test]
        async fn tool_images_within_budget_are_attached_and_persisted() {
            // Happy path: 2 images fit → both attached to the tool result
            // message and persisted as first-class chat content.
            let backend = Arc::new(VisionBackend(MockBackend::new(vec![
                vec![tool_call_delta("t1", "img_tool")],
                text_turn("完成"),
            ])));
            let (result, events) = run_execute(
                backend,
                R::new().register(ImageTool { images: 2 }),
                text_config("s1", "", image_policy()),
                None,
                allow_bridge(),
                vec![user_msg("生成两张")],
            )
            .await;

            let messages = result.expect("run succeeds");
            let attached = messages[2]
                .content
                .iter()
                .filter(|p| matches!(p, MessageContent::ToolImage { .. }))
                .count();
            assert_eq!(attached, 2, "both images attached");
            assert!(events.iter().any(|e| matches!(
                &e.event,
                RunEvent::ToolCallCompleted { tool_name, .. } if tool_name == "img_tool"
            )));
        }

        #[tokio::test]
        async fn multiple_tool_calls_in_one_turn_execute_sequentially() {
            let log = Arc::new(Mutex::new(Vec::new()));
            let tool = EchoTool::ok("read_file", "ok", log.clone());
            let backend = Arc::new(MockBackend::new(vec![
                vec![
                    tool_call_delta("t1", "read_file"),
                    tool_call_delta("t2", "read_file"),
                ],
                text_turn("都完成了"),
            ]));

            let (result, events) = run_execute(
                backend,
                R::new().register(tool),
                text_config("s1", "", ToolPolicy::default()),
                None,
                deny_bridge(),
                vec![user_msg("两次读取")],
            )
            .await;

            let messages = result.expect("应成功");
            // assistant(2 tool_use) → user(result t1) → user(result t2) → assistant(text)
            assert_eq!(messages.len(), 5);
            assert_eq!(
                messages[1].content.len(),
                2,
                "两个 tool_use 同属一条助手消息"
            );
            match &messages[2].content[0] {
                MessageContent::ToolResult { call_id, .. } => assert_eq!(call_id, "t1"),
                other => panic!("预期 tool_result，实际: {other:?}"),
            }
            match &messages[3].content[0] {
                MessageContent::ToolResult { call_id, .. } => assert_eq!(call_id, "t2"),
                other => panic!("预期 tool_result，实际: {other:?}"),
            }
            assert_eq!(
                log.lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .len(),
                2
            );
            // Both started events exist
            let started: Vec<_> = events
                .iter()
                .filter_map(|e| match &e.event {
                    RunEvent::ToolCallStarted { tool_call_id, .. } => Some(tool_call_id.clone()),
                    _ => None,
                })
                .collect();
            assert_eq!(started, vec!["t1".to_string(), "t2".to_string()]);
        }

        #[tokio::test]
        async fn assistant_turn_text_before_tool_use_is_preserved() {
            // The model speaks first, then calls a tool: the text block and tool_use share the assistant message
            let log = Arc::new(Mutex::new(Vec::new()));
            let tool = EchoTool::ok("read_file", "ok", log.clone());
            let backend = Arc::new(MockBackend::new(vec![
                vec![
                    Delta::Text {
                        text: "让我先看看文件".into(),
                    },
                    tool_call_delta("t1", "read_file"),
                ],
                text_turn("完成"),
            ]));

            let (result, _) = run_execute(
                backend,
                R::new().register(tool),
                text_config("s1", "", ToolPolicy::default()),
                None,
                deny_bridge(),
                vec![user_msg("读")],
            )
            .await;

            let messages = result.expect("应成功");
            assert_eq!(messages[1].content.len(), 2);
            assert!(
                matches!(&messages[1].content[0], MessageContent::Text { text } if text == "让我先看看文件")
            );
            assert!(matches!(
                &messages[1].content[1],
                MessageContent::ToolUse { .. }
            ));
        }

        #[tokio::test]
        async fn backend_error_propagates_as_run_failed() {
            struct FailingBackend;
            #[async_trait]
            impl ModelBackend for FailingBackend {
                async fn stream_completion(
                    &self,
                    _req: ModelRequest,
                ) -> astra_error::Result<DeltaStream> {
                    Err(Error::Model("网关 502".into()))
                }
            }

            let (result, events) = run_execute(
                Arc::new(FailingBackend),
                R::new(),
                text_config("s1", "", policy_all_deny()),
                None,
                deny_bridge(),
                vec![user_msg("hi")],
            )
            .await;

            match &result {
                Err(Error::Model(m)) => assert!(m.contains("502")),
                other => panic!("预期 Model 错误，实际: {other:?}"),
            }
            assert!(events.iter().any(|e| matches!(
                &e.event,
                RunEvent::RunFailed { error } if error.contains("502")
            )));
        }

        #[tokio::test]
        async fn mid_stream_error_yields_run_failed() {
            struct ErrMidStream;
            #[async_trait]
            impl ModelBackend for ErrMidStream {
                async fn stream_completion(
                    &self,
                    _req: ModelRequest,
                ) -> astra_error::Result<DeltaStream> {
                    let stream = futures::stream::iter(vec![
                        Ok(Delta::Text {
                            text: "开头".into(),
                        }),
                        Err(Error::Model("流中断".into())),
                    ]);
                    Ok(Box::pin(stream))
                }
            }

            let (result, events) = run_execute(
                Arc::new(ErrMidStream),
                R::new(),
                text_config("s1", "", policy_all_deny()),
                None,
                deny_bridge(),
                vec![user_msg("hi")],
            )
            .await;

            match &result {
                Err(Error::Model(m)) => assert!(m.contains("流中断"), "实际错误: {m}"),
                other => panic!("期望 Err(Error::Model(\"流中断\"))，实际为 {other:?}"),
            }
            assert!(events
                .iter()
                .any(|e| matches!(&e.event, RunEvent::RunFailed { .. })));
        }

        // ===== usage_updated (Feature: usage event) =====

        #[tokio::test]
        async fn usage_event_emitted_when_backend_reports_usage() {
            let usage = astra_model::TokenUsage {
                prompt_tokens: Some(100),
                completion_tokens: Some(20),
                total_tokens: Some(120),
                ..Default::default()
            };
            let backend = Arc::new(MockBackend::new(vec![vec![
                Delta::Usage { usage },
                Delta::Text {
                    text: "你好".into(),
                },
            ]]));
            let mut config = text_config("s1", "", policy_all_deny());
            config.auto_compact_tokens = Some(60_000);

            let (_result, events) = run_execute(
                backend,
                R::new(),
                config,
                None,
                deny_bridge(),
                vec![user_msg("hi")],
            )
            .await;

            let env = events
                .iter()
                .find(|e| matches!(e.event, RunEvent::UsageUpdated { .. }))
                .expect("后端回传 usage 时必须发出 usage_updated");
            // JSON shape (consumer contract): usage data passed through as-is + max_tokens = budget
            let v = serde_json::to_value(env).unwrap();
            assert_eq!(v["type"], "usage_updated");
            assert_eq!(v["input_tokens"], 100);
            assert_eq!(v["output_tokens"], 20);
            assert_eq!(v["total_tokens"], 120);
            assert_eq!(v["max_tokens"], 60_000);
        }

        #[tokio::test]
        async fn no_usage_event_when_backend_reports_none() {
            // The gateway did not report usage (include_usage unsupported/ignored) → no event emitted
            let backend = Arc::new(MockBackend::new(vec![text_turn("你好")]));
            let (_result, events) = run_execute(
                backend,
                R::new(),
                text_config("s1", "", policy_all_deny()),
                None,
                deny_bridge(),
                vec![user_msg("hi")],
            )
            .await;
            assert!(
                !events
                    .iter()
                    .any(|e| matches!(e.event, RunEvent::UsageUpdated { .. })),
                "无 usage 时不得发事件（不估算不补齐）"
            );
        }

        #[tokio::test]
        async fn usage_event_carries_each_turn_of_tool_loop() {
            // Tool loop: each model request that yields usage emits one event (two turns → two events)
            let usage = |out: u64| astra_model::TokenUsage {
                prompt_tokens: Some(10),
                completion_tokens: Some(out),
                total_tokens: Some(10 + out),
                ..Default::default()
            };
            let backend = Arc::new(MockBackend::new(vec![
                vec![
                    tool_call_delta("t1", "echo"),
                    Delta::Usage { usage: usage(5) },
                ],
                vec![
                    Delta::Usage { usage: usage(7) },
                    Delta::Text {
                        text: "完成".into(),
                    },
                ],
            ]));
            let log = Arc::new(Mutex::new(vec![]));
            let registry = R::new().register(EchoTool::ok("echo", "ok", log));
            let mut config = text_config("s1", "", policy_all_deny());
            config.policy.allowed_readonly = vec!["echo".into()];
            config.auto_compact_tokens = Some(60_000);

            let (_result, events) = run_execute(
                backend,
                registry,
                config,
                None,
                allow_bridge(),
                vec![user_msg("hi")],
            )
            .await;

            let usages: Vec<_> = events
                .iter()
                .filter_map(|e| match &e.event {
                    RunEvent::UsageUpdated { output_tokens, .. } => Some(*output_tokens),
                    _ => None,
                })
                .collect();
            assert_eq!(usages, vec![Some(5), Some(7)], "每轮各发一次");
        }

        // ===== Execution Record v1 =====

        use crate::execution_record::{
            ExecutionRecorder, InMemoryExecutionRecorder, RunRecord, RunRecordOutcome,
        };

        fn recorder_with_config(config: &mut RunConfig) -> Arc<InMemoryExecutionRecorder> {
            let recorder = Arc::new(InMemoryExecutionRecorder::default());
            config.execution_recorder = Some(recorder.clone());
            recorder
        }

        #[tokio::test]
        async fn record_basic_run() {
            let mut config = text_config("s1", "", policy_all_deny());
            let recorder = recorder_with_config(&mut config);
            config.thread_id = Some("t-1".to_string());
            let backend = Arc::new(MockBackend::new(vec![text_turn("你好")]));
            let (result, events) = run_execute(
                backend,
                R::new(),
                config,
                None,
                deny_bridge(),
                vec![user_msg("hi")],
            )
            .await;
            assert!(result.is_ok());
            let run_id = events[0].run_id.clone();
            let records = recorder.records();
            assert_eq!(records.len(), 1, "同 run_id 的终态交付应替换 Running 快照");
            let record = &records[0];
            assert_eq!(record.run_id, run_id, "run_id 与事件流一致");
            assert_eq!(record.session_id, "s1");
            assert_eq!(record.thread_id.as_deref(), Some("t-1"));
            assert!(matches!(record.outcome, RunRecordOutcome::Completed));
            assert!(record.complete, "无截断时记录完整");
            let ended = record.ended_at.expect("终态记录有结束时间");
            assert!(ended >= record.started_at);
            assert_eq!(record.model_requests, 1);
            assert!(record.tool_calls.is_empty());
            assert!(record.error_summary.is_none());
        }

        #[tokio::test]
        async fn record_cancelled_run() {
            let mut config = text_config("s1", "", policy_all_deny());
            let recorder = recorder_with_config(&mut config);
            let backend: Arc<dyn ModelBackend> = Arc::new(HangingBackend);
            let token = tokio_util::sync::CancellationToken::new();
            let (tx, mut rx) = mpsc::channel(1024);
            let runner = tokio::spawn(execute(
                backend,
                R::new(),
                config,
                None,
                deny_bridge(),
                vec![user_msg("写长文")],
                tx,
                token.clone(),
            ));
            wait_until(
                || {
                    rx.try_recv()
                        .ok()
                        .map(|e| matches!(e.event, RunEvent::MessageDelta { .. }))
                        .unwrap_or(false)
                },
                "等待首个文本增量",
            )
            .await;
            token.cancel();
            let result = runner.await.unwrap();
            assert!(matches!(result, Err(Error::Cancelled)));
            let records = recorder.records();
            assert_eq!(records.len(), 1);
            assert!(matches!(records[0].outcome, RunRecordOutcome::Cancelled));
            assert!(records[0].error_summary.is_none(), "取消不是错误");
            assert!(records[0].ended_at.is_some());
        }

        #[tokio::test]
        async fn record_failed_run() {
            struct FailingBackend;
            #[async_trait]
            impl ModelBackend for FailingBackend {
                async fn stream_completion(
                    &self,
                    _req: ModelRequest,
                ) -> astra_error::Result<DeltaStream> {
                    Err(Error::Model("网关 502".into()))
                }
            }
            let mut config = text_config("s1", "", policy_all_deny());
            let recorder = recorder_with_config(&mut config);
            let (result, _) = run_execute(
                Arc::new(FailingBackend),
                R::new(),
                config,
                None,
                deny_bridge(),
                vec![user_msg("hi")],
            )
            .await;
            assert!(matches!(result, Err(Error::Model(_))));
            let records = recorder.records();
            assert_eq!(records.len(), 1);
            assert!(matches!(records[0].outcome, RunRecordOutcome::Failed));
            assert!(
                records[0]
                    .error_summary
                    .as_deref()
                    .is_some_and(|e| e.contains("502")),
                "失败原因摘要与 RunFailed 事件同源: {:?}",
                records[0].error_summary
            );
        }

        #[tokio::test]
        async fn record_tool_timing() {
            let mut config = text_config("s1", "", ToolPolicy::default());
            let recorder = recorder_with_config(&mut config);
            let log = Arc::new(Mutex::new(Vec::new()));
            let backend = Arc::new(MockBackend::new(vec![
                vec![tool_call_delta("t1", "read_file")],
                text_turn("完成"),
            ]));
            let (result, _) = run_execute(
                backend,
                R::new().register(EchoTool::ok("read_file", "ok", log)),
                config,
                None,
                allow_bridge(),
                vec![user_msg("读")],
            )
            .await;
            assert!(result.is_ok());
            let record = recorder.latest().expect("终态记录已交付");
            assert!(matches!(record.outcome, RunRecordOutcome::Completed));
            assert_eq!(record.model_requests, 2, "工具循环两轮");
            assert_eq!(record.tool_calls.len(), 1);
            let call = &record.tool_calls[0];
            assert_eq!(call.call_id, "t1");
            assert_eq!(call.tool_name, "read_file");
            assert!(call.success);
            assert_eq!(call.result_summary.as_deref(), Some("ok"));
            assert!(call.error_summary.is_none());
            assert!(call.started_at > 0);
            // MockBackend returns instantly: the duration should be a small millisecond value
            // (non-negative means timing works; we additionally assert it is far below the
            // stream idle timeout to guard against misreading the unit as seconds)
            assert!(call.duration_ms < 120_000);
        }

        #[tokio::test]
        async fn record_tool_failures_recorded() {
            // Both paths — unregistered tool and execution failure — should be recorded as unsuccessful
            let mut config = text_config("s1", "", ToolPolicy::default());
            let recorder = recorder_with_config(&mut config);
            let log = Arc::new(Mutex::new(Vec::new()));
            let backend = Arc::new(MockBackend::new(vec![
                vec![tool_call_delta("t1", "no_such_tool")],
                vec![tool_call_delta("t2", "read_file")],
                text_turn("完成"),
            ]));
            let (result, _) = run_execute(
                backend,
                R::new().register(EchoTool::failing("read_file", "boom", log)),
                config,
                None,
                allow_bridge(),
                vec![user_msg("读")],
            )
            .await;
            assert!(result.is_ok(), "工具失败不中断 Run");
            let record = recorder.latest().unwrap();
            assert_eq!(record.tool_calls.len(), 2);
            assert_eq!(record.tool_calls[0].tool_name, "no_such_tool");
            assert!(!record.tool_calls[0].success);
            assert!(record.tool_calls[0].error_summary.is_some());
            assert_eq!(record.tool_calls[1].tool_name, "read_file");
            assert!(!record.tool_calls[1].success);
            assert!(record.tool_calls[1].error_summary.is_some());
        }

        #[tokio::test]
        async fn record_artifact_refs() {
            let mut config = text_config("s1", "", ToolPolicy::default());
            config.policy.confirm_tools = vec!["fake_artifact".into()];
            let recorder = recorder_with_config(&mut config);
            let backend = Arc::new(MockBackend::new(vec![
                vec![tool_call_delta("t1", "fake_artifact")],
                text_turn("done"),
            ]));
            let (_, events) = run_execute(
                backend,
                R::new().register(FakeArtifactProducerTool::new("fake_artifact")),
                config,
                None,
                allow_bridge(),
                vec![user_msg("做")],
            )
            .await;
            let artifact_id = events
                .iter()
                .find_map(|e| match &e.event {
                    RunEvent::ToolCallCompleted { artifacts, .. } => {
                        artifacts.first().map(|a| a.id.clone())
                    }
                    _ => None,
                })
                .expect("事件应携带 artifact");
            let record = recorder.latest().unwrap();
            assert_eq!(record.artifact_ids, vec![artifact_id]);
            assert!(record.tool_calls[0].artifact_ids == record.artifact_ids);
            assert!(record.complete);
        }

        #[tokio::test]
        async fn record_usage_accumulated() {
            let usage = |out: u64| astra_model::TokenUsage {
                prompt_tokens: Some(10),
                completion_tokens: Some(out),
                total_tokens: Some(10 + out),
                ..Default::default()
            };
            let mut config = text_config("s1", "", policy_all_deny());
            let recorder = recorder_with_config(&mut config);
            let backend = Arc::new(MockBackend::new(vec![
                vec![
                    tool_call_delta("t1", "echo"),
                    Delta::Usage { usage: usage(5) },
                ],
                vec![
                    Delta::Usage { usage: usage(7) },
                    Delta::Text {
                        text: "完成".into(),
                    },
                ],
            ]));
            let log = Arc::new(Mutex::new(vec![]));
            let mut policy = policy_all_deny();
            policy.allowed_readonly = vec!["echo".into()];
            config.policy = policy;
            let (result, _) = run_execute(
                backend,
                R::new().register(EchoTool::ok("echo", "ok", log)),
                config,
                None,
                allow_bridge(),
                vec![user_msg("hi")],
            )
            .await;
            assert!(result.is_ok());
            let record = recorder.latest().unwrap();
            assert_eq!(record.model_requests, 2);
            assert_eq!(record.input_tokens, 20, "两轮 usage 累计");
            assert_eq!(record.output_tokens, 12);
            assert_eq!(record.total_tokens, 32);
            assert!(record.model_duration_ms < 120_000, "模型耗时已计入");
        }

        #[tokio::test]
        async fn record_redacted_no_prompt_content() {
            let mut config = text_config("s1", "绝密系统提示TOPSECRET-SYS", ToolPolicy::default());
            let recorder = recorder_with_config(&mut config);
            let backend = Arc::new(MockBackend::new(vec![
                vec![tool_call_args(
                    "t1",
                    "read_file",
                    serde_json::json!({"path": "绝密路径TOPSECRET-PATH.txt"}),
                )],
                text_turn("完成"),
            ]));
            let log = Arc::new(Mutex::new(Vec::new()));
            let (result, _) = run_execute(
                backend,
                R::new().register(EchoTool::ok("read_file", "ok", log)),
                config,
                None,
                allow_bridge(),
                vec![user_msg("绝密用户输入TOPSECRET-USER")],
            )
            .await;
            assert!(result.is_ok());
            let record = recorder.latest().unwrap();
            let json = serde_json::to_string(&record).unwrap();
            assert!(!json.contains("TOPSECRET-USER"), "不保存 prompt 原文");
            assert!(!json.contains("TOPSECRET-PATH"), "不保存工具参数");
            assert!(!json.contains("TOPSECRET-SYS"), "不保存系统提示");
            assert_eq!(
                record.tool_calls[0].result_summary.as_deref(),
                Some("ok"),
                "只保存与事件同源的有界摘要"
            );
        }

        #[tokio::test]
        async fn record_failure_does_not_break_run() {
            struct PanickingRecorder;
            impl ExecutionRecorder for PanickingRecorder {
                fn on_run_record(&self, _record: &RunRecord) {
                    panic!("recorder boom");
                }
            }
            let mut config = text_config("s1", "", policy_all_deny());
            config.execution_recorder = Some(Arc::new(PanickingRecorder));
            let backend = Arc::new(MockBackend::new(vec![text_turn("你好")]));
            let (result, events) = run_execute(
                backend,
                R::new(),
                config,
                None,
                deny_bridge(),
                vec![user_msg("hi")],
            )
            .await;
            assert!(result.is_ok(), "sink panic 不得阻断 Run");
            assert!(
                events
                    .iter()
                    .any(|e| matches!(&e.event, RunEvent::RunCompleted { .. })),
                "事件流不受记录失败影响"
            );
        }

        // ===== Tool-call budget (RunConfig::max_tool_calls) =====

        #[tokio::test]
        async fn max_tool_calls_allows_exact_limit() {
            let log = Arc::new(Mutex::new(Vec::new()));
            // Turn 1: three tool calls (within limit = 3); turn 2: plain text ends the run
            let backend = Arc::new(MockBackend::new(vec![
                vec![
                    tool_call_delta("t1", "echo"),
                    tool_call_delta("t2", "echo"),
                    tool_call_delta("t3", "echo"),
                ],
                text_turn("完成"),
            ]));
            let mut config = text_config("s1", "", ToolPolicy::default());
            config.policy.allowed_readonly.push("echo".into());
            config.max_tool_calls = Some(3);

            let (result, _) = run_execute(
                backend,
                R::new().register(EchoTool::ok("echo", "ok", log.clone())),
                config,
                None,
                allow_bridge(),
                vec![user_msg("执行")],
            )
            .await;

            assert!(result.is_ok(), "exactly-at-limit must still succeed");
            assert_eq!(
                log.lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .len(),
                3
            );
        }

        #[tokio::test]
        async fn max_tool_calls_stops_before_next_tool() {
            let log = Arc::new(Mutex::new(Vec::new()));
            // Turn 1: three calls (exhausts limit = 3); turn 2 would call more but the run must fail before executing
            let backend = Arc::new(MockBackend::new(vec![
                vec![
                    tool_call_delta("t1", "echo"),
                    tool_call_delta("t2", "echo"),
                    tool_call_delta("t3", "echo"),
                ],
                vec![tool_call_delta("t4", "echo")],
            ]));
            let mut config = text_config("s1", "", ToolPolicy::default());
            config.policy.allowed_readonly.push("echo".into());
            config.max_tool_calls = Some(3);

            let (result, events) = run_execute(
                backend,
                R::new().register(EchoTool::ok("echo", "ok", log.clone())),
                config,
                None,
                allow_bridge(),
                vec![user_msg("执行")],
            )
            .await;

            assert!(
                matches!(
                    result,
                    Err(Error::MaxToolCallsExceeded { max_tool_calls: 3 })
                ),
                "the 4th execution must fail with the structured limit error"
            );
            assert_eq!(
                log.lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .len(),
                3,
                "only 3 tools actually ran"
            );
            assert!(events.iter().any(|e| matches!(
                &e.event,
                RunEvent::RunFailed { error } if error.contains("tool-call budget")
            )));
        }

        #[tokio::test]
        async fn permission_denied_does_not_consume_tool_budget() {
            let log = Arc::new(Mutex::new(Vec::new()));
            // Turn 1: one call denied by the bridge (must NOT consume budget); turn 2: one call allowed and executed
            let backend = Arc::new(MockBackend::new(vec![
                vec![tool_call_delta("t1", "echo")],
                vec![tool_call_delta("t2", "echo")],
                text_turn("完成"),
            ]));
            let mut config = text_config("s1", "", ToolPolicy::default());
            // confirm-class so every call routes through the bridge: the first
            // is denied there, the second allowed
            config.policy.confirm_tools.push("echo".into());
            config.max_tool_calls = Some(1);

            // First call denied, second allowed: the bridge flips after the first decision
            struct DenyOnceBridge(AtomicUsize);
            #[async_trait]
            impl astra_permission::PermissionBridge for DenyOnceBridge {
                async fn request(
                    &self,
                    _req: astra_permission::PermissionRequest,
                ) -> astra_permission::Decision {
                    if self.0.fetch_add(1, Ordering::SeqCst) == 0 {
                        astra_permission::Decision::Deny
                    } else {
                        astra_permission::Decision::Allow
                    }
                }
            }

            let (result, _) = run_execute(
                backend,
                R::new().register(EchoTool::ok("echo", "ok", log.clone())),
                config,
                None,
                Arc::new(DenyOnceBridge(AtomicUsize::new(0))),
                vec![user_msg("执行")],
            )
            .await;

            assert!(result.is_ok());
            assert_eq!(
                log.lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .len(),
                1,
                "the denied call must not consume the budget; the allowed call executes"
            );
        }

        #[tokio::test]
        async fn cancel_wins_over_tool_limit() {
            let log = Arc::new(Mutex::new(Vec::new()));
            // Limit already exhausted (limit 0) AND the token pre-cancelled:
            // the cancel check runs first, so the outcome is Cancelled, not the limit error
            let backend = Arc::new(MockBackend::new(vec![vec![tool_call_delta("t1", "echo")]]));
            let mut config = text_config("s1", "", ToolPolicy::default());
            config.policy.allowed_readonly.push("echo".into());
            config.max_tool_calls = Some(0);
            let token = tokio_util::sync::CancellationToken::new();
            token.cancel();

            let (result, events) = run_execute_with_cancel(
                backend,
                R::new().register(EchoTool::ok("echo", "ok", log)),
                config,
                None,
                allow_bridge(),
                vec![user_msg("执行")],
                token,
            )
            .await;

            assert!(matches!(result, Err(Error::Cancelled)));
            assert!(
                events
                    .iter()
                    .any(|e| matches!(&e.event, RunEvent::RunCancelled)),
                "cancel takes precedence over the tool limit"
            );
        }
        // ===== Whole-run deadline (RunConfig::max_runtime) =====

        /// Tool that sleeps before answering; logs each completed call like EchoTool
        struct SlowTool {
            name: String,
            sleep_ms: u64,
            log: Arc<Mutex<Vec<String>>>,
        }
        #[async_trait]
        impl AgentTool for SlowTool {
            fn name(&self) -> &str {
                &self.name
            }
            fn description(&self) -> &str {
                "test slow tool"
            }
            fn parameters_schema(&self) -> serde_json::Value {
                serde_json::json!({ "type": "object", "properties": {} })
            }
            fn category(&self) -> astra_tools::ToolCategory {
                astra_tools::ToolCategory::Filesystem
            }
            fn risk(&self) -> astra_tools::ToolRisk {
                astra_tools::ToolRisk::Low
            }
            async fn call(
                &self,
                _args: serde_json::Value,
                ctx: &ToolContext,
            ) -> Result<ToolOutput> {
                // A well-behaved tool wakes up on cancellation, like the real
                // shell tool does; the runtime timeout is the backstop either way
                tokio::select! {
                    _ = ctx.cancelled.cancelled() => Err(Error::Cancelled),
                    _ = tokio::time::sleep(std::time::Duration::from_millis(self.sleep_ms)) => {
                        self.log.lock().unwrap_or_else(|poisoned| poisoned.into_inner()).push("called".into());
                        Ok(ToolOutput::from("slow done".to_string()))
                    }
                }
            }
        }

        #[tokio::test]
        async fn max_runtime_stops_run_at_deadline() {
            // Deadline (200ms) fires while SlowTool (10s) executes; the runtime
            // aborts the tool and fails the run with the structured error
            let backend = Arc::new(MockBackend::new(vec![vec![tool_call_delta("t1", "slow")]]));
            let mut config = text_config("s1", "", ToolPolicy::default());
            config.policy.allowed_readonly.push("slow".into());
            config.max_runtime = Some(std::time::Duration::from_millis(200));

            let started = std::time::Instant::now();
            let (result, events) = run_execute(
                backend,
                R::new().register(SlowTool {
                    name: "slow".into(),
                    sleep_ms: 10_000,
                    log: Arc::new(Mutex::new(Vec::new())),
                }),
                config,
                None,
                allow_bridge(),
                vec![user_msg("执行")],
            )
            .await;

            assert!(
                matches!(
                    result,
                    Err(Error::RunDeadlineExceeded {
                        max_runtime_secs: 0
                    })
                ),
                "deadline expiry must produce the structured error"
            );
            assert!(
                started.elapsed() < std::time::Duration::from_secs(5),
                "the run must not wait for the slow tool to finish"
            );
            assert!(events.iter().any(|e| matches!(
                &e.event,
                RunEvent::RunFailed { error } if error.contains("deadline exceeded")
            )));
        }

        #[tokio::test]
        async fn expired_deadline_prevents_model_request() {
            // Deadline elapses during turn 1's stream; turn 2 must never start
            struct OneDeltaThenHang;
            #[async_trait]
            impl ModelBackend for OneDeltaThenHang {
                fn capabilities(&self) -> astra_model::ModelCapability {
                    astra_model::ModelCapability {
                        tool_call: true,
                        ..Default::default()
                    }
                }
                async fn stream_completion(&self, _req: ModelRequest) -> Result<DeltaStream> {
                    let stream = futures::stream::once(async {
                        Ok::<Delta, Error>(Delta::Text {
                            text: "slow stream".into(),
                        })
                    })
                    .chain(futures::stream::pending::<Result<Delta>>());
                    Ok(Box::pin(stream))
                }
            }

            let backend = Arc::new(OneDeltaThenHang);
            let mut config = text_config("s1", "", ToolPolicy::default());
            config.max_runtime = Some(std::time::Duration::from_millis(150));

            let (result, events) = run_execute(
                backend,
                R::new(),
                config,
                None,
                deny_bridge(),
                vec![user_msg("你好")],
            )
            .await;

            assert!(matches!(result, Err(Error::RunDeadlineExceeded { .. })));
            assert!(events.iter().any(|e| matches!(
                &e.event,
                RunEvent::RunFailed { error } if error.contains("deadline exceeded")
            )));
        }

        #[tokio::test]
        async fn expired_deadline_aborts_tool_and_blocks_next() {
            let log: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
            // Tool 1 (sleep 100ms) completes inside the 150ms deadline (logged);
            // tool 2 starts before the deadline but its execution is aborted by
            // the runtime at the deadline — it never logs — and the next model
            // request is never started
            let backend = Arc::new(MockBackend::new(vec![
                vec![tool_call_delta("t1", "slow")],
                vec![tool_call_delta("t2", "slow")],
            ]));
            let mut config = text_config("s1", "", ToolPolicy::default());
            config.policy.allowed_readonly.push("slow".into());
            config.max_runtime = Some(std::time::Duration::from_millis(150));

            let (result, events) = run_execute(
                backend,
                R::new().register(SlowTool {
                    name: "slow".into(),
                    sleep_ms: 100,
                    log: log.clone(),
                }),
                config,
                None,
                allow_bridge(),
                vec![user_msg("执行")],
            )
            .await;

            assert!(matches!(result, Err(Error::RunDeadlineExceeded { .. })));
            assert_eq!(
                log.lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .len(),
                1,
                "tool 1 completes within the budget; tool 2 is aborted before logging"
            );
            assert!(events.iter().any(|e| matches!(
                &e.event,
                RunEvent::RunFailed { error } if error.contains("deadline exceeded")
            )));
        }

        #[tokio::test]
        async fn cancel_wins_over_timeout() {
            // Deadline fires during a hung stream AND the user cancels at the
            // same moment: cancellation takes precedence (biased select, cancel
            // polled first)
            let backend = Arc::new(HangingBackend);
            let mut config = text_config("s1", "", ToolPolicy::default());
            config.max_runtime = Some(std::time::Duration::from_millis(50));
            let token = tokio_util::sync::CancellationToken::new();

            let (tx, mut rx) = mpsc::channel(1024);
            let runner = tokio::spawn(execute(
                backend,
                R::new(),
                config,
                None,
                deny_bridge(),
                vec![user_msg("你好")],
                tx,
                token.clone(),
            ));
            wait_until(
                || {
                    rx.try_recv()
                        .ok()
                        .map(|e| matches!(e.event, RunEvent::MessageDelta { .. }))
                        .unwrap_or(false)
                },
                "等待首个文本增量",
            )
            .await;
            token.cancel();

            let result = runner.await.unwrap();
            assert!(matches!(result, Err(Error::Cancelled)));
        }

        #[tokio::test]
        async fn tool_context_exposes_remaining_time() {
            // ToolContext helpers: remaining_time counts down to the deadline;
            // is_expired flips; no deadline → None / false
            let token = tokio_util::sync::CancellationToken::new();
            let mk = |deadline: Option<tokio::time::Instant>| ToolContext {
                project_root: None,
                bridge: Arc::new(astra_permission::AutoBridge(
                    astra_permission::Decision::Allow,
                )),
                cancelled: token.clone(),
                deadline,
                run_id: None,
                tool_call_id: None,
            };

            let ctx = mk(Some(
                tokio::time::Instant::now() + std::time::Duration::from_secs(10),
            ));
            let remaining = ctx.remaining_time().unwrap();
            assert!(remaining <= std::time::Duration::from_secs(10));
            assert!(remaining > std::time::Duration::from_secs(9));
            assert!(!ctx.is_expired());

            let ctx = mk(Some(
                tokio::time::Instant::now() - std::time::Duration::from_secs(1),
            ));
            assert_eq!(ctx.remaining_time(), None, "expired maps to None");
            assert!(ctx.is_expired());

            let ctx = mk(None);
            assert_eq!(ctx.remaining_time(), None);
            assert!(!ctx.is_expired());
        }

        /// Tool that ignores `ctx.cancelled` entirely and never completes —
        /// proves the runtime aborts it from the outside when the run is
        /// cancelled (mirrors e.g. a pandoc subprocess without its own
        /// cancellation wiring)
        struct HungTool {
            log: Arc<Mutex<Vec<String>>>,
        }
        #[async_trait]
        impl AgentTool for HungTool {
            fn name(&self) -> &str {
                "hung"
            }
            fn description(&self) -> &str {
                "test hung tool"
            }
            fn parameters_schema(&self) -> serde_json::Value {
                serde_json::json!({ "type": "object", "properties": {} })
            }
            fn category(&self) -> astra_tools::ToolCategory {
                astra_tools::ToolCategory::Filesystem
            }
            fn risk(&self) -> astra_tools::ToolRisk {
                astra_tools::ToolRisk::Low
            }
            async fn call(
                &self,
                _args: serde_json::Value,
                _ctx: &ToolContext,
            ) -> Result<ToolOutput> {
                self.log
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .push("started".into());
                std::future::pending::<()>().await;
                unreachable!("pending never resolves")
            }
        }

        #[tokio::test]
        async fn cancel_during_tool_aborts_ignorant_tool() {
            // The tool never checks the token and never returns: the runtime
            // must abort it from the outside and tear the run down as
            // Cancelled (bounded wait — an unbounded hang means the tool
            // task leaked past the cancelled run)
            let log = Arc::new(Mutex::new(Vec::new()));
            let backend = Arc::new(MockBackend::new(vec![vec![tool_call_delta("t1", "hung")]]));
            let mut config = text_config("s1", "", ToolPolicy::default());
            config.policy.allowed_readonly.push("hung".into());
            let token = tokio_util::sync::CancellationToken::new();

            let (tx, _rx) = mpsc::channel(1024);
            let runner = tokio::spawn(execute(
                backend,
                R::new().register(HungTool { log: log.clone() }),
                config,
                None,
                allow_bridge(),
                vec![user_msg("执行")],
                tx,
                token.clone(),
            ));
            wait_until(
                || {
                    log.lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner())
                        .last()
                        .map(String::as_str)
                        == Some("started")
                },
                "等待工具进入挂起",
            )
            .await;
            token.cancel();

            let result = tokio::time::timeout(std::time::Duration::from_secs(5), runner)
                .await
                .expect("run must return after cancellation, not hang on the hung tool")
                .unwrap();
            assert!(matches!(result, Err(Error::Cancelled)));
            assert_eq!(
                log.lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .len(),
                1,
                "the tool never completed; it was aborted"
            );
        }

        #[tokio::test]
        async fn graceful_tool_cancel_is_tool_failure_then_run_cancel() {
            // A well-behaved tool that observes the token and exits on its own
            // surfaces as an ordinary tool failure; the run unwinds at the
            // next checkpoint with RunCancelled (existing semantics preserved)
            let log: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
            let backend = Arc::new(MockBackend::new(vec![
                vec![tool_call_delta("t1", "slow")],
                vec![tool_call_delta("t2-never", "slow")],
            ]));
            let mut config = text_config("s1", "", ToolPolicy::default());
            config.policy.allowed_readonly.push("slow".into());
            let token = tokio_util::sync::CancellationToken::new();

            let (tx, mut rx) = mpsc::channel(1024);
            let runner = tokio::spawn(execute(
                backend,
                R::new().register(SlowTool {
                    name: "slow".into(),
                    sleep_ms: 60_000,
                    log: log.clone(),
                }),
                config,
                None,
                allow_bridge(),
                vec![user_msg("执行")],
                tx,
                token.clone(),
            ));
            // Cancel while the (graceful) tool is still sleeping
            wait_until(
                || {
                    matches!(
                        rx.try_recv().ok().map(|e| e.event),
                        Some(RunEvent::StatusChanged { .. })
                    )
                },
                "等待进入工具执行阶段",
            )
            .await;
            token.cancel();

            let result = tokio::time::timeout(std::time::Duration::from_secs(5), runner)
                .await
                .expect("run must unwind after the tool observes cancellation")
                .unwrap();
            assert!(matches!(result, Err(Error::Cancelled)));
            assert_eq!(
                log.lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .len(),
                0,
                "tool saw the token, never completed"
            );
        }
    }

    // ===== Context auto-compaction =====
    mod compaction_tests {
        use super::super::*;
        use crate::test_support::*;
        use astra_tools::tool::ToolRegistry as R;

        fn msg(role: Role, text: &str) -> ChatMessage {
            ChatMessage {
                role,
                content: vec![MessageContent::text(text)],
            }
        }

        // ----- estimate_tokens -----

        #[test]
        fn estimate_tokens_cjk_counts_one_per_char() {
            // 5 CJK chars + 1 fullwidth punctuation ≈ 6 tokens
            let msgs = vec![msg(Role::User, "你好世界呀！")];
            assert_eq!(estimate_tokens(&msgs), 6);
        }

        #[test]
        fn estimate_tokens_ascii_counts_one_per_four_bytes() {
            let msgs = vec![msg(Role::User, "abcdefgh")]; // 8 bytes → 2 tokens
            assert_eq!(estimate_tokens(&msgs), 2);
        }

        #[test]
        fn estimate_tokens_counts_tool_result_and_tool_use() {
            let call_id = "c1";
            let mut messages = vec![
                msg(Role::User, "读取文件"),
                ChatMessage {
                    role: Role::Assistant,
                    content: vec![MessageContent::ToolUse {
                        call: ToolCall {
                            id: call_id.into(),
                            call_id: None,
                            name: "read_file".into(),
                            arguments: serde_json::json!({"path": "abcdefgh"}), // 18-byte JSON
                        },
                    }],
                },
                ChatMessage {
                    role: Role::User,
                    content: vec![MessageContent::ToolResult {
                        call_id: call_id.into(),
                        content: "12345678".into(), // 8 bytes → 2
                        is_error: false,
                    }],
                },
            ];
            let _ = &mut messages;
            // user "读取文件"=4; tool_use args JSON ≈ {"path":"abcdefgh"} 18 bytes;
            // JSON serialization counts keys/quotes as bytes → at least 4 (ceil(18/4)=5)
            let est = estimate_tokens(&messages);
            assert!(est >= 4 + 5, "估算应覆盖工具参数与结果，实际 {est}");
        }

        // ----- request_view -----

        #[test]
        fn request_view_without_compaction_point_is_full_copy() {
            let msgs = vec![msg(Role::User, "一"), msg(Role::Assistant, "二")];
            let view = request_view(&msgs);
            assert_eq!(view.len(), 2);
        }

        #[test]
        fn request_view_trims_history_before_compaction_point() {
            let mut msgs = vec![
                msg(Role::User, &"旧".repeat(40_000)), // 120KB, over budget, dropped
                msg(Role::Assistant, "旧回复"),
                msg(Role::User, "近期问题"), // within budget, retained
                msg(Role::Assistant, "近期回复"),
                msg(Role::Compaction, "【摘要】 everything"), // compaction point
                msg(Role::User, "压缩后的问题"),
            ];
            msgs[1].content.clear(); // assistant text does not affect retention
            let view = request_view(&msgs);
            // Retained: the old message truncated to the remaining 79_988-byte budget +
            // recent verbatim user input + summary + everything after the compaction point
            assert_eq!(view.len(), 4);
            match &view[0].content[0] {
                MessageContent::Text { text } => {
                    // Truncated at a char boundary within the remaining 79_988-byte budget ("旧"=3 bytes → 79_986)
                    assert_eq!(text.len(), 79_986);
                }
                other => panic!("应为文本块，实际 {other:?}"),
            }
            assert!(matches!(view[1].role, Role::User));
            assert!(matches!(view[2].role, Role::Compaction));
            assert!(matches!(view[3].role, Role::User));
            match &view[2].content[0] {
                MessageContent::Text { text } => assert!(text.contains("【摘要】")),
                other => panic!("摘要应为文本块，实际 {other:?}"),
            }
        }

        #[test]
        fn request_view_retains_budget_and_truncates_overflow() {
            // Recent user messages exceed the 80KB budget: the earlier one is dropped, the later one is truncated and retained
            let big1 = "a".repeat(60_000);
            let big2 = "b".repeat(60_000);
            let msgs = vec![
                msg(Role::User, &big1),
                msg(Role::Assistant, "x"),
                msg(Role::User, &big2),
                msg(Role::Compaction, "摘要"),
            ];
            let view = request_view(&msgs);
            // Budget 80_000: after big2 (60_000) fits, 20_000 remains; big1 overflows → truncated to 20_000 and retained
            assert_eq!(view.len(), 3); // big1 truncated + big2 + summary
            match &view[0].content[0] {
                MessageContent::Text { text } => assert_eq!(text.len(), 20_000),
                other => panic!("应为文本块，实际 {other:?}"),
            }
            match &view[1].content[0] {
                MessageContent::Text { text } => assert_eq!(text.len(), 60_000),
                other => panic!("应为文本块，实际 {other:?}"),
            }
        }

        // ----- should_compact -----

        #[test]
        fn should_compact_below_threshold_is_false() {
            let msgs = vec![
                msg(Role::User, "短"),
                msg(Role::Assistant, "答"),
                msg(Role::User, "再问"),
            ];
            assert!(!should_compact(&msgs, 1_000_000));
        }

        #[test]
        fn should_compact_above_threshold_is_true() {
            let msgs = vec![
                msg(Role::User, "长".repeat(100).as_str()),
                msg(Role::Assistant, "答"),
                msg(Role::User, "再问"),
            ];
            assert!(should_compact(&msgs, 10));
        }

        #[test]
        fn should_compact_skips_when_last_is_compaction() {
            let msgs = vec![
                msg(Role::User, "长".repeat(100).as_str()),
                msg(Role::Assistant, "答"),
                msg(Role::Compaction, "摘要"),
            ];
            assert!(!should_compact(&msgs, 10));
        }

        #[test]
        fn should_compact_needs_at_least_three_messages() {
            let msgs = vec![msg(Role::User, "长".repeat(100).as_str())];
            assert!(!should_compact(&msgs, 10));
        }

        // ----- Integration: compaction triggered inside run_loop -----

        #[tokio::test]
        async fn run_loop_compacts_when_threshold_exceeded() {
            // Queue: tool call → compaction summary → final answer
            let backend = Arc::new(MockBackend::new(vec![
                vec![tool_call_delta("t1", "read_file")],
                text_turn("【压缩摘要】用户在读文件"),
                text_turn("最终回答"),
            ]));
            let registry = R::new().register(EchoTool::ok(
                "read_file",
                "文件内容",
                Arc::new(std::sync::Mutex::new(Vec::new())),
            ));

            let mut cfg = text_config("s1", "", ToolPolicy::default());
            cfg.auto_compact_tokens = Some(1); // force trigger

            let (result, events) = run_execute(
                backend.clone(),
                registry,
                cfg,
                None,
                deny_bridge(),
                vec![user_msg("读取 a.txt")],
            )
            .await;

            let messages = result.expect("应成功");
            // user → assistant(tool_use) → user(tool_result) → compaction → assistant(final)
            assert_eq!(messages.len(), 5, "实际: {messages:?}");
            assert!(matches!(&messages[3].role, Role::Compaction));
            match &messages[3].content[0] {
                MessageContent::Text { text } => assert!(text.contains("压缩摘要")),
                other => panic!("压缩消息应为文本块，实际 {other:?}"),
            }
            assert!(matches!(&messages[4].role, Role::Assistant));

            // 3 model requests: normal turn + compaction turn + final turn
            assert_eq!(
                backend.call_count.load(std::sync::atomic::Ordering::SeqCst),
                3
            );

            assert!(events.iter().any(|e| matches!(
                &e.event,
                RunEvent::StatusChanged {
                    status: RunStatus::Compacting
                }
            )));
            assert!(events
                .iter()
                .any(|e| matches!(&e.event, RunEvent::CompactionCompleted)));
            assert!(events
                .iter()
                .any(|e| matches!(&e.event, RunEvent::RunCompleted { final_text } if final_text == "最终回答")));
            assert_sequence_contiguous(&events);
        }

        #[tokio::test]
        async fn compaction_request_shares_active_skill_section() {
            // Skill v1: the compaction request must carry the same system
            // prompt (incl. ACTIVE SKILL) as normal turns
            let backend = Arc::new(SystemCaptureBackend::new(vec![
                vec![tool_call_delta("t1", "read_file")],
                text_turn("【压缩摘要】用户在读文件"),
                text_turn("最终回答"),
            ]));
            let registry = R::new().register(EchoTool::ok(
                "read_file",
                "文件内容",
                Arc::new(std::sync::Mutex::new(Vec::new())),
            ));

            let mut cfg = text_config("s1", "你是通用助手", ToolPolicy::default());
            cfg.auto_compact_tokens = Some(1); // force compaction
            cfg.active_skill = Some(astra_skill::Skill {
                id: "bid-writer".into(),
                version: "1".into(),
                name: "投标文件助手".into(),
                description: "测试".into(),
                instructions: "你是标书专家。".into(),
                triggers: vec![],
                required_tools: vec![],
                resources: vec![],
            });

            let (result, _) = run_execute(
                backend.clone(),
                registry,
                cfg,
                None,
                deny_bridge(),
                vec![user_msg("读取 a.txt")],
            )
            .await;
            result.expect("应成功");

            let systems = backend
                .systems
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .clone();
            assert_eq!(systems.len(), 3, "正常轮 + 压缩轮 + 最终轮");
            for system in &systems {
                assert!(system.contains("ACTIVE SKILL: 投标文件助手"), "{system}");
                assert!(system.contains("你是标书专家。"), "{system}");
            }
        }

        #[tokio::test]
        async fn run_loop_disables_compaction_after_failure_but_run_continues() {
            // The compaction turn returns empty text → CompactionFailed → compaction disabled for this Run, normal execution continues
            let backend = Arc::new(MockBackend::new(vec![
                vec![tool_call_delta("t1", "read_file")],
                text_turn("   "), // empty summary → failure
                text_turn("最终回答"),
            ]));
            let registry = R::new().register(EchoTool::ok(
                "read_file",
                "文件内容",
                Arc::new(std::sync::Mutex::new(Vec::new())),
            ));

            let mut cfg = text_config("s1", "", ToolPolicy::default());
            cfg.auto_compact_tokens = Some(1);

            let (result, events) = run_execute(
                backend.clone(),
                registry,
                cfg,
                None,
                deny_bridge(),
                vec![user_msg("读取 a.txt")],
            )
            .await;

            let messages = result.expect("压缩失败不应中断 Run");
            // No compaction message; completes as usual
            assert!(
                !messages.iter().any(|m| matches!(m.role, Role::Compaction)),
                "不应有压缩消息"
            );
            assert!(matches!(&messages.last().unwrap().role, Role::Assistant));
            assert_eq!(
                backend.call_count.load(std::sync::atomic::Ordering::SeqCst),
                3
            );
            // A Compacting status exists but no CompactionCompleted
            assert!(events.iter().any(|e| matches!(
                &e.event,
                RunEvent::StatusChanged {
                    status: RunStatus::Compacting
                }
            )));
            assert!(!events
                .iter()
                .any(|e| matches!(&e.event, RunEvent::CompactionCompleted)));
        }

        // ===== Phase 4.1: Artifact Registry wiring =====

        use crate::artifact_registry::{
            ArtifactRecord, ArtifactRegistry, ArtifactStatus, InMemoryArtifactRegistry,
        };
        use crate::thread_store::ThreadId;
        use async_trait::async_trait;

        /// registry.record always fails (verifies degradation without punching through the Run)
        struct FailingRegistry;

        #[async_trait]
        impl ArtifactRegistry for FailingRegistry {
            async fn record(
                &self,
                _thread_id: &ThreadId,
                _artifact: astra_events::Artifact,
            ) -> astra_error::Result<ArtifactRecord> {
                Err(astra_error::Error::Other("registry boom".into()))
            }

            async fn list(
                &self,
                _thread_id: &ThreadId,
            ) -> astra_error::Result<Vec<ArtifactRecord>> {
                Ok(vec![])
            }

            async fn history(
                &self,
                _thread_id: &ThreadId,
                _location: &str,
            ) -> astra_error::Result<Vec<ArtifactRecord>> {
                Ok(vec![])
            }

            async fn get(&self, _id: &str) -> astra_error::Result<Option<ArtifactRecord>> {
                Ok(None)
            }

            async fn delete_thread(&self, _thread_id: &ThreadId) -> astra_error::Result<()> {
                Ok(())
            }
        }

        #[tokio::test]
        async fn artifacts_recorded_into_registry_on_tool_success() {
            let reg = Arc::new(InMemoryArtifactRegistry::new());
            let tid: ThreadId = "thr_1".into();
            let backend = Arc::new(MockBackend::new(vec![
                vec![tool_call_delta("t1", "make_artifact")],
                text_turn("完成"),
            ]));
            let mut config = text_config("s1", "", ToolPolicy::default());
            // make_artifact is an unknown tool (Deny by default); the test whitelists it to allow directly
            config.policy.allowed_readonly.push("make_artifact".into());
            config.artifact_registry = Some(reg.clone());
            config.thread_id = Some("thr_1".into());

            let (result, events) = run_execute(
                backend,
                R::new().register(FakeArtifactProducerTool::new("make_artifact")),
                config,
                None,
                allow_bridge(),
                vec![user_msg("生成")],
            )
            .await;
            assert!(result.is_ok());

            // Metadata is in the table: thread ownership, version v1, location kept, born Ready
            let records = reg.list(&tid).await.unwrap();
            assert_eq!(records.len(), 1);
            assert_eq!(records[0].thread_id, "thr_1");
            assert_eq!(records[0].version, 1);
            assert_eq!(records[0].previous_id, None);
            assert_eq!(records[0].location, "out/proposal.md");
            assert_eq!(records[0].artifact_key, records[0].location);
            assert_eq!(records[0].status, ArtifactStatus::Ready);

            // Zero event-contract change: ToolCallCompleted still carries artifacts
            assert!(events.iter().any(|e| matches!(
                &e.event,
                RunEvent::ToolCallCompleted { tool_call_id, artifacts, .. }
                    if tool_call_id == "t1" && !artifacts.is_empty()
            )));
        }

        #[tokio::test]
        async fn registry_failure_degrades_without_breaking_run() {
            let backend = Arc::new(MockBackend::new(vec![
                vec![tool_call_delta("t1", "make_artifact")],
                text_turn("完成"),
            ]));
            let mut config = text_config("s1", "", ToolPolicy::default());
            config.policy.allowed_readonly.push("make_artifact".into());
            config.artifact_registry = Some(Arc::new(FailingRegistry));
            config.thread_id = Some("thr_1".into());

            let (result, events) = run_execute(
                backend,
                R::new().register(FakeArtifactProducerTool::new("make_artifact")),
                config,
                None,
                allow_bridge(),
                vec![user_msg("生成")],
            )
            .await;

            // A record failure only warns, never punches through: the Run completes normally and the tool result is still returned
            assert!(result.is_ok());
            assert!(events.iter().any(|e| matches!(
                &e.event,
                RunEvent::ToolCallCompleted { tool_call_id, .. } if tool_call_id == "t1"
            )));
            assert!(events
                .iter()
                .any(|e| matches!(&e.event, RunEvent::RunCompleted { .. })));
        }
    }

    // ===== Context optimization: dynamic threshold, micro-compaction, project rules =====
    mod context_optimization_tests {
        use super::super::*;
        use crate::test_support::*;
        use astra_model::{DeltaStream, ModelCapability, ModelRequest};
        use astra_tools::tool::ToolRegistry as R;
        use async_trait::async_trait;

        struct ContextWindowBackend(u32);

        #[async_trait]
        impl ModelBackend for ContextWindowBackend {
            fn capabilities(&self) -> ModelCapability {
                ModelCapability {
                    tool_call: true,
                    context_tokens: Some(self.0),
                    ..ModelCapability::default()
                }
            }

            async fn stream_completion(&self, _req: ModelRequest) -> Result<DeltaStream> {
                Ok(Box::pin(futures::stream::empty()))
            }
        }

        fn msg(role: Role, text: &str) -> ChatMessage {
            ChatMessage {
                role,
                content: vec![MessageContent::text(text)],
            }
        }

        fn tool_use(id: &str, name: &str) -> ChatMessage {
            ChatMessage {
                role: Role::Assistant,
                content: vec![MessageContent::ToolUse {
                    call: ToolCall {
                        id: id.into(),
                        call_id: None,
                        name: name.into(),
                        arguments: serde_json::json!({}),
                    },
                }],
            }
        }

        fn tool_result(id: &str, content: &str, is_error: bool) -> ChatMessage {
            ChatMessage {
                role: Role::User,
                content: vec![MessageContent::ToolResult {
                    call_id: id.into(),
                    content: content.into(),
                    is_error,
                }],
            }
        }

        fn eight_turns(tool: &str, content: &str) -> Vec<ChatMessage> {
            let mut messages = Vec::new();
            for i in 0..8 {
                messages.push(msg(Role::User, &format!("turn {i}")));
                messages.push(tool_use(&format!("c{i}"), tool));
                messages.push(tool_result(&format!("c{i}"), content, false));
            }
            messages
        }

        #[test]
        fn effective_threshold_scales_with_context_window() {
            let cfg = RunConfig::new("s", "");
            assert_eq!(
                effective_compact_threshold(&cfg, &ContextWindowBackend(200_000)),
                Some(156_000)
            );
            // Unknown window: keep the historical 60k default.
            assert_eq!(
                effective_compact_threshold(&cfg, &MockBackend::new(vec![])),
                Some(DEFAULT_AUTO_COMPACT_TOKENS)
            );

            let mut fixed = RunConfig::new("s", "");
            fixed.auto_compact_tokens = Some(10_000);
            assert_eq!(
                effective_compact_threshold(&fixed, &ContextWindowBackend(200_000)),
                Some(10_000)
            );

            let mut disabled = RunConfig::new("s", "");
            disabled.auto_compact_tokens = None;
            assert_eq!(
                effective_compact_threshold(&disabled, &ContextWindowBackend(200_000)),
                None
            );
        }

        #[test]
        fn micro_compact_folds_stale_large_reads_only() {
            let texts = TextPack::en();
            let view = eight_turns("read_file", &"x".repeat(3_000));
            let compacted = micro_compact_view(view.clone(), &texts);

            assert_eq!(compacted.len(), view.len(), "message count is preserved");
            // Turns 0 and 1 are older than the last six user turns.
            assert!(matches!(
                &compacted[2].content[0],
                MessageContent::ToolResult { content, .. } if content.contains("micro-compaction")
            ));
            assert!(matches!(
                &compacted[5].content[0],
                MessageContent::ToolResult { content, .. } if content.contains("micro-compaction")
            ));
            // The most recent result stays verbatim.
            match &compacted.last().unwrap().content[0] {
                MessageContent::ToolResult { content, .. } => assert_eq!(content.len(), 3_000),
                other => panic!("expected tool result, got {other:?}"),
            }
        }

        #[test]
        fn micro_compact_skips_small_results_errors_and_other_tools() {
            let texts = TextPack::en();
            let mut view = Vec::new();
            for i in 0..8 {
                view.push(msg(Role::User, &format!("turn {i}")));
                view.push(tool_use(&format!("small{i}"), "read_file"));
                view.push(tool_result(&format!("small{i}"), "tiny", false));
                view.push(tool_use(&format!("write{i}"), "write_file"));
                view.push(tool_result(&format!("write{i}"), &"y".repeat(3_000), false));
                view.push(tool_use(&format!("err{i}"), "read_file"));
                view.push(tool_result(&format!("err{i}"), &"z".repeat(3_000), true));
            }
            let compacted = micro_compact_view(view, &texts);
            // Old small read, old write result, and old error all stay.
            assert!(
                matches!(&compacted[2].content[0], MessageContent::ToolResult { content, .. } if content == "tiny")
            );
            assert!(
                matches!(&compacted[4].content[0], MessageContent::ToolResult { content, .. } if content.len() == 3_000)
            );
            assert!(
                matches!(&compacted[6].content[0], MessageContent::ToolResult { content, .. } if content.len() == 3_000)
            );
        }

        #[test]
        fn model_request_view_keeps_history_below_micro_compact_trigger() {
            let texts = TextPack::en();
            let view = eight_turns("read_file", &"x".repeat(3_000));
            // 1M threshold: 50% trigger is far above this tiny conversation.
            let out = model_request_view(&view, &texts, Some(1_000_000));
            match &out[2].content[0] {
                MessageContent::ToolResult { content, .. } => assert_eq!(content.len(), 3_000),
                other => panic!("expected tool result, got {other:?}"),
            }
        }

        #[tokio::test]
        async fn project_rules_load_agents_and_sorted_rules() {
            let dir = tempfile::tempdir().unwrap();
            tokio::fs::write(dir.path().join("AGENTS.md"), "Always answer in Chinese.")
                .await
                .unwrap();
            tokio::fs::create_dir_all(dir.path().join(".astra/rules"))
                .await
                .unwrap();
            tokio::fs::write(dir.path().join(".astra/rules/b.md"), "Rule B")
                .await
                .unwrap();
            tokio::fs::write(dir.path().join(".astra/rules/a.md"), "Rule A")
                .await
                .unwrap();

            let section = load_project_rules(Some(dir.path()), &TextPack::en())
                .await
                .expect("rules section");
            assert!(section.contains("PROJECT RULES"));
            assert!(section.contains("Always answer in Chinese."));
            assert!(section.contains("Rule A") && section.contains("Rule B"));
            assert!(
                section.find("a.md").unwrap() < section.find("b.md").unwrap(),
                "rule files are sorted by name"
            );
            assert!(load_project_rules(None, &TextPack::en()).await.is_none());
        }

        #[tokio::test]
        async fn project_rules_are_injected_into_system_prompt() {
            let dir = tempfile::tempdir().unwrap();
            tokio::fs::write(dir.path().join("AGENTS.md"), "RULE: be terse")
                .await
                .unwrap();
            let backend = Arc::new(SystemCaptureBackend::new(vec![text_turn("ok")]));
            let policy = ToolPolicy {
                allowed_readonly: vec![],
                confirm_tools: vec![],
            };
            let (result, _) = run_execute(
                backend.clone(),
                R::new(),
                text_config("s", "base prompt", policy),
                Some(dir.path().to_path_buf()),
                deny_bridge(),
                vec![user_msg("hi")],
            )
            .await;
            result.expect("run ok");

            let systems = backend
                .systems
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .clone();
            assert!(!systems.is_empty());
            for system in &systems {
                assert!(system.starts_with("base prompt"));
                assert!(system.contains("RULE: be terse"));
            }
        }

        #[tokio::test]
        async fn no_project_rules_keeps_prompt_byte_identical() {
            let dir = tempfile::tempdir().unwrap();
            let backend = Arc::new(SystemCaptureBackend::new(vec![text_turn("ok")]));
            let policy = ToolPolicy {
                allowed_readonly: vec![],
                confirm_tools: vec![],
            };
            let (result, _) = run_execute(
                backend.clone(),
                R::new(),
                text_config("s", "base prompt", policy),
                Some(dir.path().to_path_buf()),
                deny_bridge(),
                vec![user_msg("hi")],
            )
            .await;
            result.expect("run ok");
            for system in backend
                .systems
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .iter()
            {
                assert_eq!(system, "base prompt");
            }
        }
    }
}
