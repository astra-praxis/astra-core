//! Thread: the long-lived conversation layer.
//!
//! Responsibilities (aligned with the skill two-layer thread model):
//! - Owns the message sequence (the LLM-facing context) and project-bound context
//! - `send` starts a Run; the previous Run is cancelled before a new one starts
//! - UI consumes only the event stream (Envelope) and the Thread's message
//!   snapshots; it never depends on a concrete backend
//!
//! Phase 1 minimal implementation: no persistence (Phase 4), no context
//! compaction (Phase 5).

#[cfg(test)]
#[path = "run_history_suite.rs"]
mod run_history_suite;

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use tokio::sync::{mpsc, watch};
use tokio_util::sync::CancellationToken;

use crate::run::{
    classify_terminal, execute_outcome, CancelReason, RunConfig, RunEventStream, RunHandle,
    RunOutcome, RunResult, DEFAULT_AUTO_COMPACT_TOKENS, DEFAULT_MAX_TOOL_CALLS, DEFAULT_MAX_TURNS,
    EVENT_CHANNEL_CAPACITY,
};
use crate::thread_store::{ThreadId, ThreadRecord, ThreadStore};
use astra_error::{Error, Result};
use astra_events::{Envelope, RunEvent, RunStatus};
use astra_model::{ChatMessage, MessageContent, ModelBackend, Role};
use astra_permission::texts::{SharedTextPack, TextPack};
use astra_permission::{PermissionBridge, ToolPolicy};
use astra_tools::tool::ToolRegistry;

/// Cross-Run thread lifecycle state — a projection of `RunStatus`, never a
/// second state machine. Serializes for host IPC.
/// Delivered via a `watch` channel, not the Envelope stream (D2): lifecycle
/// transitions outlive a single Run's event stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ThreadState {
    /// No Run in flight (steady state; includes just-finished / failed /
    /// cancelled tails).
    Idle,
    /// A Run is executing (fine-grained phase via StatusChanged events).
    Running,
    /// A Run is paused on a permission confirm (thread-list attention badge).
    WaitingPermission,
}

pub struct ThreadConfig {
    pub session_id: String,
    pub system_prompt: String,
    /// None = pure chat mode (the caller controls the empty registry that
    /// registers no file tools)
    pub project_root: Option<PathBuf>,
    pub temperature: Option<f32>,
    pub max_tokens: Option<u32>,
    /// Maximum continuation turns (budget guard against infinite tool
    /// loops); defaults to DEFAULT_MAX_TURNS
    pub max_turns: u32,
    /// Tool-call budget per Run: caps the number of tool executions a Run
    /// may actually perform (None = unlimited); defaults to
    /// Some(DEFAULT_MAX_TOOL_CALLS)
    pub max_tool_calls: Option<u32>,
    /// Whole-run wall-clock budget flowing into `RunConfig.max_runtime`:
    /// when set, the Run enforces a deadline shared by the model stream,
    /// every tool execution and `ToolContext.deadline`. None = unlimited
    /// (default). Exposed at the SDK boundary so hosts never need the
    /// internal `run::execute` layer to bound a session.
    pub max_runtime: Option<std::time::Duration>,
    /// Context auto-compaction threshold (estimated token count); None = off.
    /// The default value scales with the backend's declared context window;
    /// any other explicit value is a fixed threshold.
    pub auto_compact_tokens: Option<u64>,
    /// Fraction of the model's real context window used when
    /// `auto_compact_tokens` is left at its default value (0.78 by default).
    pub auto_compact_ratio: f32,
    pub policy: ToolPolicy,
    /// External permission rule source (Phase 2): passed through to every
    /// Run and merged with `policy`, taking the stricter of the two
    pub rule_provider: Option<std::sync::Arc<dyn astra_permission::RuleProvider>>,
    /// Optional host precheck (session allowlist / strictly read-only shell):
    /// passed through to every Run, executed before the rule table.
    pub permission_precheck: Option<Arc<dyn astra_permission::PermissionPrecheck>>,
    /// Copy pack (defaults to English; hosts may inject a different
    /// language/tone)
    pub texts: SharedTextPack,
    /// Active skill passed through to every Run.
    /// Explicit host override — takes precedence over auto-resolution.
    pub active_skill: Option<astra_skill::Skill>,
    /// Skill library for auto-activation (Phase 2.5): each `send` resolves the
    /// user input against it when no explicit `active_skill` is set.
    /// `None` = no auto-activation (host resolves manually or runs skill-less).
    pub skill_registry: Option<std::sync::Arc<astra_skill::SkillRegistry>>,
    /// Artifact registry: passed through to
    /// every Run together with the thread id; artifacts from successful tool
    /// calls are recorded with thread attribution. `None` = artifacts stay
    /// ephemeral (event-only). `Thread::delete` also clears its records.
    pub artifact_registry: Option<std::sync::Arc<dyn crate::artifact_registry::ArtifactRegistry>>,
    /// Thinking passthrough defaults (`Thread::set_thinking` can toggle it
    /// mid-conversation and persist the change). `None` fields are omitted
    /// from the model request body (zero impact on strict gateways).
    pub thinking_enabled: Option<bool>,
    /// Thinking effort (e.g. "low" / "medium" / "high"); None is omitted
    /// from the request body
    pub thinking_effort: Option<String>,
    /// Execution Record sink: injected
    /// into every Run admitted by this thread, producing a bounded, sanitized
    /// per-run record. None = recording off (the default).
    pub execution_recorder: Option<std::sync::Arc<dyn crate::execution_record::ExecutionRecorder>>,
    /// Long-term memory capability (memory wiring): passed through to every
    /// Run, which recalls entries relevant to the user input into the system
    /// prompt (REMEMBERED CONTEXT). None = no memory (prompt byte-identical).
    /// Store/observe stays a host capability — it never flows through core.
    pub memory: Option<std::sync::Arc<dyn crate::memory::MemoryProvider>>,
    /// Upper bound of recalled entries per Run; defaults to
    /// DEFAULT_MEMORY_RECALL_LIMIT
    pub memory_recall_limit: usize,
}

impl ThreadConfig {
    pub fn new(session_id: impl Into<String>, system_prompt: impl Into<String>) -> Self {
        Self {
            session_id: session_id.into(),
            system_prompt: system_prompt.into(),
            project_root: None,
            temperature: None,
            max_tokens: None,
            max_turns: DEFAULT_MAX_TURNS,
            max_tool_calls: Some(DEFAULT_MAX_TOOL_CALLS),
            max_runtime: None,
            auto_compact_tokens: Some(DEFAULT_AUTO_COMPACT_TOKENS),
            auto_compact_ratio: crate::run::DEFAULT_AUTO_COMPACT_RATIO,
            policy: ToolPolicy::default(),
            rule_provider: None,
            permission_precheck: None,
            texts: Arc::new(TextPack::en()),
            active_skill: None,
            skill_registry: None,
            artifact_registry: None,
            thinking_enabled: None,
            thinking_effort: None,
            execution_recorder: None,
            memory: None,
            memory_recall_limit: crate::run::DEFAULT_MEMORY_RECALL_LIMIT,
        }
    }
}

pub struct Thread {
    // Fields marked `pub(crate)` are shared with the checkpoint restore
    // orchestration  — a sibling
    // module in the same crate, not an external consumer.
    pub(crate) config: ThreadConfig,
    backend: Arc<dyn ModelBackend>,
    registry: ToolRegistry,
    bridge: Arc<dyn PermissionBridge>,
    pub(crate) messages: Arc<Mutex<Vec<ChatMessage>>>,
    /// Admission slot: the active Run's token + cancellation-cause slot
    /// (`None` = idle). The cause is recorded by whoever cancels the Run with
    /// a reason more specific than the default `UserRequested`
    /// (supersession) and read by the run-task tail when settling the
    /// terminal outcome.
    pub(crate) active: Arc<Mutex<Option<ActiveRun>>>,

    /// Steering queue of the ACTIVE run (Zed-style mid-run input): the
    /// sender is installed when a Run starts and cleared when it settles;
    /// `steer` queues into it without cancelling the run. None = no run.
    pub(crate) steering: Arc<Mutex<Option<mpsc::Sender<ChatMessage>>>>,
    /// Serializes Run execution + write-through with lifecycle operations
    /// (delete / set_thinking / checkpoint create+restore).
    pub(crate) execution: Arc<tokio::sync::Mutex<()>>,
    pub(crate) deleted: Arc<AtomicBool>,
    /// Persistence boundary (Phase 3.2): `None` = pure in-memory mode.
    pub(crate) store: Option<Arc<dyn ThreadStore>>,
    pub(crate) thread_id: Option<ThreadId>,
    /// Number of in-memory messages already written through to the store.
    /// Shared across spawned Run tasks so a slow cancelled Run can never
    /// persist out of order: whoever flushes later sees a delta of nothing.
    pub(crate) persisted_len: Arc<Mutex<usize>>,
    /// Title not yet derived from the first user input (write-through init).
    title_pending: bool,
    /// Lifecycle state broadcaster: single
    /// writer is the per-Run forwarder task (D3); watch channel so hosts can
    /// observe without subscribing to the event stream (D2).
    pub(crate) state_tx: Arc<watch::Sender<ThreadState>>,
    /// Monotonic run generation (D4): bumped before the old Run is cancelled;
    /// stale forwarders must never write state (the late tail of a cancelled
    /// Run would otherwise flip the new Run back to Idle).
    pub(crate) run_generation: Arc<AtomicU64>,
    /// Thinking configuration (Zed mode: switchable mid-conversation, applies
    /// to every subsequent model request). Held separately from config so
    /// `set_thinking` needs no `&mut self`.
    thinking: Arc<Mutex<ThinkingSetting>>,
    /// Checkpoint restore in progress: admission
    /// gate — no new Run is admitted between the restore's cancel step and the
    /// rewind; otherwise a send admitted mid-restore would spawn a Run queued
    /// behind the restore on the execution lock with a pre-rewind snapshot.
    pub(crate) restoring: Arc<AtomicBool>,
}

/// Current thinking setting (mid-session switchable; see `Thread::set_thinking`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
struct ThinkingSetting {
    enabled: Option<bool>,
    effort: Option<String>,
}

/// Admission slot payload: the active Run's cancellation token plus the
/// shared cancellation-cause slot. `pub(crate)` because the `Thread.active`
/// field it populates is shared with the checkpoint restore orchestration.
#[derive(Clone)]
pub(crate) struct ActiveRun {
    token: CancellationToken,
    cause: CancelCause,
}

/// Shared per-Run cancellation cause. `None` = cancel via the default
/// (`UserRequested`); supersession records `SupersededByNewRun` before
/// cancelling the token. Read by the run-task tail when settling the
/// terminal outcome.
#[derive(Clone, Default)]
struct CancelCause(Arc<Mutex<Option<CancelReason>>>);

impl CancelCause {
    fn record(&self, reason: CancelReason) {
        *self
            .0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(reason);
    }

    fn take(&self) -> Option<CancelReason> {
        self.0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take()
    }
}

/// Writes `Failed` on drop when the run task died (panic unwind, unexpected
/// early return) before settling the outcome — `RunHandle::outcome` must
/// never hang. The normal path settles explicitly first, making this a no-op.
struct OutcomeGuard {
    tx: Arc<watch::Sender<Option<RunOutcome>>>,
}

impl OutcomeGuard {
    fn new(tx: Arc<watch::Sender<Option<RunOutcome>>>) -> Self {
        Self { tx }
    }
}

impl Drop for OutcomeGuard {
    fn drop(&mut self) {
        if self.tx.borrow().is_none() {
            let _ = self.tx.send(Some(RunOutcome::Failed {
                error: Error::Other("run task aborted before settling".into()),
            }));
        }
    }
}

impl From<&ThreadConfig> for ThinkingSetting {
    fn from(config: &ThreadConfig) -> Self {
        Self {
            enabled: config.thinking_enabled,
            effort: config.thinking_effort.clone(),
        }
    }
}

impl Thread {
    pub fn new(
        config: ThreadConfig,
        backend: Arc<dyn ModelBackend>,
        registry: ToolRegistry,
        bridge: Arc<dyn PermissionBridge>,
    ) -> Self {
        let thinking = ThinkingSetting::from(&config);
        Self {
            config,
            backend,
            registry,
            bridge,
            messages: Arc::new(Mutex::new(Vec::new())),
            active: Arc::new(Mutex::new(None)),
            execution: Arc::new(tokio::sync::Mutex::new(())),
            deleted: Arc::new(AtomicBool::new(false)),
            store: None,
            thread_id: None,
            persisted_len: Arc::new(Mutex::new(0)),
            title_pending: false,
            state_tx: Arc::new(watch::channel(ThreadState::Idle).0),
            run_generation: Arc::new(AtomicU64::new(0)),
            steering: Arc::new(Mutex::new(None)),
            thinking: Arc::new(Mutex::new(thinking)),
            restoring: Arc::new(AtomicBool::new(false)),
        }
    }

    /// Create a brand-new thread and persist its (empty) record.
    /// Title stays empty until the first write-through derives it from the
    /// first user input (host may override via `store.update`).
    pub async fn create(
        store: Arc<dyn ThreadStore>,
        config: ThreadConfig,
        backend: Arc<dyn ModelBackend>,
        registry: ToolRegistry,
        bridge: Arc<dyn PermissionBridge>,
    ) -> Result<Self> {
        let thinking = ThinkingSetting::from(&config);
        let record = store
            .create(ThreadRecord {
                id: String::new(),
                title: String::new(),
                created_at: 0,
                updated_at: 0,
                metadata: serde_json::Map::new(),
                thinking_enabled: config.thinking_enabled,
                thinking_effort: config.thinking_effort.clone(),
            })
            .await?;
        Ok(Self {
            config,
            backend,
            registry,
            bridge,
            messages: Arc::new(Mutex::new(Vec::new())),
            active: Arc::new(Mutex::new(None)),
            execution: Arc::new(tokio::sync::Mutex::new(())),
            deleted: Arc::new(AtomicBool::new(false)),
            store: Some(store),
            thread_id: Some(record.id),
            persisted_len: Arc::new(Mutex::new(0)),
            title_pending: true,
            state_tx: Arc::new(watch::channel(ThreadState::Idle).0),
            run_generation: Arc::new(AtomicU64::new(0)),
            steering: Arc::new(Mutex::new(None)),
            thinking: Arc::new(Mutex::new(thinking)),
            restoring: Arc::new(AtomicBool::new(false)),
        })
    }

    /// Restore a thread from the store: load record + all messages into the
    /// in-memory source of truth, then `send` can continue the conversation
    /// directly. Runtime config is reassembled by the host.
    pub async fn load(
        store: Arc<dyn ThreadStore>,
        id: &ThreadId,
        config: ThreadConfig,
        backend: Arc<dyn ModelBackend>,
        registry: ToolRegistry,
        bridge: Arc<dyn PermissionBridge>,
    ) -> Result<Self> {
        let record = store
            .get(id)
            .await?
            .ok_or_else(|| astra_error::Error::NotFound(format!("thread: {id}")))?;
        let records = store.messages(id).await?;
        let messages: Vec<ChatMessage> = records.into_iter().map(|r| r.message).collect();
        let title_pending = record.title.is_empty();
        let persisted_len = messages.len();
        // Thinking restore: the persisted value wins; when an old record left
        // it unset (None), fall back to the host config default
        let thinking = ThinkingSetting {
            enabled: record.thinking_enabled.or(config.thinking_enabled),
            effort: record
                .thinking_effort
                .clone()
                .or_else(|| config.thinking_effort.clone()),
        };
        Ok(Self {
            config,
            backend,
            registry,
            bridge,
            messages: Arc::new(Mutex::new(messages)),
            active: Arc::new(Mutex::new(None)),
            execution: Arc::new(tokio::sync::Mutex::new(())),
            deleted: Arc::new(AtomicBool::new(false)),
            store: Some(store),
            thread_id: Some(record.id),
            persisted_len: Arc::new(Mutex::new(persisted_len)),
            title_pending,
            state_tx: Arc::new(watch::channel(ThreadState::Idle).0),
            run_generation: Arc::new(AtomicU64::new(0)),
            steering: Arc::new(Mutex::new(None)),
            thinking: Arc::new(Mutex::new(thinking)),
            restoring: Arc::new(AtomicBool::new(false)),
        })
    }

    /// Persisted thread id (`None` for store-less threads).
    pub fn thread_id(&self) -> Option<&ThreadId> {
        self.thread_id.as_ref()
    }

    /// Delete this thread's persisted record (Phase 3) and artifact history.
    /// Store-less threads are a no-op —
    /// nothing was ever persisted. Idempotent.
    ///
    /// Fixed teardown order: artifacts first, then
    /// messages + thread record — an interrupted delete must never leave
    /// orphaned artifacts behind a missing thread.
    pub async fn delete(&self) -> Result<()> {
        let Some(tid) = &self.thread_id else {
            return Ok(());
        };
        {
            let active = self
                .active
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            self.deleted.store(true, Ordering::SeqCst);
            if let Some(run) = active.as_ref() {
                run.token.cancel();
            }
        }
        let _execution = self.execution.lock().await;
        if let Some(registry) = &self.config.artifact_registry {
            registry.delete_thread(tid).await?;
        }
        if let Some(store) = &self.store {
            store.delete(tid).await?;
        }
        Ok(())
    }

    /// Sends user input and starts one Run (returns immediately; events flow
    /// out through event_tx). A still-running previous Run is cancelled first
    /// (race rule: cancellation wins).
    ///
    /// Compatibility wrapper over [`Thread::try_send`]: a deleted thread
    /// yields an already-cancelled handle (no Run ever starts); hosts that
    /// need the rejection reason should call `try_send` directly.
    pub fn send(
        &self,
        user_text: impl Into<String>,
        event_tx: mpsc::Sender<Envelope>,
    ) -> RunHandle {
        match self.try_send(user_text, event_tx) {
            Ok(handle) => handle,
            Err(_) => RunHandle::rejected(),
        }
    }

    /// Like [`Thread::send`] but fails fast with `Error::NotFound` when the
    /// thread has been (or is being) deleted, instead of silently returning a
    /// cancelled handle. The lifecycle contract: after `delete` begins, no new
    /// Run is ever admitted — deletion is terminal for the admission gate
    /// even if a cleanup step fails (retry `delete` instead).
    pub fn try_send(
        &self,
        user_text: impl Into<String>,
        event_tx: mpsc::Sender<Envelope>,
    ) -> Result<RunHandle> {
        self.try_send_inner(vec![MessageContent::text(user_text)], event_tx, false)
    }

    /// Sends user input and starts one Run, creating the event channel
    /// internally: returns the [`RunHandle`] (cancel / terminal outcome) plus
    /// a pull-style [`RunEventStream`] (`next_event`).
    ///
    /// Single-consumer by design — the stream pairs 1:1 with this Run. Hosts
    /// that fan events out to several subscribers should keep using
    /// [`Thread::send`] with their own `mpsc::Sender` and forward themselves.
    /// A deleted thread yields an already-terminal handle and an immediately
    /// closed stream (compat path, mirrors [`Thread::send`]).
    pub fn send_stream(&self, user_text: impl Into<String>) -> (RunHandle, RunEventStream) {
        let (tx, rx) = mpsc::channel(EVENT_CHANNEL_CAPACITY);
        match self.try_send(user_text, tx) {
            Ok(handle) => (handle, RunEventStream::new(rx)),
            // The sender was moved into try_send; dropping the receiver side
            // of a failed admission would leak nothing — but try_send returns
            // Err only before using the channel, so hand back a closed stream.
            Err(_) => {
                let (dead_tx, dead_rx) = mpsc::channel(1);
                drop(dead_tx);
                (RunHandle::rejected(), RunEventStream::new(dead_rx))
            }
        }
    }

    /// Like [`Thread::send_stream`] but fails fast with `Error::NotFound`
    /// when the thread has been (or is being) deleted — same contract as
    /// [`Thread::try_send`] versus [`Thread::send`].
    pub fn try_send_stream(
        &self,
        user_text: impl Into<String>,
    ) -> Result<(RunHandle, RunEventStream)> {
        let (tx, rx) = mpsc::channel(EVENT_CHANNEL_CAPACITY);
        self.try_send(user_text, tx)
            .map(|handle| (handle, RunEventStream::new(rx)))
    }

    /// Send structured user input, preserving text/image block order.
    ///
    /// Only `Text` and `Image` blocks are accepted. Images must pass the backend
    /// vision check and the shared image budget for the post-compaction history
    /// plus this input. Rejection leaves history and any active Run unchanged;
    /// no events are emitted. Accepted input follows the same cancellation and
    /// write-through persistence lifecycle as [`Thread::try_send`].
    ///
    /// Content must contain at least one block. Runtime validation
    /// still runs before completion/compaction, including tool output produced
    /// by an earlier Run after this admission check.
    pub fn try_send_content(
        &self,
        content: Vec<MessageContent>,
        event_tx: mpsc::Sender<Envelope>,
    ) -> Result<RunHandle> {
        self.try_send_inner(content, event_tx, true)
    }

    /// Zed-style steering: queue a user message into the ACTIVE run's next
    /// turn boundary — no cancellation, no new Run. Errors when no run is
    /// active or the run settled before the message landed; the host should
    /// fall back to a normal send in that case. Best-effort by design: a
    /// message queued after the run's final turn-boundary drain is dropped
    /// (the run has already made its last request).
    pub async fn steer(&self, text: &str) -> Result<()> {
        let text = text.trim();
        if text.is_empty() {
            return Err(astra_error::Error::Model("steering input is empty".into()));
        }
        let tx = self
            .steering
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        let Some(tx) = tx else {
            return Err(astra_error::Error::Other(
                "no active run to steer".to_string(),
            ));
        };
        let message = ChatMessage {
            role: Role::User,
            content: vec![MessageContent::Text {
                text: text.to_string(),
            }],
        };
        tx.send(message).await.map_err(|_| {
            astra_error::Error::Other("run finished before the steer arrived".to_string())
        })
    }

    fn try_send_inner(
        &self,
        content: Vec<MessageContent>,
        event_tx: mpsc::Sender<Envelope>,
        validate_input: bool,
    ) -> Result<RunHandle> {
        // Admission and result commit share this lock: cancellation alone cannot
        // prevent a previously completed result from overwriting a new input.
        let mut admission = self
            .active
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if self.deleted.load(Ordering::SeqCst) {
            return Err(astra_error::Error::NotFound(format!(
                "thread deleted: {}",
                self.config.session_id
            )));
        }
        // Checkpoint restore in progress: the
        // in-flight restore will rewind this thread — a Run admitted now would
        // queue behind it on the execution lock with a pre-rewind snapshot.
        if self.restoring.load(Ordering::SeqCst) {
            return Err(astra_error::Error::Other(format!(
                "thread is restoring a checkpoint: {}",
                self.config.session_id
            )));
        }
        let message = ChatMessage {
            role: Role::User,
            content,
        };
        if validate_input {
            if message.content.is_empty() {
                return Err(astra_error::Error::Model(
                    "user input requires at least one text or image block".into(),
                ));
            }
            if message.content.iter().any(|part| {
                !matches!(
                    part,
                    MessageContent::Text { .. } | MessageContent::Image { .. }
                )
            }) {
                return Err(astra_error::Error::Model(
                    "user input accepts only text and image blocks".into(),
                ));
            }
            let mut view = crate::run::request_view(
                &self
                    .messages
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner()),
            );
            view.push(message.clone());
            // Budget-selected view: old tool images yield in the *view* (never
            // in history) so a new user message is not rejected by stale
            // inline images; genuine user-upload overflow still fails loudly.
            let view = crate::run::select_image_view(&view);
            astra_model::image::validate_images(&view, self.backend.capabilities().vision)?;
        }
        // Skill matching uses text only; encoded image data must never enter it.
        let user_text = message
            .content
            .iter()
            .filter_map(|part| match part {
                MessageContent::Text { text } => Some(text.as_str()),
                _ => None,
            })
            .collect::<Vec<_>>()
            .join("\n");

        // 1. Claim a new generation (race rule: the old forwarder may no
        // longer write state from this moment on), then cancel the old Run
        // (cancellation wins) — D4
        let generation = self.run_generation.fetch_add(1, Ordering::SeqCst) + 1;
        if let Some(old) = admission.take() {
            tracing::info!(session_id = %self.config.session_id, "cancelling the in-flight previous Run");
            // Record the cause BEFORE cancelling so the old Run's tail reports
            // `Cancelled { SupersededByNewRun }`, not a user-requested cancel.
            old.cause.record(CancelReason::SupersededByNewRun);
            old.token.cancel();
        }

        // 2. Push the user message into the sequence
        self.messages
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(message);

        // 3. Assemble the Run and spawn it
        // Per-Run outcome watch: the run task is the single writer (terminal
        // value written last, panic-guarded); hosts subscribe via RunHandle.
        let token = CancellationToken::new();
        let cause = CancelCause::default();
        *admission = Some(ActiveRun {
            token: token.clone(),
            cause: cause.clone(),
        });
        drop(admission);
        let (outcome_tx, outcome_rx) = watch::channel(None);
        let outcome_tx = Arc::new(outcome_tx);
        let handle = RunHandle::new(token.clone(), outcome_rx);

        let mut config = RunConfig::new(&self.config.session_id, &self.config.system_prompt);
        config.temperature = self.config.temperature;
        config.max_tokens = self.config.max_tokens;
        config.max_turns = self.config.max_turns;
        config.max_tool_calls = self.config.max_tool_calls;
        config.max_runtime = self.config.max_runtime;
        config.auto_compact_tokens = self.config.auto_compact_tokens;
        config.auto_compact_ratio = self.config.auto_compact_ratio;
        config.policy = self.config.policy.clone();
        config.rule_provider = self.config.rule_provider.clone();
        config.permission_precheck = self.config.permission_precheck.clone();
        config.texts = Arc::clone(&self.config.texts);
        config.active_skill = self.config.active_skill.clone();
        // Thinking config takes the current value (Zed mode: switchable
        // mid-conversation, applies to this and subsequent Runs)
        let thinking = self
            .thinking
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        config.thinking = astra_model::ThinkingConfig {
            enabled: thinking.enabled,
            effort: thinking.effort,
        };
        // Phase 4.1: registry + thread attribution flow
        // into every Run; recording itself happens in run.rs after
        // `ToolCallCompleted`.
        config.artifact_registry = self.config.artifact_registry.clone();
        config.thread_id = self.thread_id.clone();
        // Execution Record v1: the host-injected sink is passed down with
        // every Run (recording itself happens at the existing event emission
        // points in run.rs)
        config.execution_recorder = self.config.execution_recorder.clone();
        // Memory wiring: the provider is recalled against each Run's latest
        // user input inside run.rs (recall only; store/observe stays host-side)
        config.memory = self.config.memory.clone();
        config.memory_recall_limit = self.config.memory_recall_limit;
        // Steering channel for THIS run: `steer` queues into it, run_loop
        // drains at turn boundaries. Cleared on settle (guarded by the
        // generation so a newer run's channel is never wiped).
        let (steer_tx, steer_rx) = mpsc::channel::<ChatMessage>(32);
        *self
            .steering
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(steer_tx);
        config.steering = Some(Arc::new(std::sync::Mutex::new(steer_rx)));

        // Phase 2.5: auto-activate a skill by keyword-resolving the user input.
        // Explicit host `active_skill` wins (host override, never loosened);
        // the requirements.tools guard inside `execute` still applies downstream.
        if config.active_skill.is_none() {
            if let Some(skills) = &self.config.skill_registry {
                if let Some(hit) = skills.resolve(&user_text) {
                    tracing::info!(
                        session_id = %self.config.session_id,
                        skill = %hit.id,
                        "skill auto-activated from user input"
                    );
                    config.active_skill = Some(hit.clone());
                }
            }
        }

        let backend = Arc::clone(&self.backend);
        let registry = self.registry.clone();
        let bridge = Arc::clone(&self.bridge);
        let project_root = self.config.project_root.clone();
        let messages_arc = Arc::clone(&self.messages);
        let store = self.store.clone();
        let thread_id = self.thread_id.clone();
        let persisted_len = Arc::clone(&self.persisted_len);
        let title_pending = self.title_pending;
        let spawn_token = token.clone();
        let outcome_cause = cause;

        // Phase 8.1: execute writes into an
        // intermediate channel; a forwarder task relays each Envelope to the
        // host verbatim (no reordering) and is the SINGLE state writer —
        // Running on start, WaitingPermission / Running projected from
        // StatusChanged, Idle when the stream closes (any Ok/Err/cancel tail).
        let (fwd_tx, mut fwd_rx) = mpsc::channel::<Envelope>(4096);
        let state_tx = Arc::clone(&self.state_tx);
        let run_generation = Arc::clone(&self.run_generation);
        tokio::spawn(async move {
            if run_generation.load(Ordering::SeqCst) == generation {
                state_tx.send_replace(ThreadState::Running);
            }
            while let Some(envelope) = fwd_rx.recv().await {
                if let RunEvent::StatusChanged { status } = &envelope.event {
                    if run_generation.load(Ordering::SeqCst) == generation {
                        let next = match status {
                            RunStatus::AwaitingPermission => ThreadState::WaitingPermission,
                            _ => ThreadState::Running,
                        };
                        state_tx.send_replace(next);
                    }
                }
                // Host receiver may be gone; keep draining so state tracking
                // and the final Idle write stay correct.
                if event_tx.send(envelope).await.is_err() {
                    continue;
                }
            }
            if run_generation.load(Ordering::SeqCst) == generation {
                state_tx.send_replace(ThreadState::Idle);
            }
        });

        let execution = Arc::clone(&self.execution);
        let deleted = Arc::clone(&self.deleted);
        let admission = Arc::clone(&self.active);
        let generation_counter = Arc::clone(&self.run_generation);
        let steering_slot = Arc::clone(&self.steering);

        tokio::spawn(async move {
            // Panic/lifetime guard first: any early return or unwind below
            // still settles the outcome (Failed), so consumers never hang.
            let _outcome_guard = OutcomeGuard::new(Arc::clone(&outcome_tx));
            // Serialize execution and write-through, including cancelled tails.
            let _execution = execution.lock().await;
            if deleted.load(Ordering::SeqCst) {
                let _ = outcome_tx.send(Some(RunOutcome::Cancelled {
                    reason: CancelReason::UserRequested,
                }));
                return;
            }
            // Keep the stream alive until memory commit and persistence finish.
            let completion_tx = fwd_tx.clone();
            let snapshot = messages_arc
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .clone();
            let base_len = snapshot.len();

            // ===== Phase 3.3 增量钩子装配（惰性前缀冲刷） =====
            // store 的 append 是纯尾部追加：Run 产出的消息要增量落盘，前缀
            // （本次输入 + 历史待重试尾）必须先持久化。前缀冲刷惰性到第一次
            // 钩子调用时才执行——没有增量消息就零额外写入、零行为变化，也
            // 不阻塞 Run 启动（store 慢/被门禁拦住时，Run 照常跑，仅第一次
            // 钩子调用处等待）。任何一次 append 失败后永久禁用（本次 Run
            // 内），失败后缀由 Run 结束的 write-through 按序重试——避免乱序。
            //
            // hook_flushed 用独立计数而不直接推进 persisted_len：钩子 flush
            // 时消息还在 execute 的局部 vec 里（outcome 后才 splice 进内存），
            // 提前推进共享 watermark 会让结束时 min(pl, mem.len) 把最终
            // 回复的 delta 钳成空。splice 之后再并入（见下方）。
            #[derive(Default)]
            struct FlushState {
                prefix_done: std::sync::atomic::AtomicBool,
                failed: std::sync::atomic::AtomicBool,
                hook_flushed: std::sync::atomic::AtomicUsize,
                title_done: std::sync::atomic::AtomicBool,
            }
            let flush_state = Arc::new(FlushState::default());
            if let (Some(store), Some(tid)) = (store.as_ref(), thread_id.as_ref()) {
                let store = Arc::clone(store);
                let tid = tid.clone();
                let snapshot = snapshot.clone();
                let persisted_len = Arc::clone(&persisted_len);
                let title_pending = title_pending;
                let state = Arc::clone(&flush_state);
                config.message_flush = Some(Arc::new(move |msg: ChatMessage| {
                    let store = Arc::clone(&store);
                    let tid = tid.clone();
                    let snapshot = snapshot.clone();
                    let persisted_len = Arc::clone(&persisted_len);
                    let state = Arc::clone(&state);
                    Box::pin(async move {
                        if state.failed.load(Ordering::SeqCst) {
                            return;
                        }
                        // 首次调用：先按序落盘前缀（从当前 watermark 到
                        // base_len），再落盘本条消息。标题初始化也在这里做：
                        // 前缀覆盖本次输入；若留给 Run 结束，delta 里只剩最终
                        // 回复，会把回复内容误设为标题。
                        if !state.prefix_done.swap(true, Ordering::SeqCst) {
                            let base_len = snapshot.len();
                            let prefix = {
                                let pl = persisted_len
                                    .lock()
                                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                                let from = (*pl).min(base_len);
                                snapshot[from..].to_vec()
                            };
                            let mut prefix_ok = true;
                            for pmsg in &prefix {
                                if let Err(e) = store.append_message(&tid, pmsg.clone()).await {
                                    tracing::warn!(
                                        thread_id = %tid,
                                        error = %e,
                                        "thread incremental prefix flush failed; falling back to run-end write-through"
                                    );
                                    prefix_ok = false;
                                    break;
                                }
                                *persisted_len
                                    .lock()
                                    .unwrap_or_else(|poisoned| poisoned.into_inner()) += 1;
                            }
                            if !prefix_ok {
                                state.failed.store(true, Ordering::SeqCst);
                                return;
                            }
                            if title_pending {
                                if let Some(text) = prefix.iter().find_map(|m| {
                                    m.content.iter().find_map(|c| match c {
                                        MessageContent::Text { text } => Some(text.clone()),
                                        _ => None,
                                    })
                                }) {
                                    let title: String = text.trim().chars().take(30).collect();
                                    if let Ok(Some(mut rec)) = store.get(&tid).await {
                                        if rec.title.is_empty() {
                                            rec.title = title;
                                            let _ = store.update(rec).await;
                                        }
                                    }
                                }
                            }
                            state.title_done.store(true, Ordering::SeqCst);
                        }
                        match store.append_message(&tid, msg).await {
                            Ok(_) => {
                                state.hook_flushed.fetch_add(1, Ordering::SeqCst);
                            }
                            Err(e) => {
                                tracing::warn!(
                                    thread_id = %tid,
                                    error = %e,
                                    "thread incremental flush failed; remaining suffix left for run-end write-through"
                                );
                                state.failed.store(true, Ordering::SeqCst);
                            }
                        }
                    }) as futures::future::BoxFuture<'static, ()>
                })
                    as std::sync::Arc<
                        dyn Fn(ChatMessage) -> futures::future::BoxFuture<'static, ()>
                            + Send
                            + Sync,
                    >);
            }

            let mut outcome = if spawn_token.is_cancelled() {
                RunResult {
                    messages: snapshot,
                    result: Err(astra_error::Error::Cancelled),
                }
            } else {
                execute_outcome(
                    backend,
                    registry,
                    config,
                    project_root,
                    bridge,
                    snapshot,
                    fwd_tx,
                    spawn_token,
                )
                .await
            };
            // Final assistant message for the terminal outcome — captured
            // before the history splice below consumes the message vec.
            let final_message = outcome
                .messages
                .iter()
                .rev()
                .find(|m| m.role == Role::Assistant)
                .cloned();
            {
                let _admission = admission
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                if !deleted.load(Ordering::SeqCst) {
                    // A stale final reply must not answer the newer input. Successful
                    // Runs end with one text reply; retain all preceding tool history.
                    if generation_counter.load(Ordering::SeqCst) != generation
                        && outcome.result.is_ok()
                        && outcome.messages.len() > base_len
                    {
                        outcome.messages.pop();
                    }
                    // Execution serializes Run writers; admission only appends input.
                    // Insert this Run's suffix before input admitted after its snapshot,
                    // even on failure or cancellation, without replacing that input.
                    messages_arc
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner())
                        .splice(
                            base_len..base_len,
                            outcome.messages.into_iter().skip(base_len),
                        );
                }
            }
            // Settle the steering slot: only when this run is still the
            // current generation (a newer run owns the slot otherwise).
            if generation_counter.load(Ordering::SeqCst) == generation {
                *steering_slot
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner()) = None;
            }

            // 并入增量钩子已落盘的条数：此时本 Run 产出的消息已通过上方
            // splice 进入内存，watermark 重新满足 persisted_len ≤ mem.len，
            // 结束时 write-through 的 delta 自然只剩未被钩子覆盖的尾部
            // （最终回复 + 运行期间新准入的输入）。
            *persisted_len
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()) +=
                flush_state.hook_flushed.load(Ordering::SeqCst);

            // Phase 3.2 write-through: persist the in-memory delta beyond what
            // earlier Runs already flushed. The shared `persisted_len` watermark
            // makes this safe across concurrent spawned tasks (a slow cancelled
            // Run flushing late simply sees an empty delta), so the persisted
            // order always matches in-memory order. Delta covers user input +
            // produced messages regardless of Ok / Err / cancel outcome.
            //
            // Failure semantics: a failing
            // append only warns and breaks — the watermark never advances past
            // a failed message, so the failed suffix stays pending and the
            // next Run's tail retries it in order. No event is emitted for a
            // write-through failure and the lifecycle state still settles to
            // Idle: stream closure means "the tail finished", not "every
            // message is durable". Hosts that need a durability confirmation
            // must reconcile against the store.
            if let (Some(store), Some(tid)) = (store, thread_id) {
                let delta = {
                    let pl = persisted_len
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    let mem = messages_arc
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner())
                        .clone();
                    let from = (*pl).min(mem.len());
                    mem[from..].to_vec()
                };
                if !delta.is_empty() {
                    // One-time title init from the first user input. Skipped when the
                    // incremental hook already initialized it from the prefix
                    // (otherwise the delta here holds only the final reply,
                    // which must not become the title).
                    if title_pending && !flush_state.title_done.load(Ordering::SeqCst) {
                        if let Some(text) = delta.iter().find_map(|m| {
                            m.content.iter().find_map(|c| match c {
                                MessageContent::Text { text } => Some(text.clone()),
                                _ => None,
                            })
                        }) {
                            let title: String = text.trim().chars().take(30).collect();
                            match store.get(&tid).await {
                                Ok(Some(mut rec)) if rec.title.is_empty() => {
                                    rec.title = title;
                                    let _ = store.update(rec).await;
                                }
                                _ => {}
                            }
                        }
                    }
                    for msg in &delta {
                        if let Err(e) = store.append_message(&tid, msg.clone()).await {
                            // Leave the failed suffix pending for the next Run.
                            // Never acknowledge an append that did not succeed.
                            tracing::warn!(
                                thread_id = %tid,
                                error = %e,
                                "thread write-through failed; suffix left pending for the next Run's tail to retry"
                            );
                            break;
                        }
                        *persisted_len
                            .lock()
                            .unwrap_or_else(|poisoned| poisoned.into_inner()) += 1;
                    }
                }
            }
            drop(completion_tx);
            // Settle the per-Run outcome as the LAST action of this task:
            // observing a terminal outcome implies the event stream closed,
            // the history was merged and write-through executed. A recorded cause (supersession) wins
            // over the raw result: a stale Run whose final reply was
            // discarded reports Cancelled, not Completed.
            let terminal = match outcome_cause.take() {
                Some(reason) => RunOutcome::Cancelled { reason },
                None => classify_terminal(outcome.result, final_message),
            };
            let _ = outcome_tx.send(Some(terminal));
        });

        Ok(handle)
    }

    /// Snapshot of the current message sequence (for persistence and UI restore)
    pub fn messages(&self) -> Vec<ChatMessage> {
        self.messages
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    pub fn history_len(&self) -> usize {
        self.messages
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .len()
    }

    // ===== Conversation rewind (host "edit & resend" / rewind flows) =====

    /// Anchor seq that precedes the Nth-from-end user turn (`1` = the last
    /// user message). Reads the persisted records — the in-memory sequence
    /// carries no seq — and returns the seq of the record before the target
    /// user message (`0` = rewind to an empty thread). The anchor is derived
    /// from the neighboring record instead of `seq - 1` so it stays valid
    /// even when seqs are sparse after a rewind.
    pub async fn anchor_before_user_turn(&self, turns_back: u32) -> Result<u64> {
        let store = self
            .store
            .as_ref()
            .ok_or_else(|| Error::Other("thread store closed".into()))?;
        let tid = self
            .thread_id
            .as_ref()
            .ok_or_else(|| Error::Other("thread id unavailable".into()))?;
        let records = store.messages(tid).await?;
        let mut seen: u32 = 0;
        for (index, record) in records.iter().enumerate().rev() {
            if record.message.role != Role::User {
                continue;
            }
            seen += 1;
            if seen == turns_back {
                return Ok(if index == 0 {
                    0
                } else {
                    records[index - 1].seq
                });
            }
        }
        Err(Error::Other(format!(
            "user turn not found: turns_back={turns_back}"
        )))
    }

    /// Rewind the conversation to `anchor` (messages with seq <= anchor are
    /// kept). Protocol steps 1–5 of the checkpoint restore
    /// (checkpoint_runtime): cancel the active Run so it starts converging
    /// now, wait for it to truly finish (execution lock covers memory commit
    /// AND the write-through tail), fence the generation, then rebuild the
    /// in-memory source of truth from the store — cursor and buffer state
    /// come from the store, never from `messages.len`; un-persisted
    /// in-memory suffixes above the anchor are dropped.
    /// Conversation-only: no workspace restore or artifact reconciliation.
    pub async fn rewind_to(&self, anchor: u64) -> Result<()> {
        if let Some(run) = self
            .active
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take()
        {
            run.token.cancel();
        }
        let _execution = self.execution.lock().await;
        self.run_generation.fetch_add(1, Ordering::SeqCst);
        self.state_tx.send_replace(ThreadState::Idle);
        let store = self
            .store
            .as_ref()
            .ok_or_else(|| Error::Other("thread store closed".into()))?;
        let tid = self
            .thread_id
            .as_ref()
            .ok_or_else(|| Error::Other("thread id unavailable".into()))?;
        store.rewind_messages_to(tid, anchor).await?;
        let records = store.messages(tid).await?;
        {
            let mut messages = self
                .messages
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            *messages = records.into_iter().map(|r| r.message).collect();
            *self
                .persisted_len
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()) = messages.len();
        }
        Ok(())
    }

    /// Current lifecycle state. For reactive UIs
    /// prefer [`Thread::subscribe`].
    pub fn state(&self) -> ThreadState {
        *self.state_tx.borrow()
    }

    /// Subscribe to lifecycle changes (watch channel; the current value is
    /// delivered immediately). Hosts use this for thread-list badges without
    /// subscribing to the per-Run event stream (D2).
    pub fn subscribe(&self) -> watch::Receiver<ThreadState> {
        self.state_tx.subscribe()
    }

    /// Cancel the in-flight Run, if any (D5). The resulting `Idle` arrives
    /// through the forwarder's stream-close path — cancel itself never
    /// writes state.
    pub fn cancel(&self) {
        if let Some(run) = self
            .active
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .take()
        {
            run.token.cancel();
        }
    }

    pub fn session_id(&self) -> &str {
        &self.config.session_id
    }

    /// The tool registry this thread's runs execute against. Per-session hosts
    /// inject a session-specific registry (ask_user, filesystem state) —
    /// exposed so callers/tests can inspect the actual injected toolset.
    pub fn tool_registry(&self) -> &ToolRegistry {
        &self.registry
    }

    pub fn project_root(&self) -> Option<&PathBuf> {
        self.config.project_root.as_ref()
    }

    /// Snapshot of the current thinking configuration (for host UI echo)
    pub fn thinking(&self) -> (Option<bool>, Option<String>) {
        let t = self
            .thinking
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        (t.enabled, t.effort.clone())
    }

    /// Replace both thinking fields; `None` clears a field rather than keeping
    /// its previous value. Explicit settings override restored/configured values.
    /// Await completion before sending a Run that should use the new settings;
    /// already admitted Runs retain their thinking snapshot.
    ///
    /// Waits for execution/write-through and serializes with other setters and
    /// deletion on this Thread. A deleted thread or missing record returns
    /// `Error::NotFound`; store errors propagate unchanged. Memory changes only
    /// after the store update succeeds (or immediately under the lock without a
    /// store). No detached persistence task is spawned. External store writers
    /// and separately loaded Thread instances do not share this lock.
    ///
    /// Dropping the future does not guarantee rollback of an in-flight store
    /// operation. Restore still falls back to config defaults for stored `None`.
    /// Gateway support is not validated here: unsupported thinking settings
    /// remain real model errors reported through RunFailed.
    pub async fn set_thinking(&self, enabled: Option<bool>, effort: Option<String>) -> Result<()> {
        let _execution = self.execution.lock().await;
        if self.deleted.load(Ordering::SeqCst) {
            return Err(astra_error::Error::NotFound(format!(
                "thread deleted: {}",
                self.config.session_id
            )));
        }
        if let (Some(store), Some(tid)) = (&self.store, &self.thread_id) {
            let mut record = store
                .get(tid)
                .await?
                .ok_or_else(|| astra_error::Error::NotFound(format!("thread: {tid}")))?;
            record.thinking_enabled = enabled;
            record.thinking_effort = effort.clone();
            store.update(record).await?;
        }
        tracing::info!(
            session_id = %self.config.session_id,
            ?enabled,
            ?effort,
            "thinking settings updated for subsequent Runs"
        );
        *self
            .thinking
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = ThinkingSetting { enabled, effort };
        Ok(())
    }

    /// Create a checkpoint.
    /// Thin wrapper over `checkpoint_runtime::create_checkpoint` — the
    /// orchestration lives there so a future second recovery target
    /// (Workflow/Task) can promote it into a CheckpointCoordinator without
    /// touching Thread's public surface. Requires a persisted thread
    /// (store-less threads have no cursor to anchor).
    pub async fn create_checkpoint(
        &self,
        checkpoints: std::sync::Arc<dyn crate::checkpoint::CheckpointStore>,
        workspace: Option<std::sync::Arc<dyn crate::checkpoint::WorkspaceCheckpoint>>,
        kind: crate::checkpoint::CheckpointKind,
        parent_id: Option<crate::checkpoint::CheckpointId>,
        events: Option<mpsc::Sender<Envelope>>,
    ) -> Result<crate::checkpoint::CheckpointRecord> {
        crate::checkpoint_runtime::create_checkpoint(
            self,
            checkpoints,
            workspace,
            kind,
            parent_id,
            events,
        )
        .await
    }

    /// Restore to a checkpoint.
    /// Thin wrapper over `checkpoint_runtime::restore_checkpoint`. Returns a
    /// reconcile report (workspace coverage + artifact audit); the conversation
    /// is rewound to the anchor and the in-memory source of truth is rebuilt
    /// from the store.
    pub async fn restore_checkpoint(
        &self,
        checkpoints: std::sync::Arc<dyn crate::checkpoint::CheckpointStore>,
        checkpoint_id: &crate::checkpoint::CheckpointId,
        workspace: Option<std::sync::Arc<dyn crate::checkpoint::WorkspaceCheckpoint>>,
        events: Option<mpsc::Sender<Envelope>>,
    ) -> Result<crate::checkpoint_runtime::RestoreReport> {
        crate::checkpoint_runtime::restore_checkpoint(
            self,
            checkpoints,
            checkpoint_id,
            workspace,
            events,
        )
        .await
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{
        text_turn, tool_call_delta, wait_until, EchoTool, HangingBackend, MockBackend,
        RequestCaptureBackend, SystemCaptureBackend,
    };
    use astra_model::Delta;
    use astra_permission::{AutoBridge, Decision, ToolPolicy};
    use astra_tools::tool::ToolRegistry as R;
    use async_trait::async_trait;
    use std::collections::VecDeque;
    use std::time::Duration;

    fn deny_policy() -> ToolPolicy {
        ToolPolicy {
            allowed_readonly: vec![],
            confirm_tools: vec![],
        }
    }

    fn make_thread(
        turns: Vec<Vec<Delta>>,
    ) -> (Thread, mpsc::Sender<Envelope>, mpsc::Receiver<Envelope>) {
        let backend: Arc<dyn ModelBackend> = Arc::new(MockBackend::new(turns));
        let mut config = ThreadConfig::new("t1", "系统提示");
        config.policy = deny_policy();
        let thread = Thread::new(
            config,
            backend,
            R::new(),
            Arc::new(AutoBridge(Decision::Deny)),
        );
        let (tx, rx) = mpsc::channel(4096);
        (thread, tx, rx)
    }

    // ===== Execution Record v1: host-injected sink passed down with each Run =====

    // ===== Memory wiring: ThreadConfig.memory flows into every Run =====

    /// One-hit provider recording every (query, limit) pair.
    struct RecordingMemory {
        queries: Mutex<Vec<(String, usize)>>,
    }

    impl RecordingMemory {
        fn new() -> Self {
            Self {
                queries: Mutex::new(Vec::new()),
            }
        }
    }

    #[async_trait]
    impl crate::memory::MemoryProvider for RecordingMemory {
        async fn store(
            &self,
            mut entry: crate::memory::MemoryEntry,
        ) -> astra_error::Result<crate::memory::MemoryEntry> {
            entry.id = "stored".into();
            Ok(entry)
        }

        async fn search(
            &self,
            query: &str,
            _scope: Option<crate::memory::MemoryScope>,
            limit: usize,
        ) -> astra_error::Result<Vec<crate::memory::MemoryEntry>> {
            self.queries
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .push((query.to_owned(), limit));
            Ok(vec![crate::memory::MemoryEntry {
                id: "m1".into(),
                scope: crate::memory::MemoryScope::User,
                content: "用户偏好深色主题".into(),
                created_at: 0,
                metadata: serde_json::Map::new(),
            }])
        }
    }

    #[tokio::test]
    async fn send_passes_memory_to_run() {
        let memory = Arc::new(RecordingMemory::new());
        let mut config = ThreadConfig::new("t1", "系统提示");
        config.policy = deny_policy();
        config.memory = Some(memory.clone());
        config.memory_recall_limit = 3;
        let backend = Arc::new(SystemCaptureBackend::new(vec![text_turn("回复")]));
        let thread = Thread::new(
            config,
            backend.clone(),
            R::new(),
            Arc::new(AutoBridge(Decision::Deny)),
        );
        let (tx, mut rx) = mpsc::channel(4096);
        let _handle = thread.send("帮我配一下主题", tx);
        wait_until(
            || thread.history_len() == 2,
            "waiting for the Run to write back the message sequence",
        )
        .await;
        while rx.recv().await.is_some() {}

        // The user input reached the provider with the thread's limit...
        assert_eq!(
            memory
                .queries
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .as_slice(),
            [("帮我配一下主题".to_string(), 3)]
        );
        // ...and the hit landed in the model's system prompt.
        let systems = backend
            .systems
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        assert!(!systems.is_empty());
        assert!(systems
            .iter()
            .all(|s| s.contains("REMEMBERED CONTEXT") && s.contains("用户偏好深色主题")));
    }

    #[tokio::test]
    async fn thread_run_produces_execution_record() {
        let recorder = Arc::new(crate::execution_record::InMemoryExecutionRecorder::default());
        let mut config = ThreadConfig::new("t1", "系统提示");
        config.policy = deny_policy();
        config.execution_recorder = Some(recorder.clone());
        let backend = Arc::new(MockBackend::new(vec![text_turn("回复")]));
        let thread = Thread::new(
            config,
            backend,
            R::new(),
            Arc::new(AutoBridge(Decision::Deny)),
        );
        let (tx, mut rx) = mpsc::channel(4096);
        let _handle = thread.send("你好", tx);
        wait_until(
            || thread.history_len() == 2,
            "waiting for the Run to write back the message sequence",
        )
        .await;
        while rx.recv().await.is_some() {}
        let records = recorder.records();
        assert_eq!(records.len(), 1, "同 run_id 终态替换 Running 快照");
        let record = &records[0];
        assert_eq!(record.thread_id, thread.thread_id().cloned());
        assert!(matches!(
            record.outcome,
            crate::execution_record::RunRecordOutcome::Completed
        ));
        assert!(record.complete);
    }

    #[tokio::test]
    async fn send_passes_active_skill_to_run() {
        // Skill v1: ThreadConfig.active_skill must reach every model request
        let backend = Arc::new(SystemCaptureBackend::new(vec![vec![Delta::Text {
            text: "回复".into(),
        }]]));
        let mut config = ThreadConfig::new("t1", "你是通用助手");
        config.policy = deny_policy();
        config.active_skill = Some(astra_skill::Skill {
            id: "bid-writer".into(),
            version: "1".into(),
            name: "投标文件助手".into(),
            description: "测试".into(),
            instructions: "你是标书专家。".into(),
            triggers: vec![],
            required_tools: vec![],
            resources: vec![],
        });
        let thread = Thread::new(
            config,
            backend.clone(),
            R::new(),
            Arc::new(AutoBridge(Decision::Deny)),
        );
        let (tx, mut rx) = mpsc::channel(4096);
        let _handle = thread.send("写标书", tx);
        wait_until(
            || thread.history_len() == 2,
            "waiting for the Run to write back the message sequence",
        )
        .await;

        let systems = backend
            .systems
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        assert!(!systems.is_empty());
        for system in &systems {
            assert!(system.starts_with("你是通用助手"));
            assert!(system.contains("ACTIVE SKILL: 投标文件助手"));
            assert!(system.contains("你是标书专家。"));
        }
        while rx.recv().await.is_some() {}
    }

    // ===== Phase 2.5: Skill auto-activation (resolver wiring) =====

    /// Assembles a real, loadable skill library in a temp dir (goes through
    /// the full loader path). dir_tag isolates parallel tests' directories
    /// (remove/create races — same-named dirs would delete each other)
    fn write_skill_dir(dir_tag: &str, name: &str, skill_md: &str, yaml: Option<&str>) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("astra-thread-skill-{dir_tag}"));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(dir.join(name)).unwrap();
        std::fs::write(dir.join(name).join("SKILL.md"), skill_md).unwrap();
        if let Some(y) = yaml {
            std::fs::write(dir.join(name).join("skill.yaml"), y).unwrap();
        }
        dir
    }

    #[tokio::test]
    async fn send_auto_resolves_skill_and_injects_prompt() {
        // user input hits triggers → auto-activate → system prompt contains the ACTIVE SKILL section
        let dir = write_skill_dir(
            "auto-bid",
            "bid-writer",
            "---\nname: 投标文件助手\ndescription: 自动生成投标文件\n---\n你是标书专家。",
            Some("id: bid-writer\nversion: \"1\"\ntriggers:\n  keywords:\n    - 标书\n"),
        );
        let loaded = astra_skill::SkillRegistry::load(&dir);
        assert!(
            loaded.warnings.is_empty(),
            "skill load must not produce warnings: {:?}",
            loaded.warnings
        );

        let backend = Arc::new(SystemCaptureBackend::new(vec![vec![Delta::Text {
            text: "回复".into(),
        }]]));
        let mut config = ThreadConfig::new("t1", "你是通用助手");
        config.policy = deny_policy();
        config.skill_registry = Some(Arc::new(loaded.registry));
        let thread = Thread::new(
            config,
            backend.clone(),
            R::new(),
            Arc::new(AutoBridge(Decision::Deny)),
        );
        let (tx, mut rx) = mpsc::channel(4096);
        let _handle = thread.send("帮我做一份标书", tx);
        wait_until(
            || thread.history_len() == 2,
            "waiting for the Run to write back the message sequence",
        )
        .await;

        let systems = backend
            .systems
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        assert!(!systems.is_empty());
        for system in &systems {
            assert!(system.starts_with("你是通用助手"));
            assert!(system.contains("ACTIVE SKILL: 投标文件助手"));
            assert!(system.contains("你是标书专家。"));
        }
        while rx.recv().await.is_some() {}
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[tokio::test]
    async fn explicit_active_skill_wins_over_auto_resolve() {
        // The host-set explicit active_skill wins; auto-resolution never overrides it
        let dir = write_skill_dir(
            "explicit-bid",
            "bid-writer",
            "---\nname: 投标文件助手\ndescription: x\n---\n自动技能指令。",
            Some("id: bid-writer\nversion: \"1\"\ntriggers:\n  keywords:\n    - 标书\n"),
        );
        let loaded = astra_skill::SkillRegistry::load(&dir);

        let backend = Arc::new(SystemCaptureBackend::new(vec![vec![Delta::Text {
            text: "回复".into(),
        }]]));
        let mut config = ThreadConfig::new("t1", "你是通用助手");
        config.policy = deny_policy();
        config.skill_registry = Some(Arc::new(loaded.registry));
        config.active_skill = Some(astra_skill::Skill {
            id: "code-reviewer".into(),
            version: "1".into(),
            name: "代码评审员".into(),
            description: "x".into(),
            instructions: "显式注入的评审指令。".into(),
            triggers: vec![],
            required_tools: vec![],
            resources: vec![],
        });
        let thread = Thread::new(
            config,
            backend.clone(),
            R::new(),
            Arc::new(AutoBridge(Decision::Deny)),
        );
        let (tx, mut rx) = mpsc::channel(4096);
        let _handle = thread.send("帮我做标书", tx);
        wait_until(
            || thread.history_len() == 2,
            "waiting for the Run to write back the message sequence",
        )
        .await;

        let systems = backend
            .systems
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        assert!(!systems.is_empty());
        for system in &systems {
            assert!(system.contains("ACTIVE SKILL: 代码评审员"));
            assert!(system.contains("显式注入的评审指令。"));
            assert!(
                !system.contains("投标文件助手"),
                "auto-resolution must not override the explicit setting"
            );
        }
        while rx.recv().await.is_some() {}
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[tokio::test]
    async fn auto_resolved_skill_with_missing_tools_degrades() {
        // auto-activated skill requires an unregistered tool → the execute startup guard degrades:
        // the Run proceeds normally and the system prompt returns byte-for-byte to the skill-less state
        let dir = write_skill_dir(
            "degrade-pdf",
            "pdf-agent",
            "---\nname: PDF 助手\ndescription: x\n---\n需要 pdf_reader。",
            Some("id: pdf-agent\nversion: \"1\"\ntriggers:\n  keywords:\n    - pdf\nrequirements:\n  tools:\n    - pdf_reader\n"),
        );
        let loaded = astra_skill::SkillRegistry::load(&dir);

        let backend = Arc::new(SystemCaptureBackend::new(vec![vec![Delta::Text {
            text: "回复".into(),
        }]]));
        let mut config = ThreadConfig::new("t1", "你是通用助手");
        config.policy = deny_policy();
        config.skill_registry = Some(Arc::new(loaded.registry));
        let thread = Thread::new(
            config,
            backend.clone(),
            R::new(), // empty registry: pdf_reader does not exist
            Arc::new(AutoBridge(Decision::Deny)),
        );
        let (tx, mut rx) = mpsc::channel(4096);
        let _handle = thread.send("解析这份 pdf", tx);
        wait_until(
            || thread.history_len() == 2,
            "waiting for the Run to write back the message sequence",
        )
        .await;

        let systems = backend
            .systems
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone();
        assert!(!systems.is_empty());
        for system in &systems {
            assert_eq!(
                system, "你是通用助手",
                "after degradation the system prompt must be byte-for-byte unchanged"
            );
        }
        while rx.recv().await.is_some() {}
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[tokio::test]
    async fn send_accumulates_messages_after_run_completes() {
        let (thread, tx, mut rx) = make_thread(vec![vec![Delta::Text {
            text: "回复".into(),
        }]]);
        let _handle = thread.send("问题", tx);
        wait_until(
            || thread.history_len() == 2,
            "waiting for the Run to write back the message sequence",
        )
        .await;

        let messages = thread.messages();
        assert!(matches!(&messages[0].role, Role::User));
        assert!(matches!(
            &messages[1].content[0],
            MessageContent::Text { text } if text == "回复"
        ));
        // Drain the event channel (the spawned execute holds a sender until it returns)
        while rx.recv().await.is_some() {}
    }

    #[tokio::test]
    async fn send_twice_runs_sequential_turns() {
        let (thread, tx, mut rx) = make_thread(vec![
            vec![Delta::Text {
                text: "一答".into(),
            }],
            vec![Delta::Text {
                text: "二答".into(),
            }],
        ]);
        let _h1 = thread.send("一问", tx.clone());
        wait_until(|| thread.history_len() == 2, "turn 1 complete").await;

        let _h2 = thread.send("二问", tx.clone());
        wait_until(|| thread.history_len() == 4, "turn 2 complete").await;

        let messages = thread.messages();
        assert!(matches!(
            &messages[1].content[0],
            MessageContent::Text { text } if text == "一答"
        ));
        assert!(matches!(
            &messages[3].content[0],
            MessageContent::Text { text } if text == "二答"
        ));
        drop(tx); // holding tx in the test would keep recv() from ever returning None
        while rx.recv().await.is_some() {}
    }

    #[tokio::test]
    async fn new_send_cancels_previous_active_run() {
        // The old Run hangs on HangingBackend; the second send must cancel it first
        let backend: Arc<dyn ModelBackend> = Arc::new(HangingBackend);
        let mut config = ThreadConfig::new("t1", "");
        config.policy = deny_policy();
        let thread = Thread::new(
            config,
            backend,
            R::new(),
            Arc::new(AutoBridge(Decision::Deny)),
        );
        let (tx, mut rx) = mpsc::channel(1024);

        let h1 = thread.send("第一个长问题", tx.clone());
        // Wait until the old Run has actually started (first event received)
        wait_until(|| rx.try_recv().is_ok(), "old Run started").await;
        assert!(!h1.is_cancelled());

        let h2 = thread.send("第二个问题", tx.clone());
        assert!(h1.is_cancelled(), "old Run should be cancelled");
        assert!(!h2.is_cancelled(), "new Run unaffected");

        // The old Run's cancelled terminal event flows out
        let mut saw_cancelled = false;
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        while tokio::time::Instant::now() < deadline {
            match rx.try_recv() {
                Ok(env) => {
                    if matches!(env.event, astra_events::RunEvent::RunCancelled) {
                        saw_cancelled = true;
                    }
                }
                Err(_) => tokio::time::sleep(Duration::from_millis(10)).await,
            }
            if saw_cancelled {
                break;
            }
        }
        assert!(saw_cancelled, "old Run should emit RunCancelled");
    }

    #[tokio::test]
    async fn failed_run_keeps_partial_messages_but_next_send_continues() {
        // Turn 1 backend fails outright → the message sequence keeps only the user input; a new turn still continues
        struct FailingBackend;
        #[async_trait]
        impl ModelBackend for FailingBackend {
            async fn stream_completion(
                &self,
                _req: astra_model::ModelRequest,
            ) -> astra_error::Result<astra_model::DeltaStream> {
                Err(astra_error::Error::Model("网关不可用".into()))
            }
        }

        let backend: Arc<dyn ModelBackend> = Arc::new(FailingBackend);
        let mut config = ThreadConfig::new("t1", "");
        config.policy = deny_policy();
        let thread = Thread::new(
            config,
            backend,
            R::new(),
            Arc::new(AutoBridge(Decision::Deny)),
        );
        let (tx, mut rx) = mpsc::channel(1024);

        let _h = thread.send("问题", tx.clone());
        wait_until(
            || {
                rx.try_recv()
                    .is_ok_and(|e| matches!(e.event, astra_events::RunEvent::RunFailed { .. }))
            },
            "waiting for RunFailed",
        )
        .await;
        assert_eq!(thread.history_len(), 1, "failure keeps only the user input");
        assert_eq!(thread.session_id(), "t1");
        assert!(thread.project_root().is_none());
    }

    #[tokio::test]
    async fn thread_max_tool_calls_reaches_run_budget() {
        // ThreadConfig.max_tool_calls must flow into every Run: with budget = 1,
        // the first echo executes and the second turn fails with RunFailed
        // before executing another tool
        let log = Arc::new(Mutex::new(Vec::new()));
        let mut config = ThreadConfig::new("t1", "");
        config.policy = deny_policy();
        config.policy.allowed_readonly.push("echo".into());
        config.max_tool_calls = Some(1);
        let thread = Thread::new(
            config,
            Arc::new(MockBackend::new(vec![
                vec![tool_call_delta("t1", "echo")],
                vec![tool_call_delta("t2", "echo")],
            ])),
            R::new().register(EchoTool::ok("echo", "工具输出", Arc::clone(&log))),
            Arc::new(AutoBridge(Decision::Deny)),
        );
        let (tx, mut rx) = mpsc::channel(1024);
        let _h = thread.send("问题", tx.clone());
        wait_until(
            || {
                rx.try_recv()
                    .is_ok_and(|e| matches!(e.event, astra_events::RunEvent::RunFailed { .. }))
            },
            "waiting for RunFailed (budget exhausted)",
        )
        .await;
        assert_eq!(
            log.lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .len(),
            1,
            "only the first tool call executes within the budget"
        );
        drop(tx); // release the test-side sender so the drain below can end
        while rx.recv().await.is_some() {}
    }

    // ===== Phase 3.1/3.2: ThreadStore wiring =====

    use crate::thread_store::{InMemoryThreadStore, ThreadStore};

    /// FailingStore: create succeeds, append_message always fails (verifies
    /// graceful degradation without punching through)
    struct FailingStore;

    #[async_trait::async_trait]
    impl ThreadStore for FailingStore {
        async fn create(
            &self,
            record: crate::thread_store::ThreadRecord,
        ) -> astra_error::Result<crate::thread_store::ThreadRecord> {
            Ok(record)
        }
        async fn get(
            &self,
            _id: &crate::thread_store::ThreadId,
        ) -> astra_error::Result<Option<crate::thread_store::ThreadRecord>> {
            Ok(None)
        }
        async fn update(
            &self,
            _record: crate::thread_store::ThreadRecord,
        ) -> astra_error::Result<()> {
            Ok(())
        }
        async fn append_message(
            &self,
            _thread_id: &crate::thread_store::ThreadId,
            _message: ChatMessage,
        ) -> astra_error::Result<crate::thread_store::MessageRecord> {
            Err(astra_error::Error::Other("存储盘已满".into()))
        }
        async fn messages(
            &self,
            _thread_id: &crate::thread_store::ThreadId,
        ) -> astra_error::Result<Vec<crate::thread_store::MessageRecord>> {
            Ok(vec![])
        }
        async fn rewind_messages_to(
            &self,
            _thread_id: &crate::thread_store::ThreadId,
            _seq: u64,
        ) -> astra_error::Result<()> {
            Err(astra_error::Error::Other("存储盘已满".into()))
        }
        async fn delete(&self, _id: &crate::thread_store::ThreadId) -> astra_error::Result<()> {
            Ok(())
        }
        async fn list(
            &self,
            _query: crate::thread_store::ThreadQuery,
        ) -> astra_error::Result<Vec<crate::thread_store::ThreadRecord>> {
            Ok(vec![])
        }
    }

    #[tokio::test]
    async fn store_roundtrip_matches_uninterrupted_session() {
        // Closed-loop acceptance: create → send (with a tool call)
        // → drop → load → send continues → history matches the uninterrupted session
        // message-for-message in json.
        let make_registry = || {
            let log = Arc::new(Mutex::new(Vec::new()));
            R::new().register(EchoTool::ok("echo", "工具输出", log))
        };
        let bridge: Arc<dyn PermissionBridge> = Arc::new(AutoBridge(Decision::Allow));

        // Session A: persisted closed loop (two MockBackend segments with drop + load in between)
        let store: Arc<dyn ThreadStore> = Arc::new(InMemoryThreadStore::new());
        let backend1: Arc<dyn ModelBackend> = Arc::new(MockBackend::new(vec![
            vec![tool_call_delta("c1", "echo")],
            text_turn("一答"),
        ]));
        let mut config = ThreadConfig::new("t1", "系统提示");
        config.policy = deny_policy();
        let thread = Thread::create(
            Arc::clone(&store),
            config,
            backend1,
            make_registry(),
            Arc::clone(&bridge),
        )
        .await
        .unwrap();
        let tid = thread.thread_id().unwrap().clone();

        // tx is moved directly into send; draining the event channel = spawned task
        // finished = write-through is durable (removes the drop→load race). After
        // draining, recv returns None instead of hanging.
        let (tx, mut rx) = mpsc::channel(4096);
        let _h = thread.send("一问", tx);
        wait_until(
            || thread.history_len() == 4, // user + assistant(tool_use) + tool_result + assistant
            "turn 1 (with tool call) complete",
        )
        .await;
        while rx.recv().await.is_some() {}
        drop(thread); // simulate the app shutting down

        // Restore: the new backend scripts only turn 2
        let backend2: Arc<dyn ModelBackend> = Arc::new(MockBackend::new(vec![text_turn("二答")]));
        let mut config2 = ThreadConfig::new("t1", "系统提示");
        config2.policy = deny_policy();
        let thread = Thread::load(
            Arc::clone(&store),
            &tid,
            config2,
            backend2,
            make_registry(),
            Arc::clone(&bridge),
        )
        .await
        .unwrap();
        assert_eq!(
            thread.history_len(),
            4,
            "history after restore must match what was persisted"
        );

        let (tx2, mut rx2) = mpsc::channel(4096);
        let _h = thread.send("二问", tx2);
        wait_until(|| thread.history_len() == 6, "turn 2 complete").await;
        while rx2.recv().await.is_some() {}
        let restored = thread.messages();
        drop(thread);

        // Session B (control): same script, uninterrupted
        let backend3: Arc<dyn ModelBackend> = Arc::new(MockBackend::new(vec![
            vec![tool_call_delta("c1", "echo")],
            text_turn("一答"),
            text_turn("二答"),
        ]));
        let mut config3 = ThreadConfig::new("t1", "系统提示");
        config3.policy = deny_policy();
        let thread_b = Thread::new(config3, backend3, make_registry(), Arc::clone(&bridge));
        let (tx_b, mut rx_b) = mpsc::channel(4096);
        let _h = thread_b.send("一问", tx_b.clone());
        wait_until(|| thread_b.history_len() == 4, "control turn 1 complete").await;
        let _h = thread_b.send("二问", tx_b.clone());
        wait_until(|| thread_b.history_len() == 6, "control turn 2 complete").await;
        drop(tx_b); // without dropping, draining never returns None (same trap as send_twice)
        while rx_b.recv().await.is_some() {}
        let control = thread_b.messages();

        // Message-for-message json equality (ChatMessage has no PartialEq; compare via serde)
        assert_eq!(restored.len(), control.len());
        for (a, b) in restored.iter().zip(control.iter()) {
            assert_eq!(
                serde_json::to_value(a).unwrap(),
                serde_json::to_value(b).unwrap()
            );
        }
    }

    #[tokio::test]
    async fn incremental_flush_persists_messages_during_run() {
        // Phase 3.3 验收：Run 仍在执行（工具挂在 gate 上）时，store 已增量
        // 落盘前缀（本次输入）+ assistant(tool_use)；Run 结束后 store 与
        // 内存全量一致。
        let gate = Arc::new(tokio::sync::Mutex::new(()));
        let entered = Arc::new(AtomicBool::new(false));
        let store: Arc<dyn ThreadStore> = Arc::new(InMemoryThreadStore::new());
        let backend: Arc<dyn ModelBackend> = Arc::new(MockBackend::new(vec![
            vec![tool_call_delta("c1", "gated_tool")],
            text_turn("终答"),
        ]));
        let mut config = ThreadConfig::new("t1", "系统提示");
        config.policy = ToolPolicy {
            allowed_readonly: vec!["gated_tool".into()],
            confirm_tools: vec![],
        };
        let thread = Thread::create(
            Arc::clone(&store),
            config,
            backend,
            R::new().register(GatedTool {
                name: "gated_tool".into(),
                gate: Arc::clone(&gate),
                entered: Arc::clone(&entered),
            }),
            Arc::new(AutoBridge(Decision::Allow)),
        )
        .await
        .unwrap();
        let tid = thread.thread_id().unwrap().clone();

        let _guard = gate.lock().await; // 工具挂在 gate 上，Run 停留在执行中
        let (tx, mut rx) = mpsc::channel(4096);
        let _h = thread.send("一问", tx);
        wait_until(|| entered.load(Ordering::SeqCst), "tool entered").await;

        // 工具已进入执行：钩子在工具执行前已把前缀 + assistant(tool_use)
        // 落盘（消息此时还在 execute 的局部 vec 里，尚未 splice 进内存）
        wait_until_eq_store(store.as_ref(), &tid, 2).await;
        assert_eq!(thread.state(), ThreadState::Running, "Run 仍在执行中");
        assert_eq!(
            thread.history_len(),
            1,
            "Run 产出未 splice 进内存，内存侧只有本次输入"
        );

        // 释放 gate：工具完成 → tool_result 增量落盘 → 最终回复由收尾
        // write-through 落盘（不经过钩子，保持 stale-pop 不变量）
        drop(_guard);
        wait_until(|| thread.history_len() == 4, "Run completes").await;
        while rx.recv().await.is_some() {}
        wait_until_eq_store(store.as_ref(), &tid, 4).await;

        let stored = messages_json(store.as_ref(), &tid).await;
        let memory = thread.messages();
        assert_eq!(stored.len(), memory.len());
        for (s, m) in stored.iter().zip(memory.iter()) {
            assert_eq!(s, &serde_json::to_value(m).unwrap());
        }
    }

    #[tokio::test]
    async fn incremental_flush_failure_falls_back_to_run_end_write_through() {
        // 钩子落盘失败 → 告警并永久禁用增量，watermark 不推进；失败后缀由
        // 后续 Run 的收尾 write-through 按序补齐。
        let fail = Arc::new(AtomicBool::new(true));
        let store = Arc::new(FlakyStore {
            inner: InMemoryThreadStore::new(),
            fail: Arc::clone(&fail),
        });
        let store_dyn: Arc<dyn ThreadStore> = Arc::clone(&store) as Arc<dyn ThreadStore>;
        let backend: Arc<dyn ModelBackend> = Arc::new(MockBackend::new(vec![
            vec![tool_call_delta("c1", "echo")],
            text_turn("一答"),
            text_turn("二答"),
        ]));
        let log = Arc::new(Mutex::new(Vec::new()));
        let mut config = ThreadConfig::new("t1", "系统提示");
        config.policy = deny_policy();
        let thread = Thread::create(
            Arc::clone(&store_dyn),
            config,
            backend,
            R::new().register(EchoTool::ok("echo", "工具输出", log)),
            Arc::new(AutoBridge(Decision::Allow)),
        )
        .await
        .unwrap();
        let tid = thread.thread_id().unwrap().clone();

        // Run 1：钩子首次调用即失败（前缀落盘失败），增量被禁用；收尾
        // write-through 也因 store 故障失败——Run 结束后 store 仍为空，
        // 内存权威不受影响。
        let (tx, mut rx) = mpsc::channel(4096);
        let _h = thread.send("一问", tx);
        wait_until(|| thread.history_len() == 4, "Run1 completes").await;
        while rx.recv().await.is_some() {}
        assert_eq!(
            store.inner.messages(&tid).await.unwrap().len(),
            0,
            "store 故障期间不产生任何落盘"
        );
        assert_eq!(thread.history_len(), 4, "内存权威不受 store 故障影响");

        // 故障恢复：Run 2（纯文本，钩子不触发）的收尾 write-through 从
        // watermark=0 出发，把整个失败后缀按序补齐。
        fail.store(false, Ordering::SeqCst);
        let (tx2, mut rx2) = mpsc::channel(4096);
        let _h2 = thread.send("二问", tx2);
        wait_until(|| thread.history_len() == 6, "Run2 completes").await;
        while rx2.recv().await.is_some() {}
        wait_until_eq_store(store_dyn.as_ref(), &tid, 6).await;

        let stored = messages_json(store_dyn.as_ref(), &tid).await;
        let memory = thread.messages();
        assert_eq!(stored.len(), memory.len());
        for (s, m) in stored.iter().zip(memory.iter()) {
            assert_eq!(s, &serde_json::to_value(m).unwrap());
        }
    }

    #[tokio::test]
    async fn store_failure_degrades_to_in_memory_mode() {
        // store append failure → warn degradation, send never punches through, the in-memory source of truth stays intact
        let store: Arc<dyn ThreadStore> = Arc::new(FailingStore);
        let backend: Arc<dyn ModelBackend> = Arc::new(MockBackend::new(vec![text_turn("回复")]));
        let mut config = ThreadConfig::new("t1", "系统提示");
        config.policy = deny_policy();
        let thread = Thread::create(
            store,
            config,
            backend,
            R::new(),
            Arc::new(AutoBridge(Decision::Deny)),
        )
        .await
        .unwrap();
        let (tx, mut rx) = mpsc::channel(4096);
        let _h = thread.send("问题", tx);
        wait_until(|| thread.history_len() == 2, "Run completes normally").await;

        let messages = thread.messages();
        assert!(matches!(messages[0].role, Role::User));
        assert!(matches!(
            &messages[1].content[0],
            MessageContent::Text { text } if text == "回复"
        ));
        while rx.recv().await.is_some() {}
    }

    #[tokio::test]
    async fn title_initialized_from_first_user_input_and_restored() {
        // create → send: the persisted title = first 30 chars of the first user input; load/restore never rewrites it
        let store: Arc<dyn ThreadStore> = Arc::new(InMemoryThreadStore::new());
        let backend: Arc<dyn ModelBackend> = Arc::new(MockBackend::new(vec![text_turn("回复")]));
        let mut config = ThreadConfig::new("t1", "系统提示");
        config.policy = deny_policy();
        let thread = Thread::create(
            Arc::clone(&store),
            config,
            backend,
            R::new(),
            Arc::new(AutoBridge(Decision::Deny)),
        )
        .await
        .unwrap();
        let tid = thread.thread_id().unwrap().clone();
        let long_input = "这是一条很长很长的用户输入需要被截断到三十个字符以内作为线程标题用";
        let (tx, mut rx) = mpsc::channel(4096);
        let _h = thread.send(long_input, tx);
        wait_until(|| thread.history_len() == 2, "Run completes").await;
        while rx.recv().await.is_some() {} // drain → write-through is durable

        let rec = store.get(&tid).await.unwrap().unwrap();
        let expect: String = long_input.chars().take(30).collect();
        assert_eq!(rec.title, expect);

        // After restore, send again: the title already exists and is not overwritten by the second turn's input
        let backend2: Arc<dyn ModelBackend> = Arc::new(MockBackend::new(vec![text_turn("再回复")]));
        let mut config2 = ThreadConfig::new("t1", "系统提示");
        config2.policy = deny_policy();
        let thread = Thread::load(
            Arc::clone(&store),
            &tid,
            config2,
            backend2,
            R::new(),
            Arc::new(AutoBridge(Decision::Deny)),
        )
        .await
        .unwrap();
        let (tx2, mut rx2) = mpsc::channel(4096);
        let _h = thread.send("第二条输入", tx2);
        wait_until(|| thread.history_len() == 4, "turn 2 complete").await;
        while rx2.recv().await.is_some() {}

        let rec = store.get(&tid).await.unwrap().unwrap();
        assert_eq!(rec.title, expect, "title is not rewritten after restore");
        // Persisted messages match memory (6 = 2 + 2 conversation turns)
        let msgs = store.messages(&tid).await.unwrap();
        assert_eq!(msgs.len(), thread.history_len());
        assert_eq!(msgs[0].seq, 1);
        assert_eq!(msgs[3].seq, 4);
    }

    // ===== Phase 4.1: cascading delete =====

    #[tokio::test]
    async fn delete_cascades_store_and_artifact_registry() {
        use crate::artifact_registry::{ArtifactRegistry, InMemoryArtifactRegistry};
        use astra_events::{Artifact, ArtifactKind};

        let store: Arc<dyn ThreadStore> = Arc::new(InMemoryThreadStore::new());
        let reg = Arc::new(InMemoryArtifactRegistry::new());
        let mut config = ThreadConfig::new("t1", "系统提示");
        config.artifact_registry = Some(reg.clone());
        let thread = Thread::create(
            Arc::clone(&store),
            config,
            Arc::new(MockBackend::new(vec![])),
            R::new(),
            Arc::new(AutoBridge(Decision::Deny)),
        )
        .await
        .unwrap();
        let tid = thread.thread_id().unwrap().clone();

        // Seed one artifact record directly
        reg.record(&tid, Artifact::new(ArtifactKind::FileChange, "out/a.md"))
            .await
            .unwrap();

        thread.delete().await.unwrap();

        // Thread record and artifact history are cleared together; repeated delete is idempotent
        assert!(store.get(&tid).await.unwrap().is_none());
        assert!(reg.list(&tid).await.unwrap().is_empty());
        thread.delete().await.unwrap();
    }

    #[tokio::test]
    async fn delete_storeless_thread_is_noop() {
        let thread = Thread::new(
            ThreadConfig::new("t1", "系统提示"),
            Arc::new(MockBackend::new(vec![])),
            R::new(),
            Arc::new(AutoBridge(Decision::Deny)),
        );
        // A never-persisted thread has no id and no store: delete returns Ok directly and never touches the registry
        thread.delete().await.unwrap();
    }

    // ===== Phase 8.1: ThreadState =====

    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Permission bridge that never decides (WaitingPermission projection + cancel back to Idle)
    struct PendingPermissionBridge;

    #[async_trait]
    impl PermissionBridge for PendingPermissionBridge {
        async fn request(&self, _req: astra_permission::PermissionRequest) -> Decision {
            std::future::pending().await
        }
    }

    /// Backend that emits a text delta after a delay (Running stability window / race sampling)
    struct DelayedTextBackend {
        millis: u64,
    }

    #[async_trait]
    impl ModelBackend for DelayedTextBackend {
        fn capabilities(&self) -> astra_model::ModelCapability {
            astra_model::ModelCapability {
                tool_call: true,
                ..astra_model::ModelCapability::default()
            }
        }

        async fn stream_completion(
            &self,
            _req: astra_model::ModelRequest,
        ) -> Result<astra_model::DeltaStream> {
            let delay = self.millis;
            let stream = futures::stream::once(async move {
                tokio::time::sleep(Duration::from_millis(delay)).await;
                Ok::<Delta, astra_error::Error>(Delta::Text {
                    text: "迟到的回复".into(),
                })
            });
            Ok(Box::pin(stream))
        }
    }

    /// Call 1 emits a tool-call delta (enters permission wait);
    /// call 2 emits text after a delay (widens Run2's execution window)
    struct ToolThenDelayedBackend {
        millis: u64,
        call_count: AtomicUsize,
    }

    #[async_trait]
    impl ModelBackend for ToolThenDelayedBackend {
        fn capabilities(&self) -> astra_model::ModelCapability {
            astra_model::ModelCapability {
                tool_call: true,
                ..astra_model::ModelCapability::default()
            }
        }

        async fn stream_completion(
            &self,
            _req: astra_model::ModelRequest,
        ) -> Result<astra_model::DeltaStream> {
            let n = self.call_count.fetch_add(1, Ordering::SeqCst);
            if n == 0 {
                let stream = futures::stream::once(async {
                    Ok::<Delta, astra_error::Error>(tool_call_delta("c1", "echo"))
                });
                return Ok(Box::pin(stream));
            }
            let delay = self.millis;
            let stream = futures::stream::once(async move {
                tokio::time::sleep(Duration::from_millis(delay)).await;
                Ok::<Delta, astra_error::Error>(Delta::Text {
                    text: "第二次回复".into(),
                })
            });
            Ok(Box::pin(stream))
        }
    }

    #[tokio::test]
    async fn thread_state_starts_idle_and_completes_back_to_idle() {
        let thread = Thread::new(
            ThreadConfig::new("t1", "系统提示"),
            Arc::new(MockBackend::new(vec![text_turn("答")])),
            R::new(),
            Arc::new(AutoBridge(Decision::Deny)),
        );
        assert_eq!(
            thread.state(),
            ThreadState::Idle,
            "starts Idle unconditionally"
        );

        let (tx, mut rx) = mpsc::channel(4096);
        let _h = thread.send("你好", tx);
        wait_until(|| thread.history_len() == 2, "Run completes").await;
        while rx.recv().await.is_some() {}
        // The event stream is closed = the forwarder's tail is scheduled; assert after one scheduling period
        wait_until(
            || thread.state() == ThreadState::Idle,
            "completes back to Idle",
        )
        .await;
    }

    #[tokio::test]
    async fn thread_state_running_during_run_and_visible_via_subscribe() {
        let thread = Thread::new(
            ThreadConfig::new("t1", "系统提示"),
            Arc::new(DelayedTextBackend { millis: 150 }),
            R::new(),
            Arc::new(AutoBridge(Decision::Deny)),
        );
        let state_rx = thread.subscribe();
        assert_eq!(
            *state_rx.borrow(),
            ThreadState::Idle,
            "subscribe delivers the current value immediately"
        );

        let (tx, mut rx) = mpsc::channel(4096);
        let _h = thread.send("你好", tx);

        // The forwarder writes Running as soon as it starts (the delayed backend guarantees a wide enough window)
        wait_until(
            || *state_rx.borrow() == ThreadState::Running,
            "subscribe channel observes Running",
        )
        .await;
        assert_eq!(thread.state(), ThreadState::Running);

        wait_until(|| thread.history_len() == 2, "Run completes").await;
        while rx.recv().await.is_some() {}
        wait_until(
            || thread.state() == ThreadState::Idle,
            "completes back to Idle",
        )
        .await;
    }

    #[tokio::test]
    async fn thread_state_waiting_permission_projected_and_cancel_returns_to_idle() {
        // confirm tool + a never-deciding bridge: the Run stalls in AwaitingPermission
        let mut config = ThreadConfig::new("t1", "系统提示");
        config.policy = ToolPolicy {
            allowed_readonly: vec![],
            confirm_tools: vec!["echo".into()],
        };
        let log = Arc::new(Mutex::new(Vec::new()));
        let thread = Thread::new(
            config,
            Arc::new(MockBackend::new(vec![vec![tool_call_delta("c1", "echo")]])),
            R::new().register(EchoTool::ok("echo", "输出", log)),
            Arc::new(PendingPermissionBridge),
        );
        let state_rx = thread.subscribe();

        let (tx, mut rx) = mpsc::channel(4096);
        let _h = thread.send("调用工具", tx);
        wait_until(
            || *state_rx.borrow() == ThreadState::WaitingPermission,
            "StatusChanged(AwaitingPermission) projects to WaitingPermission",
        )
        .await;

        // Thread::cancel never writes state directly: cancel → stream closes → forwarder writes Idle
        thread.cancel();
        wait_until(
            || *state_rx.borrow() == ThreadState::Idle,
            "after cancel, back to Idle via the stream-close path",
        )
        .await;
        while rx.recv().await.is_some() {}
    }

    #[tokio::test]
    async fn consecutive_send_stale_tail_never_flips_new_run_state() {
        // D4 race guard (key acceptance): Run1 stalls waiting for permission; send#2 claims a new
        // generation and cancels the old Run. The old forwarder closes quickly on cancellation —
        // if the guard failed, it would write Idle late and overwrite the new Run's Running.
        // Run2's delayed output widens the execution window; assertions sample the state.
        let mut config = ThreadConfig::new("t1", "系统提示");
        config.policy = ToolPolicy {
            allowed_readonly: vec![],
            confirm_tools: vec!["echo".into()],
        };
        let log = Arc::new(Mutex::new(Vec::new()));
        let registry = R::new().register(EchoTool::ok("echo", "输出", log));
        let backend = Arc::new(ToolThenDelayedBackend {
            millis: 250,
            call_count: AtomicUsize::new(0),
        });
        let thread = Thread::new(config, backend, registry, Arc::new(PendingPermissionBridge));

        // Run1: turn 1 emits a tool call → stalls in WaitingPermission
        let (tx1, mut rx1) = mpsc::channel(4096);
        let _h1 = thread.send("第一次", tx1);
        wait_until(
            || thread.state() == ThreadState::WaitingPermission,
            "Run1 enters the permission wait",
        )
        .await;

        // send#2: claims a new generation + cancels Run1; the new Run emits after 250ms
        let (tx2, mut rx2) = mpsc::channel(4096);
        let _h2 = thread.send("第二次", tx2);

        // Keep sampling within the old forwarder's close window (cancel propagation + queue drain):
        // it must never fall back to Idle — it must stay Running until Run2 truly completes.
        // The new forwarder starts and writes Running (residual watch stale values don't count).
        wait_until(
            || thread.state() == ThreadState::Running,
            "Run2 forwarder started",
        )
        .await;

        // Keep sampling within the old forwarder's close window: never back to WaitingPermission/Idle
        // (the guard failure mode: the old forwarder writes Idle late, overwriting Running)
        for _ in 0..15 {
            assert_eq!(
                thread.state(),
                ThreadState::Running,
                "a late-finishing old Run must not overwrite the new Run's state (D4 guard failure)"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }

        wait_until(|| thread.history_len() >= 2, "Run2 completes").await;
        while rx1.recv().await.is_some() {}
        while rx2.recv().await.is_some() {}
        wait_until(
            || thread.state() == ThreadState::Idle,
            "Run2 finishes back to Idle",
        )
        .await;
    }

    #[tokio::test]
    async fn cancel_when_idle_is_noop_and_stays_idle() {
        let thread = Thread::new(
            ThreadConfig::new("t1", "系统提示"),
            Arc::new(MockBackend::new(vec![])),
            R::new(),
            Arc::new(AutoBridge(Decision::Deny)),
        );
        thread.cancel();
        assert_eq!(
            thread.state(),
            ThreadState::Idle,
            "cancel while idle has no side effects"
        );
    }

    // ===== Lifecycle consistency regression tests (release hardening) =====
    // Deterministic interleavings via gates/notify — never sleep-based.

    use crate::artifact_registry::{ArtifactRegistry, InMemoryArtifactRegistry};
    use astra_events::{Artifact, ArtifactKind};
    use astra_model::{DeltaStream, ModelRequest};

    /// Store whose `append_message` blocks on a gate — freezes the
    /// write-through tail at a deterministic point.
    struct GatedStore {
        inner: InMemoryThreadStore,
        gate: Arc<tokio::sync::Mutex<()>>,
    }

    #[async_trait::async_trait]
    impl ThreadStore for GatedStore {
        async fn create(
            &self,
            record: crate::thread_store::ThreadRecord,
        ) -> astra_error::Result<crate::thread_store::ThreadRecord> {
            self.inner.create(record).await
        }
        async fn get(
            &self,
            id: &crate::thread_store::ThreadId,
        ) -> astra_error::Result<Option<crate::thread_store::ThreadRecord>> {
            self.inner.get(id).await
        }
        async fn update(
            &self,
            record: crate::thread_store::ThreadRecord,
        ) -> astra_error::Result<()> {
            self.inner.update(record).await
        }
        async fn append_message(
            &self,
            thread_id: &crate::thread_store::ThreadId,
            message: ChatMessage,
        ) -> astra_error::Result<crate::thread_store::MessageRecord> {
            let _guard = self.gate.lock().await;
            self.inner.append_message(thread_id, message).await
        }
        async fn messages(
            &self,
            thread_id: &crate::thread_store::ThreadId,
        ) -> astra_error::Result<Vec<crate::thread_store::MessageRecord>> {
            self.inner.messages(thread_id).await
        }
        async fn rewind_messages_to(
            &self,
            thread_id: &crate::thread_store::ThreadId,
            seq: u64,
        ) -> astra_error::Result<()> {
            let _guard = self.gate.lock().await;
            self.inner.rewind_messages_to(thread_id, seq).await
        }
        async fn delete(&self, id: &crate::thread_store::ThreadId) -> astra_error::Result<()> {
            self.inner.delete(id).await
        }
        async fn list(
            &self,
            query: crate::thread_store::ThreadQuery,
        ) -> astra_error::Result<Vec<crate::thread_store::ThreadRecord>> {
            self.inner.list(query).await
        }
    }

    /// Store whose `append_message` fails while `fail` is set — exercises the
    /// pending-suffix retry semantics of the write-through watermark.
    struct FlakyStore {
        inner: InMemoryThreadStore,
        fail: Arc<AtomicBool>,
    }

    #[async_trait::async_trait]
    impl ThreadStore for FlakyStore {
        async fn create(
            &self,
            record: crate::thread_store::ThreadRecord,
        ) -> astra_error::Result<crate::thread_store::ThreadRecord> {
            self.inner.create(record).await
        }
        async fn get(
            &self,
            id: &crate::thread_store::ThreadId,
        ) -> astra_error::Result<Option<crate::thread_store::ThreadRecord>> {
            self.inner.get(id).await
        }
        async fn update(
            &self,
            record: crate::thread_store::ThreadRecord,
        ) -> astra_error::Result<()> {
            self.inner.update(record).await
        }
        async fn append_message(
            &self,
            thread_id: &crate::thread_store::ThreadId,
            message: ChatMessage,
        ) -> astra_error::Result<crate::thread_store::MessageRecord> {
            if self.fail.load(Ordering::SeqCst) {
                return Err(astra_error::Error::Other("存储暂时不可用".into()));
            }
            self.inner.append_message(thread_id, message).await
        }
        async fn messages(
            &self,
            thread_id: &crate::thread_store::ThreadId,
        ) -> astra_error::Result<Vec<crate::thread_store::MessageRecord>> {
            self.inner.messages(thread_id).await
        }
        async fn rewind_messages_to(
            &self,
            thread_id: &crate::thread_store::ThreadId,
            seq: u64,
        ) -> astra_error::Result<()> {
            if self.fail.load(Ordering::SeqCst) {
                return Err(astra_error::Error::Other("存储暂时不可用".into()));
            }
            self.inner.rewind_messages_to(thread_id, seq).await
        }
        async fn delete(&self, id: &crate::thread_store::ThreadId) -> astra_error::Result<()> {
            self.inner.delete(id).await
        }
        async fn list(
            &self,
            query: crate::thread_store::ThreadQuery,
        ) -> astra_error::Result<Vec<crate::thread_store::ThreadRecord>> {
            self.inner.list(query).await
        }
    }

    /// Backend whose scripted turns are released one-by-one by a gate — holds
    /// a Run mid-stream deterministically; each call pops the next turn.
    struct GatedBackend {
        gate: Arc<tokio::sync::Mutex<()>>,
        entered: Arc<AtomicBool>,
        turns: Mutex<VecDeque<Vec<Delta>>>,
    }

    #[async_trait]
    impl ModelBackend for GatedBackend {
        fn capabilities(&self) -> astra_model::ModelCapability {
            astra_model::ModelCapability {
                tool_call: true,
                ..astra_model::ModelCapability::default()
            }
        }
        async fn stream_completion(&self, _req: ModelRequest) -> astra_error::Result<DeltaStream> {
            self.entered.store(true, Ordering::SeqCst);
            let _guard = self.gate.lock().await;
            let script = self
                .turns
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .pop_front()
                .unwrap_or_else(|| {
                    vec![Delta::Text {
                        text: "late".into(),
                    }]
                });
            Ok(Box::pin(futures::stream::iter(script.into_iter().map(Ok))))
        }
    }

    /// Tool that blocks on a gate until released or cancelled; returns an
    /// artifact when the gate (not the cancellation) wins.
    struct GatedTool {
        name: String,
        gate: Arc<tokio::sync::Mutex<()>>,
        entered: Arc<AtomicBool>,
    }

    #[async_trait]
    impl astra_tools::tool::AgentTool for GatedTool {
        fn name(&self) -> &str {
            &self.name
        }
        fn description(&self) -> &str {
            "gated test tool"
        }
        fn parameters_schema(&self) -> serde_json::Value {
            serde_json::json!({"type": "object", "properties": {"path": {"type": "string"}}})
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
            ctx: &astra_tools::tool::ToolContext,
        ) -> astra_error::Result<astra_tools::tool::ToolOutput> {
            self.entered.store(true, Ordering::SeqCst);
            let released = tokio::select! {
                biased;
                _ = async { let _g = self.gate.lock().await; } => true,
                _ = ctx.cancelled.cancelled() => false,
            };
            if released {
                Ok(astra_tools::tool::ToolOutput::with_artifacts(
                    "gated done",
                    vec![Artifact::new(ArtifactKind::FileChange, "late.txt")],
                ))
            } else {
                Ok(astra_tools::tool::ToolOutput::from("cancelled".to_string()))
            }
        }
    }

    async fn messages_json(
        store: &dyn ThreadStore,
        tid: &crate::thread_store::ThreadId,
    ) -> Vec<serde_json::Value> {
        store
            .messages(tid)
            .await
            .unwrap()
            .into_iter()
            .map(|r| serde_json::to_value(&r.message).unwrap())
            .collect()
    }

    /// A cancelled Run whose model output arrives only after a new send must
    /// never corrupt the sequence: memory keeps both inputs plus exactly one
    /// current-generation reply, and the store order matches memory order.
    ///
    /// Note: the cancelled Run may be dropped while still parked inside
    /// `stream_completion` (run_loop selects cancel vs stream setup), in which
    /// case it never pops a scripted turn — so either Run may consume the
    /// first turn. Both turns therefore carry the current-generation marker:
    /// the final committed reply must read "二答" either way.
    #[tokio::test]
    async fn stale_cancelled_run_never_overwrites_new_input() {
        let gate = Arc::new(tokio::sync::Mutex::new(()));
        let backend_entered = Arc::new(AtomicBool::new(false));
        let backend = Arc::new(GatedBackend {
            gate: Arc::clone(&gate),
            entered: Arc::clone(&backend_entered),
            // Both turns carry the current-generation marker: whichever Run
            // pops first, the committed result must read "二答" (the stale
            // Run's "一答" output, if any, is never committed).
            turns: Mutex::new(VecDeque::from(vec![text_turn("二答"), text_turn("二答")])),
        });
        let store: Arc<dyn ThreadStore> = Arc::new(InMemoryThreadStore::new());
        let mut config = ThreadConfig::new("t1", "系统提示");
        config.policy = deny_policy();
        let bridge: Arc<dyn PermissionBridge> = Arc::new(AutoBridge(Decision::Allow));
        let thread = Thread::create(
            Arc::clone(&store),
            config,
            backend,
            R::new(),
            Arc::clone(&bridge),
        )
        .await
        .unwrap();
        let tid = thread.thread_id().unwrap().clone();

        let _guard = gate.lock().await; // hold Run1 mid-stream
        let (tx1, _rx1) = mpsc::channel(4096);
        let _h1 = thread.send("一问", tx1);
        // Ensure Run1 is actually parked inside the model stream before the
        // new send cancels it — otherwise Run1 would be pre-cancelled without
        // ever reaching the backend and this test would not exercise the
        // stale-tail path.
        wait_until(
            || backend_entered.load(Ordering::SeqCst),
            "Run1 entered the model stream",
        )
        .await;
        let (tx2, mut rx2) = mpsc::channel(4096);
        let _h2 = thread.send("二问", tx2); // cancels Run1, bumps generation
        drop(_guard); // release Run1 — its output is now stale

        wait_until(|| thread.history_len() == 3, "Run2 completes").await;
        while rx2.recv().await.is_some() {}

        let messages = thread.messages();
        assert_eq!(messages.len(), 3);
        assert!(matches!(&messages[0].content[0], MessageContent::Text { text } if text == "一问"));
        assert!(matches!(&messages[1].content[0], MessageContent::Text { text } if text == "二问"));
        assert!(matches!(&messages[2].content[0], MessageContent::Text { text } if text == "二答"));

        // Store mirrors the committed memory order exactly (no 一答 anywhere).
        wait_until_eq_store(store.as_ref(), &tid, 3).await;
        assert_eq!(messages_json(store.as_ref(), &tid).await, {
            let mut v = Vec::new();
            for m in &messages {
                v.push(serde_json::to_value(m).unwrap());
            }
            v
        });
    }

    /// M0-C probe: two truly concurrent `try_send` calls on the SAME thread.
    ///
    /// Contract under test: admission is serialized
    /// by the `active` mutex and the second admission supersedes the first
    /// ("cancellation wins"), so exactly one of the two Runs is cancelled,
    /// the loser never commits state, and the final history is always
    /// [userA, userB, winner-reply] regardless of which task acquires the
    /// admission lock first. Both scripted turns carry the same marker:
    /// whichever turn the winner pops, the committed reply reads "终答".
    /// The gate is held until both admissions have returned, excluding the
    /// benign "first Run completed before the second try_send" sequential
    /// outcome — this loop is race-only, repeated 25x to sample interleavings.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn concurrent_try_send_on_same_thread_yields_single_winner() {
        for _ in 0..25 {
            let gate = Arc::new(tokio::sync::Mutex::new(()));
            let backend_entered = Arc::new(AtomicBool::new(false));
            let backend = Arc::new(GatedBackend {
                gate: Arc::clone(&gate),
                entered: Arc::clone(&backend_entered),
                turns: Mutex::new(VecDeque::from(vec![text_turn("终答"), text_turn("终答")])),
            });
            let store: Arc<dyn ThreadStore> = Arc::new(InMemoryThreadStore::new());
            let mut config = ThreadConfig::new("t1", "系统提示");
            config.policy = deny_policy();
            let thread = Arc::new(
                Thread::create(
                    Arc::clone(&store),
                    config,
                    backend,
                    R::new(),
                    Arc::new(AutoBridge(Decision::Allow)),
                )
                .await
                .unwrap(),
            );
            let tid = thread.thread_id().unwrap().clone();

            let guard = gate.lock().await;
            let barrier = Arc::new(tokio::sync::Barrier::new(2));
            let (ack_tx1, mut ack_rx1) = mpsc::channel::<RunHandle>(1);
            let (ack_tx2, mut ack_rx2) = mpsc::channel::<RunHandle>(1);
            let (tx1, mut rx1) = mpsc::channel(4096);
            let (tx2, mut rx2) = mpsc::channel(4096);

            let t1 = Arc::clone(&thread);
            let b1 = Arc::clone(&barrier);
            tokio::spawn(async move {
                b1.wait().await;
                let h = t1.try_send("A问", tx1).expect("admission must succeed");
                ack_tx1.send(h).await.unwrap();
            });
            let t2 = Arc::clone(&thread);
            let b2 = Arc::clone(&barrier);
            tokio::spawn(async move {
                b2.wait().await;
                let h = t2.try_send("B问", tx2).expect("admission must succeed");
                ack_tx2.send(h).await.unwrap();
            });

            // Both admissions have returned: the mutex has decided the winner.
            let h1 = ack_rx1.recv().await.unwrap();
            let h2 = ack_rx2.recv().await.unwrap();
            drop(guard);

            assert!(
                h1.is_cancelled() ^ h2.is_cancelled(),
                "exactly one of the two concurrent submissions must be cancelled"
            );

            wait_until(|| thread.history_len() == 3, "winner Run committed").await;
            while rx1.recv().await.is_some() {}
            while rx2.recv().await.is_some() {}

            let messages = thread.messages();
            assert_eq!(messages.len(), 3, "both user inputs + exactly one reply");
            let mut users: Vec<String> = Vec::new();
            for m in &messages[..2] {
                assert!(matches!(m.role, Role::User));
                match &m.content[0] {
                    MessageContent::Text { text } => users.push(text.clone()),
                    other => panic!("unexpected non-text user content: {:?}", other),
                }
            }
            users.sort();
            assert_eq!(users, vec!["A问".to_string(), "B问".to_string()]);
            assert!(matches!(messages[2].role, Role::Assistant));
            assert!(
                matches!(&messages[2].content[0], MessageContent::Text { text } if text == "终答"),
                "only the surviving generation's reply may be committed"
            );

            // Memory and store agree: the loser never wrote a persistence tail.
            wait_until_eq_store(store.as_ref(), &tid, 3).await;
            assert_eq!(messages_json(store.as_ref(), &tid).await, {
                let mut v = Vec::new();
                for m in &messages {
                    v.push(serde_json::to_value(m).unwrap());
                }
                v
            });

            assert_eq!(
                thread.state(),
                ThreadState::Idle,
                "thread returns to Idle after the race"
            );
        }
    }

    /// M0-C probe: slow event consumer (tiny host channel + slow reader).
    ///
    /// Backpressure contract: the forwarder relays Envelopes verbatim, so a
    /// slow host only delays delivery — the Run still commits, no event is
    /// dropped or reordered (per-Run sequence stays contiguous from 1), and
    /// the thread settles back to Idle once the stream is drained.
    #[tokio::test]
    async fn slow_consumer_receives_every_event_in_order_and_run_completes() {
        // 50 delta chunks: overflows a capacity-4 channel many times over.
        let turn: Vec<Delta> = (0..50).map(|_| Delta::Text { text: "星".into() }).collect();
        let (thread, _tx, _rx) = make_thread(vec![turn]);
        drop(_tx);
        drop(_rx);
        let (tx, mut rx) = mpsc::channel::<Envelope>(4);

        let consumer = tokio::spawn(async move {
            let mut seqs: Vec<u64> = Vec::new();
            let mut text = String::new();
            while let Some(env) = rx.recv().await {
                if let astra_events::RunEvent::MessageDelta { text: t } = &env.event {
                    text.push_str(t);
                }
                seqs.push(env.sequence);
                tokio::time::sleep(Duration::from_millis(1)).await;
            }
            (seqs, text)
        });

        let _h = thread.try_send("你好", tx).unwrap();
        wait_until(|| thread.history_len() == 2, "Run completes").await;
        let (seqs, text) = consumer.await.unwrap();

        // No loss, no reorder: sequence contiguous 1..=N.
        assert!(
            seqs.iter().enumerate().all(|(i, s)| *s == i as u64 + 1),
            "sequence must be contiguous from 1, got {:?}",
            &seqs[..seqs.len().min(8)]
        );
        // Every delta arrived intact and in order.
        assert_eq!(text, "星".repeat(50));
        wait_until(
            || thread.state() == ThreadState::Idle,
            "back to Idle after draining",
        )
        .await;
    }

    /// M0-C probe: stalled consumer (channel full, never read) must not block
    /// Run completion, write-through persistence, or admission of the next
    /// Run. The forwarder may stay parked on the full host channel — that is
    /// delivery delay, not a Runtime deadlock; dropping the receiver lets it
    /// finish draining.
    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn stalled_consumer_does_not_block_commit_or_next_run() {
        let gate = Arc::new(tokio::sync::Mutex::new(()));
        let backend_entered = Arc::new(AtomicBool::new(false));
        let backend = Arc::new(GatedBackend {
            gate: Arc::clone(&gate),
            entered: Arc::clone(&backend_entered),
            turns: Mutex::new(VecDeque::from(vec![text_turn("一答"), text_turn("二答")])),
        });
        let store: Arc<dyn ThreadStore> = Arc::new(InMemoryThreadStore::new());
        let mut config = ThreadConfig::new("t1", "系统提示");
        config.policy = deny_policy();
        let thread = Thread::create(
            Arc::clone(&store),
            config,
            backend,
            R::new(),
            Arc::new(AutoBridge(Decision::Allow)),
        )
        .await
        .unwrap();
        let tid = thread.thread_id().unwrap().clone();

        let guard = gate.lock().await;
        let (tx1, stalled_rx1) = mpsc::channel(4); // nobody ever reads this
        let _h1 = thread.try_send("一问", tx1).unwrap();
        wait_until(
            || backend_entered.load(Ordering::SeqCst),
            "Run1 entered the model stream",
        )
        .await;

        // Cancel mid-stream while the host channel is full and unread.
        thread.cancel();
        // The Run task (memory commit + write-through) is independent of the
        // forwarder: the user input persists even though delivery is stalled.
        wait_until_eq_store(store.as_ref(), &tid, 1).await;

        // A new Run is admitted while the old consumer is still stalled.
        drop(guard);
        let (tx2, mut rx2) = mpsc::channel(4096);
        let _h2 = thread.try_send("二问", tx2).unwrap();
        wait_until(|| thread.history_len() == 3, "Run2 completes").await;
        while rx2.recv().await.is_some() {}

        let messages = thread.messages();
        assert_eq!(messages.len(), 3);
        assert!(matches!(&messages[2].content[0], MessageContent::Text { text } if text == "一答"));

        // Releasing the stalled receiver lets the old forwarder drain; the
        // new generation's forwarder owns the final Idle write.
        drop(stalled_rx1);
        wait_until(|| thread.state() == ThreadState::Idle, "back to Idle").await;
        wait_until_eq_store(store.as_ref(), &tid, 3).await;
    }

    async fn wait_until_eq_store(
        store: &dyn ThreadStore,
        tid: &crate::thread_store::ThreadId,
        expected: usize,
    ) {
        for _ in 0..300 {
            if store
                .messages(tid)
                .await
                .map(|r| r.len() == expected)
                .unwrap_or(false)
            {
                return;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!(
            "timed out: store did not reach the expected message count {} (actual {})",
            expected,
            store.messages(tid).await.unwrap().len()
        );
    }

    /// Persistence tails are serialized per thread: a blocked append must not
    /// reorder messages across Runs, and a later Run's tail waits its turn.
    #[tokio::test]
    async fn store_append_order_matches_memory_across_runs() {
        let gate = Arc::new(tokio::sync::Mutex::new(()));
        let store = Arc::new(GatedStore {
            inner: InMemoryThreadStore::new(),
            gate: Arc::clone(&gate),
        });
        let store_dyn: Arc<dyn ThreadStore> = Arc::clone(&store) as Arc<dyn ThreadStore>;
        let backend: Arc<dyn ModelBackend> =
            Arc::new(MockBackend::new(vec![text_turn("一答"), text_turn("二答")]));
        let mut config = ThreadConfig::new("t1", "系统提示");
        config.policy = deny_policy();
        let thread = Thread::create(
            Arc::clone(&store_dyn),
            config,
            backend,
            R::new(),
            Arc::new(AutoBridge(Decision::Allow)),
        )
        .await
        .unwrap();
        let tid = thread.thread_id().unwrap().clone();

        let guard = gate.lock().await; // freeze write-through appends
        let (tx1, _rx1) = mpsc::channel(4096);
        let _h1 = thread.send("一问", tx1);
        wait_until(|| thread.history_len() == 2, "Run1 committed").await;
        let (tx2, mut rx2) = mpsc::channel(4096);
        let _h2 = thread.send("二问", tx2);

        // While Run1's tail is blocked, nothing is persisted yet.
        tokio::time::sleep(Duration::from_millis(20)).await;
        assert_eq!(store.inner.messages(&tid).await.unwrap().len(), 0);

        drop(guard); // Run1 tail flushes, then Run2 executes and flushes
        wait_until(|| thread.history_len() == 4, "Run2 completes").await;
        while rx2.recv().await.is_some() {}
        wait_until_eq_store(store_dyn.as_ref(), &tid, 4).await;

        let stored = messages_json(store_dyn.as_ref(), &tid).await;
        let memory = thread.messages();
        assert_eq!(stored.len(), memory.len());
        for (s, m) in stored.iter().zip(memory.iter()) {
            assert_eq!(
                s,
                &serde_json::to_value(m).unwrap(),
                "persisted order must match memory"
            );
        }
    }

    /// An append that failed mid-tail leaves its suffix pending (the watermark
    /// only advances on success); the next Run retries the pending suffix in
    /// order instead of skipping it.
    #[tokio::test]
    async fn failed_append_suffix_retried_on_next_run() {
        let fail = Arc::new(AtomicBool::new(true));
        let store = Arc::new(FlakyStore {
            inner: InMemoryThreadStore::new(),
            fail: Arc::clone(&fail),
        });
        let store_dyn: Arc<dyn ThreadStore> = Arc::clone(&store) as Arc<dyn ThreadStore>;
        let backend: Arc<dyn ModelBackend> =
            Arc::new(MockBackend::new(vec![text_turn("一答"), text_turn("二答")]));
        let mut config = ThreadConfig::new("t1", "系统提示");
        config.policy = deny_policy();
        let thread = Thread::create(
            Arc::clone(&store_dyn),
            config,
            backend,
            R::new(),
            Arc::new(AutoBridge(Decision::Allow)),
        )
        .await
        .unwrap();
        let tid = thread.thread_id().unwrap().clone();

        let (tx1, mut rx1) = mpsc::channel(4096);
        let _h1 = thread.send("一问", tx1);
        wait_until(|| thread.history_len() == 2, "Run1 completes").await;
        while rx1.recv().await.is_some() {}
        assert_eq!(
            store.inner.messages(&tid).await.unwrap().len(),
            0,
            "nothing persisted while failing"
        );

        fail.store(false, Ordering::SeqCst);
        let (tx2, mut rx2) = mpsc::channel(4096);
        let _h2 = thread.send("二问", tx2);
        wait_until(|| thread.history_len() == 4, "Run2 completes").await;
        while rx2.recv().await.is_some() {}
        wait_until_eq_store(store_dyn.as_ref(), &tid, 4).await;

        let stored = messages_json(store_dyn.as_ref(), &tid).await;
        let memory = thread.messages();
        for (s, m) in stored.iter().zip(memory.iter()) {
            assert_eq!(
                s,
                &serde_json::to_value(m).unwrap(),
                "memory order preserved after retry"
            );
        }
    }

    /// The host event stream stays open until the write-through tail finishes:
    /// a blocked append must keep the channel alive, and closing it signals
    /// "tail finished", not merely "model done".
    #[tokio::test]
    async fn event_stream_stays_open_until_write_through_completes() {
        let gate = Arc::new(tokio::sync::Mutex::new(()));
        let store = Arc::new(GatedStore {
            inner: InMemoryThreadStore::new(),
            gate: Arc::clone(&gate),
        });
        let store_dyn: Arc<dyn ThreadStore> = Arc::clone(&store) as Arc<dyn ThreadStore>;
        let backend: Arc<dyn ModelBackend> = Arc::new(MockBackend::new(vec![text_turn("一答")]));
        let mut config = ThreadConfig::new("t1", "系统提示");
        config.policy = deny_policy();
        let thread = Thread::create(
            Arc::clone(&store_dyn),
            config,
            backend,
            R::new(),
            Arc::new(AutoBridge(Decision::Allow)),
        )
        .await
        .unwrap();

        let _guard = gate.lock().await;
        let (tx, mut rx) = mpsc::channel(4096);
        let _h = thread.send("一问", tx);
        wait_until(|| thread.history_len() == 2, "Run committed").await;

        // Drain buffered events; the channel must NOT close while the tail is
        // blocked on the gated store.
        while rx.try_recv().is_ok() {}
        let still_open = tokio::time::timeout(Duration::from_millis(100), rx.recv()).await;
        assert!(
            still_open.is_err(),
            "event stream must not close early while persistence is pending"
        );

        drop(_guard); // tail finishes → completion sender dropped → stream closes
        let closed = tokio::time::timeout(Duration::from_secs(2), rx.recv()).await;
        assert!(
            matches!(closed, Ok(None)),
            "event stream closes only after persistence completes"
        );
    }

    /// A cancelled Run's partial history (completed tool turn, cancelled
    /// model request) is committed, persisted, and reloads into a usable
    /// conversation: the restored thread continues from the interrupted tail
    /// and the next model request sees the full stored history.
    #[tokio::test]
    async fn cancelled_run_partial_history_persists_and_reloads() {
        // Turn 1 emits a tool call; turn 2 parks forever (cancellation is
        // the only way out — exercises the select! cancel path mid-stream).
        struct ToolThenPendingBackend {
            calls: AtomicUsize,
            entered: Arc<AtomicBool>,
        }
        #[async_trait]
        impl ModelBackend for ToolThenPendingBackend {
            fn capabilities(&self) -> astra_model::ModelCapability {
                astra_model::ModelCapability {
                    tool_call: true,
                    ..astra_model::ModelCapability::default()
                }
            }
            async fn stream_completion(
                &self,
                _req: ModelRequest,
            ) -> astra_error::Result<DeltaStream> {
                match self.calls.fetch_add(1, Ordering::SeqCst) {
                    0 => Ok(Box::pin(futures::stream::iter(vec![Ok(tool_call_delta(
                        "c1", "echo",
                    ))]))),
                    _ => {
                        self.entered.store(true, Ordering::SeqCst);
                        std::future::pending().await
                    }
                }
            }
        }

        fn thread_config() -> ThreadConfig {
            let mut config = ThreadConfig::new("t1", "系统提示");
            config.policy = ToolPolicy {
                allowed_readonly: vec!["echo".into()],
                confirm_tools: vec![],
            };
            config
        }

        let entered = Arc::new(AtomicBool::new(false));
        let store: Arc<dyn ThreadStore> = Arc::new(InMemoryThreadStore::new());
        let thread = Thread::create(
            Arc::clone(&store),
            thread_config(),
            Arc::new(ToolThenPendingBackend {
                calls: AtomicUsize::new(0),
                entered: Arc::clone(&entered),
            }),
            R::new().register(EchoTool::ok(
                "echo",
                "completed",
                Arc::new(Mutex::new(vec![])),
            )),
            Arc::new(AutoBridge(Decision::Allow)),
        )
        .await
        .unwrap();
        let tid = thread.thread_id().unwrap().clone();

        let (tx, mut rx) = mpsc::channel(4096);
        let _h = thread.send("一问", tx);
        wait_until(
            || entered.load(Ordering::SeqCst),
            "Run entered the second model request",
        )
        .await;
        thread.cancel();
        while rx.recv().await.is_some() {} // stream closure = tail committed + persisted

        // Memory keeps the completed tool turn; the cancelled tail adds nothing.
        let committed = thread.messages();
        assert_eq!(
            committed.len(),
            3,
            "completed tool turns are kept after cancellation"
        );
        assert!(
            matches!(&committed[1].content[0], MessageContent::ToolUse { call } if call.id == "c1")
        );
        assert!(matches!(
            &committed[2].content[0],
            MessageContent::ToolResult { call_id, content, is_error: false }
                if call_id == "c1" && content == "completed"
        ));

        // The partial history is persisted exactly as committed.
        let stored = store.messages(&tid).await.unwrap();
        assert_eq!(stored.len(), 3);
        for (record, message) in stored.iter().zip(committed.iter()) {
            assert_eq!(
                serde_json::to_value(&record.message).unwrap(),
                serde_json::to_value(message).unwrap()
            );
        }
        drop(thread);

        // Reload and continue: the interrupted tail is part of the context.
        let capture = Arc::new(RequestCaptureBackend::new(vec![text_turn("续答")]));
        let restored = Thread::load(
            Arc::clone(&store),
            &tid,
            thread_config(),
            capture.clone(),
            R::new(),
            Arc::new(AutoBridge(Decision::Allow)),
        )
        .await
        .unwrap();
        assert_eq!(
            restored.history_len(),
            3,
            "history after restore matches the committed state at cancellation"
        );

        let (tx2, mut rx2) = mpsc::channel(4096);
        let _h2 = restored.send("二问", tx2);
        wait_until(|| restored.history_len() == 5, "post-restore Run completes").await;
        while rx2.recv().await.is_some() {}

        {
            let requests = capture
                .requests
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            assert_eq!(requests.len(), 1);
            assert_eq!(
                requests[0].messages.len(),
                4,
                "the restored model request must see the full history including the cancelled turn"
            );
            assert!(matches!(
                &requests[0].messages[2].content[0],
                MessageContent::ToolResult { call_id, content, is_error: false }
                    if call_id == "c1" && content == "completed"
            ));
        }
        wait_until_eq_store(store.as_ref(), &tid, 5).await;
    }

    /// `delete` during an active Run: cancels it, waits for the full tail
    /// (including an artifact recorded while deletion was already waiting),
    /// then cleans store + registry — no orphan may survive.
    #[tokio::test]
    async fn delete_waits_for_active_run_tail_and_cleans_everything() {
        let gate = Arc::new(tokio::sync::Mutex::new(()));
        let entered = Arc::new(AtomicBool::new(false));
        let store: Arc<dyn ThreadStore> = Arc::new(InMemoryThreadStore::new());
        let registry: Arc<dyn ArtifactRegistry> = Arc::new(InMemoryArtifactRegistry::new());
        let backend: Arc<dyn ModelBackend> = Arc::new(MockBackend::new(vec![
            vec![tool_call_delta("c1", "gated_tool")],
            text_turn("done"),
        ]));
        let mut config = ThreadConfig::new("t1", "系统提示");
        config.policy = ToolPolicy {
            allowed_readonly: vec!["gated_tool".into()],
            confirm_tools: vec![],
        };
        config.artifact_registry = Some(Arc::clone(&registry));
        let thread = Thread::create(
            Arc::clone(&store),
            config,
            backend,
            R::new().register(GatedTool {
                name: "gated_tool".into(),
                gate: Arc::clone(&gate),
                entered: Arc::clone(&entered),
            }),
            Arc::new(AutoBridge(Decision::Allow)),
        )
        .await
        .unwrap();
        let tid = thread.thread_id().unwrap().clone();

        let _guard = gate.lock().await; // tool hangs inside the Run
        let (tx, _rx) = mpsc::channel(4096);
        let _h = thread.send("一问", tx);
        wait_until(|| entered.load(Ordering::SeqCst), "tool entered").await;

        // Begin deletion while the tool is still parked: it cancels the Run
        // and must wait for the tail before cleaning.
        let delete = thread.delete();
        drop(_guard); // tool unblocks, returns an artifact, Run records it
        let result = tokio::time::timeout(Duration::from_secs(5), delete)
            .await
            .expect("delete must complete after the Run's tail finishes, never block forever");
        result.expect("delete should succeed");

        assert!(
            store.get(&tid).await.unwrap().is_none(),
            "thread record must be deleted"
        );
        assert!(
            registry.list(&tid).await.unwrap().is_empty(),
            "no late-written artifact may survive after delete waits for the tail"
        );
    }

    /// After delete begins, `try_send` fails fast with `Error::NotFound` (the
    /// compat `send` still returns a cancelled handle, no Run ever starts).
    #[tokio::test]
    async fn try_send_rejects_after_delete() {
        let store: Arc<dyn ThreadStore> = Arc::new(InMemoryThreadStore::new());
        let backend: Arc<dyn ModelBackend> = Arc::new(MockBackend::new(vec![text_turn("回复")]));
        let mut config = ThreadConfig::new("t1", "系统提示");
        config.policy = deny_policy();
        let thread = Thread::create(
            Arc::clone(&store),
            config,
            backend,
            R::new(),
            Arc::new(AutoBridge(Decision::Allow)),
        )
        .await
        .unwrap();
        thread.delete().await.unwrap();

        let (tx, _rx) = mpsc::channel(4096);
        let err = match thread.try_send("问题", tx) {
            Err(e) => e,
            Ok(_) => panic!("try_send on a deleted thread must fail"),
        };
        assert!(matches!(err, astra_error::Error::NotFound(_)));

        let (tx2, _rx2) = mpsc::channel(4096);
        assert!(thread.send("问题", tx2).is_cancelled());
        assert_eq!(
            thread.history_len(),
            0,
            "send after delete must not touch the message sequence"
        );
    }

    /// Delete is idempotent: a completed thread can be deleted twice; both
    /// calls succeed and the store stays clean.
    #[tokio::test]
    async fn delete_is_idempotent_after_completion() {
        let store: Arc<dyn ThreadStore> = Arc::new(InMemoryThreadStore::new());
        let backend: Arc<dyn ModelBackend> = Arc::new(MockBackend::new(vec![text_turn("回复")]));
        let mut config = ThreadConfig::new("t1", "系统提示");
        config.policy = deny_policy();
        let thread = Thread::create(
            Arc::clone(&store),
            config,
            backend,
            R::new(),
            Arc::new(AutoBridge(Decision::Allow)),
        )
        .await
        .unwrap();
        let tid = thread.thread_id().unwrap().clone();

        let (tx, mut rx) = mpsc::channel(4096);
        let _h = thread.send("一问", tx);
        wait_until(|| thread.history_len() == 2, "Run completes").await;
        while rx.recv().await.is_some() {}

        thread.delete().await.unwrap();
        thread.delete().await.unwrap();
        // Deleting removes the whole thread record; either way there must be
        // no messages left behind.
        match store.messages(&tid).await {
            Ok(m) => assert!(m.is_empty(), "no messages may remain after delete"),
            Err(astra_error::Error::NotFound(_)) => {}
            Err(e) => panic!("unexpected error: {e:?}"),
        }
    }

    // ===== Thinking config passthrough (Feature: thinking passthrough) =====

    fn thinking_thread_config() -> ThreadConfig {
        let mut config = ThreadConfig::new("t1", "系统提示");
        config.policy = deny_policy();
        config
    }

    /// After set_thinking switches, subsequent Runs' model requests carry the
    /// new config; requests before the switch are unaffected
    #[tokio::test]
    async fn set_thinking_applies_to_subsequent_requests() {
        let backend = Arc::new(RequestCaptureBackend::new(vec![
            text_turn("一答"),
            text_turn("二答"),
        ]));
        let thread = Thread::new(
            thinking_thread_config(),
            backend.clone(),
            R::new(),
            Arc::new(AutoBridge(Decision::Deny)),
        );
        let (tx, _rx) = mpsc::channel(4096);

        let _h = thread.send("一问", tx.clone());
        wait_until(|| thread.history_len() == 2, "第一轮 Run 完成").await;

        thread
            .set_thinking(Some(true), Some("high".into()))
            .await
            .unwrap();
        assert_eq!(thread.thinking(), (Some(true), Some("high".into())));

        let _h = thread.send("二问", tx);
        wait_until(|| thread.history_len() == 4, "第二轮 Run 完成").await;

        let requests = backend
            .requests
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        assert_eq!(requests.len(), 2);
        assert_eq!(requests[0].thinking.enabled, None, "切换前不携带字段");
        assert_eq!(requests[0].thinking.effort, None);
        assert_eq!(requests[1].thinking.enabled, Some(true), "切换后生效");
        assert_eq!(requests[1].thinking.effort.as_deref(), Some("high"));
    }

    /// Config defaults go into the ThreadRecord on create; set_thinking writes
    /// back to the store; on load the persisted value takes precedence, falling
    /// back to the host config default when an old record has it unset (None)
    #[tokio::test]
    async fn thinking_config_persists_and_restores_from_record() {
        let store: Arc<dyn ThreadStore> = Arc::new(InMemoryThreadStore::new());
        let mut config = thinking_thread_config();
        config.thinking_enabled = Some(true);
        config.thinking_effort = Some("medium".into());
        let thread = Thread::create(
            Arc::clone(&store),
            config,
            Arc::new(MockBackend::new(vec![text_turn("答")])),
            R::new(),
            Arc::new(AutoBridge(Decision::Deny)),
        )
        .await
        .unwrap();
        let tid = thread.thread_id().unwrap().clone();

        // create: config defaults are written into the ThreadRecord
        let rec = store.get(&tid).await.unwrap().unwrap();
        assert_eq!(rec.thinking_enabled, Some(true));
        assert_eq!(rec.thinking_effort.as_deref(), Some("medium"));

        // Awaited success includes the store update; no polling or flush is needed.
        thread.set_thinking(Some(false), None).await.unwrap();
        let rec = store.get(&tid).await.unwrap().unwrap();
        assert_eq!(rec.thinking_enabled, Some(false), "thinking 配置写回 store");
        assert_eq!(rec.thinking_effort, None);
        drop(thread);

        // load: the persisted value takes precedence over the host config default
        let backend = Arc::new(RequestCaptureBackend::new(vec![text_turn("恢复")]));
        let restored = Thread::load(
            Arc::clone(&store),
            &tid,
            thinking_thread_config(),
            backend.clone(),
            R::new(),
            Arc::new(AutoBridge(Decision::Deny)),
        )
        .await
        .unwrap();
        assert_eq!(restored.thinking(), (Some(false), None));
        let (tx, _rx) = mpsc::channel(4096);
        let _h = restored.send("继续", tx);
        wait_until(|| restored.history_len() == 2, "恢复后 Run 完成").await;
        let requests = backend
            .requests
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        assert_eq!(requests[0].thinking.enabled, Some(false));
        assert_eq!(requests[0].thinking.effort, None);
    }

    /// Gates metadata updates and injects read/write errors without detached tasks.
    #[derive(Default)]
    struct ThinkingStore {
        inner: InMemoryThreadStore,
        update_gate: tokio::sync::Mutex<()>,
        fail_get: AtomicBool,
        fail_update: AtomicBool,
    }

    #[async_trait]
    impl ThreadStore for ThinkingStore {
        async fn create(&self, record: ThreadRecord) -> Result<ThreadRecord> {
            self.inner.create(record).await
        }

        async fn get(&self, id: &ThreadId) -> Result<Option<ThreadRecord>> {
            if self.fail_get.load(Ordering::SeqCst) {
                return Err(astra_error::Error::Other("thinking read failed".into()));
            }
            self.inner.get(id).await
        }

        async fn update(&self, record: ThreadRecord) -> Result<()> {
            let _guard = self.update_gate.lock().await;
            if self.fail_update.load(Ordering::SeqCst) {
                return Err(astra_error::Error::Other("thinking update failed".into()));
            }
            self.inner.update(record).await
        }

        async fn append_message(
            &self,
            id: &ThreadId,
            message: ChatMessage,
        ) -> Result<crate::thread_store::MessageRecord> {
            self.inner.append_message(id, message).await
        }

        async fn messages(&self, id: &ThreadId) -> Result<Vec<crate::thread_store::MessageRecord>> {
            self.inner.messages(id).await
        }

        async fn rewind_messages_to(&self, id: &ThreadId, seq: u64) -> Result<()> {
            self.inner.rewind_messages_to(id, seq).await
        }

        async fn delete(&self, id: &ThreadId) -> Result<()> {
            self.inner.delete(id).await
        }

        async fn list(&self, query: crate::thread_store::ThreadQuery) -> Result<Vec<ThreadRecord>> {
            self.inner.list(query).await
        }
    }

    async fn create_thinking_test_thread(store: Arc<dyn ThreadStore>) -> Thread {
        Thread::create(
            store,
            thinking_thread_config(),
            Arc::new(MockBackend::new(vec![text_turn("reply")])),
            R::new(),
            Arc::new(AutoBridge(Decision::Deny)),
        )
        .await
        .unwrap()
    }

    #[tokio::test]
    async fn set_thinking_serializes_updates_and_preserves_title_write_through() {
        let store = Arc::new(ThinkingStore::default());
        let thread = create_thinking_test_thread(store.clone()).await;
        let tid = thread.thread_id().unwrap();
        let gate = store.update_gate.lock().await;
        let first = thread.set_thinking(Some(true), Some("high".into()));
        let second = thread.set_thinking(Some(false), None);
        tokio::pin!(first, second);

        // The first setter has read the record but cannot finish its update.
        assert!(futures::poll!(&mut first).is_pending());
        assert!(futures::poll!(&mut second).is_pending());
        assert_eq!(thread.thinking(), (None, None));
        let (tx, mut rx) = mpsc::channel(4096);
        let _handle = thread.try_send("title survives", tx).unwrap();

        drop(gate);
        first.await.unwrap();
        assert_eq!(thread.thinking(), (Some(true), Some("high".into())));
        second.await.unwrap();
        while rx.recv().await.is_some() {}

        let record = store.get(tid).await.unwrap().unwrap();
        assert_eq!(record.title, "title survives");
        assert_eq!(
            (record.thinking_enabled, record.thinking_effort),
            (Some(false), None)
        );
        assert_eq!(thread.thinking(), (Some(false), None));
    }

    #[tokio::test]
    async fn set_thinking_waits_for_run_tail_before_reading_record() {
        let store = Arc::new(ThinkingStore::default());
        let thread = create_thinking_test_thread(store.clone()).await;
        let gate = store.update_gate.lock().await;
        let (tx, mut rx) = mpsc::channel(4096);
        let _handle = thread.try_send("first title", tx).unwrap();
        // Memory is committed before the gated title update; execution is still held.
        wait_until(|| thread.history_len() == 2, "run reached write-through").await;
        let setting = thread.set_thinking(Some(true), Some("low".into()));
        tokio::pin!(setting);
        assert!(futures::poll!(&mut setting).is_pending());
        assert_eq!(thread.thinking(), (None, None));

        drop(gate);
        setting.await.unwrap();
        while rx.recv().await.is_some() {}
        let record = store
            .get(thread.thread_id().unwrap())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(record.title, "first title");
        assert_eq!(
            (record.thinking_enabled, record.thinking_effort),
            (Some(true), Some("low".into()))
        );
    }

    #[tokio::test]
    async fn set_thinking_rejects_when_delete_begins_while_waiting() {
        let store = Arc::new(ThinkingStore::default());
        let thread = create_thinking_test_thread(store.clone()).await;
        let execution = thread.execution.lock().await;
        let setting = thread.set_thinking(Some(true), Some("high".into()));
        let deletion = thread.delete();
        tokio::pin!(setting, deletion);
        assert!(futures::poll!(&mut setting).is_pending());
        assert!(futures::poll!(&mut deletion).is_pending());
        drop(execution);

        assert!(matches!(
            setting.await,
            Err(astra_error::Error::NotFound(_))
        ));
        assert_eq!(thread.thinking(), (None, None));
        let record = store
            .get(thread.thread_id().unwrap())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(
            (record.thinking_enabled, record.thinking_effort),
            (None, None)
        );
        deletion.await.unwrap();
        assert!(matches!(
            thread.set_thinking(Some(false), None).await,
            Err(astra_error::Error::NotFound(_))
        ));
        assert!(store
            .get(thread.thread_id().unwrap())
            .await
            .unwrap()
            .is_none());
    }

    #[tokio::test]
    async fn set_thinking_preserves_store_errors_and_memory_then_allows_retry() {
        let store = Arc::new(ThinkingStore::default());
        let thread = create_thinking_test_thread(store.clone()).await;
        for (fail_get, expected) in [
            (true, "thinking read failed"),
            (false, "thinking update failed"),
        ] {
            store.fail_get.store(fail_get, Ordering::SeqCst);
            store.fail_update.store(!fail_get, Ordering::SeqCst);
            let error = thread
                .set_thinking(Some(true), Some("high".into()))
                .await
                .unwrap_err();
            assert!(matches!(error, astra_error::Error::Other(ref message) if message == expected));
            assert_eq!(thread.thinking(), (None, None));
            let record = store
                .inner
                .get(thread.thread_id().unwrap())
                .await
                .unwrap()
                .unwrap();
            assert_eq!(
                (record.thinking_enabled, record.thinking_effort),
                (None, None)
            );
        }
        store.fail_update.store(false, Ordering::SeqCst);
        thread
            .set_thinking(Some(false), Some("low".into()))
            .await
            .unwrap();
        let record = store
            .get(thread.thread_id().unwrap())
            .await
            .unwrap()
            .unwrap();
        assert_eq!(thread.thinking(), (Some(false), Some("low".into())));
        assert_eq!(
            (record.thinking_enabled, record.thinking_effort),
            thread.thinking()
        );
    }

    #[tokio::test]
    async fn set_thinking_rejects_missing_record_without_changing_memory() {
        let store = Arc::new(ThinkingStore::default());
        let thread = create_thinking_test_thread(store.clone()).await;
        let tid = thread.thread_id().unwrap();
        store.delete(tid).await.unwrap();
        assert!(matches!(
            thread.set_thinking(Some(true), None).await,
            Err(astra_error::Error::NotFound(message)) if message == format!("thread: {tid}")
        ));
        assert_eq!(thread.thinking(), (None, None));
        assert!(store.get(tid).await.unwrap().is_none());
    }

    /// Old record (no thinking field → None): falls back to the host ThreadConfig default on restore
    #[tokio::test]
    async fn old_record_without_thinking_falls_back_to_config_defaults() {
        let store: Arc<dyn ThreadStore> = Arc::new(InMemoryThreadStore::new());
        // Simulate an old record: field unset
        let legacy = store
            .create(ThreadRecord {
                id: String::new(),
                title: "旧线程".into(),
                created_at: 0,
                updated_at: 0,
                metadata: serde_json::Map::new(),
                thinking_enabled: None,
                thinking_effort: None,
            })
            .await
            .unwrap();
        let mut config = thinking_thread_config();
        config.thinking_enabled = Some(true);
        config.thinking_effort = Some("low".into());
        let thread = Thread::load(
            store,
            &legacy.id,
            config,
            Arc::new(MockBackend::new(vec![])),
            R::new(),
            Arc::new(AutoBridge(Decision::Deny)),
        )
        .await
        .unwrap();
        assert_eq!(thread.thinking(), (Some(true), Some("low".into())));
    }

    // ===== Run terminal outcome (RunHandle::outcome — per-Run watch contract) =====

    /// Backend that fails the stream immediately with a model error.
    struct FailingBackend;

    #[async_trait]
    impl ModelBackend for FailingBackend {
        fn capabilities(&self) -> astra_model::ModelCapability {
            astra_model::ModelCapability::default()
        }

        async fn stream_completion(
            &self,
            _req: astra_model::ModelRequest,
        ) -> Result<astra_model::DeltaStream> {
            Err(Error::Model("simulated model outage".into()))
        }
    }

    /// Backend that panics inside `stream_completion` (polled in the spawned
    /// run task): the task unwinds and the OutcomeGuard must settle the
    /// outcome instead of leaving it pending forever.
    struct PanickingBackend;

    #[async_trait]
    impl ModelBackend for PanickingBackend {
        fn capabilities(&self) -> astra_model::ModelCapability {
            astra_model::ModelCapability::default()
        }

        async fn stream_completion(
            &self,
            _req: astra_model::ModelRequest,
        ) -> Result<astra_model::DeltaStream> {
            panic!("backend exploded mid-stream");
        }
    }

    #[tokio::test]
    async fn outcome_completed_after_stream_close_and_store_caught_up() {
        let store: Arc<dyn ThreadStore> = Arc::new(InMemoryThreadStore::new());
        let mut config = ThreadConfig::new("t1", "系统提示");
        config.policy = deny_policy();
        let thread = Thread::create(
            Arc::clone(&store),
            config,
            Arc::new(MockBackend::new(vec![text_turn("终答")])),
            R::new(),
            Arc::new(AutoBridge(Decision::Deny)),
        )
        .await
        .unwrap();
        let tid = thread.thread_id().unwrap().clone();

        let (tx, mut rx) = mpsc::channel(4096);
        let handle = thread.send("问题", tx);
        // Drain the event stream to None FIRST: the outcome must remain
        // awaitable (and settled) after the stream has closed.
        while rx.recv().await.is_some() {}
        let outcome = handle.outcome().await;
        match &outcome {
            RunOutcome::Completed { final_message } => {
                let message = final_message.as_ref().expect("assistant reply present");
                assert_eq!(message.role, Role::Assistant);
                assert!(matches!(
                    &message.content[0],
                    MessageContent::Text { text } if text == "终答"
                ));
            }
            other => panic!("expected Completed, got {other:?}"),
        }

        // Strong ordering: observing the terminal outcome implies write-through
        // already ran — the store holds exactly the in-memory history.
        assert_eq!(
            store.messages(&tid).await.unwrap().len(),
            thread.history_len()
        );
        assert!(handle.is_finished());
    }

    #[tokio::test]
    async fn outcome_cancelled_reports_user_requested() {
        let thread = Thread::new(
            ThreadConfig::new("t1", "系统提示"),
            Arc::new(DelayedTextBackend { millis: 150 }),
            R::new(),
            Arc::new(AutoBridge(Decision::Deny)),
        );
        let (tx, _rx) = mpsc::channel(4096);
        let handle = thread.send("你好", tx);
        handle.cancel();
        match handle.outcome().await {
            RunOutcome::Cancelled { reason } => assert_eq!(reason, CancelReason::UserRequested),
            other => panic!("expected Cancelled, got {other:?}"),
        }
        assert!(handle.is_finished());
    }

    #[tokio::test]
    async fn outcome_superseded_reports_superseded_by_new_run() {
        // Run1 stalls in WaitingPermission (confirm tool + never-deciding
        // bridge); send #2 supersedes it and completes with delayed text.
        let mut config = ThreadConfig::new("t1", "系统提示");
        config.policy = ToolPolicy {
            allowed_readonly: vec![],
            confirm_tools: vec!["echo".into()],
        };
        let log = Arc::new(Mutex::new(Vec::new()));
        let registry = R::new().register(EchoTool::ok("echo", "输出", log));
        let backend = Arc::new(ToolThenDelayedBackend {
            millis: 250,
            call_count: AtomicUsize::new(0),
        });
        let thread = Thread::new(config, backend, registry, Arc::new(PendingPermissionBridge));

        let (tx1, _rx1) = mpsc::channel(4096);
        let h1 = thread.send("第一次", tx1);
        wait_until(
            || thread.state() == ThreadState::WaitingPermission,
            "Run1 enters the permission wait",
        )
        .await;

        let (tx2, _rx2) = mpsc::channel(4096);
        let h2 = thread.send("第二次", tx2);
        match h1.outcome().await {
            RunOutcome::Cancelled { reason } => {
                assert_eq!(reason, CancelReason::SupersededByNewRun);
            }
            other => panic!("expected Cancelled(SupersededByNewRun), got {other:?}"),
        }
        match h2.outcome().await {
            RunOutcome::Completed { .. } => {}
            other => panic!("expected Completed, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn outcome_failed_maps_model_error() {
        let thread = Thread::new(
            ThreadConfig::new("t1", "系统提示"),
            Arc::new(FailingBackend),
            R::new(),
            Arc::new(AutoBridge(Decision::Deny)),
        );
        let (tx, _rx) = mpsc::channel(4096);
        let handle = thread.send("你好", tx);
        match handle.outcome().await {
            RunOutcome::Failed { error } => {
                assert!(matches!(error, Error::Model(message) if message.contains("outage")));
            }
            other => panic!("expected Failed, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn outcome_idempotent_and_late_subscriber() {
        let thread = Thread::new(
            ThreadConfig::new("t1", "系统提示"),
            Arc::new(MockBackend::new(vec![text_turn("答")])),
            R::new(),
            Arc::new(AutoBridge(Decision::Deny)),
        );
        let (tx, mut rx) = mpsc::channel(4096);
        let handle = thread.send("你好", tx);
        wait_until(|| thread.history_len() == 2, "Run completes").await;
        while rx.recv().await.is_some() {}

        assert!(handle.is_finished(), "settled once the stream closed");
        let first = handle.outcome().await;
        // Latecomer call: same value, immediately.
        let second = handle.outcome().await;
        assert_eq!(format!("{first:?}"), format!("{second:?}"));
        if let RunOutcome::Completed { final_message } = &first {
            let message = final_message.as_ref().expect("assistant reply present");
            assert!(matches!(
                &message.content[0],
                MessageContent::Text { text } if text == "答"
            ));
        } else {
            panic!("expected Completed, got {first:?}");
        }
        // A freshly cloned watch sees the settled value without awaiting.
        assert!(handle.outcome_rx().borrow().is_some());
    }

    #[tokio::test]
    async fn outcome_rejected_admission_is_immediately_terminal() {
        let store: Arc<dyn ThreadStore> = Arc::new(InMemoryThreadStore::new());
        let mut config = ThreadConfig::new("t1", "系统提示");
        config.policy = deny_policy();
        let thread = Thread::create(
            Arc::clone(&store),
            config,
            Arc::new(MockBackend::new(vec![])),
            R::new(),
            Arc::new(AutoBridge(Decision::Deny)),
        )
        .await
        .unwrap();
        thread.delete().await.unwrap();

        // Compat path: send after delete returns a rejected handle — already
        // terminal, no run ever admitted.
        let (tx, _rx) = mpsc::channel(4096);
        let handle = thread.send("你好", tx);
        assert!(handle.is_finished(), "rejected handle is terminal at once");
        match handle.outcome().await {
            RunOutcome::Cancelled { reason } => assert_eq!(reason, CancelReason::UserRequested),
            other => panic!("expected Cancelled, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn outcome_panic_is_guarded_as_failed() {
        let thread = Thread::new(
            ThreadConfig::new("t1", "系统提示"),
            Arc::new(PanickingBackend),
            R::new(),
            Arc::new(AutoBridge(Decision::Deny)),
        );
        let (tx, _rx) = mpsc::channel(4096);
        let handle = thread.send("你好", tx);
        match handle.outcome().await {
            RunOutcome::Failed { error } => {
                assert!(matches!(error, Error::Other(_)));
            }
            other => panic!("expected Failed (guard), got {other:?}"),
        }
        assert!(handle.is_finished());
    }

    // ===== Pull-style event stream (send_stream / RunEventStream) =====

    #[tokio::test]
    async fn send_stream_delivers_events_then_closes_with_settled_outcome() {
        let thread = Thread::new(
            ThreadConfig::new("t1", "系统提示"),
            Arc::new(MockBackend::new(vec![text_turn("流答")])),
            R::new(),
            Arc::new(AutoBridge(Decision::Deny)),
        );
        let (handle, mut stream) = thread.send_stream("你好");

        let mut text_deltas = 0usize;
        while let Some(envelope) = stream.next_event().await {
            assert_eq!(envelope.session_id, thread.session_id());
            if matches!(envelope.event, RunEvent::MessageDelta { .. }) {
                text_deltas += 1;
            }
        }
        assert!(text_deltas > 0, "stream carries the text deltas");

        // Stream closed = run tail settled; the outcome is immediately
        // available and reports success.
        assert!(handle.is_finished());
        match handle.outcome().await {
            RunOutcome::Completed { final_message } => {
                let message = final_message.as_ref().expect("assistant reply present");
                assert!(matches!(
                    &message.content[0],
                    MessageContent::Text { text } if text == "流答"
                ));
            }
            other => panic!("expected Completed, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn send_stream_cancellation_flows_through_the_stream() {
        let thread = Thread::new(
            ThreadConfig::new("t1", "系统提示"),
            Arc::new(DelayedTextBackend { millis: 150 }),
            R::new(),
            Arc::new(AutoBridge(Decision::Deny)),
        );
        let (handle, mut stream) = thread.send_stream("你好");
        // Wait until the Run is actually executing (first event observed),
        // then cancel: cancel-before-execute short-circuits without any event
        // (existing contract), so a mid-stream cancel is the meaningful case.
        let first = stream
            .next_event()
            .await
            .expect("Run emits StatusChanged before anything else");
        assert!(matches!(first.event, RunEvent::StatusChanged { .. }));
        handle.cancel();

        let mut saw_cancelled = false;
        while let Some(envelope) = stream.next_event().await {
            if matches!(envelope.event, RunEvent::RunCancelled) {
                saw_cancelled = true;
            }
        }
        assert!(saw_cancelled, "stream carries RunCancelled before closing");
        match handle.outcome().await {
            RunOutcome::Cancelled { reason } => assert_eq!(reason, CancelReason::UserRequested),
            other => panic!("expected Cancelled, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn send_stream_after_delete_returns_closed_stream_and_rejected_handle() {
        let store: Arc<dyn ThreadStore> = Arc::new(InMemoryThreadStore::new());
        let mut config = ThreadConfig::new("t1", "系统提示");
        config.policy = deny_policy();
        let thread = Thread::create(
            Arc::clone(&store),
            config,
            Arc::new(MockBackend::new(vec![])),
            R::new(),
            Arc::new(AutoBridge(Decision::Deny)),
        )
        .await
        .unwrap();
        thread.delete().await.unwrap();

        let (handle, mut stream) = thread.send_stream("你好");
        assert!(handle.is_finished(), "rejected handle is terminal at once");
        assert!(stream.next_event().await.is_none(), "closed stream");
        match handle.outcome().await {
            RunOutcome::Cancelled { reason } => assert_eq!(reason, CancelReason::UserRequested),
            other => panic!("expected Cancelled, got {other:?}"),
        }

        // try_send_stream fails fast with the rejection reason instead.
        assert!(matches!(
            thread.try_send_stream("你好"),
            Err(Error::NotFound(_))
        ));
    }

    #[tokio::test]
    async fn incremental_flush_compaction_followed_by_tool_call_matches_memory_in_store() {
        // Regression test for Batch A Item 3:
        // Previously, Role::Compaction skipped `flush_last`, so when a compaction
        // was followed by another tool call in the same Run, `hook_flushed` still
        // counted the later tool messages, shifting the watermark and causing
        // ThreadStore to miss Role::Compaction while duplicating the tail ToolResult.
        let store: Arc<dyn ThreadStore> = Arc::new(InMemoryThreadStore::new());
        let log = Arc::new(Mutex::new(Vec::new()));
        let backend: Arc<dyn ModelBackend> = Arc::new(MockBackend::new(vec![
            vec![tool_call_delta("c1", "echo")],
            text_turn("【压缩摘要】已执行 c1"),
            vec![tool_call_delta("c2", "echo")],
            text_turn("【压缩摘要】已执行 c2"),
            text_turn("终答"),
        ]));
        let mut config = ThreadConfig::new("t1", "系统提示");
        config.policy = ToolPolicy {
            allowed_readonly: vec!["echo".into()],
            confirm_tools: vec![],
        };
        config.auto_compact_tokens = Some(1);
        let thread = Thread::create(
            Arc::clone(&store),
            config,
            backend,
            R::new().register(EchoTool::ok("echo", "工具输出", log)),
            Arc::new(AutoBridge(Decision::Allow)),
        )
        .await
        .unwrap();
        let tid = thread.thread_id().unwrap().clone();

        let (handle, mut stream) = thread.send_stream("一问");
        while stream.next_event().await.is_some() {}
        assert!(
            matches!(handle.outcome().await, RunOutcome::Completed { .. }),
            "Run should complete"
        );

        let memory = thread.messages();
        let stored = messages_json(store.as_ref(), &tid).await;
        // [User, ToolUse(c1), ToolResult(c1), Compaction, ToolUse(c2), ToolResult(c2), Compaction, Assistant("终答")]
        assert_eq!(memory.len(), 8, "expected 8 messages in memory");
        assert_eq!(
            stored.len(),
            memory.len(),
            "store message count must equal memory message count"
        );
        for (s, m) in stored.iter().zip(memory.iter()) {
            assert_eq!(
                s,
                &serde_json::to_value(m).unwrap(),
                "store and memory must match 1-to-1 with Role::Compaction preserved and no duplicates"
            );
        }
    }
}
