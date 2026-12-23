//! SessionHub: the multi-session orchestration layer.
//!
//! One `SessionHub` owns a pool of long-lived [`Thread`]s and exposes the
//! operations a *remote* host needs — list / open / create / delete, submit
//! input (queued while a Run is in flight), stream events to any number of
//! subscribers with replay, and resolve asynchronous approval tickets.
//!
//! Layering: this module is pure core. It has no HTTP, WebSocket, Tauri or
//! daemon dependency. The desktop host, the CLI and a headless cloud daemon all
//! embed the same `SessionHub`; only the transport shells differ.
//!
//! Three invariants make the three-end (desktop / cloud / phone) story work:
//!
//! 1. **Server-side queue.** `Thread::send_stream` cancels the in-flight Run.
//!    A phone that sends while the agent is working must therefore *enqueue*
//!    here; the queue is drained when the current Run settles, so a remote
//!    message never silently kills work.
//! 2. **Approval tickets.** Permission confirms and `ask_user` questions
//!    become tickets with a stable id. Any authorised end (desktop, HTTP,
//!    phone relay) may resolve one; the first resolution wins and every later
//!    attempt is a no-op. Tickets expire into `Deny` so a Run can never hang.
//! 3. **Session-scoped allowlist.** Approving with
//!    [`ApprovalDecision::AllowForSession`] records the tool (or the tool
//!    bound to the project root) so repeat writes stop paging the phone. This
//!    never touches `astra-events`: the allowlist is a host-side precheck and
//!    the Run still observes a plain `Decision::Allow`.

use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex as StdMutex, OnceLock, Weak};
use std::time::Duration;

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::sync::{broadcast, oneshot, watch, Mutex as AsyncMutex};
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use astra_error::{Error, Result};
use astra_events::{Decision, Envelope};
use astra_model::MessageContent;
use astra_permission::{
    ensure_within_root_with, CompositePrecheck, PermissionBridge, PermissionPrecheck,
    PermissionRequest, ReadOnlyShellPrecheck, TextPack,
};
use astra_tools::ask_tool::{AskUserTool, UserQuestionBridge};
use astra_tools::tool::ToolRegistry;

use crate::outcome::RunOutcome;
use crate::run::{RunEventStream, RunHandle};
use crate::runtime::AgentRuntime;
use crate::thread::{Thread, ThreadState};
use crate::thread_store::{
    generate_thread_id, unix_millis_now, ThreadQuery, ThreadRecord, ThreadStore,
};

/// Default bounded replay window. A reconnecting client asking for a sequence
/// older than the ring receives [`HubEvent::ResyncRequired`] instead of a
/// silently truncated replay.
pub const DEFAULT_RING_CAPACITY: usize = 2048;

/// Default broadcast fan-out buffer. A subscriber lagging past this capacity
/// receives `ResyncRequired` rather than blocking publishers.
pub const DEFAULT_BROADCAST_CAPACITY: usize = 1024;

/// Default approval ticket lifetime. Bounds how long a Run may wait for a
/// human decision (a phone that went offline expires into `Deny`).
pub const DEFAULT_TICKET_TTL: Duration = Duration::from_secs(600);

/// Tools that may **never** be remembered for a session. A remote "allow for
/// session" on a shell has unbounded blast radius (`rm`, `find -delete`,
/// `sed -i`, …), and `generate_image` triggers a paid external generation per
/// call (one remembered allow would silently bill N images), so both degrade
/// to a single allow and ask again next time.
const SESSION_ALLOW_DENIED_TOOLS: &[&str] = &["shell_execute", "generate_image", "delete_path"];

// ===== Approval vocabulary =====

/// Resolution of a permission ticket.
///
/// `AllowForSession` is consumed *here*, at the hub boundary. The Run always
/// sees a plain `Decision::Allow`, so `astra-events` stays at schema v3.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ApprovalDecision {
    /// Approve this one tool call.
    AllowOnce,
    /// Approve this tool for the rest of the session (bounded by the project
    /// root when the request carries path arguments).
    AllowForSession,
    /// Reject this call.
    Deny,
}

impl ApprovalDecision {
    pub fn is_allow(self) -> bool {
        !matches!(self, Self::Deny)
    }
}

/// What a session allowlist remembers.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum SessionAllowScope {
    /// The whole tool is trusted for this session (no path arguments to bind).
    Tool(String),
    /// The tool is trusted only when every path argument stays inside `root`.
    ToolAndPaths { tool: String, root: PathBuf },
}

impl SessionAllowScope {
    pub fn tool(&self) -> &str {
        match self {
            Self::Tool(tool) | Self::ToolAndPaths { tool, .. } => tool,
        }
    }

    /// Whether this scope covers the request. Only ever *narrows*: an
    /// out-of-root path (or a request with no path arguments for a
    /// `ToolAndPaths` scope) does not match, and the request falls through to
    /// the normal confirm flow.
    pub fn allows(&self, tool: &str, arguments: &Value, _project_root: Option<&Path>) -> bool {
        if self.tool() != tool {
            return false;
        }
        match self {
            Self::Tool(_) => true,
            Self::ToolAndPaths { root, .. } => {
                let paths = path_arguments(arguments);
                !paths.is_empty()
                    && paths.iter().all(|path| {
                        ensure_within_root_with(root, Path::new(path), &TextPack::en()).is_ok()
                    })
            }
        }
    }
}

/// Session-scoped allowlist (lives and dies with one [`HubSession`]).
#[derive(Debug, Default, Clone)]
pub struct SessionAllowList {
    scopes: Vec<SessionAllowScope>,
}

impl SessionAllowList {
    pub fn allow(&mut self, scope: SessionAllowScope) {
        if !self.scopes.contains(&scope) {
            self.scopes.push(scope);
        }
    }

    pub fn allows(&self, tool: &str, arguments: &Value, project_root: Option<&Path>) -> bool {
        self.scopes
            .iter()
            .any(|scope| scope.allows(tool, arguments, project_root))
    }

    pub fn scopes(&self) -> &[SessionAllowScope] {
        &self.scopes
    }

    pub fn is_empty(&self) -> bool {
        self.scopes.is_empty()
    }

    pub fn clear(&mut self) {
        self.scopes.clear();
    }
}

/// Precheck adapter over a [`SessionAllowList`]. Returning `Some(Allow)` skips
/// the confirmation card entirely; the hardcoded security veto in `run.rs`
/// still runs first.
pub struct SessionAllowPrecheck {
    allowlist: Arc<StdMutex<SessionAllowList>>,
}

impl SessionAllowPrecheck {
    pub fn new(allowlist: Arc<StdMutex<SessionAllowList>>) -> Self {
        Self { allowlist }
    }
}

#[async_trait]
impl PermissionPrecheck for SessionAllowPrecheck {
    async fn precheck(
        &self,
        tool_name: &str,
        arguments: &Value,
        project_root: Option<&Path>,
    ) -> Option<Decision> {
        let allowlist = self
            .allowlist
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if allowlist.allows(tool_name, arguments, project_root) {
            Some(Decision::Allow)
        } else {
            None
        }
    }
}

// ===== Tickets =====

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum TicketKind {
    Permission {
        tool_call_id: String,
        tool_name: String,
        summary: String,
    },
    Question {
        question: String,
        options: Vec<String>,
        allow_free_text: bool,
    },
}

impl TicketKind {
    pub fn is_permission(&self) -> bool {
        matches!(self, Self::Permission { .. })
    }
}

/// A pending decision a Run is blocked on.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Ticket {
    pub id: String,
    pub session_id: String,
    pub run_id: Option<String>,
    pub kind: TicketKind,
    pub created_at: u64,
    pub expires_at: u64,
}

impl Ticket {
    pub fn tool_call_id(&self) -> Option<&str> {
        match &self.kind {
            TicketKind::Permission { tool_call_id, .. } => Some(tool_call_id),
            TicketKind::Question { .. } => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind")]
pub enum TicketResolution {
    Permission(ApprovalDecision),
    Question { answer: String },
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "status")]
pub enum TicketOutcome {
    Resolved(TicketResolution),
    Expired,
    Cancelled,
}

struct PendingTicket {
    ticket: Ticket,
    session: Weak<HubSession>,
    /// Permission requests keep their arguments so `AllowForSession` can bind
    /// the remembered scope to the actual target paths.
    request: Option<PermissionRequest>,
    tx: oneshot::Sender<TicketOutcome>,
}

/// Removes a still-pending ticket when the awaiting Run is cancelled (the
/// bridge future is dropped) so a dead Run never leaves an orphan card.
struct TicketGuard {
    inner: Arc<HubInner>,
    ticket_id: String,
}

impl Drop for TicketGuard {
    fn drop(&mut self) {
        self.inner.cancel_ticket(&self.ticket_id);
    }
}

// ===== Hub events =====

/// One hub event with the hub-wide monotonic sequence used for reconnect
/// replay (`Envelope.sequence` is per-Run and cannot order across Runs).
#[derive(Debug, Clone)]
pub struct HubEnvelope {
    pub sequence: u64,
    pub event: HubEvent,
}

#[derive(Debug, Clone)]
pub enum HubEvent {
    /// A user message was admitted. Broadcast before the Run's first event so
    /// a remote UI can adopt its optimistic bubble (`msg_id`). `sender` is the
    /// originating device label (optional; pure passthrough).
    UserMessage {
        session_id: String,
        msg_id: String,
        text: String,
        sender: Option<String>,
    },
    /// A protocol event from a Run, verbatim (`astra-events` v3).
    Envelope(Envelope),
    RunSettled {
        session_id: String,
        run_id: Option<String>,
        outcome: RunOutcome,
    },
    SessionState {
        session_id: String,
        state: ThreadState,
    },
    Queue {
        session_id: String,
        items: Vec<QueueItem>,
    },
    TicketCreated {
        ticket: Ticket,
    },
    TicketResolved {
        ticket_id: String,
        session_id: String,
        outcome: TicketOutcome,
    },
    SessionRemoved {
        session_id: String,
    },
    /// The requested replay window is no longer available; the subscriber
    /// must rebuild from a snapshot (session list + message history).
    ResyncRequired {
        session_id: Option<String>,
        snapshot_sequence: u64,
    },
}

impl HubEvent {
    pub fn session_id(&self) -> Option<&str> {
        match self {
            Self::UserMessage { session_id, .. }
            | Self::RunSettled { session_id, .. }
            | Self::SessionState { session_id, .. }
            | Self::Queue { session_id, .. }
            | Self::TicketResolved { session_id, .. }
            | Self::SessionRemoved { session_id } => Some(session_id),
            Self::Envelope(envelope) => Some(&envelope.session_id),
            Self::TicketCreated { ticket } => Some(&ticket.session_id),
            Self::ResyncRequired { session_id, .. } => session_id.as_deref(),
        }
    }
}

/// Subscription filter. `All` is what a desktop global event bus wants; a
/// phone usually subscribes to one session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HubFilter {
    All,
    Session(String),
}

impl HubFilter {
    fn matches(&self, event: &HubEvent) -> bool {
        match self {
            Self::All => true,
            Self::Session(id) => event.session_id().map(|s| s == id).unwrap_or(false),
        }
    }
}

/// Replay-then-live event subscription. `next` first drains the bounded ring
/// (events after the requested sequence) and then follows the live broadcast.
pub struct HubSubscription {
    inner: Arc<HubInner>,
    filter: HubFilter,
    replay: VecDeque<HubEnvelope>,
    live: broadcast::Receiver<HubEnvelope>,
    last_sequence: u64,
}

impl HubSubscription {
    pub async fn next(&mut self) -> Option<HubEnvelope> {
        if let Some(envelope) = self.replay.pop_front() {
            self.last_sequence = envelope.sequence;
            return Some(envelope);
        }
        loop {
            match self.live.recv().await {
                Ok(envelope) => {
                    if envelope.sequence <= self.last_sequence {
                        continue;
                    }
                    if !self.filter.matches(&envelope.event) {
                        continue;
                    }
                    self.last_sequence = envelope.sequence;
                    return Some(envelope);
                }
                Err(broadcast::error::RecvError::Lagged(_)) => {
                    let snapshot_sequence = self.inner.current_sequence();
                    self.last_sequence = snapshot_sequence;
                    return Some(HubEnvelope {
                        sequence: snapshot_sequence,
                        event: HubEvent::ResyncRequired {
                            session_id: match &self.filter {
                                HubFilter::Session(id) => Some(id.clone()),
                                HubFilter::All => None,
                            },
                            snapshot_sequence,
                        },
                    });
                }
                Err(broadcast::error::RecvError::Closed) => return None,
            }
        }
    }

    /// Last sequence the caller has consumed (persist this for reconnects).
    pub fn cursor(&self) -> u64 {
        self.last_sequence
    }
}

// ===== Queue =====

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QueueItem {
    pub queue_id: String,
    pub msg_id: String,
    pub text: String,
}

#[derive(Debug, Clone)]
struct QueuedInput {
    queue_id: String,
    msg_id: String,
    text: String,
    sender: Option<String>,
}

impl QueuedInput {
    fn view(&self) -> QueueItem {
        QueueItem {
            queue_id: self.queue_id.clone(),
            msg_id: self.msg_id.clone(),
            text: self.text.clone(),
        }
    }
}

/// Result of submitting input.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "status")]
pub enum SubmitOutcome {
    /// A Run was started immediately.
    Started,
    /// A Run is already in flight; the input is queued behind it.
    Queued { position: usize, queue_id: String },
}

// ===== Summaries =====

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionSummary {
    pub id: String,
    pub title: String,
    pub project_name: Option<String>,
    pub project_path: Option<String>,
    pub updated_at: u64,
    pub archived: bool,
}

// ===== Defaults =====

#[derive(Debug, Clone)]
pub struct HubDefaults {
    /// System prompt for sessions created by the hub (persisted sessions keep
    /// their own metadata).
    pub system_prompt: String,
    /// Project root for sessions created by the hub.
    pub project_root: Option<PathBuf>,
    /// How long an approval ticket may wait before it expires into `Deny`.
    pub ticket_ttl: Duration,
    /// Enable the strictly read-only shell precheck (never a general shell
    /// parser — see `astra_permission::readonly_shell`).
    pub read_only_shell: bool,
    /// Bounded replay ring size.
    pub ring_capacity: usize,
    /// Broadcast fan-out buffer size.
    pub broadcast_capacity: usize,
}

impl Default for HubDefaults {
    fn default() -> Self {
        Self {
            system_prompt: String::new(),
            project_root: None,
            ticket_ttl: DEFAULT_TICKET_TTL,
            read_only_shell: true,
            ring_capacity: DEFAULT_RING_CAPACITY,
            broadcast_capacity: DEFAULT_BROADCAST_CAPACITY,
        }
    }
}

impl HubDefaults {
    pub fn new(system_prompt: impl Into<String>) -> Self {
        Self {
            system_prompt: system_prompt.into(),
            ..Self::default()
        }
    }

    pub fn with_project_root(mut self, root: impl Into<PathBuf>) -> Self {
        self.project_root = Some(root.into());
        self
    }

    pub fn with_ticket_ttl(mut self, ttl: Duration) -> Self {
        self.ticket_ttl = ttl;
        self
    }

    pub fn with_read_only_shell(mut self, enabled: bool) -> Self {
        self.read_only_shell = enabled;
        self
    }

    pub fn with_ring_capacity(mut self, capacity: usize) -> Self {
        self.ring_capacity = capacity.max(1);
        self
    }
}

// ===== Hub internals =====

struct HubInner {
    runtime: Arc<AgentRuntime>,
    store: Option<Arc<dyn ThreadStore>>,
    defaults: HubDefaults,
    sessions: AsyncMutex<HashMap<String, Arc<HubSession>>>,
    events: broadcast::Sender<HubEnvelope>,
    ring: StdMutex<VecDeque<HubEnvelope>>,
    tickets: StdMutex<HashMap<String, PendingTicket>>,
    sequence: AtomicU64,
    run_generation: AtomicU64,
    shutdown: CancellationToken,
}

impl HubInner {
    fn current_sequence(&self) -> u64 {
        self.sequence.load(Ordering::SeqCst)
    }

    fn next_run_generation(&self) -> u64 {
        self.run_generation.fetch_add(1, Ordering::SeqCst) + 1
    }

    /// Assign the next hub sequence, append to the ring and fan out. Fully
    /// synchronous (bounded, non-blocking) so callers never hold a lock across
    /// an `.await` just to publish.
    fn publish(&self, event: HubEvent) -> u64 {
        let sequence = self.sequence.fetch_add(1, Ordering::SeqCst) + 1;
        let envelope = HubEnvelope { sequence, event };
        {
            let mut ring = self
                .ring
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            ring.push_back(envelope.clone());
            while ring.len() > self.defaults.ring_capacity {
                ring.pop_front();
            }
        }
        // No live subscribers is not an error.
        let _ = self.events.send(envelope);
        sequence
    }

    fn spawn_ticket_timer(self: &Arc<Self>, ticket_id: String, ttl: Duration) {
        if ttl.is_zero() {
            return;
        }
        let inner = Arc::clone(self);
        tokio::spawn(async move {
            tokio::select! {
                _ = inner.shutdown.cancelled() => {}
                _ = tokio::time::sleep(ttl) => inner.expire_ticket(&ticket_id),
            }
        });
    }

    fn expire_ticket(&self, ticket_id: &str) {
        let pending = self
            .tickets
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .remove(ticket_id);
        if let Some(pending) = pending {
            let _ = pending.tx.send(TicketOutcome::Expired);
            self.publish(HubEvent::TicketResolved {
                ticket_id: ticket_id.to_string(),
                session_id: pending.ticket.session_id.clone(),
                outcome: TicketOutcome::Expired,
            });
        }
    }

    fn cancel_ticket(&self, ticket_id: &str) {
        let pending = self
            .tickets
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .remove(ticket_id);
        if let Some(pending) = pending {
            let _ = pending.tx.send(TicketOutcome::Cancelled);
            self.publish(HubEvent::TicketResolved {
                ticket_id: ticket_id.to_string(),
                session_id: pending.ticket.session_id.clone(),
                outcome: TicketOutcome::Cancelled,
            });
        }
    }

    fn cancel_tickets_of_session(&self, session_id: &str) {
        let removed: Vec<PendingTicket> = {
            let mut tickets = self
                .tickets
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let ids: Vec<String> = tickets
                .iter()
                .filter(|(_, pending)| pending.ticket.session_id == session_id)
                .map(|(id, _)| id.clone())
                .collect();
            ids.into_iter()
                .filter_map(|id| tickets.remove(&id))
                .collect()
        };
        for pending in removed {
            let _ = pending.tx.send(TicketOutcome::Cancelled);
            self.publish(HubEvent::TicketResolved {
                ticket_id: pending.ticket.id.clone(),
                session_id: pending.ticket.session_id.clone(),
                outcome: TicketOutcome::Cancelled,
            });
        }
    }

    fn cancel_all_tickets(&self) {
        let removed: Vec<PendingTicket> = {
            let mut tickets = self
                .tickets
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            tickets.drain().map(|(_, pending)| pending).collect()
        };
        for pending in removed {
            let _ = pending.tx.send(TicketOutcome::Cancelled);
        }
    }

    /// Resolve a permission ticket. First caller wins; a second caller sees
    /// `Error::NotFound` (the entry is gone). Question tickets are rejected
    /// here — use [`SessionHub::answer`].
    fn decide(&self, ticket_id: &str, decision: ApprovalDecision) -> Result<TicketResolution> {
        let pending = {
            let mut tickets = self
                .tickets
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            tickets.remove(ticket_id)
        }
        .ok_or_else(|| Error::NotFound(format!("ticket: {ticket_id}")))?;

        if !pending.ticket.kind.is_permission() {
            // Put it back so the caller can `answer` instead.
            self.tickets
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .insert(ticket_id.to_string(), pending);
            return Err(Error::Config(
                "question ticket requires an answer, not a permission decision".into(),
            ));
        }

        let mut effective = decision;
        if decision == ApprovalDecision::AllowForSession {
            let scope = pending.session.upgrade().and_then(|session| {
                pending
                    .request
                    .as_ref()
                    .and_then(|request| session.allow_scope_for(request))
            });
            match scope {
                Some(scope) => {
                    if let Some(session) = pending.session.upgrade() {
                        session.remember_allow(scope);
                    }
                }
                // Shell (or a session-less request): downgrade to one-shot.
                None => effective = ApprovalDecision::AllowOnce,
            }
        }

        let resolution = TicketResolution::Permission(effective);
        let outcome = TicketOutcome::Resolved(resolution.clone());
        let _ = pending.tx.send(outcome.clone());
        self.publish(HubEvent::TicketResolved {
            ticket_id: ticket_id.to_string(),
            session_id: pending.ticket.session_id.clone(),
            outcome,
        });
        Ok(resolution)
    }

    fn answer(&self, ticket_id: &str, answer: impl Into<String>) -> Result<()> {
        let pending = {
            let mut tickets = self
                .tickets
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            tickets.remove(ticket_id)
        }
        .ok_or_else(|| Error::NotFound(format!("ticket: {ticket_id}")))?;

        if pending.ticket.kind.is_permission() {
            self.tickets
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .insert(ticket_id.to_string(), pending);
            return Err(Error::Config(
                "permission ticket requires a decision, not an answer".into(),
            ));
        }

        let outcome = TicketOutcome::Resolved(TicketResolution::Question {
            answer: answer.into(),
        });
        let _ = pending.tx.send(outcome.clone());
        self.publish(HubEvent::TicketResolved {
            ticket_id: ticket_id.to_string(),
            session_id: pending.ticket.session_id.clone(),
            outcome,
        });
        Ok(())
    }
}

// ===== Session =====

struct ActiveHubRun {
    generation: u64,
    handle: RunHandle,
}

/// One open session: a [`Thread`] plus its queue, allowlist and hub wiring.
pub struct HubSession {
    id: String,
    thread: Arc<Thread>,
    inner: Arc<HubInner>,
    state: watch::Receiver<ThreadState>,
    active_run: StdMutex<Option<ActiveHubRun>>,
    queue: StdMutex<VecDeque<QueuedInput>>,
    allowlist: Arc<StdMutex<SessionAllowList>>,
    last_run_id: StdMutex<Option<String>>,
    project_root: Option<PathBuf>,
}

impl HubSession {
    pub fn id(&self) -> &str {
        &self.id
    }

    pub fn state(&self) -> ThreadState {
        *self.state.borrow()
    }

    pub fn project_root(&self) -> Option<&Path> {
        self.project_root.as_deref()
    }

    /// Display title: the first user text, like the thread store's derived
    /// title. Empty for a brand-new session.
    pub fn title(&self) -> String {
        self.derived_title()
    }

    pub fn project_name(&self) -> Option<String> {
        self.project_root
            .as_ref()
            .and_then(|root| root.file_name())
            .map(|name| name.to_string_lossy().into_owned())
    }

    pub fn project_path(&self) -> Option<String> {
        self.project_root
            .as_ref()
            .map(|root| root.display().to_string())
    }

    pub fn thread(&self) -> &Arc<Thread> {
        &self.thread
    }

    pub fn messages(&self) -> Vec<astra_model::ChatMessage> {
        self.thread.messages()
    }

    pub fn allowlist(&self) -> SessionAllowList {
        self.allowlist
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    pub fn clear_allowlist(&self) {
        self.allowlist
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clear();
    }

    fn remember_allow(&self, scope: SessionAllowScope) {
        self.allowlist
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .allow(scope);
    }

    /// Build the scope an `AllowForSession` decision records. `None` means the
    /// tool must not be remembered (shell / paid generation) and the decision
    /// degrades to `AllowOnce`.
    fn allow_scope_for(&self, request: &PermissionRequest) -> Option<SessionAllowScope> {
        if request.is_in_tool() || SESSION_ALLOW_DENIED_TOOLS.contains(&request.tool_name.as_str())
        {
            return None;
        }
        match (
            &self.project_root,
            path_arguments(&request.arguments).is_empty(),
        ) {
            (Some(root), false) => Some(SessionAllowScope::ToolAndPaths {
                tool: request.tool_name.clone(),
                root: root.clone(),
            }),
            _ => Some(SessionAllowScope::Tool(request.tool_name.clone())),
        }
    }

    fn last_run_id(&self) -> Option<String> {
        self.last_run_id
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .clone()
    }

    fn record_run_id(&self, run_id: &str) {
        let mut slot = self
            .last_run_id
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if slot.as_deref() != Some(run_id) {
            *slot = Some(run_id.to_string());
        }
    }

    fn publish(&self, event: HubEvent) {
        self.inner.publish(event);
    }

    fn queue_snapshot(&self) -> Vec<QueueItem> {
        self.queue
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .iter()
            .map(QueuedInput::view)
            .collect()
    }

    /// Current queued inputs (server-side order).
    pub fn queue(&self) -> Vec<QueueItem> {
        self.queue_snapshot()
    }

    /// Remove one queued input by its `queue_id`. Returns whether it existed.
    pub fn remove_queued(&self, queue_id: &str) -> bool {
        let removed = {
            let mut queue = self
                .queue
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            match queue.iter().position(|item| item.queue_id == queue_id) {
                Some(index) => {
                    queue.remove(index);
                    true
                }
                None => false,
            }
        };
        if removed {
            self.publish_queue();
        }
        removed
    }

    /// Move `queue_id` before/after `target_id`. Returns whether it moved.
    pub fn reorder_queued(&self, queue_id: &str, target_id: &str, after: bool) -> bool {
        let changed = {
            let mut queue = self
                .queue
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let Some(from) = queue.iter().position(|item| item.queue_id == queue_id) else {
                return false;
            };
            let Some(item) = queue.remove(from) else {
                return false;
            };
            let Some(to) = queue.iter().position(|item| item.queue_id == target_id) else {
                // Unknown target: restore the original position.
                let index = from.min(queue.len());
                queue.insert(index, item);
                return false;
            };
            let insert_at = if after { to + 1 } else { to };
            let index = insert_at.min(queue.len());
            queue.insert(index, item);
            true
        };
        if changed {
            self.publish_queue();
        }
        changed
    }

    fn publish_queue(&self) {
        self.publish(HubEvent::Queue {
            session_id: self.id.clone(),
            items: self.queue_snapshot(),
        });
    }

    fn summary(&self) -> SessionSummary {
        SessionSummary {
            id: self.id.clone(),
            title: self.derived_title(),
            project_name: self
                .project_root
                .as_ref()
                .and_then(|root| root.file_name())
                .map(|name| name.to_string_lossy().into_owned()),
            project_path: self.project_root.as_ref().map(|p| p.display().to_string()),
            updated_at: unix_millis_now(),
            archived: false,
        }
    }

    fn derived_title(&self) -> String {
        self.thread
            .messages()
            .iter()
            .find_map(|message| {
                message.content.iter().find_map(|part| match part {
                    MessageContent::Text { text } => Some(text.trim().chars().take(30).collect()),
                    _ => None,
                })
            })
            .unwrap_or_default()
    }

    // ----- submission -----

    /// Submit text. Starts a Run when idle, otherwise queues behind the
    /// in-flight one (a remote "send" must never cancel work).
    pub fn submit(self: &Arc<Self>, text: impl Into<String>) -> Result<SubmitOutcome> {
        self.submit_with(text, None)
    }

    /// Like [`HubSession::submit`] with a client-supplied message id (the
    /// remote UI echoes it back to adopt its optimistic bubble).
    pub fn submit_with(
        self: &Arc<Self>,
        text: impl Into<String>,
        msg_id: Option<String>,
    ) -> Result<SubmitOutcome> {
        self.submit_from(text, msg_id, None)
    }

    /// Submit with a message id and the originating device label (shown on
    /// remote user bubbles; pure passthrough, never used for authorisation).
    pub fn submit_from(
        self: &Arc<Self>,
        text: impl Into<String>,
        msg_id: Option<String>,
        sender: Option<String>,
    ) -> Result<SubmitOutcome> {
        let text = text.into();
        if text.trim().is_empty() {
            return Err(Error::Config("message text is empty".into()));
        }
        if self.inner.shutdown.is_cancelled() {
            return Err(Error::Config("session hub is shut down".into()));
        }
        let input = QueuedInput {
            queue_id: format!("q_{}", Uuid::new_v4()),
            msg_id: msg_id.unwrap_or_else(|| format!("msg_{}", Uuid::new_v4())),
            text,
            sender: sender
                .map(|sender| sender.trim().to_string())
                .filter(|sender| !sender.is_empty()),
        };

        enum Plan {
            Start(RunEventStream, RunHandle, u64),
            Queued(usize),
        }

        let plan = {
            let mut active = self
                .active_run
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if active.is_some() {
                let mut queue = self
                    .queue
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner());
                queue.push_back(input.clone());
                Plan::Queued(queue.len() - 1)
            } else {
                let (stream, handle, generation) = self.begin_run_locked(&input, &mut active)?;
                Plan::Start(stream, handle, generation)
            }
        };

        match plan {
            Plan::Start(stream, handle, generation) => {
                self.publish_user_message(&input);
                self.publish_queue();
                self.spawn_forwarder(stream, handle, generation);
                Ok(SubmitOutcome::Started)
            }
            Plan::Queued(position) => {
                self.publish_queue();
                Ok(SubmitOutcome::Queued {
                    position,
                    queue_id: input.queue_id,
                })
            }
        }
    }

    /// Admit a Run while the caller holds the `active_run` lock. `try_send`
    /// is synchronous (it spawns the Run task), so no lock is held across an
    /// `.await`.
    fn begin_run_locked(
        &self,
        input: &QueuedInput,
        active: &mut Option<ActiveHubRun>,
    ) -> Result<(RunEventStream, RunHandle, u64)> {
        let (handle, stream) = self.thread.try_send_stream(&input.text)?;
        let generation = self.inner.next_run_generation();
        *active = Some(ActiveHubRun {
            generation,
            handle: handle.clone(),
        });
        Ok((stream, handle, generation))
    }

    fn publish_user_message(&self, input: &QueuedInput) {
        self.publish(HubEvent::UserMessage {
            session_id: self.id.clone(),
            msg_id: input.msg_id.clone(),
            text: input.text.clone(),
            sender: input.sender.clone(),
        });
    }

    /// Forward one Run's event stream to the hub, then settle and relay the
    /// next queued input. Locks are never held while awaiting the stream.
    fn spawn_forwarder(
        self: &Arc<Self>,
        mut stream: RunEventStream,
        handle: RunHandle,
        generation: u64,
    ) {
        let session = Arc::clone(self);
        tokio::spawn(async move {
            while let Some(envelope) = stream.next_event().await {
                session.record_run_id(&envelope.run_id);
                session.publish(HubEvent::Envelope(envelope));
            }
            // Stream close means the tail ran; the terminal outcome is written
            // last, so wait for it.
            let mut outcome_rx = handle.outcome_rx();
            let outcome = loop {
                if let Some(outcome) = outcome_rx.borrow().clone() {
                    break outcome;
                }
                if outcome_rx.changed().await.is_err() {
                    break RunOutcome::Failed {
                        error: Error::Other("run task ended without settling its outcome".into()),
                    };
                }
            };
            session.publish(HubEvent::RunSettled {
                session_id: session.id.clone(),
                run_id: session.last_run_id(),
                outcome,
            });
            session.finish_run(generation);
        });
    }

    /// Clear the settled Run and start the next queued input, all inside one
    /// `active_run` critical section so two submissions cannot double-start.
    fn finish_run(self: &Arc<Self>, generation: u64) {
        let started = {
            let mut active = self
                .active_run
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if active.as_ref().map(|run| run.generation) != Some(generation) {
                return; // a newer run owns the slot
            }
            *active = None;
            let next = self
                .queue
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .pop_front();
            match next {
                None => None,
                Some(input) => match self.begin_run_locked(&input, &mut active) {
                    Ok((stream, handle, generation)) => Some((input, stream, handle, generation)),
                    Err(error) => {
                        tracing::warn!(
                            session_id = %self.id,
                            error = %error,
                            "failed to start the next queued input; dropping it"
                        );
                        None
                    }
                },
            }
        };

        match started {
            Some((input, stream, handle, generation)) => {
                self.publish_user_message(&input);
                self.publish_queue();
                self.spawn_forwarder(stream, handle, generation);
            }
            None => self.publish_queue(),
        }
    }

    /// Cancel the in-flight Run and drop every queued input (session delete /
    /// hub shutdown). Pending tickets are cleared by the hub.
    pub fn cancel(&self) {
        let handle = {
            let active = self
                .active_run
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            active.as_ref().map(|run| run.handle.clone())
        };
        if let Some(handle) = handle {
            handle.cancel();
        }
        let dropped = {
            let mut queue = self
                .queue
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let dropped = queue.len();
            queue.clear();
            dropped
        };
        if dropped > 0 {
            self.publish_queue();
        }
    }

    /// Zed-style steering: inject text into the *active* Run's next turn
    /// boundary without cancelling it. Fails when no Run is active — the host
    /// should fall back to [`HubSession::submit`] in that case.
    pub async fn steer(&self, text: &str) -> Result<()> {
        self.thread.steer(text).await
    }

    // ----- tickets -----

    async fn request_permission(self: &Arc<Self>, request: PermissionRequest) -> ApprovalDecision {
        let ticket = self.new_ticket(TicketKind::Permission {
            tool_call_id: request.tool_call_id.clone(),
            tool_name: request.tool_name.clone(),
            summary: request.summary.clone(),
        });
        let (tx, rx) = oneshot::channel();
        self.inner
            .tickets
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(
                ticket.id.clone(),
                PendingTicket {
                    ticket: ticket.clone(),
                    session: Arc::downgrade(self),
                    request: Some(request),
                    tx,
                },
            );
        self.publish(HubEvent::TicketCreated {
            ticket: ticket.clone(),
        });
        self.inner
            .spawn_ticket_timer(ticket.id.clone(), self.inner.defaults.ticket_ttl);
        let guard = TicketGuard {
            inner: Arc::clone(&self.inner),
            ticket_id: ticket.id.clone(),
        };
        let outcome = rx.await.unwrap_or(TicketOutcome::Cancelled);
        drop(guard);
        match outcome {
            TicketOutcome::Resolved(TicketResolution::Permission(decision)) => decision,
            _ => ApprovalDecision::Deny,
        }
    }

    async fn request_question(
        self: &Arc<Self>,
        question: String,
        options: Vec<String>,
        allow_free_text: bool,
    ) -> std::result::Result<String, String> {
        let ticket = self.new_ticket(TicketKind::Question {
            question,
            options,
            allow_free_text,
        });
        let (tx, rx) = oneshot::channel();
        self.inner
            .tickets
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .insert(
                ticket.id.clone(),
                PendingTicket {
                    ticket: ticket.clone(),
                    session: Arc::downgrade(self),
                    request: None,
                    tx,
                },
            );
        self.publish(HubEvent::TicketCreated {
            ticket: ticket.clone(),
        });
        self.inner
            .spawn_ticket_timer(ticket.id.clone(), self.inner.defaults.ticket_ttl);
        let guard = TicketGuard {
            inner: Arc::clone(&self.inner),
            ticket_id: ticket.id.clone(),
        };
        let outcome = rx.await.unwrap_or(TicketOutcome::Cancelled);
        drop(guard);
        match outcome {
            TicketOutcome::Resolved(TicketResolution::Question { answer }) => Ok(answer),
            TicketOutcome::Expired => Err("question expired without an answer".into()),
            _ => Err("question cancelled".into()),
        }
    }

    fn new_ticket(&self, kind: TicketKind) -> Ticket {
        let now = unix_millis_now();
        let ttl_ms = self.inner.defaults.ticket_ttl.as_millis() as u64;
        Ticket {
            id: match kind {
                TicketKind::Permission { .. } => format!("perm_{}", Uuid::new_v4()),
                TicketKind::Question { .. } => format!("q_{}", Uuid::new_v4()),
            },
            session_id: self.id.clone(),
            run_id: self.last_run_id(),
            kind,
            created_at: now,
            expires_at: now.saturating_add(ttl_ms),
        }
    }

    fn spawn_state_watcher(self: &Arc<Self>) {
        let session = Arc::clone(self);
        let mut state = self.state.clone();
        tokio::spawn(async move {
            loop {
                tokio::select! {
                    _ = session.inner.shutdown.cancelled() => break,
                    changed = state.changed() => {
                        if changed.is_err() {
                            break;
                        }
                        let current = *state.borrow();
                        session.publish(HubEvent::SessionState {
                            session_id: session.id.clone(),
                            state: current,
                        });
                    }
                }
            }
        });
    }
}

// ===== Bridges =====

/// Lets the hub resolve the owning session from a bridge without creating a
/// strong reference cycle (session → thread → bridge → session).
type SessionSlot = Arc<OnceLock<Weak<HubSession>>>;

struct HubPermissionBridge {
    slot: SessionSlot,
}

#[async_trait]
impl PermissionBridge for HubPermissionBridge {
    async fn request(&self, request: PermissionRequest) -> Decision {
        let Some(session) = self.slot.get().and_then(|weak| weak.upgrade()) else {
            return Decision::Deny;
        };
        match session.request_permission(request).await {
            ApprovalDecision::AllowOnce | ApprovalDecision::AllowForSession => Decision::Allow,
            ApprovalDecision::Deny => Decision::Deny,
        }
    }
}

struct HubQuestionBridge {
    slot: SessionSlot,
}

#[async_trait]
impl UserQuestionBridge for HubQuestionBridge {
    async fn ask(
        &self,
        question: String,
        options: Vec<String>,
        allow_free_text: bool,
    ) -> std::result::Result<String, String> {
        let Some(session) = self.slot.get().and_then(|weak| weak.upgrade()) else {
            return Err("session closed".into());
        };
        session
            .request_question(question, options, allow_free_text)
            .await
    }
}

// ===== Hub =====

/// Multi-session orchestration entry point. Cheap to clone by `Arc`.
pub struct SessionHub {
    inner: Arc<HubInner>,
}

impl Clone for SessionHub {
    fn clone(&self) -> Self {
        Self {
            inner: Arc::clone(&self.inner),
        }
    }
}

impl SessionHub {
    pub fn new(runtime: Arc<AgentRuntime>, defaults: HubDefaults) -> Self {
        let (events, _) = broadcast::channel(defaults.broadcast_capacity.max(1));
        Self {
            inner: Arc::new(HubInner {
                store: runtime.store(),
                runtime,
                defaults,
                sessions: AsyncMutex::new(HashMap::new()),
                events,
                ring: StdMutex::new(VecDeque::new()),
                tickets: StdMutex::new(HashMap::new()),
                sequence: AtomicU64::new(0),
                run_generation: AtomicU64::new(0),
                shutdown: CancellationToken::new(),
            }),
        }
    }

    /// Persisted sessions ordered by recency, or the open in-memory sessions
    /// when the runtime has no store.
    pub async fn list(&self) -> Result<Vec<SessionSummary>> {
        match &self.inner.store {
            Some(store) => {
                let records = store
                    .list(ThreadQuery {
                        limit: None,
                        keyword: None,
                    })
                    .await?;
                Ok(records.iter().map(summary_from_record).collect())
            }
            None => {
                let sessions = self.inner.sessions.lock().await;
                let mut summaries: Vec<SessionSummary> =
                    sessions.values().map(|session| session.summary()).collect();
                summaries.sort_by_key(|summary| std::cmp::Reverse(summary.updated_at));
                Ok(summaries)
            }
        }
    }

    /// Open (lazily load) a session, reusing an already-open one.
    pub async fn open(&self, session_id: &str) -> Result<Arc<HubSession>> {
        {
            let sessions = self.inner.sessions.lock().await;
            if let Some(session) = sessions.get(session_id) {
                return Ok(Arc::clone(session));
            }
        }
        // No store and not open: there is nothing to lazily load. Ephemeral
        // sessions are created explicitly with [`SessionHub::create`].
        if self.inner.store.is_none() {
            return Err(Error::NotFound(format!("session: {session_id}")));
        }
        let record = match &self.inner.store {
            Some(store) => Some(
                store
                    .get(&session_id.to_string())
                    .await?
                    .ok_or_else(|| Error::NotFound(format!("session: {session_id}")))?,
            ),
            None => None,
        };
        let session =
            build_session(Arc::clone(&self.inner), session_id.to_string(), record).await?;
        let mut sessions = self.inner.sessions.lock().await;
        // Two concurrent opens: return the winner, drop the duplicate Thread.
        if let Some(existing) = sessions.get(session_id) {
            return Ok(Arc::clone(existing));
        }
        sessions.insert(session_id.to_string(), Arc::clone(&session));
        Ok(session)
    }

    /// Create a new session (persisted when the runtime has a store).
    pub async fn create(&self) -> Result<Arc<HubSession>> {
        if self.inner.shutdown.is_cancelled() {
            return Err(Error::Config("session hub is shut down".into()));
        }
        let session_id = generate_thread_id();
        let session = build_session(Arc::clone(&self.inner), session_id.clone(), None).await?;
        self.inner
            .sessions
            .lock()
            .await
            .insert(session_id, Arc::clone(&session));
        Ok(session)
    }

    /// Delete a session: cancel the run, drain the queue, drop tickets and
    /// clear the persisted record.
    pub async fn delete(&self, session_id: &str) -> Result<()> {
        let session = self.inner.sessions.lock().await.remove(session_id);
        self.inner.cancel_tickets_of_session(session_id);
        if let Some(session) = session {
            session.cancel();
            if let Err(error) = session.thread.delete().await {
                // Put it back so the host can retry the delete.
                self.inner
                    .sessions
                    .lock()
                    .await
                    .insert(session_id.to_string(), session);
                return Err(error);
            }
        }
        self.inner.publish(HubEvent::SessionRemoved {
            session_id: session_id.to_string(),
        });
        Ok(())
    }

    /// Submit text to a session (opening it lazily).
    pub async fn submit(&self, session_id: &str, text: impl Into<String>) -> Result<SubmitOutcome> {
        let session = self.open(session_id).await?;
        session.submit(text)
    }

    /// Submit with a client-supplied message id.
    pub async fn submit_with(
        &self,
        session_id: &str,
        text: impl Into<String>,
        msg_id: Option<String>,
    ) -> Result<SubmitOutcome> {
        let session = self.open(session_id).await?;
        session.submit_with(text, msg_id)
    }

    /// Submit with a message id and the originating device label.
    pub async fn submit_from(
        &self,
        session_id: &str,
        text: impl Into<String>,
        msg_id: Option<String>,
        sender: Option<String>,
    ) -> Result<SubmitOutcome> {
        let session = self.open(session_id).await?;
        session.submit_from(text, msg_id, sender)
    }

    /// Steer the active Run of a session (no new Run, no cancellation).
    pub async fn steer(&self, session_id: &str, text: &str) -> Result<()> {
        let session = self.open(session_id).await?;
        session.steer(text).await
    }

    /// Cancel the active Run of a session and clear its queue.
    pub async fn cancel(&self, session_id: &str) -> Result<()> {
        let session = self.open(session_id).await?;
        session.cancel();
        Ok(())
    }

    /// Pending tickets, optionally filtered to one session.
    pub fn tickets(&self, session_id: Option<&str>) -> Vec<Ticket> {
        let tickets = self
            .inner
            .tickets
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut out: Vec<Ticket> = tickets
            .values()
            .filter(|pending| {
                session_id
                    .map(|id| pending.ticket.session_id == id)
                    .unwrap_or(true)
            })
            .map(|pending| pending.ticket.clone())
            .collect();
        out.sort_by_key(|ticket| ticket.created_at);
        out
    }

    pub fn ticket(&self, ticket_id: &str) -> Option<Ticket> {
        self.inner
            .tickets
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get(ticket_id)
            .map(|pending| pending.ticket.clone())
    }

    /// Resolve a permission ticket (first call wins).
    pub fn decide(&self, ticket_id: &str, decision: ApprovalDecision) -> Result<TicketResolution> {
        self.inner.decide(ticket_id, decision)
    }

    /// Resolve a permission ticket by its tool-call id within a session (the
    /// shape the existing mobile protocol speaks).
    pub fn decide_by_tool_call(
        &self,
        session_id: &str,
        tool_call_id: &str,
        decision: ApprovalDecision,
    ) -> Result<TicketResolution> {
        let ticket_id = {
            let tickets = self
                .inner
                .tickets
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            tickets
                .values()
                .find(|pending| {
                    pending.ticket.session_id == session_id
                        && pending.ticket.tool_call_id() == Some(tool_call_id)
                })
                .map(|pending| pending.ticket.id.clone())
        }
        .ok_or_else(|| Error::NotFound(format!("permission ticket for {tool_call_id}")))?;
        self.inner.decide(&ticket_id, decision)
    }

    /// Resolve a permission ticket by its tool-call id across every session
    /// (unscoped remote clients). Tool-call ids are unique per Run, and only
    /// one Run per session is active, so a match is unambiguous in practice.
    pub fn decide_by_tool_call_id(
        &self,
        tool_call_id: &str,
        decision: ApprovalDecision,
    ) -> Result<TicketResolution> {
        let ticket_id = {
            let tickets = self
                .inner
                .tickets
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            tickets
                .values()
                .find(|pending| pending.ticket.tool_call_id() == Some(tool_call_id))
                .map(|pending| pending.ticket.id.clone())
        }
        .ok_or_else(|| Error::NotFound(format!("permission ticket for {tool_call_id}")))?;
        self.inner.decide(&ticket_id, decision)
    }

    /// Pending permission ticket for a tool-call id (scope checks / debugging).
    pub fn pending_permission(&self, tool_call_id: &str) -> Option<Ticket> {
        self.inner
            .tickets
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .values()
            .find(|pending| pending.ticket.tool_call_id() == Some(tool_call_id))
            .map(|pending| pending.ticket.clone())
    }

    /// Answer a question ticket (first call wins).
    pub fn answer(&self, ticket_id: &str, answer: impl Into<String>) -> Result<()> {
        self.inner.answer(ticket_id, answer)
    }

    /// Event subscription with optional replay after `last_sequence`.
    /// `None` yields live-only events from the current position.
    pub fn subscribe(&self, filter: HubFilter, last_sequence: Option<u64>) -> HubSubscription {
        let live = self.inner.events.subscribe();
        let mut replay = VecDeque::new();
        let mut cursor = self.inner.current_sequence();

        if let Some(after) = last_sequence {
            let ring = self
                .inner
                .ring
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            let oldest = ring.front().map(|envelope| envelope.sequence);
            match oldest {
                Some(oldest) if after.saturating_add(1) < oldest => {
                    cursor = self.inner.current_sequence();
                    replay.push_back(HubEnvelope {
                        sequence: cursor,
                        event: HubEvent::ResyncRequired {
                            session_id: match &filter {
                                HubFilter::Session(id) => Some(id.clone()),
                                HubFilter::All => None,
                            },
                            snapshot_sequence: cursor,
                        },
                    });
                }
                _ => {
                    for envelope in ring.iter().filter(|envelope| {
                        envelope.sequence > after && filter.matches(&envelope.event)
                    }) {
                        replay.push_back(envelope.clone());
                    }
                    cursor = after;
                }
            }
        }

        HubSubscription {
            inner: Arc::clone(&self.inner),
            filter,
            replay,
            live,
            last_sequence: cursor,
        }
    }

    /// Current hub sequence (persist as a client's replay cursor).
    pub fn sequence(&self) -> u64 {
        self.inner.current_sequence()
    }

    pub fn is_shutdown(&self) -> bool {
        self.inner.shutdown.is_cancelled()
    }

    /// Drain every session, deny pending tickets and shut the runtime down.
    /// Idempotent.
    pub async fn shutdown(&self) {
        if self.inner.shutdown.is_cancelled() {
            return;
        }
        self.inner.shutdown.cancel();
        let sessions: Vec<Arc<HubSession>> =
            { self.inner.sessions.lock().await.values().cloned().collect() };
        for session in sessions {
            session.cancel();
        }
        self.inner.cancel_all_tickets();
        self.inner.runtime.shutdown().await;
    }
}

// ===== Session assembly =====

async fn build_session(
    inner: Arc<HubInner>,
    session_id: String,
    record: Option<ThreadRecord>,
) -> Result<Arc<HubSession>> {
    let slot: SessionSlot = Arc::new(OnceLock::new());
    let permission_bridge: Arc<dyn PermissionBridge> = Arc::new(HubPermissionBridge {
        slot: Arc::clone(&slot),
    });
    let allowlist = Arc::new(StdMutex::new(SessionAllowList::default()));

    let (system_prompt, project_root) = match &record {
        Some(record) => (
            metadata_string(record, "system_prompt")
                .unwrap_or_else(|| inner.defaults.system_prompt.clone()),
            metadata_string(record, "project_root")
                .map(PathBuf::from)
                .or_else(|| inner.defaults.project_root.clone()),
        ),
        None => (
            inner.defaults.system_prompt.clone(),
            inner.defaults.project_root.clone(),
        ),
    };

    let mut config = inner.runtime.thread_config(&session_id, system_prompt);
    config.project_root = project_root.clone();

    let mut prechecks: Vec<Arc<dyn PermissionPrecheck>> =
        vec![Arc::new(SessionAllowPrecheck::new(Arc::clone(&allowlist)))];
    if inner.defaults.read_only_shell {
        prechecks.push(Arc::new(ReadOnlyShellPrecheck));
    }
    config.permission_precheck = Some(Arc::new(CompositePrecheck::new(prechecks)));

    // Per-session registry: swap the shared ask_user for one bound to this
    // session's ticket center.
    let question_bridge: Arc<dyn UserQuestionBridge> = Arc::new(HubQuestionBridge {
        slot: Arc::clone(&slot),
    });
    let mut registry: ToolRegistry = inner.runtime.base_registry();
    registry.unregister("ask_user");
    registry = registry.register_arc(Arc::new(AskUserTool::new(question_bridge)));

    // Per-session filesystem state: `FileStateCache` holds read baselines and
    // per-path locks for stale-write protection. Sharing one cache across
    // sessions let session B's read/write advance session A's baseline, so A
    // could silently overwrite B's edit. When the base registry ships the
    // file tools, rebuild them with a fresh cache rooted at this session's
    // project root (first-registration-wins would otherwise keep the shared
    // instances).
    if let Some(root) = &project_root {
        if registry.get("read_file").is_some() && registry.get("edit_file").is_some() {
            let cache = Arc::new(astra_tools::FileStateCache::default());
            let texts: astra_permission::SharedTextPack =
                Arc::new(astra_permission::TextPack::default());
            for name in [
                "list_files",
                "read_file",
                "write_file",
                "search_files",
                "find_path",
                "edit_file",
                "undo_edit",
                "copy_path",
                "move_path",
                "delete_path",
                "create_directory",
            ] {
                registry.unregister(name);
            }
            registry = astra_tools::fs_basic::register_with_cache(
                registry,
                root,
                Arc::clone(&cache),
                texts.clone(),
            );
            registry = astra_tools::fs_tools::register_with_cache(registry, root, cache, texts);
        }
    }

    let backend = inner.runtime.backend();
    let thread = match (&inner.store, record) {
        (Some(store), Some(_)) => {
            Thread::load(
                Arc::clone(store),
                &session_id,
                config,
                backend,
                registry,
                permission_bridge,
            )
            .await?
        }
        (Some(store), None) => {
            let mut metadata = serde_json::Map::new();
            if !config.system_prompt.is_empty() {
                metadata.insert(
                    "system_prompt".to_string(),
                    serde_json::Value::String(config.system_prompt.clone()),
                );
            }
            if let Some(root) = &project_root {
                metadata.insert(
                    "project_root".to_string(),
                    serde_json::Value::String(root.display().to_string()),
                );
            }
            store
                .create(ThreadRecord {
                    id: session_id.clone(),
                    title: String::new(),
                    created_at: 0,
                    updated_at: 0,
                    metadata,
                    thinking_enabled: config.thinking_enabled,
                    thinking_effort: config.thinking_effort.clone(),
                })
                .await?;
            Thread::load(
                Arc::clone(store),
                &session_id,
                config,
                backend,
                registry,
                permission_bridge,
            )
            .await?
        }
        (None, _) => Thread::new(config, backend, registry, permission_bridge),
    };

    let state = thread.subscribe();
    let session = Arc::new(HubSession {
        id: session_id,
        thread: Arc::new(thread),
        inner,
        state,
        active_run: StdMutex::new(None),
        queue: StdMutex::new(VecDeque::new()),
        allowlist,
        last_run_id: StdMutex::new(None),
        project_root,
    });
    let _ = slot.set(Arc::downgrade(&session));
    session.spawn_state_watcher();
    Ok(session)
}

fn summary_from_record(record: &ThreadRecord) -> SessionSummary {
    SessionSummary {
        id: record.id.clone(),
        title: record.title.clone(),
        project_name: metadata_string(record, "project_name").or_else(|| {
            metadata_string(record, "project_root").and_then(|root| {
                Path::new(&root)
                    .file_name()
                    .map(|name| name.to_string_lossy().into_owned())
            })
        }),
        project_path: metadata_string(record, "project_root"),
        updated_at: record.updated_at,
        archived: record
            .metadata
            .get("archived")
            .and_then(|value| value.as_bool())
            .unwrap_or(false),
    }
}

fn metadata_string(record: &ThreadRecord, key: &str) -> Option<String> {
    record
        .metadata
        .get(key)
        .and_then(|value| value.as_str())
        .map(|value| value.to_string())
}

/// Top-level argument values whose key names a filesystem path. Used only to
/// *narrow* a remembered scope (an out-of-root path falls back to a normal
/// confirmation), never to widen one.
fn path_arguments(arguments: &Value) -> Vec<String> {
    let Some(map) = arguments.as_object() else {
        return Vec::new();
    };
    map.iter()
        .filter(|(key, _)| looks_like_path_key(key))
        .filter_map(|(_, value)| value.as_str().map(|value| value.to_string()))
        .collect()
}

fn looks_like_path_key(key: &str) -> bool {
    let key = key.to_ascii_lowercase();
    matches!(
        key.as_str(),
        "path"
            | "file"
            | "target"
            | "source"
            | "destination"
            | "dest"
            | "dir"
            | "directory"
            | "root"
            | "cwd"
    ) || key.ends_with("_path")
        || key.ends_with("_file")
        || key.ends_with("_dir")
}

#[cfg(test)]
#[path = "session_hub_tests.rs"]
mod tests;
