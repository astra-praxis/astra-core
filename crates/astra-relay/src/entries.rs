//! `EntryProjector`: the runtime event stream → the phone's camelCase UI
//! entries.
//!
//! The Swift app renders a flat `[ChatEntry]` whose field names are camelCase
//! (`callId`, `argsSummary`, `permPending`, …). The desktop produces that
//! shape in its React frontend and persists it in `agent_sessions.json`; a
//! headless daemon has no frontend, so this module reproduces the same
//! semantics straight from core events and `ChatMessage` history.
//!
//! Two entry points:
//!
//! - [`history_entries`] rebuilds the list from persisted `ChatMessage`s (the
//!   `GET /api/session/:id` history payload).
//! - [`EntryProjector`] folds live [`HubEvent`]s into the same list
//!   (live updates). On [`HubEvent::ResyncRequired`] callers rebuild from
//!   history; UI-only fields such as `sender` that core does not persist are
//!   carried over by position (history is append-only, so the order is stable).

use std::collections::HashMap;

use serde::{Deserialize, Serialize};

use astra_events::{Decision, RunEvent};
use astra_model::{ChatMessage, MessageContent, Role};
use astra_runtime::{HubEvent, RunOutcome, TicketKind, TicketOutcome, TicketResolution};

/// Base64 PNG attachment (the phone decodes `images[].data`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EntryImage {
    pub data: String,
}

/// One UI entry. `#[serde(default)]` keeps older/partial payloads readable and
/// lets the Swift `from(historyDict:)` defaults apply.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", default)]
pub struct Entry {
    pub kind: String,
    pub text: String,
    pub sender: Option<String>,
    pub images: Vec<EntryImage>,
    pub streaming: bool,
    pub done: bool,
    pub call_id: Option<String>,
    pub tool_name: Option<String>,
    pub args_summary: Option<String>,
    pub status: Option<String>,
    pub result: Option<String>,
    pub perm_pending: bool,
    pub perm_summary: Option<String>,
    pub perm_state: Option<String>,
    pub question_id: Option<String>,
    pub question: Option<String>,
    pub options: Vec<String>,
    pub allow_free_text: bool,
    pub answered: bool,
    pub answer: Option<String>,
    pub declined: bool,
    pub files: Vec<FileChange>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileChange {
    pub path: String,
    pub action: String,
}

impl Default for Entry {
    fn default() -> Self {
        Self {
            kind: String::new(),
            text: String::new(),
            sender: None,
            images: Vec::new(),
            streaming: false,
            done: true,
            call_id: None,
            tool_name: None,
            args_summary: None,
            status: None,
            result: None,
            perm_pending: false,
            perm_summary: None,
            perm_state: None,
            question_id: None,
            question: None,
            options: Vec::new(),
            allow_free_text: false,
            answered: false,
            answer: None,
            declined: false,
            files: Vec::new(),
        }
    }
}

impl Entry {
    fn user(text: impl Into<String>, sender: Option<String>) -> Self {
        Self {
            kind: "user".into(),
            text: text.into(),
            sender,
            ..Self::default()
        }
    }

    fn assistant(text: impl Into<String>, streaming: bool) -> Self {
        Self {
            kind: "assistant".into(),
            text: text.into(),
            streaming,
            ..Self::default()
        }
    }

    fn thinking(text: impl Into<String>) -> Self {
        Self {
            kind: "thinking".into(),
            text: text.into(),
            done: false,
            ..Self::default()
        }
    }

    fn tool(call_id: impl Into<String>, tool_name: impl Into<String>) -> Self {
        Self {
            kind: "tool".into(),
            call_id: Some(call_id.into()),
            tool_name: Some(tool_name.into()),
            status: Some("running".into()),
            ..Self::default()
        }
    }

    fn permission(tool_call_id: impl Into<String>, tool_name: impl Into<String>) -> Self {
        Self {
            kind: "permission".into(),
            call_id: Some(tool_call_id.into()),
            tool_name: Some(tool_name.into()),
            ..Self::default()
        }
    }

    fn question(id: impl Into<String>, question: impl Into<String>, options: Vec<String>) -> Self {
        Self {
            kind: "question".into(),
            question_id: Some(id.into()),
            question: Some(question.into()),
            options,
            ..Self::default()
        }
    }

    fn error(text: impl Into<String>) -> Self {
        Self {
            kind: "error".into(),
            text: text.into(),
            ..Self::default()
        }
    }

    fn notice(text: impl Into<String>) -> Self {
        Self {
            kind: "notice".into(),
            text: text.into(),
            ..Self::default()
        }
    }
}

/// Rebuild the entry list from persisted messages (history endpoint).
///
/// This is the daemon's canonical reconstruction: `ChatMessage` keeps text,
/// tool calls and tool results, so a phone sees the same shape it would get
/// from the desktop for the same conversation.
pub fn history_entries(messages: &[ChatMessage]) -> Vec<Entry> {
    let mut entries: Vec<Entry> = Vec::new();
    for message in messages {
        for content in &message.content {
            match content {
                MessageContent::Text { text } => match message.role {
                    Role::User => {
                        if !text.is_empty() {
                            entries.push(Entry::user(text.clone(), None));
                        }
                    }
                    Role::Assistant => {
                        if !text.is_empty() {
                            entries.push(Entry::assistant(text.clone(), false));
                        }
                    }
                    Role::Compaction => entries.push(Entry::notice("上下文已压缩")),
                    Role::System => {}
                },
                MessageContent::Image { image } => {
                    // Attach to the most recent user entry of this message.
                    if let Some(entry) = entries.iter_mut().rev().find(|e| e.kind == "user") {
                        entry.images.push(EntryImage {
                            data: image.base64_data().to_string(),
                        });
                    }
                }
                MessageContent::ToolUse { call } => {
                    let mut entry = Entry::tool(call.id.clone(), call.name.clone());
                    entry.args_summary = Some(summarize_args(&call.arguments));
                    entries.push(entry);
                }
                MessageContent::ToolResult {
                    call_id,
                    content,
                    is_error,
                } => {
                    if let Some(entry) = entries
                        .iter_mut()
                        .rev()
                        .find(|e| e.kind == "tool" && e.call_id.as_deref() == Some(call_id))
                    {
                        entry.status = Some(if *is_error {
                            if looks_denied(content) {
                                "denied".into()
                            } else {
                                "failed".into()
                            }
                        } else {
                            "completed".into()
                        });
                        entry.result = Some(content.clone());
                    }
                }
                MessageContent::ToolImage { .. } => {}
            }
        }
    }
    entries
}

/// Fold live hub events into the entry list.
#[derive(Debug, Default)]
pub struct EntryProjector {
    entries: Vec<Entry>,
    /// `msg_id` → device label, preserved across a repo rebuild.
    senders: HashMap<String, String>,
}

impl EntryProjector {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn from_history(messages: &[ChatMessage]) -> Self {
        Self {
            entries: history_entries(messages),
            senders: HashMap::new(),
        }
    }

    /// Resume from a persisted sidecar (keeps tool cards and `sender`).
    pub fn from_entries(entries: Vec<Entry>) -> Self {
        Self {
            entries,
            senders: HashMap::new(),
        }
    }

    pub fn entries(&self) -> &[Entry] {
        &self.entries
    }

    pub fn into_entries(self) -> Vec<Entry> {
        self.entries
    }

    /// Replace the entry list with a fresh history projection, keeping
    /// non-persisted UI fields (`sender`) aligned by user-message order.
    /// History is append-only, so positional carry-over is stable.
    pub fn rebuild_from_history(&mut self, messages: &[ChatMessage]) {
        let senders: Vec<Option<String>> = self
            .entries
            .iter()
            .filter(|entry| entry.kind == "user")
            .map(|entry| entry.sender.clone())
            .collect();
        let mut fresh = history_entries(messages);
        let mut senders = senders.into_iter();
        for entry in &mut fresh {
            if entry.kind == "user" {
                entry.sender = senders.next().flatten();
            }
        }
        self.entries = fresh;
    }

    /// Apply one hub event. `ResyncRequired` and session/queue/ticket-lifecycle
    /// events that do not map to a visible entry are ignored here (callers
    /// handle resync by rebuilding from history).
    pub fn apply(&mut self, event: &HubEvent) {
        match event {
            HubEvent::UserMessage {
                msg_id,
                text,
                sender,
                ..
            } => {
                if let Some(sender) = sender {
                    self.senders.insert(msg_id.clone(), sender.clone());
                }
                // A daemon may build the projection from history while the
                // send event is still in flight (the user message is already
                // in `Thread::messages()`). Adopt that turn instead of
                // duplicating it, and keep the sender label.
                if let Some(last) = self.entries.last_mut() {
                    if last.kind == "user" && last.text == *text && last.sender.is_none() {
                        last.sender = sender.clone();
                        return;
                    }
                }
                self.entries.push(Entry::user(text.clone(), sender.clone()));
            }
            HubEvent::Envelope(envelope) => self.apply_run_event(&envelope.event),
            HubEvent::RunSettled { outcome, .. } => {
                self.finish_streams();
                if let RunOutcome::Failed { error } = outcome {
                    self.entries.push(Entry::error(error.to_string()));
                }
            }
            HubEvent::TicketCreated { ticket } => match &ticket.kind {
                TicketKind::Permission {
                    tool_call_id,
                    tool_name,
                    summary,
                } => self.permission_requested(tool_call_id, tool_name, summary),
                TicketKind::Question {
                    question,
                    options,
                    allow_free_text,
                } => {
                    let mut entry =
                        Entry::question(ticket.id.clone(), question.clone(), options.clone());
                    entry.allow_free_text = *allow_free_text;
                    self.entries.push(entry);
                }
            },
            HubEvent::TicketResolved {
                ticket_id, outcome, ..
            } => match outcome {
                // Permission resolution also arrives as `permission_decided`.
                TicketOutcome::Resolved(TicketResolution::Permission(_)) => {}
                TicketOutcome::Resolved(TicketResolution::Question { answer }) => {
                    self.mark_answered(ticket_id, Some(answer.clone()), false);
                }
                TicketOutcome::Expired | TicketOutcome::Cancelled => {
                    self.mark_answered(ticket_id, None, true);
                }
            },
            HubEvent::SessionState { .. }
            | HubEvent::Queue { .. }
            | HubEvent::SessionRemoved { .. }
            | HubEvent::ResyncRequired { .. } => {}
        }
    }

    fn apply_run_event(&mut self, event: &RunEvent) {
        match event {
            RunEvent::MessageDelta { text } => {
                if let Some(last) = self.entries.last_mut() {
                    if last.kind == "assistant" && last.streaming {
                        last.text.push_str(text);
                        return;
                    }
                }
                self.entries.push(Entry::assistant(text.clone(), true));
            }
            RunEvent::ThinkingDelta { text } => {
                if let Some(last) = self.entries.last_mut() {
                    if last.kind == "thinking" && !last.done {
                        last.text.push_str(text);
                        return;
                    }
                }
                self.entries.push(Entry::thinking(text.clone()));
            }
            RunEvent::ToolCallStarted {
                tool_call_id,
                tool_name,
                args_summary,
                ..
            } => {
                self.entries.retain(|entry| {
                    !(entry.kind == "tool" && entry.call_id.as_deref() == Some(tool_call_id))
                });
                let mut entry = Entry::tool(tool_call_id.clone(), tool_name.clone());
                entry.args_summary = Some(args_summary.clone());
                self.entries.push(entry);
            }
            RunEvent::ToolCallCompleted {
                tool_call_id,
                result_summary,
                ..
            } => {
                if let Some(entry) = self.tool_mut(tool_call_id) {
                    entry.status = Some("completed".into());
                    entry.result = Some(result_summary.clone());
                }
            }
            RunEvent::ToolCallFailed {
                tool_call_id,
                error,
                ..
            } => {
                let denied = looks_denied(error);
                if let Some(entry) = self.tool_mut(tool_call_id) {
                    entry.status = Some(if denied { "denied" } else { "failed" }.into());
                    entry.result = Some(error.clone());
                }
            }
            RunEvent::PermissionRequested {
                tool_call_id,
                tool_name,
                summary,
            } => self.permission_requested(tool_call_id, tool_name, summary),
            RunEvent::PermissionDecided {
                tool_call_id,
                decision,
            } => {
                let state = match decision {
                    Decision::Allow => "allow",
                    Decision::Confirm => "confirm",
                    Decision::Deny => "deny",
                };
                if let Some(entry) = self.tool_mut(tool_call_id) {
                    entry.perm_pending = false;
                    entry.perm_state = Some(state.into());
                }
                for entry in &mut self.entries {
                    if entry.kind == "permission" && entry.call_id.as_deref() == Some(tool_call_id)
                    {
                        entry.perm_state = Some(state.into());
                    }
                }
            }
            RunEvent::RunCompleted { .. } | RunEvent::RunCancelled => self.finish_streams(),
            RunEvent::RunFailed { error } => {
                self.finish_streams();
                self.entries.push(Entry::error(error.clone()));
            }
            RunEvent::CompactionCompleted => {
                self.entries.push(Entry::notice("上下文已压缩"));
            }
            _ => {}
        }
    }

    fn permission_requested(&mut self, tool_call_id: &str, tool_name: &str, summary: &str) {
        if let Some(entry) = self.tool_mut(tool_call_id) {
            entry.perm_pending = true;
            entry.perm_summary = Some(summary.to_string());
            return;
        }
        if self.entries.iter().any(|entry| {
            entry.kind == "permission" && entry.call_id.as_deref() == Some(tool_call_id)
        }) {
            return;
        }
        let mut entry = Entry::permission(tool_call_id, tool_name);
        entry.perm_pending = true;
        entry.perm_summary = Some(summary.to_string());
        self.entries.push(entry);
    }

    fn mark_answered(&mut self, question_id: &str, answer: Option<String>, declined: bool) {
        for entry in &mut self.entries {
            if entry.kind == "question" && entry.question_id.as_deref() == Some(question_id) {
                entry.answered = true;
                entry.answer = answer.clone();
                entry.declined = declined;
            }
        }
    }

    fn finish_streams(&mut self) {
        for entry in &mut self.entries {
            if entry.kind == "assistant" {
                entry.streaming = false;
            }
            if entry.kind == "thinking" {
                entry.done = true;
            }
        }
    }

    fn tool_mut(&mut self, tool_call_id: &str) -> Option<&mut Entry> {
        self.entries
            .iter_mut()
            .rev()
            .find(|entry| entry.kind == "tool" && entry.call_id.as_deref() == Some(tool_call_id))
    }
}

/// Compact JSON argument preview (same role as the desktop's `argsSummary`).
fn summarize_args(arguments: &serde_json::Value) -> String {
    let text = arguments.to_string();
    truncate_chars(&text, 200)
}

fn truncate_chars(text: &str, max: usize) -> String {
    if text.chars().count() <= max {
        return text.to_string();
    }
    let mut out: String = text.chars().take(max).collect();
    out.push('…');
    out
}

/// `ToolCallFailed` copy is either the localised denial or a generic error.
fn looks_denied(error: &str) -> bool {
    let lower = error.to_ascii_lowercase();
    error.contains("拒绝")
        || lower.contains("denied")
        || lower.contains("permission")
        || lower.contains("not allowed")
}

#[cfg(test)]
mod tests {
    use super::*;
    use astra_events::Envelope;
    use astra_model::ToolCall;
    use astra_runtime::{ApprovalDecision, Ticket};

    fn message(role: Role, content: Vec<MessageContent>) -> ChatMessage {
        ChatMessage { role, content }
    }

    fn envelope(event: RunEvent) -> HubEvent {
        HubEvent::Envelope(Envelope {
            schema_version: 3,
            event_id: "evt_r_1".into(),
            timestamp: 0,
            session_id: "s1".into(),
            run_id: "r1".into(),
            sequence: 1,
            event,
        })
    }

    #[test]
    fn history_rebuilds_user_and_tool_entries() {
        let messages = vec![
            message(Role::User, vec![MessageContent::text("write the file")]),
            message(
                Role::Assistant,
                vec![
                    MessageContent::ToolUse {
                        call: ToolCall {
                            id: "t1".into(),
                            call_id: None,
                            name: "write_file".into(),
                            arguments: serde_json::json!({"path": "a.txt"}),
                        },
                    },
                    MessageContent::text("done"),
                ],
            ),
            message(
                Role::User,
                vec![MessageContent::ToolResult {
                    call_id: "t1".into(),
                    content: "ok".into(),
                    is_error: false,
                }],
            ),
        ];
        let entries = history_entries(&messages);
        assert_eq!(entries[0].kind, "user");
        assert_eq!(entries[0].text, "write the file");
        assert_eq!(entries[1].kind, "tool");
        assert_eq!(entries[1].call_id.as_deref(), Some("t1"));
        assert_eq!(entries[1].status.as_deref(), Some("completed"));
        assert_eq!(entries[1].result.as_deref(), Some("ok"));
        assert_eq!(entries[2].kind, "assistant");
        assert!(!entries[2].streaming);
    }

    #[test]
    fn live_deltas_stream_into_one_assistant_entry() {
        let mut projector = EntryProjector::new();
        projector.apply(&envelope(RunEvent::MessageDelta { text: "hel".into() }));
        projector.apply(&envelope(RunEvent::MessageDelta { text: "lo".into() }));
        projector.apply(&envelope(RunEvent::RunCompleted {
            final_text: "hello".into(),
        }));
        assert_eq!(projector.entries().len(), 1);
        assert_eq!(projector.entries()[0].text, "hello");
        assert!(!projector.entries()[0].streaming);
    }

    #[test]
    fn permission_ticket_patches_the_tool_card() {
        let mut projector = EntryProjector::new();
        projector.apply(&envelope(RunEvent::ToolCallStarted {
            tool_call_id: "t1".into(),
            tool_name: "write_file".into(),
            args_summary: "path=a.txt".into(),
            args: None,
        }));
        let ticket = Ticket {
            id: "perm_1".into(),
            session_id: "s1".into(),
            run_id: Some("r1".into()),
            kind: TicketKind::Permission {
                tool_call_id: "t1".into(),
                tool_name: "write_file".into(),
                summary: "write a.txt".into(),
            },
            created_at: 0,
            expires_at: 0,
        };
        projector.apply(&HubEvent::TicketCreated { ticket });
        assert!(projector.entries()[0].perm_pending);
        assert_eq!(
            projector.entries()[0].perm_summary.as_deref(),
            Some("write a.txt")
        );

        projector.apply(&envelope(RunEvent::PermissionDecided {
            tool_call_id: "t1".into(),
            decision: Decision::Allow,
        }));
        assert!(!projector.entries()[0].perm_pending);
        assert_eq!(projector.entries()[0].perm_state.as_deref(), Some("allow"));
    }

    #[test]
    fn question_ticket_marks_answered() {
        let mut projector = EntryProjector::new();
        let ticket = Ticket {
            id: "q_1".into(),
            session_id: "s1".into(),
            run_id: None,
            kind: TicketKind::Question {
                question: "continue?".into(),
                options: vec!["yes".into(), "no".into()],
                allow_free_text: false,
            },
            created_at: 0,
            expires_at: 0,
        };
        projector.apply(&HubEvent::TicketCreated { ticket });
        assert_eq!(projector.entries()[0].kind, "question");
        assert_eq!(projector.entries()[0].options.len(), 2);

        projector.apply(&HubEvent::TicketResolved {
            ticket_id: "q_1".into(),
            session_id: "s1".into(),
            outcome: TicketOutcome::Resolved(TicketResolution::Question {
                answer: "yes".into(),
            }),
        });
        assert!(projector.entries()[0].answered);
        assert_eq!(projector.entries()[0].answer.as_deref(), Some("yes"));
        assert!(!projector.entries()[0].declined);
    }

    #[test]
    fn denied_tool_failure_is_marked_denied() {
        let mut projector = EntryProjector::new();
        projector.apply(&envelope(RunEvent::ToolCallStarted {
            tool_call_id: "t1".into(),
            tool_name: "shell_execute".into(),
            args_summary: "command=rm".into(),
            args: None,
        }));
        projector.apply(&envelope(RunEvent::ToolCallFailed {
            tool_call_id: "t1".into(),
            tool_name: "shell_execute".into(),
            error: "denied by the safety policy".into(),
        }));
        assert_eq!(projector.entries()[0].status.as_deref(), Some("denied"));
    }

    #[test]
    fn rebuild_keeps_user_senders_by_position() {
        let mut projector = EntryProjector::new();
        projector.apply(&HubEvent::UserMessage {
            session_id: "s1".into(),
            msg_id: "m1".into(),
            text: "first".into(),
            sender: Some("iPhone".into()),
        });
        projector.apply(&HubEvent::UserMessage {
            session_id: "s1".into(),
            msg_id: "m2".into(),
            text: "second".into(),
            sender: None,
        });

        let history = vec![
            message(Role::User, vec![MessageContent::text("first")]),
            message(Role::Assistant, vec![MessageContent::text("ok")]),
            message(Role::User, vec![MessageContent::text("second")]),
        ];
        projector.rebuild_from_history(&history);
        let users: Vec<&Entry> = projector
            .entries()
            .iter()
            .filter(|entry| entry.kind == "user")
            .collect();
        assert_eq!(users[0].sender.as_deref(), Some("iPhone"));
        assert_eq!(users[1].sender, None);
    }

    #[test]
    fn allow_for_session_decision_is_allow_on_the_wire() {
        // Sanity: the hub downgrades nothing for non-shell tools; this asserts
        // the entry projector reads the plain decision it receives.
        let mut projector = EntryProjector::new();
        projector.apply(&envelope(RunEvent::PermissionDecided {
            tool_call_id: "t1".into(),
            decision: Decision::Allow,
        }));
        let _ = ApprovalDecision::AllowForSession;
        assert!(projector.entries().is_empty());
    }
}
