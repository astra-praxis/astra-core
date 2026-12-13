//! Mobile wire protocol (server → phone frames, phone → server commands).
//!
//! These shapes are frozen against the **existing Swift app** and the desktop
//! bridge: the cloud daemon must emit byte-compatible JSON so the phone needs
//! no code change. Field casing is deliberately mixed and follows the current
//! protocol rather than a uniform convention:
//!
//! - `agent-event` / `agent-question` payloads are the runtime's `snake_case`
//!   event JSON (`Envelope` flattened).
//! - `queue` items are `camelCase` (`sessionId`), matching the desktop's
//!   frontend `QueuedMessage` and the Swift `QueueItem` parser.
//! - `hello` mixes top-level `snake_case` (`project_name`, `updated_at`) with
//!   the same `sessions`/`queue` shapes.
//!
//! Every server frame is built as `serde_json::Value`; do not "tidy" casing
//! without checking `ios/AstraMobile/Models/BridgeModels.swift`.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use astra_events::Envelope;
use astra_runtime::{HubSession, QueueItem, SessionSummary, Ticket};

/// Queue entry as the phone parses it (`parseQueue`): `id`, `sessionId`,
/// `text`, optional `sender`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QueueWire {
    /// Stable server-side identity used by `queue_reorder` / `queue_remove`.
    pub id: String,
    #[serde(rename = "sessionId")]
    pub session_id: String,
    pub text: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sender: Option<String>,
}

impl QueueWire {
    pub fn from_core(session_id: &str, item: &QueueItem) -> Self {
        Self {
            id: item.queue_id.clone(),
            session_id: session_id.to_string(),
            text: item.text.clone(),
            // The hub does not carry a sender on the queue item yet; the phone
            // treats a missing sender as "unknown device".
            sender: None,
        }
    }
}

/// Session metadata as the phone parses it (`parseSessions`).
pub fn session_meta(summary: &SessionSummary) -> Value {
    json!({
        "id": summary.id,
        "title": if summary.title.is_empty() { "未命名".to_string() } else { summary.title.clone() },
        "project_name": summary.project_name,
        "project_path": summary.project_path,
        "updated_at": summary.updated_at,
        "archived": summary.archived,
    })
}

/// `{"type":"hello", ...}` connection snapshot.
#[allow(clippy::too_many_arguments)]
pub fn hello(
    sessions: Vec<Value>,
    queue: Vec<QueueWire>,
    paired: u64,
    current: Option<String>,
    live: Vec<Value>,
    scope: &str,
    machine_user: &str,
    machine_host: &str,
) -> Value {
    json!({
        "type": "hello",
        "sessions": sessions,
        "queue": queue,
        "paired": paired,
        "current": current,
        "live": live,
        "scope": scope,
        "machine": { "user": machine_user, "host": machine_host },
    })
}

/// `{"type":"agent-event","payload": <flat Envelope>}`.
pub fn agent_event(envelope: &Envelope) -> Value {
    json!({ "type": "agent-event", "payload": envelope })
}

/// `{"type":"agent-question","payload": ...}` (question card).
pub fn agent_question(ticket: &Ticket) -> Option<Value> {
    let astra_runtime::TicketKind::Question {
        question,
        options,
        allow_free_text,
    } = &ticket.kind
    else {
        return None;
    };
    Some(json!({
        "type": "agent-question",
        "payload": {
            "session_id": ticket.session_id,
            "question_id": ticket.id,
            "question": question,
            "options": options,
            "allow_free_text": allow_free_text,
        },
    }))
}

/// `{"type":"run-settled","payload":{"session_id":..,"persistence_error":..}}`.
pub fn run_settled(session_id: &str, persistence_error: Option<&str>) -> Value {
    json!({
        "type": "run-settled",
        "payload": {
            "session_id": session_id,
            "persistence_error": persistence_error,
        },
    })
}

pub fn queue(session_id: &str, items: Vec<QueueWire>) -> Value {
    json!({ "type": "queue", "session_id": session_id, "items": items })
}

pub fn view(session_id: &str) -> Value {
    json!({ "type": "view", "session_id": session_id })
}

pub fn toast(text: impl Into<String>) -> Value {
    json!({ "type": "toast", "text": text.into() })
}

pub fn pair(count: u64) -> Value {
    json!({ "type": "pair", "count": count })
}

pub fn pong() -> Value {
    json!({ "type": "pong" })
}

/// `GET /api/session/:id` response body (history endpoint).
pub fn session_detail(session: &HubSession, entries: &[crate::entries::Entry]) -> Value {
    json!({
        "id": session.id(),
        "title": if session.title().is_empty() { "未命名".to_string() } else { session.title().to_string() },
        "project_name": session.project_name(),
        "project_path": session.project_path(),
        "updated_at": astra_runtime::thread_store::unix_millis_now(),
        "archived": false,
        // The frontend entry stream (camelCase Entry shape); the phone renders
        // the same `kind`s it gets from live agent-event frames.
        "entries": entries,
    })
}

// ===== Phone → server commands =====

/// Commands the phone may send over the WebSocket. Unknown fields are ignored
/// and unknown `type`s deserialize to `None` (the daemon replies with a toast
/// only when it cares).
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ClientCommand {
    Ping,
    Send {
        #[serde(default)]
        msg_id: Option<String>,
        #[serde(default)]
        session_id: Option<String>,
        #[serde(default)]
        text: Option<String>,
        #[serde(default)]
        images: Option<Vec<Value>>,
        #[serde(default)]
        files: Option<Vec<Value>>,
        #[serde(default)]
        skill: Option<String>,
        #[serde(default)]
        sender: Option<String>,
    },
    PermissionDecide {
        tool_call_id: String,
        decision: String,
        /// `"once"` / `"session"` / `"session_tool"` / `"session_path"`.
        #[serde(default)]
        scope: Option<String>,
    },
    QuestionAnswer {
        question_id: String,
        #[serde(default)]
        answer: Option<String>,
    },
    FsFiles {
        #[serde(default)]
        req_id: u64,
    },
    FsRead {
        #[serde(default)]
        req_id: u64,
        #[serde(default)]
        path: String,
    },
    FsDirs {
        #[serde(default)]
        req_id: u64,
    },
    FsSetDir {
        #[serde(default)]
        req_id: u64,
        #[serde(default)]
        path: String,
    },
    QueueReorder {
        id: String,
        target_id: String,
        #[serde(default)]
        after: bool,
    },
    QueueRemove {
        id: String,
    },
    SetModel {
        #[serde(default)]
        source: Option<String>,
        #[serde(default)]
        port: Option<u64>,
        #[serde(default)]
        provider_id: Option<String>,
        #[serde(default)]
        model: Option<String>,
    },
    SetThinking {
        #[serde(default)]
        enabled: bool,
        #[serde(default)]
        effort: Option<String>,
    },
    SetAutoMode {
        #[serde(default)]
        mode: String,
    },
}

impl ClientCommand {
    /// Parse one WS text frame. Anything unparseable (including unknown
    /// `type`s) is `None`; the connection stays open.
    pub fn parse(text: &str) -> Option<Self> {
        serde_json::from_str(text).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_phone_commands() {
        let send = ClientCommand::parse(
            r#"{"type":"send","msg_id":"1","session_id":"s1","text":"hi","sender":"iPhone"}"#,
        )
        .expect("send");
        match send {
            ClientCommand::Send {
                msg_id,
                text,
                sender,
                ..
            } => {
                assert_eq!(msg_id.as_deref(), Some("1"));
                assert_eq!(text.as_deref(), Some("hi"));
                assert_eq!(sender.as_deref(), Some("iPhone"));
            }
            other => panic!("expected Send, got {other:?}"),
        }

        assert!(matches!(
            ClientCommand::parse(
                r#"{"type":"permission_decide","tool_call_id":"t1","decision":"allow"}"#
            ),
            Some(ClientCommand::PermissionDecide { .. })
        ));
        assert!(matches!(
            ClientCommand::parse(r#"{"type":"ping"}"#),
            Some(ClientCommand::Ping)
        ));
        assert!(ClientCommand::parse(r#"{"type":"nope"}"#).is_none());
    }

    #[test]
    fn queue_items_use_the_camel_case_phone_shape() {
        let item = QueueItem {
            queue_id: "q1".into(),
            msg_id: "m1".into(),
            text: "later".into(),
        };
        let wire = QueueWire::from_core("s1", &item);
        let value = serde_json::to_value(queue("s1", vec![wire])).unwrap();
        assert_eq!(value["items"][0]["id"], "q1");
        assert_eq!(value["items"][0]["sessionId"], "s1");
        assert_eq!(value["items"][0]["text"], "later");
    }

    #[test]
    fn agent_event_flattens_the_envelope() {
        let envelope = Envelope {
            schema_version: 3,
            event_id: "evt_r1_1".into(),
            timestamp: 0,
            session_id: "s1".into(),
            run_id: "r1".into(),
            sequence: 1,
            event: astra_events::RunEvent::MessageDelta { text: "hi".into() },
        };
        let value = agent_event(&envelope);
        assert_eq!(value["type"], "agent-event");
        assert_eq!(value["payload"]["type"], "message_delta");
        assert_eq!(value["payload"]["text"], "hi");
        assert_eq!(value["payload"]["session_id"], "s1");
    }
}
