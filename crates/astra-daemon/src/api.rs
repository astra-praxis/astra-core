//! HTTP + SSE handlers.
//!
//! All `/api/*` routes require a ticket (or a direct master/device
//! credential). Scoped device keys can only see and act on their bound
//! session; the master token sees everything.

use std::convert::Infallible;
use std::sync::Arc;
use std::time::Duration;

use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use futures_util::stream;
use serde::Deserialize;
use serde_json::{json, Value};

use astra_relay::keys::KeyScope;
use astra_relay::protocol;
use astra_runtime::{ApprovalDecision, HubEvent, HubFilter, Ticket};

use crate::AppState;

// ===== auth helpers =====

#[derive(Debug, Default, Deserialize)]
pub struct TicketQuery {
    pub ticket: Option<String>,
    pub last_sequence: Option<u64>,
    pub session_id: Option<String>,
}

pub(crate) fn bearer(headers: &HeaderMap) -> Option<String> {
    headers
        .get(axum::http::header::AUTHORIZATION)
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.strip_prefix("Bearer "))
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
}

pub(crate) fn scope_of(
    state: &AppState,
    headers: &HeaderMap,
    query_ticket: Option<&str>,
) -> Option<KeyScope> {
    if let Some(secret) = bearer(headers) {
        if let Some(scope) = state.auth.resolve(&secret) {
            return Some(scope);
        }
    }
    if let Some(ticket) = query_ticket {
        if let Some(scope) = state.auth.resolve(ticket) {
            return Some(scope);
        }
    }
    None
}

fn unauthorized() -> Response {
    (StatusCode::UNAUTHORIZED, "missing or invalid credential").into_response()
}

fn forbidden() -> Response {
    (
        StatusCode::FORBIDDEN,
        "credential does not cover this session",
    )
        .into_response()
}

fn not_found(message: &str) -> Response {
    (StatusCode::NOT_FOUND, message.to_string()).into_response()
}

fn bad_request(message: impl Into<String>) -> Response {
    (StatusCode::BAD_REQUEST, message.into()).into_response()
}

fn internal(error: impl std::fmt::Display) -> Response {
    tracing::warn!(%error, "daemon request failed");
    (StatusCode::INTERNAL_SERVER_ERROR, error.to_string()).into_response()
}

// ===== handlers =====

pub async fn healthz() -> Json<Value> {
    Json(json!({ "ok": true, "service": "astra-daemon" }))
}

/// The daemon intentionally serves no H5 page (no unauthenticated surface).
pub async fn m_disabled() -> Response {
    (
        StatusCode::NOT_FOUND,
        "the daemon does not serve a web UI; pair the mobile app instead",
    )
        .into_response()
}

/// Exchange a master token / device key for a short-lived ticket.
pub async fn api_ticket(State(state): State<Arc<AppState>>, headers: HeaderMap) -> Response {
    let Some(secret) = bearer(&headers) else {
        return unauthorized();
    };
    let Some(scope) = state.auth.authenticate(&secret) else {
        return unauthorized();
    };
    let (ticket, expires_at) = state.auth.issue_ticket(&scope);
    Json(json!({
        "ticket": ticket,
        "expires_at": expires_at,
        "scope": scope.tag(),
        "session_id": scope.session_id(),
    }))
    .into_response()
}

pub async fn list_sessions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(query): Query<TicketQuery>,
) -> Response {
    let Some(scope) = scope_of(&state, &headers, query.ticket.as_deref()) else {
        return unauthorized();
    };
    let summaries = match state.hub.list().await {
        Ok(summaries) => summaries,
        Err(error) => return internal(error),
    };
    let sessions: Vec<Value> = summaries
        .iter()
        .filter(|summary| scope.allows_session(&summary.id))
        .map(protocol::session_meta)
        .collect();
    Json(sessions).into_response()
}

pub async fn create_session(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(query): Query<TicketQuery>,
) -> Response {
    let Some(scope) = scope_of(&state, &headers, query.ticket.as_deref()) else {
        return unauthorized();
    };
    if !matches!(scope, KeyScope::All) {
        return forbidden();
    }
    match state.hub.create().await {
        Ok(session) => Json(json!({
            "id": session.id(),
            "title": session.title(),
            "project_name": session.project_name(),
            "project_path": session.project_path(),
        }))
        .into_response(),
        Err(error) => internal(error),
    }
}

pub async fn session_detail(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Query(query): Query<TicketQuery>,
) -> Response {
    let Some(scope) = scope_of(&state, &headers, query.ticket.as_deref()) else {
        return unauthorized();
    };
    if !scope.allows_session(&id) {
        return forbidden();
    }
    let session = match state.hub.open(&id).await {
        Ok(session) => session,
        Err(_) => return not_found("session not found"),
    };
    let entries = state.projections.ensure(&state.hub, &id).await;
    Json(protocol::session_detail(&session, &entries)).into_response()
}

pub async fn delete_session(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Query(query): Query<TicketQuery>,
) -> Response {
    let Some(scope) = scope_of(&state, &headers, query.ticket.as_deref()) else {
        return unauthorized();
    };
    if !matches!(scope, KeyScope::All) {
        return forbidden();
    }
    match state.hub.delete(&id).await {
        Ok(()) => Json(json!({ "ok": true })).into_response(),
        Err(error) => internal(error),
    }
}

#[derive(Debug, Deserialize)]
pub struct SendBody {
    pub text: String,
    #[serde(default)]
    pub msg_id: Option<String>,
    #[serde(default)]
    pub sender: Option<String>,
}

pub async fn send(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Query(query): Query<TicketQuery>,
    Json(body): Json<SendBody>,
) -> Response {
    let Some(scope) = scope_of(&state, &headers, query.ticket.as_deref()) else {
        return unauthorized();
    };
    if !scope.allows_session(&id) {
        return forbidden();
    }
    let session = match state.hub.open(&id).await {
        Ok(session) => session,
        Err(_) => return not_found("session not found"),
    };
    match session.submit_from(body.text, body.msg_id, body.sender) {
        Ok(outcome) => Json(outcome).into_response(),
        Err(error) => bad_request(error.to_string()),
    }
}

#[derive(Debug, Deserialize)]
pub struct SteerBody {
    pub text: String,
}

pub async fn steer(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Query(query): Query<TicketQuery>,
    Json(body): Json<SteerBody>,
) -> Response {
    let Some(scope) = scope_of(&state, &headers, query.ticket.as_deref()) else {
        return unauthorized();
    };
    if !scope.allows_session(&id) {
        return forbidden();
    }
    let session = match state.hub.open(&id).await {
        Ok(session) => session,
        Err(_) => return not_found("session not found"),
    };
    match session.steer(&body.text).await {
        Ok(()) => Json(json!({ "ok": true })).into_response(),
        Err(error) => bad_request(error.to_string()),
    }
}

pub async fn cancel(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(id): Path<String>,
    Query(query): Query<TicketQuery>,
) -> Response {
    let Some(scope) = scope_of(&state, &headers, query.ticket.as_deref()) else {
        return unauthorized();
    };
    if !scope.allows_session(&id) {
        return forbidden();
    }
    let session = match state.hub.open(&id).await {
        Ok(session) => session,
        Err(_) => return not_found("session not found"),
    };
    session.cancel();
    Json(json!({ "ok": true })).into_response()
}

pub async fn list_tickets(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(query): Query<TicketQuery>,
) -> Response {
    let Some(scope) = scope_of(&state, &headers, query.ticket.as_deref()) else {
        return unauthorized();
    };
    let tickets: Vec<Ticket> = state
        .hub
        .tickets(query.session_id.as_deref())
        .into_iter()
        .filter(|ticket| scope.allows_session(&ticket.session_id))
        .collect();
    Json(tickets).into_response()
}

#[derive(Debug, Deserialize)]
pub struct DecideBody {
    pub decision: String,
    /// `"once"` (default) / `"session"` / `"session_tool"` /
    /// `"session_path"`.
    #[serde(default)]
    pub scope: Option<String>,
}

/// Single source of truth for the permission wire strings, shared by the HTTP
/// `/decide` route and the WS `permission_decide` command.
///
/// - `allow` + no scope / `once` → one-shot approval;
/// - `allow` + `session` / `session_tool` / `session_path` → remember the tool
///   for the session. The hub narrows a path-carrying tool to the project root
///   automatically (and never remembers `shell_execute`);
/// - anything else (including `deny`) → deny.
pub(crate) fn parse_decision(decision: &str, scope: Option<&str>) -> ApprovalDecision {
    if !decision.eq_ignore_ascii_case("allow") {
        return ApprovalDecision::Deny;
    }
    match scope
        .map(|scope| scope.trim().to_ascii_lowercase())
        .as_deref()
    {
        Some("session") | Some("session_tool") | Some("session_path") => {
            ApprovalDecision::AllowForSession
        }
        _ => ApprovalDecision::AllowOnce,
    }
}

pub async fn decide(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(ticket_id): Path<String>,
    Query(query): Query<TicketQuery>,
    Json(body): Json<DecideBody>,
) -> Response {
    let Some(scope) = scope_of(&state, &headers, query.ticket.as_deref()) else {
        return unauthorized();
    };
    let Some(ticket) = state.hub.ticket(&ticket_id) else {
        return not_found("ticket not found");
    };
    if !scope.allows_session(&ticket.session_id) {
        return forbidden();
    }
    let decision = parse_decision(&body.decision, body.scope.as_deref());
    match state.hub.decide(&ticket_id, decision) {
        Ok(resolution) => Json(resolution).into_response(),
        Err(error) => bad_request(error.to_string()),
    }
}

#[derive(Debug, Deserialize)]
pub struct AnswerBody {
    #[serde(default)]
    pub answer: String,
}

pub async fn answer(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Path(ticket_id): Path<String>,
    Query(query): Query<TicketQuery>,
    Json(body): Json<AnswerBody>,
) -> Response {
    let Some(scope) = scope_of(&state, &headers, query.ticket.as_deref()) else {
        return unauthorized();
    };
    let Some(ticket) = state.hub.ticket(&ticket_id) else {
        return not_found("ticket not found");
    };
    if !scope.allows_session(&ticket.session_id) {
        return forbidden();
    }
    match state.hub.answer(&ticket_id, body.answer) {
        Ok(()) => Json(json!({ "ok": true })).into_response(),
        Err(error) => bad_request(error.to_string()),
    }
}

/// Server-Sent Events: reconnect with `Last-Event-ID` (or `last_sequence`)
/// replays the retained tail; a gap yields a `resync` frame.
pub async fn events(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(query): Query<TicketQuery>,
) -> Response {
    let Some(scope) = scope_of(&state, &headers, query.ticket.as_deref()) else {
        return unauthorized();
    };
    if let Some(session_id) = &query.session_id {
        if !scope.allows_session(session_id) {
            return forbidden();
        }
    }
    let filter = match &scope {
        KeyScope::All => HubFilter::All,
        KeyScope::Session { session_id } => HubFilter::Session(session_id.clone()),
    };
    let last = last_event_id(&headers).or(query.last_sequence);
    let subscription = state.hub.subscribe(filter, last);
    let stream = stream::unfold(subscription, |mut subscription| async move {
        loop {
            let envelope = subscription.next().await?;
            if let Some(payload) = sse_payload(&envelope.event) {
                let event = Event::default()
                    .id(envelope.sequence.to_string())
                    .data(payload.to_string());
                return Some((Ok::<_, Infallible>(event), subscription));
            }
        }
    });
    Sse::new(stream)
        .keep_alive(
            KeepAlive::new()
                .interval(Duration::from_secs(15))
                .text("ping"),
        )
        .into_response()
}

fn last_event_id(headers: &HeaderMap) -> Option<u64> {
    headers
        .get("last-event-id")
        .and_then(|value| value.to_str().ok())
        .and_then(|value| value.trim().parse::<u64>().ok())
}

/// Map a hub event to the phone-facing frame (same shapes as the WS stream).
pub(crate) fn sse_payload(event: &HubEvent) -> Option<Value> {
    match event {
        HubEvent::Envelope(envelope) => Some(protocol::agent_event(envelope)),
        HubEvent::UserMessage {
            session_id,
            text,
            sender,
            ..
        } => Some(json!({
            "type": "agent-event",
            "payload": {
                "type": "user_message",
                "session_id": session_id,
                "text": text,
                "sender": sender,
            },
        })),
        HubEvent::RunSettled { session_id, .. } => Some(protocol::run_settled(session_id, None)),
        HubEvent::TicketCreated { ticket } => protocol::agent_question(ticket),
        HubEvent::Queue { session_id, items } => Some(protocol::queue(
            session_id,
            items
                .iter()
                .map(|item| protocol::QueueWire::from_core(session_id, item))
                .collect(),
        )),
        HubEvent::ResyncRequired {
            snapshot_sequence, ..
        } => Some(json!({ "type": "resync", "snapshot_sequence": snapshot_sequence })),
        HubEvent::SessionRemoved { session_id } => {
            Some(json!({ "type": "session-removed", "session_id": session_id }))
        }
        HubEvent::SessionState { .. } | HubEvent::TicketResolved { .. } => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn decision_scope_strings_are_shared_by_http_and_ws() {
        assert_eq!(parse_decision("allow", None), ApprovalDecision::AllowOnce);
        assert_eq!(
            parse_decision("allow", Some("once")),
            ApprovalDecision::AllowOnce
        );
        // Legacy alias and the design-list names all mean "remember the tool".
        for scope in ["session", "session_tool", "session_path", "SESSION_TOOL"] {
            assert_eq!(
                parse_decision("allow", Some(scope)),
                ApprovalDecision::AllowForSession,
                "scope {scope}"
            );
        }
        assert_eq!(
            parse_decision("deny", Some("session")),
            ApprovalDecision::Deny
        );
        assert_eq!(parse_decision("garbage", None), ApprovalDecision::Deny);
        assert_eq!(parse_decision("ALLOW", None), ApprovalDecision::AllowOnce);
    }
}
