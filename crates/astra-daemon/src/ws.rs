//! WebSocket surface: the exact protocol the existing Swift app speaks.
//!
//! Frame shapes are defined in `astra-relay::protocol`; this module only
//! dispatches commands and reuses the projection sidecars for `hello.live`.

use std::path::{Path, PathBuf};
use std::sync::atomic::Ordering;
use std::sync::Arc;

use axum::extract::ws::{Message, WebSocket, WebSocketUpgrade};
use axum::extract::{Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use futures_util::{SinkExt, StreamExt};
use serde_json::{json, Value};

use astra_permission::{ensure_within_root_with, TextPack};
use astra_relay::keys::KeyScope;
use astra_relay::protocol::{self, ClientCommand, QueueWire};
use astra_runtime::{HubEvent, HubFilter, HubSession};

use crate::api::{parse_decision, scope_of, sse_payload, TicketQuery};
use crate::AppState;

/// Hard read limit for phone file browsing.
const FS_READ_LIMIT: u64 = 256 * 1024;
/// Entry cap for a phone directory listing.
const FS_LIST_LIMIT: usize = 2000;
const SKIP_DIRS: &[&str] = &[
    ".git",
    "node_modules",
    "target",
    ".next",
    "dist",
    "build",
    ".venv",
    "__pycache__",
];

pub async fn ws_upgrade(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    Query(query): Query<TicketQuery>,
    ws: WebSocketUpgrade,
) -> Response {
    let Some(scope) = scope_of(&state, &headers, query.ticket.as_deref()) else {
        return (StatusCode::UNAUTHORIZED, "missing or invalid credential").into_response();
    };
    ws.on_upgrade(move |socket| handle_socket(socket, state, scope))
}

async fn handle_socket(socket: WebSocket, state: Arc<AppState>, scope: KeyScope) {
    let (mut sink, mut stream) = socket.split();
    state.paired.fetch_add(1, Ordering::SeqCst);
    let paired = state.paired.load(Ordering::SeqCst);

    if let Some(hello) = build_hello(&state, &scope, paired).await {
        if sink.send(Message::Text(hello.to_string())).await.is_err() {
            state.paired.fetch_sub(1, Ordering::SeqCst);
            return;
        }
    }

    let filter = match &scope {
        KeyScope::All => HubFilter::All,
        KeyScope::Session { session_id } => HubFilter::Session(session_id.clone()),
    };
    let mut subscription = state.hub.subscribe(filter, None);

    loop {
        tokio::select! {
            incoming = stream.next() => {
                let Some(Ok(message)) = incoming else { break };
                match message {
                    Message::Text(text) => {
                        let frames = handle_command(&state, &scope, &text).await;
                        let mut failed = false;
                        for frame in frames {
                            if sink.send(Message::Text(frame.to_string())).await.is_err() {
                                failed = true;
                                break;
                            }
                        }
                        if failed { break; }
                    }
                    Message::Close(_) => break,
                    _ => {}
                }
            }
            event = subscription.next() => {
                let Some(envelope) = event else { break };
                if let Some(frame) = ws_frame(&envelope.event) {
                    if sink.send(Message::Text(frame.to_string())).await.is_err() {
                        break;
                    }
                }
            }
        }
    }
    state.paired.fetch_sub(1, Ordering::SeqCst);
}

fn ws_frame(event: &HubEvent) -> Option<Value> {
    sse_payload(event)
}

async fn build_hello(state: &AppState, scope: &KeyScope, paired: u64) -> Option<Value> {
    let summaries = state.hub.list().await.ok()?;
    let sessions: Vec<Value> = summaries
        .iter()
        .filter(|summary| scope.allows_session(&summary.id))
        .map(protocol::session_meta)
        .collect();
    let bound = match scope {
        KeyScope::All => None,
        KeyScope::Session { session_id } => Some(session_id.clone()),
    };
    let queue: Vec<QueueWire> = match &bound {
        Some(session_id) => match state.hub.open(session_id).await {
            Ok(session) => session
                .queue()
                .iter()
                .map(|item| QueueWire::from_core(session_id, item))
                .collect(),
            Err(_) => Vec::new(),
        },
        None => Vec::new(),
    };
    let live = bound
        .as_deref()
        .map(|session_id| state.projections.live_events(session_id))
        .unwrap_or_default();
    Some(protocol::hello(
        sessions,
        queue,
        paired,
        bound,
        live,
        scope.tag(),
        &state.machine_user,
        &state.machine_host,
    ))
}

async fn handle_command(state: &Arc<AppState>, scope: &KeyScope, text: &str) -> Vec<Value> {
    let Some(command) = ClientCommand::parse(text) else {
        return Vec::new();
    };
    match command {
        ClientCommand::Ping => vec![protocol::pong()],
        ClientCommand::Send {
            msg_id,
            session_id,
            text,
            images,
            files,
            skill,
            sender,
        } => {
            let Some(session_id) = bound_session(scope, session_id) else {
                return vec![protocol::toast("session_id required")];
            };
            if !scope.allows_session(&session_id) {
                return vec![protocol::toast("该设备未授权操作此会话")];
            }
            if images.is_some() || files.is_some() {
                return vec![protocol::toast("daemon: 图片/附件暂不支持，请用桌面端发送")];
            }
            let Some(text) = text.filter(|text| !text.trim().is_empty()) else {
                return vec![protocol::toast("消息为空")];
            };
            match state.hub.open(&session_id).await {
                Ok(session) => match session.submit_from(text, msg_id, sender) {
                    Ok(_) => {
                        let mut frames = Vec::new();
                        if skill.is_some() {
                            frames.push(protocol::toast("daemon: 技能选择暂不支持"));
                        }
                        frames
                    }
                    Err(error) => vec![protocol::toast(error.to_string())],
                },
                Err(error) => vec![protocol::toast(error.to_string())],
            }
        }
        ClientCommand::PermissionDecide {
            tool_call_id,
            decision,
            scope: decide_scope,
        } => {
            let Some(ticket) = state.hub.pending_permission(&tool_call_id) else {
                return vec![protocol::toast("没有等待中的审批")];
            };
            if !scope.allows_session(&ticket.session_id) {
                return vec![protocol::toast("该设备未授权处置此会话的审批")];
            }
            let decision = parse_decision(&decision, decide_scope.as_deref());
            match state.hub.decide_by_tool_call_id(&tool_call_id, decision) {
                Ok(_) => Vec::new(),
                Err(error) => vec![protocol::toast(error.to_string())],
            }
        }
        ClientCommand::QuestionAnswer {
            question_id,
            answer,
        } => {
            if let Some(ticket) = state.hub.ticket(&question_id) {
                if !scope.allows_session(&ticket.session_id) {
                    return vec![protocol::toast("该设备未授权回答此会话的提问")];
                }
            }
            match state.hub.answer(&question_id, answer.unwrap_or_default()) {
                Ok(()) => Vec::new(),
                Err(error) => vec![protocol::toast(error.to_string())],
            }
        }
        ClientCommand::FsFiles { req_id } => {
            let Some(root) = session_root(state, scope).await else {
                return vec![json!({
                    "type": "fs_files_result",
                    "req_id": req_id,
                    "files": [],
                    "error": "没有可用的项目目录",
                })];
            };
            match list_files(&root) {
                Ok(files) => vec![json!({
                    "type": "fs_files_result",
                    "req_id": req_id,
                    "project": root.display().to_string(),
                    "files": files,
                })],
                Err(error) => vec![json!({
                    "type": "fs_files_result",
                    "req_id": req_id,
                    "error": error,
                })],
            }
        }
        ClientCommand::FsRead { req_id, path } => {
            let Some(root) = session_root(state, scope).await else {
                return vec![json!({
                    "type": "fs_read_result",
                    "req_id": req_id,
                    "path": path,
                    "error": "没有可用的项目目录",
                })];
            };
            match read_bounded(&root, &path) {
                Ok(content) => vec![json!({
                    "type": "fs_read_result",
                    "req_id": req_id,
                    "path": path,
                    "content": content,
                })],
                Err(error) => vec![json!({
                    "type": "fs_read_result",
                    "req_id": req_id,
                    "path": path,
                    "error": error,
                })],
            }
        }
        ClientCommand::FsDirs { req_id } => vec![json!({
            "type": "fs_dirs_result",
            "req_id": req_id,
            "dirs": [],
            "error": "无头守护端不支持切换目录，请在桌面端操作",
        })],
        ClientCommand::FsSetDir { req_id, .. } => vec![json!({
            "type": "fs_set_dir_result",
            "req_id": req_id,
            "error": "无头守护端不支持切换目录，请在桌面端操作",
        })],
        ClientCommand::QueueReorder {
            id,
            target_id,
            after,
        } => match session_of_queue_item(state, scope, &id).await {
            Some(session) => {
                if session.reorder_queued(&id, &target_id, after) {
                    Vec::new()
                } else {
                    vec![protocol::toast("队列条目不存在")]
                }
            }
            None => vec![protocol::toast("该设备只能操作绑定会话的队列")],
        },
        ClientCommand::QueueRemove { id } => match session_of_queue_item(state, scope, &id).await {
            Some(session) => {
                if session.remove_queued(&id) {
                    Vec::new()
                } else {
                    vec![protocol::toast("队列条目不存在")]
                }
            }
            None => vec![protocol::toast("该设备只能操作绑定会话的队列")],
        },
        ClientCommand::SetModel { .. } => {
            vec![protocol::toast("daemon: 模型已由服务器配置固定")]
        }
        ClientCommand::SetThinking { .. } => {
            vec![protocol::toast("daemon: 思考开关暂不支持")]
        }
        ClientCommand::SetAutoMode { .. } => {
            vec![protocol::toast("daemon: 放权级别由服务器配置固定")]
        }
    }
}

fn bound_session(scope: &KeyScope, requested: Option<String>) -> Option<String> {
    match scope {
        KeyScope::Session { session_id } => Some(session_id.clone()),
        KeyScope::All => requested,
    }
}

/// Session whose project root backs file browsing (bound session, or the most
/// recently updated one for an unscoped credential).
async fn target_session(state: &AppState, scope: &KeyScope) -> Option<Arc<HubSession>> {
    let session_id = match scope {
        KeyScope::Session { session_id } => session_id.clone(),
        KeyScope::All => state.hub.list().await.ok()?.first()?.id.clone(),
    };
    state.hub.open(&session_id).await.ok()
}

async fn session_root(state: &AppState, scope: &KeyScope) -> Option<PathBuf> {
    target_session(state, scope)
        .await
        .and_then(|session| session.project_root().map(Path::to_path_buf))
        .or_else(|| state.project_root.clone())
}

async fn session_of_queue_item(
    state: &AppState,
    scope: &KeyScope,
    queue_id: &str,
) -> Option<Arc<HubSession>> {
    let ids: Vec<String> = match scope {
        KeyScope::Session { session_id } => vec![session_id.clone()],
        KeyScope::All => state
            .hub
            .list()
            .await
            .ok()?
            .into_iter()
            .map(|summary| summary.id)
            .collect(),
    };
    for id in ids {
        if let Ok(session) = state.hub.open(&id).await {
            if session.queue().iter().any(|item| item.queue_id == queue_id) {
                return Some(session);
            }
        }
    }
    None
}

fn list_files(root: &Path) -> Result<Vec<String>, String> {
    let mut files = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let entries = std::fs::read_dir(&dir)
            .map_err(|error| format!("读取目录失败 {}: {error}", dir.display()))?;
        for entry in entries.flatten() {
            let path = entry.path();
            let file_type = match entry.file_type() {
                Ok(file_type) => file_type,
                Err(_) => continue,
            };
            // Never follow symlinks (they may escape the project root).
            if file_type.is_symlink() {
                continue;
            }
            if file_type.is_dir() {
                let name = entry.file_name().to_string_lossy().to_string();
                if !SKIP_DIRS.contains(&name.as_str()) {
                    stack.push(path);
                }
                continue;
            }
            if let Ok(relative) = path.strip_prefix(root) {
                files.push(relative.to_string_lossy().replace('\\', "/"));
                if files.len() >= FS_LIST_LIMIT {
                    files.sort();
                    return Ok(files);
                }
            }
        }
    }
    files.sort();
    Ok(files)
}

fn read_bounded(root: &Path, path: &str) -> Result<String, String> {
    let full = ensure_within_root_with(root, Path::new(path), &TextPack::en())
        .map_err(|error| format!("路径越界或不可访问: {error}"))?;
    let metadata = std::fs::metadata(&full)
        .map_err(|error| format!("读取文件失败 {}: {error}", full.display()))?;
    if !metadata.is_file() {
        return Err("目标不是普通文件".into());
    }
    if metadata.len() > FS_READ_LIMIT {
        return Err(format!(
            "文件过大（{} 字节），手机端上限 256 KiB",
            metadata.len()
        ));
    }
    let bytes = std::fs::read(&full)
        .map_err(|error| format!("读取文件失败 {}: {error}", full.display()))?;
    String::from_utf8(bytes).map_err(|_| "二进制文件（非 UTF-8），无法在手机端显示".to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn file_listing_skips_noise_and_symlinks() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::create_dir(dir.path().join("src")).unwrap();
        std::fs::write(dir.path().join("src/main.rs"), "fn main() {}").unwrap();
        std::fs::create_dir(dir.path().join("node_modules")).unwrap();
        std::fs::write(dir.path().join("node_modules/x.js"), "x").unwrap();

        let files = list_files(dir.path()).unwrap();
        assert!(files.contains(&"src/main.rs".to_string()));
        assert!(!files.iter().any(|file| file.starts_with("node_modules")));
    }

    #[test]
    fn read_rejects_escape_oversize_and_binary() {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("ok.txt"), "hello").unwrap();
        assert_eq!(read_bounded(dir.path(), "ok.txt").unwrap(), "hello");

        // Path escape.
        assert!(read_bounded(dir.path(), "../outside.txt").is_err());

        // Oversize.
        std::fs::write(
            dir.path().join("big.txt"),
            "x".repeat((FS_READ_LIMIT + 1) as usize),
        )
        .unwrap();
        assert!(read_bounded(dir.path(), "big.txt").is_err());

        // Non-UTF-8.
        std::fs::write(dir.path().join("bin.dat"), [0xff, 0xfe, 0xfd]).unwrap();
        let error = read_bounded(dir.path(), "bin.dat").unwrap_err();
        assert!(error.contains("UTF-8"));
    }
}
