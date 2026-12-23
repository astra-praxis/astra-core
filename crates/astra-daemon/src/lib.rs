//! # astra-daemon
//!
//! A thin, headless surface over [`SessionHub`]: HTTP + SSE + the exact
//! WebSocket protocol the existing Swift app speaks. One static binary can run
//! 24/7 on a Linux VPS and serve the phone through the same `mobile_relay`.
//!
//! Security posture:
//! - every `/api/*` route requires a credential (master token or a paired
//!   `mbk_` key) exchanged for a short-lived ticket;
//! - binding a non-loopback address without any credential is refused at
//!   startup (no accidental public exposure);
//! - no unauthenticated `/m` HTML entry point is served.
//!
//! This crate deliberately stays small: sessions, permissions, events and
//! secrets live in core; the relay transport lives in `astra-relay`.

pub mod api;
pub mod auth;
pub mod projections;
pub mod ws;

use std::net::{IpAddr, SocketAddr};
use std::path::PathBuf;
use std::str::FromStr;
use std::sync::atomic::AtomicU64;
use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use tokio::net::TcpListener;
use tokio_util::sync::CancellationToken;

use astra_config::AstraConfig;
use astra_error::{Error, Result};
use astra_relay::keys;
use astra_relay::relay::{RelayClient, RelayEndpoint};
use astra_runtime::{HubDefaults, HubEvent, HubFilter, SessionHub};
use astra_store_sqlite::{SqliteTaskStore, SqliteThreadStore};
use astra_task::{TaskManager, TaskStore, DEFAULT_MAX_TASKS};
use astra_tools::net_tools::SearchEngine;
use astra_tools::tool::ToolRegistry;

use crate::auth::Auth;
use crate::projections::Projections;

/// Resolved daemon settings (config.toml + env).
#[derive(Debug, Clone)]
pub struct DaemonConfig {
    pub bind: SocketAddr,
    pub token: Option<String>,
    pub project_root: Option<PathBuf>,
    pub readonly_shell_auto_allow: bool,
    pub system_prompt: String,
    pub astra_home: PathBuf,
    pub relay: Option<RelayEndpoint>,
    pub relay_auto: bool,
}

impl DaemonConfig {
    pub fn from_astra_config(config: &AstraConfig) -> Result<Self> {
        let store = config.secret_store();
        let token = match config.daemon.token.as_deref() {
            Some(_) => match config.daemon.resolve_token(&store) {
                Some(token) => Some(token),
                None => {
                    return Err(Error::Config(
                        "[daemon].token must be `secret:<ns>/<key>` or `env:<VAR>`; literal values are rejected"
                            .into(),
                    ))
                }
            },
            None => std::env::var("ASTRA_DAEMON_TOKEN")
                .ok()
                .map(|token| token.trim().to_string())
                .filter(|token| !token.is_empty()),
        };

        let bind = parse_bind(config.daemon.bind.as_deref().unwrap_or("127.0.0.1:8787"))?;

        let project_root = config
            .daemon
            .project_root
            .clone()
            .or_else(|| config.resolved_workspace_root());

        let (relay, relay_auto) = match config.relay.host.as_deref() {
            Some(host) => {
                let token = match config.relay.resolve_token(&store) {
                    Some(token) => token,
                    None => {
                        return Err(Error::Config(
                            "[relay].token is required when [relay].host is set (use `secret:relay/token` or `env:ASTRA_RELAY_TOKEN`)"
                                .into(),
                        ))
                    }
                };
                let endpoint = RelayEndpoint::new(
                    host,
                    config.relay.control_port.unwrap_or(21000),
                    token,
                    config.relay.tls,
                );
                endpoint
                    .validate()
                    .map_err(|error| Error::Config(format!("[relay]: {error}")))?;
                (Some(endpoint), config.relay.auto)
            }
            None => (None, false),
        };

        Ok(Self {
            bind,
            token,
            project_root,
            readonly_shell_auto_allow: config.daemon.readonly_shell_auto_allow,
            system_prompt: DEFAULT_SYSTEM_PROMPT.to_string(),
            astra_home: config.astra_home.clone(),
            relay,
            relay_auto,
        })
    }
}

const DEFAULT_SYSTEM_PROMPT: &str =
    "You are Astra, a coding agent running headless on a remote server. \
Work inside the project directory, use the available tools, and keep replies concise. \
Read before you write, and prefer small, verifiable changes.";

fn parse_bind(raw: &str) -> Result<SocketAddr> {
    let raw = raw.trim();
    if let Ok(addr) = SocketAddr::from_str(raw) {
        return Ok(addr);
    }
    if raw.chars().all(|c| c.is_ascii_digit()) {
        if let Ok(port) = raw.parse::<u16>() {
            return Ok(SocketAddr::new(IpAddr::from([127, 0, 0, 1]), port));
        }
    }
    Err(Error::Config(format!(
        "invalid [daemon].bind `{raw}` (expected `IP:PORT` or a port)"
    )))
}

/// Shared state for every handler.
pub struct AppState {
    pub hub: Arc<SessionHub>,
    pub auth: Arc<Auth>,
    pub projections: Arc<Projections>,
    pub project_root: Option<PathBuf>,
    /// Active WebSocket connections (`hello.paired`).
    pub paired: AtomicU64,
    pub machine_user: String,
    pub machine_host: String,
    pub shutdown: CancellationToken,
}

/// Build the runtime, hub and projection state from configuration.
pub async fn build_state(config: &AstraConfig, daemon: &DaemonConfig) -> Result<Arc<AppState>> {
    let assembly = astra_config::assemble(config).await?;

    // The daemon always persists; fall back to SQLite under the astra home
    // when the config asks for in-memory storage.
    let (store, task_store) = match (assembly.store.clone(), assembly.task_store.clone()) {
        (Some(store), Some(task_store)) => (store, task_store),
        _ => {
            let path = daemon.astra_home.join("data").join("daemon.db");
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent).map_err(|error| {
                    Error::Config(format!(
                        "failed to create data directory {}: {error}",
                        parent.display()
                    ))
                })?;
            }
            let thread_store = Arc::new(SqliteThreadStore::open(&path).await?)
                as Arc<dyn astra_runtime::ThreadStore>;
            let task_store = Arc::new(SqliteTaskStore::open(&path).await?) as Arc<dyn TaskStore>;
            (thread_store, task_store)
        }
    };

    let registry = build_registry(
        daemon.project_root.as_deref(),
        &daemon.astra_home,
        task_store,
    )
    .await?;
    // The shared bridge is never used: SessionHub installs a per-session
    // bridge. Deny is the safe placeholder.
    let bridge = Arc::new(astra_permission::AutoBridge(astra_events::Decision::Deny));
    let builder = assembly.into_runtime_builder(registry, bridge).await?;
    let runtime = Arc::new(builder.store(store).build()?);

    let hub = Arc::new(SessionHub::new(
        runtime,
        HubDefaults {
            system_prompt: daemon.system_prompt.clone(),
            project_root: daemon.project_root.clone(),
            read_only_shell: daemon.readonly_shell_auto_allow,
            ..HubDefaults::default()
        },
    ));

    let astra_home = daemon.astra_home.clone();
    let auth = Arc::new(Auth::new(
        daemon.token.clone(),
        keys::default_keys_path(&astra_home),
    ));
    let projections = Arc::new(Projections::new(astra_home.join("data").join("entries")));
    let (machine_user, machine_host) = machine_identity();

    Ok(Arc::new(AppState {
        hub,
        auth,
        projections,
        project_root: daemon.project_root.clone(),
        paired: AtomicU64::new(0),
        machine_user,
        machine_host,
        shutdown: CancellationToken::new(),
    }))
}

/// Headless tool set: network, tasks, filesystem, shell, background
/// processes and skills (no desktop-only tools).
async fn build_registry(
    project_root: Option<&std::path::Path>,
    astra_home: &std::path::Path,
    task_store: Arc<dyn TaskStore>,
) -> Result<ToolRegistry> {
    let tasks = Arc::new(TaskManager::restore(DEFAULT_MAX_TASKS, None, task_store).await?);
    let processes = Arc::new(astra_tools::shell_background::ProcessManager::new());
    let registry =
        astra_tools::net_tools::register_with_search(ToolRegistry::new(), SearchEngine::default());
    let registry = astra_tools::task_tools::register(registry, tasks.clone());
    // Skill libraries: project `.astra/skills` shadows `<astra_home>/skills`
    // (same layering as desktop and CLI).
    let skill_dirs = astra_tools::skill_tools::layered_dirs(project_root, astra_home);
    let registry = astra_tools::skill_tools::register_dirs(registry, &skill_dirs);
    let registry = match project_root {
        Some(root) => {
            let registry = astra_tools::fs_basic::register(registry, root);
            let registry = astra_tools::fs_tools::register(registry, root);
            let registry = astra_tools::shell_tool::register(registry, root);
            astra_tools::shell_background::register(registry, root, processes, Some(tasks))
        }
        None => registry,
    };
    Ok(registry)
}

fn machine_identity() -> (String, String) {
    let user = std::env::var("USER")
        .or_else(|_| std::env::var("USERNAME"))
        .unwrap_or_default()
        .trim()
        .to_string();
    let host = std::process::Command::new("hostname")
        .arg("-s")
        .output()
        .ok()
        .and_then(|output| String::from_utf8(output.stdout).ok())
        .map(|text| text.trim().to_string())
        .filter(|text| !text.is_empty())
        .unwrap_or_default();
    (user, host)
}

/// All HTTP + SSE + WS routes.
pub fn router(state: Arc<AppState>) -> Router {
    use axum::routing::{get, post};
    Router::new()
        .route("/healthz", get(api::healthz))
        .route("/api/ticket", post(api::api_ticket))
        .route(
            "/api/sessions",
            get(api::list_sessions).post(api::create_session),
        )
        .route(
            "/api/session/:id",
            get(api::session_detail).delete(api::delete_session),
        )
        .route("/api/session/:id/send", post(api::send))
        .route("/api/session/:id/steer", post(api::steer))
        .route("/api/session/:id/cancel", post(api::cancel))
        .route("/api/tickets", get(api::list_tickets))
        .route("/api/tickets/:id/decide", post(api::decide))
        .route("/api/tickets/:id/answer", post(api::answer))
        .route("/api/events", get(api::events))
        .route("/api/ws", get(ws::ws_upgrade))
        .route("/m", get(api::m_disabled))
        .route("/m/", get(api::m_disabled))
        .with_state(state)
}

/// Bind and serve until Ctrl-C / SIGTERM. Refuses public binding without a
/// credential.
pub async fn serve(state: Arc<AppState>, bind: SocketAddr) -> Result<()> {
    ensure_bind_is_safe(&state, bind)?;
    spawn_pump(Arc::clone(&state));
    spawn_flusher(Arc::clone(&state));
    let listener = TcpListener::bind(bind)
        .await
        .map_err(|error| Error::Config(format!("failed to bind {bind}: {error}")))?;
    let actual = listener.local_addr().unwrap_or(bind);
    tracing::info!(%actual, "astra-daemon listening");
    let app = router(Arc::clone(&state));
    axum::serve(listener, app)
        .with_graceful_shutdown(shutdown_signal())
        .await
        .map_err(|error| Error::Other(format!("daemon server failed: {error}")))?;
    state.shutdown.cancel();
    state.hub.shutdown().await;
    state.projections.flush();
    Ok(())
}

/// Full startup: state → server → optional relay → graceful shutdown.
pub async fn run(config: AstraConfig, daemon: DaemonConfig) -> Result<()> {
    ensure_bind_is_safe_needs_auth(&daemon)?;
    let state = build_state(&config, &daemon).await?;
    spawn_pump(Arc::clone(&state));
    spawn_flusher(Arc::clone(&state));

    let listener = TcpListener::bind(daemon.bind)
        .await
        .map_err(|error| Error::Config(format!("failed to bind {}: {error}", daemon.bind)))?;
    let actual = listener.local_addr().unwrap_or(daemon.bind);
    tracing::info!(%actual, "astra-daemon listening");
    let app = router(Arc::clone(&state));
    let server = tokio::spawn(async move {
        axum::serve(listener, app)
            .with_graceful_shutdown(shutdown_signal())
            .await
    });

    let relay: Option<RelayClient> = match (&daemon.relay, daemon.relay_auto) {
        (Some(endpoint), true) => match RelayClient::start(endpoint.clone(), actual.port()).await {
            Ok(client) => {
                tracing::info!(data_port = client.entry().data_port, "relay connected");
                Some(client)
            }
            Err(error) => {
                tracing::warn!(%error, "relay connection failed; serving direct only");
                None
            }
        },
        (Some(_), false) => {
            tracing::info!("[relay] configured but auto = false; not connecting");
            None
        }
        (None, _) => None,
    };

    let _ = server.await;
    state.shutdown.cancel();
    if let Some(relay) = relay {
        relay.shutdown().await;
    }
    state.hub.shutdown().await;
    state.projections.flush();
    tracing::info!("astra-daemon stopped");
    Ok(())
}

fn ensure_bind_is_safe(state: &AppState, bind: SocketAddr) -> Result<()> {
    if !bind.ip().is_loopback() && !state.auth.has_credentials() {
        return Err(Error::Config(format!(
            "refusing to listen on {bind} without credentials: set [daemon].token / ASTRA_DAEMON_TOKEN, or run `astra-daemon pair` to create a device key first"
        )));
    }
    Ok(())
}

fn ensure_bind_is_safe_needs_auth(daemon: &DaemonConfig) -> Result<()> {
    let keys_path = keys::default_keys_path(&daemon.astra_home);
    let has_keys = keys::load_from(&keys_path)
        .map(|keys| !keys.is_empty())
        .unwrap_or(false);
    if !daemon.bind.ip().is_loopback() && daemon.token.is_none() && !has_keys {
        return Err(Error::Config(format!(
            "refusing to listen on {} without credentials: set [daemon].token / ASTRA_DAEMON_TOKEN, or run `astra-daemon pair` first",
            daemon.bind
        )));
    }
    Ok(())
}

/// Fold hub events into projections and persist sidecars.
pub fn spawn_pump(state: Arc<AppState>) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut subscription = state
            .hub
            .subscribe(HubFilter::All, Some(state.hub.sequence()));
        loop {
            tokio::select! {
                _ = state.shutdown.cancelled() => break,
                envelope = subscription.next() => {
                    let Some(envelope) = envelope else { break };
                    if matches!(envelope.event, HubEvent::ResyncRequired { .. }) {
                        rebuild_all(&state).await;
                        continue;
                    }
                    if let Some(session_id) = envelope.event.session_id() {
                        state.projections.ensure(&state.hub, session_id).await;
                    }
                    state.projections.apply(&envelope.event);
                }
            }
        }
    })
}

async fn rebuild_all(state: &AppState) {
    let summaries = match state.hub.list().await {
        Ok(summaries) => summaries,
        Err(error) => {
            tracing::warn!(%error, "cannot list sessions for resync");
            return;
        }
    };
    for summary in summaries {
        if let Ok(session) = state.hub.open(&summary.id).await {
            state.projections.rebuild(&summary.id, &session.messages());
        }
    }
}

/// Periodically flush dirty entry sidecars (debounced writes).
pub fn spawn_flusher(state: Arc<AppState>) -> tokio::task::JoinHandle<()> {
    tokio::spawn(async move {
        let mut tick = tokio::time::interval(Duration::from_millis(500));
        tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
        loop {
            tokio::select! {
                _ = state.shutdown.cancelled() => break,
                _ = tick.tick() => state.projections.flush(),
            }
        }
    })
}

/// Ctrl-C or SIGTERM.
pub async fn shutdown_signal() {
    let ctrl_c = async {
        let _ = tokio::signal::ctrl_c().await;
    };
    #[cfg(unix)]
    let terminate = async {
        if let Ok(mut signal) =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
        {
            signal.recv().await;
        }
    };
    #[cfg(not(unix))]
    let terminate = std::future::pending::<()>();
    tokio::select! {
        _ = ctrl_c => {},
        _ = terminate => {},
    }
}

#[cfg(test)]
mod task_restore_tests {
    use super::*;
    use astra_task::task::{Task, TaskId, TaskResult, TaskSource, TaskStatus};
    use astra_task::TaskRecord;
    use astra_tools::tool::ToolContext;

    fn dummy_ctx() -> ToolContext {
        ToolContext {
            project_root: None,
            bridge: Arc::new(astra_permission::AutoBridge(astra_events::Decision::Allow)),
            cancelled: CancellationToken::new(),
            deadline: None,
            run_id: None,
            tool_call_id: None,
        }
    }

    fn sample_record(id: &str, status: TaskStatus, result: Option<TaskResult>) -> TaskRecord {
        TaskRecord {
            task: Task {
                id: TaskId(id.to_string()),
                run_id: "run_prev".to_string(),
                source: TaskSource::Shell {
                    command: "echo hi".to_string(),
                },
                status,
                created_at_ms: 100,
                updated_at_ms: 200,
                scope: None,
            },
            handle: None,
            result,
        }
    }

    #[tokio::test]
    async fn build_registry_restores_persisted_tasks_and_marks_interrupted_failed() {
        let dir = tempfile::tempdir().unwrap();
        let db = dir.path().join("daemon.db");
        let store = Arc::new(SqliteTaskStore::open(&db).await.unwrap());

        store
            .save(&sample_record("task_1", TaskStatus::Running, None))
            .await
            .unwrap();
        store
            .save(&sample_record("task_2", TaskStatus::Cancelling, None))
            .await
            .unwrap();
        store
            .save(&sample_record(
                "task_3",
                TaskStatus::SubmissionUnknown,
                None,
            ))
            .await
            .unwrap();
        store
            .save(&sample_record(
                "task_4",
                TaskStatus::Completed,
                Some(TaskResult::ok("saved output")),
            ))
            .await
            .unwrap();

        let registry = build_registry(None, dir.path(), store as Arc<dyn TaskStore>)
            .await
            .unwrap();
        let status_tool = registry.get("task_status").expect("task_status tool");
        let result_tool = registry.get("task_result").expect("task_result tool");
        let ctx = dummy_ctx();

        // Running and Cancelling become Failed (interrupted on restart).
        let s1 = status_tool
            .call(serde_json::json!({"task_id": "task_1"}), &ctx)
            .await
            .unwrap();
        assert!(
            s1.content.to_lowercase().contains("failed"),
            "{}",
            s1.content
        );
        let r1 = result_tool
            .call(serde_json::json!({"task_id": "task_1"}), &ctx)
            .await
            .unwrap();
        assert!(r1.content.contains("interrupted"), "{}", r1.content);

        let s2 = status_tool
            .call(serde_json::json!({"task_id": "task_2"}), &ctx)
            .await
            .unwrap();
        assert!(
            s2.content.to_lowercase().contains("failed"),
            "{}",
            s2.content
        );

        // SubmissionUnknown stays preserved (no auto-replay, no collapse to Failed):
        // `task_result` rejects it as non-terminal rather than returning a terminal
        // Failed result.
        let r3_err = result_tool
            .call(serde_json::json!({"task_id": "task_3"}), &ctx)
            .await
            .unwrap_err();
        assert!(
            r3_err.to_string().contains("not terminal"),
            "task_3 should remain non-terminal SubmissionUnknown, got: {r3_err}"
        );

        // Completed keeps its persisted result.
        let r4 = result_tool
            .call(serde_json::json!({"task_id": "task_4"}), &ctx)
            .await
            .unwrap();
        assert!(r4.content.contains("saved output"), "{}", r4.content);
    }

    #[tokio::test]
    async fn build_registry_surfaces_task_store_restore_errors() {
        struct FailingTaskStore;
        #[async_trait::async_trait]
        impl TaskStore for FailingTaskStore {
            async fn save(&self, _record: &TaskRecord) -> Result<()> {
                Ok(())
            }
            async fn get(&self, _id: &TaskId) -> Result<Option<TaskRecord>> {
                Err(Error::Storage("sqlite corrupted".into()))
            }
            async fn load_all(&self) -> Result<Vec<TaskRecord>> {
                Err(Error::Storage("sqlite corrupted".into()))
            }
        }

        let dir = tempfile::tempdir().unwrap();
        let err = build_registry(None, dir.path(), Arc::new(FailingTaskStore))
            .await
            .err()
            .expect("restore failure must surface as Err, not be silently ignored");
        assert!(err.to_string().contains("sqlite corrupted"), "{err}");
    }
}
