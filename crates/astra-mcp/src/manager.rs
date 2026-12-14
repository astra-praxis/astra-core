//! Multi-server MCP lifecycle manager.
//!
//! Owns one connection + one adapter set per configured server, plus the
//! frozen lifecycle semantics:
//!
//! - state machine: `Stopped → Starting → Ready | Failed`; a failed
//!   load never aborts the other servers (`required` is reported so the
//!   host can decide to block startup).
//! - conflict detection: two tools that normalize to the same
//!   registry name — within one server or across servers — fail that
//!   server's load with the conflicting name; they are never silently
//!   dropped into the registry's first-wins rule (G-1).
//! - boundedness: servers ≤ [`MAX_SERVERS`], per-server call
//!   concurrency via one shared [`Semaphore`] handed to the adapters.
//! - lazy reconnect: [`McpManager::ensure_ready`] re-attempts Failed
//!   servers with a cumulative attempt budget; a Run never reconnects
//!   mid-flight (the adapter surfaces the transport error instead).
//! - re-discovery is a whole-server replacement: [`load`] /
//!   [`load_and_register`] rebuild every state; hosts call them between
//!   Runs, never during one.

use crate::adapter::{AdapterConfig, McpToolAdapter, MAX_OUTPUT_BYTES};
use crate::client::{McpClientOptions, McpConnection, McpSpawnConfig};
use astra_error::Result;
use astra_tools::{ToolRegistry, ToolRisk};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::{Mutex, Semaphore};

/// Frozen bound: max simultaneously configured servers.
pub const MAX_SERVERS: usize = 8;

/// Frozen default: cumulative lazy-reconnect attempts per server.
pub const DEFAULT_MAX_RECONNECT_ATTEMPTS: u32 = 3;

/// Frozen default: per-server call queue depth.
pub const DEFAULT_MAX_CONCURRENT_CALLS: usize = 4;

/// Upper bound for one graceful shutdown during [`McpManager::shutdown_all`];
/// a hung server is abandoned, not waited on forever.
const SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(5);

/// One configured MCP server.
#[derive(Debug, Clone)]
pub struct McpServerConfig {
    /// Server identifier; folds into tool names (`mcp_{server}_{tool}`).
    pub id: String,
    /// stdio spawn description (D10: direct exec, env whitelist).
    pub spawn: McpSpawnConfig,
    /// Boundedness knobs: startup/call timeouts, max tools.
    pub options: McpClientOptions,
    ///`true` = a failed load must be surfaced as startup-blocking by
    /// the host (the report carries it); `false` = degrade and continue.
    pub required: bool,
    /// per-server call queue depth.
    pub max_concurrent_calls: usize,
    /// cumulative lazy-reconnect budget.
    pub max_reconnect_attempts: u32,
    /// explicit downgrade list (MCP-side tool names): listed tools get
    /// `ToolRisk::Low` instead of the default High. Never derived from
    /// server annotations.
    pub readonly: Vec<String>,
}

impl Default for McpServerConfig {
    fn default() -> Self {
        Self {
            id: String::new(),
            spawn: McpSpawnConfig::default(),
            options: McpClientOptions::default(),
            required: false,
            max_concurrent_calls: DEFAULT_MAX_CONCURRENT_CALLS,
            max_reconnect_attempts: DEFAULT_MAX_RECONNECT_ATTEMPTS,
            readonly: Vec::new(),
        }
    }
}

/// lifecycle state of one server.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ServerStatus {
    /// Configured but never loaded (or shut down).
    Stopped,
    /// Load in progress.
    Starting,
    /// Connected + discovered; tools may be registered.
    Ready,
    /// Last load attempt failed; see `error`.
    Failed,
}

/// Tool entry of a ready server: registry-facing namespaced name plus the
/// MCP-side remote name.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SnapshotTool {
    /// `mcp_{server}_{tool}` — the ToolRegistry identity (D6).
    pub name: String,
    /// Tool name as the MCP server knows it (call target).
    pub remote: String,
}

/// Point-in-time view of one server (host UI / rule generation data source).
#[derive(Debug, Clone)]
pub struct ServerSnapshot {
    pub id: String,
    pub status: ServerStatus,
    pub tools: Vec<SnapshotTool>,
    pub error: Option<String>,
    /// Cumulative load/reconnect failures so far.
    pub attempts: u32,
}

/// A tool dropped during discovery. Single tools are
/// dropped; the rest of the server still loads.
#[derive(Debug, Clone)]
pub struct DroppedTool {
    pub server: String,
    /// MCP-side tool name.
    pub tool: String,
    pub reason: String,
}

/// One server that failed to load.
#[derive(Debug, Clone)]
pub struct FailedServer {
    pub id: String,
    pub error: String,
    ///Host must block startup when this is `true`.
    pub required: bool,
}

/// Outcome of a load pass.
#[derive(Debug, Clone, Default)]
pub struct LoadReport {
    pub loaded: Vec<String>,
    pub failed: Vec<FailedServer>,
    pub dropped_tools: Vec<DroppedTool>,
}

struct ServerState {
    status: ServerStatus,
    connection: Option<Arc<McpConnection>>,
    adapters: Vec<Arc<McpToolAdapter>>,
    error: Option<String>,
    /// Total failed load passes so far (observability, snapshot.attempts).
    attempts: u32,
    /// Lazy-reconnect attempts spent against the cumulative budget;
    /// reset on success. The initial load failure does not consume it.
    reconnects: u32,
}

impl Default for ServerState {
    fn default() -> Self {
        Self {
            status: ServerStatus::Stopped,
            connection: None,
            adapters: Vec::new(),
            error: None,
            attempts: 0,
            reconnects: 0,
        }
    }
}

/// Owner of all MCP server connections and their adapters. Cheap to share
/// (`Arc<McpManager>` inside `McpAssembly`); all state is behind a lock and
/// every method is `&self`.
pub struct McpManager {
    configs: BTreeMap<String, McpServerConfig>,
    /// One call-depth semaphore per server, created up front and handed to
    /// every adapter of that server.
    semaphores: HashMap<String, Arc<Semaphore>>,
    states: Mutex<HashMap<String, ServerState>>,
    /// Unified task-adoption wiring: when `Some`, every
    /// adapter receives TaskTracking and tasks materialized by the server are
    /// adopted into the global TaskManager; when `None`, the old semantics
    /// remain (Task responses fail with an explicit "not wired" error).
    task_tracking: Option<crate::adapter::TaskTracking>,
    /// Default working directory for server processes whose spawn config has
    /// no explicit `cwd` (see [`Self::with_default_cwd`]). Interior-mutable so
    /// hosts that receive the manager pre-wrapped in `Arc` (CLI, Assembly
    /// path) can still bind the session workspace after assembly.
    default_cwd: std::sync::Mutex<Option<std::path::PathBuf>>,
}

/// Internal failure of one server load, with its partial report.
struct ServerFailure {
    error: String,
    dropped: Vec<DroppedTool>,
}

impl McpManager {
    /// Validate the configuration set and build the manager. Fail-fast on
    /// structural problems;
    /// servers are *not* spawned here — call [`load`](Self::load).
    pub fn new(configs: Vec<McpServerConfig>) -> Result<Self> {
        if configs.len() > MAX_SERVERS {
            return Err(astra_error::Error::Config(format!(
                "mcp: {} servers configured, limit is {MAX_SERVERS}",
                configs.len()
            )));
        }
        let mut semaphores = HashMap::new();
        let mut states = HashMap::new();
        let mut configs_by_id = BTreeMap::new();
        for cfg in configs {
            if cfg.id.trim().is_empty() {
                return Err(astra_error::Error::Config(
                    "mcp: server id must not be empty".into(),
                ));
            }
            if configs_by_id.contains_key(&cfg.id) {
                return Err(astra_error::Error::Config(format!(
                    "mcp: duplicate server id '{}'",
                    cfg.id
                )));
            }
            semaphores.insert(
                cfg.id.clone(),
                Arc::new(Semaphore::new(cfg.max_concurrent_calls.max(1))),
            );
            states.insert(cfg.id.clone(), ServerState::default());
            configs_by_id.insert(cfg.id.clone(), cfg);
        }
        Ok(Self {
            configs: configs_by_id,
            semaphores,
            states: Mutex::new(states),
            task_tracking: None,
            default_cwd: std::sync::Mutex::new(None),
        })
    }

    /// Default working directory for server processes (session workspace or
    /// user home). Applied when the per-server spawn config has no explicit
    /// `cwd`. Without it a GUI-launched host leaves servers at `/`, where
    /// relative-path writes (snapshot dirs, temp files) fail.
    pub fn with_default_cwd(self, cwd: impl Into<std::path::PathBuf>) -> Self {
        *self
            .default_cwd
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(cwd.into());
        self
    }

    /// Post-assembly variant for managers already shared as `Arc` (CLI
    /// host: bind the session workspace right before `load_and_register`).
    /// Last writer wins; callers set it once before any server spawns.
    pub fn set_default_cwd(&self, cwd: impl Into<std::path::PathBuf>) {
        *self
            .default_cwd
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = Some(cwd.into());
    }

    /// Wire up unified task adoption (D6 rev.): the host calls this in
    /// attach_extensions, declaring the session id and the global TaskManager.
    /// All adapters loaded afterwards carry this wiring; without it, Task
    /// responses keep the old semantics (explicit error).
    pub fn with_task_tracking(
        mut self,
        session_id: String,
        tasks: Arc<astra_task::TaskManager>,
    ) -> Self {
        self.task_tracking = Some(crate::adapter::TaskTracking { tasks, session_id });
        self
    }

    /// Load every configured server: connect → discover → adapt. Idempotent;
    /// re-running it replaces each server's state wholesale  and shuts
    /// down the previous connection of a still-ready server.
    pub async fn load(&self) -> LoadReport {
        // Cross-server conflict detection: normalized tool name →
        // owning server id, built in configuration order; the first server
        // to claim a name wins, later claimants fail their whole load.
        let mut claimed: HashMap<String, String> = HashMap::new();
        let mut report = LoadReport::default();

        for (id, cfg) in &self.configs {
            self.set_starting(id).await;
            match self.load_server(cfg, &mut claimed).await {
                Ok((connection, adapters)) => {
                    self.commit_ready(id, connection, adapters).await;
                    report.loaded.push(id.clone());
                }
                Err(failure) => {
                    self.commit_failed(id, &failure.error, false).await;
                    report.failed.push(FailedServer {
                        id: id.clone(),
                        error: failure.error,
                        required: cfg.required,
                    });
                    report.dropped_tools.extend(failure.dropped);
                }
            }
        }
        report
    }

    /// Load, then register all ready servers' tools into `registry`.
    /// Returns the new registry plus the report so the host can warn / block
    /// on `required` failures before building the Thread.
    pub async fn load_and_register(&self, registry: ToolRegistry) -> (ToolRegistry, LoadReport) {
        let report = self.load().await;
        let mut registry = registry;
        let states = self.states.lock().await;
        for state in states.values() {
            if state.status == ServerStatus::Ready {
                for adapter in &state.adapters {
                    registry = registry.register_arc(adapter.clone());
                }
            }
        }
        (registry, report)
    }

    /// lazy reconnect: re-attempt servers in `Failed` state that still
    /// have reconnect budget left (cumulative across load + ensure_ready).
    /// Ready servers are untouched; re-registration of reconnected tools is
    /// the host's job before the next Run.
    pub async fn ensure_ready(&self) -> LoadReport {
        let mut report = LoadReport::default();
        let mut claimed: HashMap<String, String> = HashMap::new();

        // Ready servers keep their claims so a reconnected server cannot
        // collide with already-registered names.
        {
            let states = self.states.lock().await;
            for (id, state) in states.iter() {
                if state.status == ServerStatus::Ready {
                    for adapter in &state.adapters {
                        claimed.insert(adapter.name().to_string(), id.clone());
                    }
                }
            }
        }

        for (id, cfg) in &self.configs {
            let (eligible, attempt) = {
                let states = self.states.lock().await;
                states
                    .get(id)
                    .map(|s| {
                        (
                            s.status == ServerStatus::Failed
                                && s.reconnects < cfg.max_reconnect_attempts,
                            s.reconnects + 1,
                        )
                    })
                    .unwrap_or((false, 0))
            };
            if !eligible {
                continue;
            }

            tracing::info!(
                server = %id,
                attempt,
                max = cfg.max_reconnect_attempts,
                "mcp: reconnecting server"
            );
            self.set_starting(id).await;
            match self.load_server(cfg, &mut claimed).await {
                Ok((connection, adapters)) => {
                    self.commit_ready(id, connection, adapters).await;
                    report.loaded.push(id.clone());
                }
                Err(failure) => {
                    self.commit_failed(id, &failure.error, true).await;
                    report.failed.push(FailedServer {
                        id: id.clone(),
                        error: failure.error,
                        required: cfg.required,
                    });
                    report.dropped_tools.extend(failure.dropped);
                }
            }
        }
        report
    }

    /// Point-in-time view of all servers (host UI / rule generation source).
    pub async fn snapshot(&self) -> Vec<ServerSnapshot> {
        let states = self.states.lock().await;
        self.configs
            .values()
            .map(|cfg| {
                let state = states.get(&cfg.id);
                ServerSnapshot {
                    id: cfg.id.clone(),
                    status: state.map_or(ServerStatus::Stopped, |s| s.status),
                    tools: state
                        .map(|s| {
                            s.adapters
                                .iter()
                                .map(|a| SnapshotTool {
                                    name: a.name().to_string(),
                                    remote: a.tool_name().to_string(),
                                })
                                .collect()
                        })
                        .unwrap_or_default(),
                    error: state.and_then(|s| s.error.clone()),
                    attempts: state.map_or(0, |s| s.attempts),
                }
            })
            .collect()
    }

    /// bounded drain: shut every live connection down, each within
    /// [`SHUTDOWN_TIMEOUT`]; a hung server is abandoned with a warning.
    /// Afterwards the manager is equivalent to a freshly built one (statuses
    /// back to `Stopped`), so a `load` may follow. Takes `Arc<Self>` —
    /// hosts (e.g. the CLI) hold the manager shared inside `McpAssembly`.
    pub async fn shutdown_all(self: Arc<Self>) {
        let mut states = self.states.lock().await;
        for (id, state) in states.iter_mut() {
            if let Some(connection) = state.connection.take() {
                match tokio::time::timeout(SHUTDOWN_TIMEOUT, connection.shutdown()).await {
                    Ok(Ok(())) => {}
                    Ok(Err(e)) => tracing::warn!(server = %id, "mcp shutdown error: {e}"),
                    Err(_) => tracing::warn!(server = %id, "mcp shutdown timed out; abandoning"),
                }
            }
            state.status = ServerStatus::Stopped;
            state.adapters.clear();
        }
    }

    /// Load one server: connect, discover, adapt, detect conflicts. On any
    /// failure the (possibly live) connection is shut down before returning.
    /// Spawn config with the manager-level default cwd applied when the
    /// per-server config does not carry one.
    fn spawn_with_cwd(&self, cfg: &McpServerConfig) -> McpSpawnConfig {
        let mut spawn = cfg.spawn.clone();
        if spawn.cwd.is_none() {
            spawn.cwd = self
                .default_cwd
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .clone();
        }
        spawn
    }

    async fn load_server(
        &self,
        cfg: &McpServerConfig,
        claimed: &mut HashMap<String, String>,
    ) -> std::result::Result<(Arc<McpConnection>, Vec<Arc<McpToolAdapter>>), ServerFailure> {
        let dropped = |server: &str, tool: &str, error: &astra_error::Error| DroppedTool {
            server: server.to_string(),
            tool: tool.to_string(),
            reason: error.to_string(),
        };

        let connection = Arc::new(
            McpConnection::connect(self.spawn_with_cwd(cfg), cfg.options.clone())
                .await
                .map_err(|e| ServerFailure {
                    error: format!("connect: {e}"),
                    dropped: Vec::new(),
                })?,
        );

        let tools = connection.list_tools().await.map_err(|e| {
            let error = ServerFailure {
                error: format!("discover: {e}"),
                dropped: Vec::new(),
            };
            // Connection is live but unusable for load; end it now.
            Self::end_connection(&connection);
            error
        })?;

        let readonly: HashSet<&str> = cfg.readonly.iter().map(|s| s.as_str()).collect();
        let mut adapters = Vec::new();
        let mut local: HashSet<String> = HashSet::new();
        let mut dropped_tools = Vec::new();

        for tool in &tools {
            let risk = if readonly.contains(tool.name.as_ref()) {
                ToolRisk::Low
            } else {
                ToolRisk::High
            };
            let adapter = match McpToolAdapter::new(
                Arc::clone(&connection),
                &cfg.id,
                tool,
                AdapterConfig {
                    risk,
                    output_limit: MAX_OUTPUT_BYTES,
                    permits: Some(Arc::clone(
                        self.semaphores.get(&cfg.id).expect("semaphore per server"),
                    )),
                    task_tracking: self.task_tracking.clone(),
                },
            ) {
                Ok(adapter) => adapter,
                Err(e) => {
                    //Drop this tool, keep loading the server.
                    tracing::warn!(
                        server = %cfg.id,
                        tool = %tool.name,
                        "mcp: tool dropped (schema rejected): {e}"
                    );
                    dropped_tools.push(dropped(&cfg.id, &tool.name, &e));
                    continue;
                }
            };

            let name = adapter.name().to_string();
            //Same normalized name twice inside one server, or claimed
            // by an earlier server, fails the whole server load.
            if !local.insert(name.clone()) {
                let error = ServerFailure {
                    error: format!("tool name conflict within server: '{name}'"),
                    dropped: dropped_tools,
                };
                Self::end_connection(&connection);
                return Err(error);
            }
            if let Some(owner) = claimed.get(&name) {
                let error = ServerFailure {
                    error: format!("tool name conflict with server '{owner}': '{name}'"),
                    dropped: dropped_tools,
                };
                Self::end_connection(&connection);
                return Err(error);
            }
            claimed.insert(name, cfg.id.clone());
            adapters.push(Arc::new(adapter));
        }

        Ok((connection, adapters))
    }

    /// Best-effort connection teardown during a failed load.
    fn end_connection(connection: &Arc<McpConnection>) {
        let connection = Arc::clone(connection);
        tokio::spawn(async move {
            if let Err(e) = connection.shutdown().await {
                tracing::warn!("mcp: teardown after failed load: {e}");
            }
        });
    }

    async fn set_starting(&self, id: &str) {
        let mut states = self.states.lock().await;
        if let Some(state) = states.get_mut(id) {
            state.status = ServerStatus::Starting;
        }
    }

    async fn commit_ready(
        &self,
        id: &str,
        connection: Arc<McpConnection>,
        adapters: Vec<Arc<McpToolAdapter>>,
    ) {
        let mut states = self.states.lock().await;
        if let Some(state) = states.get_mut(id) {
            // wholesale replacement: end the previous connection of a
            // still-ready server before overwriting it.
            if let Some(previous) = state.connection.take() {
                Self::end_connection(&previous);
            }
            state.status = ServerStatus::Ready;
            state.connection = Some(connection);
            state.adapters = adapters;
            state.error = None;
            state.attempts = 0;
            state.reconnects = 0;
            tracing::info!(
                server = %id,
                tools = state.adapters.len(),
                "mcp: server ready"
            );
        }
    }

    /// Live connection lookup for the MCP task backend:
    /// fetch the ready connection by server id; returns None when not Ready
    /// (not loaded / failed / reconnecting).
    pub async fn connection_for(&self, server_id: &str) -> Option<Arc<McpConnection>> {
        let states = self.states.lock().await;
        states
            .get(server_id)
            .filter(|s| s.status == ServerStatus::Ready)
            .and_then(|s| s.connection.clone())
    }

    async fn commit_failed(&self, id: &str, error: &str, is_reconnect: bool) {
        let mut states = self.states.lock().await;
        if let Some(state) = states.get_mut(id) {
            state.status = ServerStatus::Failed;
            state.error = Some(error.to_string());
            state.attempts += 1;
            if is_reconnect {
                state.reconnects += 1;
            }
            tracing::warn!(
                server = %id,
                reconnect = is_reconnect,
                attempt = state.attempts,
                "mcp: server load failed: {error}"
            );
        }
    }
}

impl std::fmt::Debug for McpManager {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("McpManager")
            .field("servers", &self.configs.keys().collect::<Vec<_>>())
            .finish()
    }
}
