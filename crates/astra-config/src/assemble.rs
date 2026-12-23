//! Assembly layer: turn a parsed
//! `AstraConfig` into the runtime parts a host needs to build a `Thread`.
//!
//! Boundary invariants:
//! - Config never touches `Thread` / `Run` — it produces parts, hosts wire
//!   them (registry + bridge stay host concerns).
//! - `backend: None` when no `[model]` section: the host supplies its own
//!   backend (or a test fake). Building no model connection also keeps the
//!   zero-footprint promise of the default config.
//! - `store: None` for `memory` storage — aligns with Thread's "None = pure
//!   in-memory mode" semantics; no third storage shape is introduced.
//! - sqlite storage opens `SqliteThreadStore`, `SqliteArtifactRegistry` and
//!   `SqliteCheckpointStore` on the same database file.

use std::path::PathBuf;
use std::sync::Arc;

use astra_error::{Error, Result};
use astra_mcp::McpManager;
use astra_model::{AnthropicBackend, ModelBackend, RigBackend};
use astra_permission::{PermissionBridge, ToolPolicy};
use astra_runtime::artifact_registry::ArtifactRegistry;
use astra_runtime::checkpoint::CheckpointStore;
use astra_runtime::runtime::{AgentRuntimeBuilder, RuntimeShutdown};
use astra_runtime::thread::ThreadConfig;
use astra_runtime::thread_store::ThreadStore;
use astra_store_sqlite::{
    SqliteArtifactRegistry, SqliteCheckpointStore, SqliteTaskStore, SqliteThreadStore,
};
use astra_task::TaskStore;
use astra_tools::ToolRegistry;

use crate::secret::SecretStore;
use crate::{
    AstraConfig, McpPermissions, McpRuleProvider, ModelProvider, PermissionPreset, ResolvedModel,
};

/// Runtime parts derived from a config. Hosts combine these with their own
/// tool registry / permission bridge to construct a `Thread`.
#[derive(Clone)]
pub struct Assembly {
    /// `None` = no `[model]` section: host supplies its own backend.
    pub backend: Option<Arc<dyn ModelBackend>>,
    /// `None` = pure in-memory mode (`storage.type = "memory"`).
    pub store: Option<Arc<dyn ThreadStore>>,
    /// Present iff sqlite storage: shares the database file with `store`.
    pub artifact_registry: Option<Arc<dyn ArtifactRegistry>>,
    /// Present iff sqlite storage: shares the database file with `store`.
    pub checkpoint_store: Option<Arc<dyn CheckpointStore>>,
    /// Present iff sqlite storage: shares the database file with `store`.
    pub task_store: Option<Arc<dyn TaskStore>>,
    pub policy: ToolPolicy,
    /// Present iff `[mcp.servers]` has at least one enabled entry: the
    /// manager (not yet loaded — call `load`/`load_and_register` before
    /// building the Thread) plus the permission rule provider.
    pub mcp: Option<McpAssembly>,
    /// Absolute workspace root; `None` = file-tool boundary disabled.
    pub project_root: Option<PathBuf>,
    /// Resolved astra home (config file, skills library, storage bases).
    pub astra_home: PathBuf,
    pub temperature: Option<f32>,
    pub max_tokens: Option<u32>,
}

/// MCP runtime parts: the manager is shared with the rule
/// provider, so a reload between Runs is immediately visible to permissions.
pub struct McpAssembly {
    pub manager: std::sync::Arc<McpManager>,
    pub rule_provider: std::sync::Arc<dyn astra_permission::RuleProvider>,
}

impl Clone for McpAssembly {
    fn clone(&self) -> Self {
        Self {
            manager: self.manager.clone(),
            rule_provider: self.rule_provider.clone(),
        }
    }
}

impl std::fmt::Debug for McpAssembly {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("McpAssembly").finish_non_exhaustive()
    }
}

impl std::fmt::Debug for Assembly {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Assembly")
            .field("backend", &self.backend.is_some())
            .field("store", &self.store.is_some())
            .field("artifact_registry", &self.artifact_registry.is_some())
            .field("checkpoint_store", &self.checkpoint_store.is_some())
            .field("task_store", &self.task_store.is_some())
            .field("policy", &self.policy)
            .field("mcp", &self.mcp.is_some())
            .field("project_root", &self.project_root)
            .field("temperature", &self.temperature)
            .field("max_tokens", &self.max_tokens)
            .finish()
    }
}

/// Select the model backend by provider protocol (astra-model owns the
/// adapters; this layer only wires config into construction).
///
/// This legacy entry point does not resolve `secret:` references; hosts that
/// have a [`SecretStore`] should use [`build_backend_with_secrets`].
#[cfg(test)]
pub(crate) fn build_backend(m: &ResolvedModel) -> Arc<dyn ModelBackend> {
    build_backend_with_secrets(m, None)
}

/// Select the model backend, resolving `secret:` references from the shared
/// [`SecretStore`] (desktop / CLI / daemon use the same implementation).
pub(crate) fn build_backend_with_secrets(
    m: &ResolvedModel,
    secrets: Option<&SecretStore>,
) -> Arc<dyn ModelBackend> {
    let api_key = match secrets {
        Some(store) => m.api_key_with(store),
        None => m.api_key(),
    };
    match m.protocol {
        ModelProvider::OpenAiCompatible => Arc::new(
            RigBackend::new(m.base_url.clone(), api_key, m.model_id.clone())
                // The resolved context window drives dynamic compaction; it is
                // merged into the backend's declared capabilities without
                // changing its conservative vision/tool defaults.
                .with_context_tokens(m.context_window),
        ),
        ModelProvider::Anthropic => Arc::new(
            AnthropicBackend::new(m.base_url.clone(), api_key, m.model_id.clone())
                .with_context_tokens(m.context_window),
        ),
    }
}

/// Build the runtime parts from a parsed config (fail-fast: sqlite open /
/// dir creation errors surface here, not at first `send`).
pub async fn assemble(config: &AstraConfig) -> Result<Assembly> {
    let resolved = config.resolve_model()?;
    let secrets = config.secret_store();
    let backend = resolved
        .as_ref()
        .map(|m| build_backend_with_secrets(m, Some(&secrets)));

    let storage_path = config.resolved_storage_path();
    let store = match &storage_path {
        None => None,
        Some(path) => {
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent).map_err(|e| {
                    Error::Config(format!(
                        "failed to create data directory {}: {e}",
                        parent.display()
                    ))
                })?;
            }
            Some(Arc::new(SqliteThreadStore::open(path).await?) as Arc<dyn ThreadStore>)
        }
    };

    let artifact_registry = match &storage_path {
        None => None,
        Some(path) => {
            Some(Arc::new(SqliteArtifactRegistry::open(path).await?) as Arc<dyn ArtifactRegistry>)
        }
    };

    let checkpoint_store = match &storage_path {
        None => None,
        Some(path) => {
            Some(Arc::new(SqliteCheckpointStore::open(path).await?) as Arc<dyn CheckpointStore>)
        }
    };

    let task_store = match &storage_path {
        None => None,
        Some(path) => Some(Arc::new(SqliteTaskStore::open(path).await?) as Arc<dyn TaskStore>),
    };

    let policy = match config.permission.preset {
        PermissionPreset::Standard => ToolPolicy::default(),
        PermissionPreset::Strict => ToolPolicy::strict(),
    };

    let mcp = build_mcp(config).await?;

    Ok(Assembly {
        backend,
        store,
        artifact_registry,
        checkpoint_store,
        task_store,
        policy,
        mcp,
        project_root: config.resolved_workspace_root(),
        astra_home: config.astra_home.clone(),
        // 采样参数（temperature / max_tokens）由 Runtime 按模型家族接管，
        // 不再由配置文件暴露。
        temperature: None,
        max_tokens: None,
    })
}

/// MCP assembly: no enabled servers → `None`
/// (zero footprint); otherwise a validated manager plus its rule provider.
/// Managers start unloaded — the host runs `load_and_register` before the
/// first Run and blocks on `required` failures in the `LoadReport`.
async fn build_mcp(config: &AstraConfig) -> Result<Option<McpAssembly>> {
    if config.mcp.servers.values().all(|e| !e.enabled) {
        return Ok(None);
    }
    let configs = config.mcp.to_manager_configs();
    let manager = McpManager::new(configs).map_err(|e| Error::Config(e.to_string()))?;
    let permissions: std::collections::HashMap<String, McpPermissions> = config
        .mcp
        .servers
        .iter()
        .filter(|(_, e)| e.enabled)
        .map(|(id, e)| (id.clone(), e.permissions.clone()))
        .collect();
    let manager = std::sync::Arc::new(manager);
    let rule_provider = std::sync::Arc::new(McpRuleProvider::new(manager.clone(), permissions));
    Ok(Some(McpAssembly {
        manager,
        rule_provider,
    }))
}

impl Assembly {
    /// Fill a `ThreadConfig` from the assembled values. The
    /// host still owns session id, system prompt, registry and bridge.
    pub fn to_thread_config(
        &self,
        session_id: impl Into<String>,
        system_prompt: impl Into<String>,
    ) -> ThreadConfig {
        let mut config = ThreadConfig::new(session_id, system_prompt);
        config.project_root = self.project_root.clone();
        config.temperature = self.temperature;
        config.max_tokens = self.max_tokens;
        config.policy = self.policy.clone();
        config.artifact_registry = self.artifact_registry.clone();
        if let Some(mcp) = &self.mcp {
            config.rule_provider = Some(mcp.rule_provider.clone());
        }
        config
    }

    /// Feed the assembled parts into the core
    /// [`AgentRuntimeBuilder`](astra_runtime::runtime::AgentRuntimeBuilder) —
    /// the one-call replacement for the manual host checklist. This runs
    /// the async capability steps the core builder deliberately does not
    /// know about (crate-granularity governance):
    ///
    /// - loads MCP servers into `registry`;
    /// - registers their managers as bounded shutdown hooks (drained by
    ///   `AgentRuntime::shutdown`).
    ///
    /// `registry` is the host's base registry (built-in tools, ask tool,
    /// fs/shell per project_root); `bridge` stays a host concern.
    pub async fn into_runtime_builder(
        &self,
        registry: ToolRegistry,
        bridge: Arc<dyn PermissionBridge>,
    ) -> Result<AgentRuntimeBuilder> {
        let backend = self.backend.clone().ok_or_else(|| {
            Error::Config(
                "config resolves to no model ([model] absent or its [providers.*] target missing); supply your own backend via AgentRuntime::builder directly".into(),
            )
        })?;

        let mut registry = registry;

        // MCP: load external servers before the runtime
        // exists; required failures block, optional ones degrade.
        if let Some(mcp) = &self.mcp {
            let (loaded, report) = mcp.manager.load_and_register(registry).await;
            registry = loaded;
            for failed in &report.failed {
                if failed.required {
                    return Err(Error::Config(format!(
                        "required MCP server '{}' failed to load: {}",
                        failed.id, failed.error
                    )));
                }
                tracing::warn!(server = %failed.id, error = %failed.error, "optional MCP server failed to load; degrading");
            }
            for dropped in &report.dropped_tools {
                tracing::warn!(server = %dropped.server, tool = %dropped.tool, reason = %dropped.reason, "MCP tool dropped");
            }
        }

        let mut builder = astra_runtime::runtime::AgentRuntime::builder()
            .backend(backend)
            .registry(registry)
            .bridge(bridge)
            .policy(self.policy.clone())
            .temperature(self.temperature)
            .max_tokens(self.max_tokens)
            .shutdown_hook(Arc::new(McpShutdownHook(
                self.mcp.as_ref().map(|m| m.manager.clone()),
            )));
        if let Some(root) = &self.project_root {
            builder = builder.project_root(root.clone());
        }
        if let Some(rule_provider) = self.mcp.as_ref().map(|m| m.rule_provider.clone()) {
            builder = builder.rule_provider(rule_provider);
        }
        if let Some(artifact_registry) = &self.artifact_registry {
            builder = builder.artifact_registry(Arc::clone(artifact_registry));
        }
        Ok(builder)
    }
}

/// Bounded drain of the MCP manager (no-op without one); runs inside
/// `AgentRuntime::shutdown`.
struct McpShutdownHook(Option<std::sync::Arc<McpManager>>);

#[async_trait::async_trait]
impl RuntimeShutdown for McpShutdownHook {
    async fn shutdown(&self) {
        if let Some(manager) = &self.0 {
            manager.clone().shutdown_all().await;
        }
    }
}
