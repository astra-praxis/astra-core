//! AgentRuntime: the embeddable entry point that aggregates the runtime
//! parts (model backend, tool registry, permission bridge, optional store)
//! and creates session threads from them — the programmatic equivalent of
//! the host checklist in / the README minimal host.
//!
//! Layering rule: this module never names optional capability crates
//! (MCP managers, pools, ...). Capabilities register an async
//! [`RuntimeShutdown`] task at build time and load their tools into the
//! registry themselves before feeding it to the builder (crate-granularity
//! governance: a minimal embed pulls in only the crates it needs).

use std::sync::Arc;

use astra_model::ModelBackend;
use astra_permission::{PermissionBridge, ToolPolicy};
use astra_tools::ToolRegistry;
use async_trait::async_trait;
use tokio::sync::Mutex;

use crate::thread::{Thread, ThreadConfig};
use crate::thread_store::ThreadStore;
use astra_error::{Error, Result};

#[cfg(test)]
#[path = "runtime_isolation_suite.rs"]
mod runtime_isolation_suite;

/// An async task contributed by an optional capability to be run by
/// [`AgentRuntime::shutdown`]. Bounded by the capability itself (e.g. the
/// MCP manager's 5s per-server drain); core awaits hooks to completion.
#[async_trait]
pub trait RuntimeShutdown: Send + Sync {
    /// Drain this capability. Called at most once, after which the runtime
    /// rejects new threads.
    async fn shutdown(&self);
}

/// Mutable runtime state: open while threads can be created, shut down
/// forever after the first `shutdown` (idempotent, and no new threads —
/// capability backends may already be drained).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RuntimeState {
    Running,
    ShutDown,
}

/// Aggregated runtime: one backend + base registry + bridge (+ optional
/// store and defaults) from which session threads are created. Cheap to
/// share (`Clone`-like by reference); threads own clones of the base
/// registry.
pub struct AgentRuntime {
    backend: Arc<dyn ModelBackend>,
    registry: ToolRegistry,
    bridge: Arc<dyn PermissionBridge>,
    store: Option<Arc<dyn ThreadStore>>,
    defaults: RuntimeDefaults,
    shutdown_hooks: Vec<Arc<dyn RuntimeShutdown>>,
    state: Arc<Mutex<RuntimeState>>,
}

/// Non-registry defaults merged into every `ThreadConfig` created by the
/// runtime.
#[derive(Clone, Default)]
struct RuntimeDefaults {
    policy: Option<ToolPolicy>,
    project_root: Option<std::path::PathBuf>,
    temperature: Option<f32>,
    max_tokens: Option<u32>,
    max_runtime: Option<std::time::Duration>,
    auto_compact_tokens: Option<u64>,
    auto_compact_ratio: Option<f32>,
    rule_provider: Option<Arc<dyn astra_permission::RuleProvider>>,
    artifact_registry: Option<Arc<dyn crate::artifact_registry::ArtifactRegistry>>,
    skill_registry: Option<Arc<astra_skill::SkillRegistry>>,
}

impl RuntimeDefaults {
    fn apply(&self, config: &mut ThreadConfig) {
        if let Some(policy) = &self.policy {
            config.policy = policy.clone();
        }
        config.project_root = self.project_root.clone();
        config.temperature = self.temperature;
        config.max_tokens = self.max_tokens;
        config.max_runtime = self.max_runtime;
        if let Some(tokens) = self.auto_compact_tokens {
            config.auto_compact_tokens = Some(tokens);
        }
        if let Some(ratio) = self.auto_compact_ratio {
            config.auto_compact_ratio = ratio;
        }
        config.rule_provider = self.rule_provider.clone();
        config.artifact_registry = self.artifact_registry.clone();
        config.skill_registry = self.skill_registry.clone();
    }
}

impl AgentRuntime {
    /// Start a builder over the required runtime parts.
    pub fn builder() -> AgentRuntimeBuilder {
        AgentRuntimeBuilder {
            backend: None,
            registry: None,
            bridge: None,
            store: None,
            defaults: RuntimeDefaults::default(),
            shutdown_hooks: Vec::new(),
        }
    }

    /// Assemble a [`ThreadConfig`] pre-populated with this runtime's defaults
    /// (the same merge [`AgentRuntime::create_thread`] performs).
    ///
    /// Hosts that need a per-session tool registry, permission bridge or
    /// precheck cannot use `create_thread` (it reuses the shared bridge and
    /// registry) and build their thread from this config plus the accessors
    /// below instead.
    pub fn thread_config(
        &self,
        session_id: impl Into<String>,
        system_prompt: impl Into<String>,
    ) -> ThreadConfig {
        let mut config = ThreadConfig::new(session_id, system_prompt);
        self.defaults.apply(&mut config);
        config
    }

    /// Shared model backend (cheap `Arc` clone).
    pub fn backend(&self) -> Arc<dyn ModelBackend> {
        self.backend_clone()
    }

    /// Snapshot of the base tool registry (per-session hosts clone it and
    /// swap session-bound tools such as `ask_user`).
    pub fn base_registry(&self) -> ToolRegistry {
        self.registry.clone()
    }

    /// Persistence boundary, when the runtime was built with a store.
    pub fn store(&self) -> Option<Arc<dyn ThreadStore>> {
        self.store.clone()
    }

    /// Create a brand-new session thread. Persisted (via the configured
    /// store) when the runtime has one, in-memory otherwise.
    pub async fn create_thread(
        &self,
        session_id: impl Into<String>,
        system_prompt: impl Into<String>,
    ) -> Result<Thread> {
        if *self.state.lock().await != RuntimeState::Running {
            return Err(Error::Config(
                "runtime is shut down; create_thread rejected".into(),
            ));
        }
        let mut config = ThreadConfig::new(session_id, system_prompt);
        self.defaults.apply(&mut config);
        match &self.store {
            Some(store) => {
                Thread::create(
                    Arc::clone(store),
                    config,
                    self.backend_clone(),
                    self.registry.clone(),
                    Arc::clone(&self.bridge),
                )
                .await
            }
            None => Ok(Thread::new(
                config,
                self.backend_clone(),
                self.registry.clone(),
                Arc::clone(&self.bridge),
            )),
        }
    }

    /// Drain optional capabilities (registered shutdown hooks), then reject
    /// new threads forever. Idempotent: every call after the first is a
    /// no-op. Existing threads are not forcibly cancelled — draining a
    /// capability while a Run is mid-tool-call is the host's shutdown-order
    /// responsibility (hooks are bounded, not infinite waits).
    pub async fn shutdown(&self) {
        {
            let mut state = self.state.lock().await;
            if *state == RuntimeState::ShutDown {
                return;
            }
            *state = RuntimeState::ShutDown;
        }
        for hook in &self.shutdown_hooks {
            hook.shutdown().await;
        }
    }

    fn backend_clone(&self) -> Arc<dyn ModelBackend> {
        Arc::clone(&self.backend)
    }
}

/// Builder for [`AgentRuntime`]: inject the runtime parts
/// (`backend` / `registry` / `bridge` required; `store` and defaults
/// optional). Capability tools (MCP) must be loaded into the registry by
/// the caller before `build` — the builder owns no external-process
/// semantics.
pub struct AgentRuntimeBuilder {
    backend: Option<Arc<dyn ModelBackend>>,
    registry: Option<ToolRegistry>,
    bridge: Option<Arc<dyn PermissionBridge>>,
    store: Option<Arc<dyn ThreadStore>>,
    defaults: RuntimeDefaults,
    shutdown_hooks: Vec<Arc<dyn RuntimeShutdown>>,
}

impl AgentRuntimeBuilder {
    /// Required: the model backend every thread will run on.
    pub fn backend(mut self, backend: Arc<dyn ModelBackend>) -> Self {
        self.backend = Some(backend);
        self
    }

    /// Required: the base tool registry. Cloned into every created thread.
    pub fn registry(mut self, registry: ToolRegistry) -> Self {
        self.registry = Some(registry);
        self
    }

    /// Required: the permission bridge deciding tool confirm/deny.
    pub fn bridge(mut self, bridge: Arc<dyn PermissionBridge>) -> Self {
        self.bridge = Some(bridge);
        self
    }

    /// Optional: thread store — present, threads persist; absent, threads
    /// are pure in-memory.
    pub fn store(mut self, store: Arc<dyn ThreadStore>) -> Self {
        self.store = Some(store);
        self
    }

    /// Optional: default [`ToolPolicy`] merged into every thread config.
    pub fn policy(mut self, policy: ToolPolicy) -> Self {
        self.defaults.policy = Some(policy);
        self
    }

    /// Optional: workspace root (file-tool boundary in thread configs).
    pub fn project_root(mut self, root: impl Into<std::path::PathBuf>) -> Self {
        self.defaults.project_root = Some(root.into());
        self
    }

    /// Optional: default sampling temperature (None = model default).
    pub fn temperature(mut self, temperature: Option<f32>) -> Self {
        self.defaults.temperature = temperature;
        self
    }

    /// Optional: default max tokens per model request (None = unlimited).
    pub fn max_tokens(mut self, max_tokens: Option<u32>) -> Self {
        self.defaults.max_tokens = max_tokens;
        self
    }

    /// Optional: default whole-run wall-clock budget merged into every
    /// thread config (None = unlimited). Bound a session without touching
    /// the internal run layer.
    pub fn max_runtime(mut self, max_runtime: Option<std::time::Duration>) -> Self {
        self.defaults.max_runtime = max_runtime;
        self
    }

    /// Optional: fixed context-compaction threshold in estimated tokens.
    /// Omitted = scale the runtime default with the backend's context window.
    pub fn auto_compact_tokens(mut self, auto_compact_tokens: Option<u64>) -> Self {
        self.defaults.auto_compact_tokens = auto_compact_tokens;
        self
    }

    /// Optional: fraction of the backend's context window used as the
    /// compaction threshold when no fixed threshold is configured.
    pub fn auto_compact_ratio(mut self, auto_compact_ratio: f32) -> Self {
        self.defaults.auto_compact_ratio = Some(auto_compact_ratio);
        self
    }

    /// Optional: external permission rule source (e.g. the MCP rule
    /// provider) merged into every thread config.
    pub fn rule_provider(mut self, provider: Arc<dyn astra_permission::RuleProvider>) -> Self {
        self.defaults.rule_provider = Some(provider);
        self
    }

    /// Optional: artifact registry passed into every thread config.
    pub fn artifact_registry(
        mut self,
        registry: Arc<dyn crate::artifact_registry::ArtifactRegistry>,
    ) -> Self {
        self.defaults.artifact_registry = Some(registry);
        self
    }

    /// Optional: skill library for auto-activation in every thread.
    pub fn skill_registry(mut self, registry: Arc<astra_skill::SkillRegistry>) -> Self {
        self.defaults.skill_registry = Some(registry);
        self
    }

    /// Register an async task run by [`AgentRuntime::shutdown`] (capabilities
    /// drain their connections here; hooks run in registration order).
    pub fn shutdown_hook(mut self, hook: Arc<dyn RuntimeShutdown>) -> Self {
        self.shutdown_hooks.push(hook);
        self
    }

    /// Assemble the runtime. Synchronous by design: loading optional
    /// capability tools (MCP) is an async host-checklist step that happens
    /// *before* this call (see `Assembly::into_runtime_builder`).
    pub fn build(self) -> Result<AgentRuntime> {
        let backend = self.backend.ok_or_else(|| {
            Error::Config("AgentRuntime::builder requires a model backend".into())
        })?;
        let registry = self.registry.ok_or_else(|| {
            Error::Config("AgentRuntime::builder requires a tool registry".into())
        })?;
        let bridge = self.bridge.ok_or_else(|| {
            Error::Config("AgentRuntime::builder requires a permission bridge".into())
        })?;
        Ok(AgentRuntime {
            backend,
            registry,
            bridge,
            store: self.store,
            defaults: self.defaults,
            shutdown_hooks: self.shutdown_hooks,
            state: Arc::new(Mutex::new(RuntimeState::Running)),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_support::{text_turn, EchoTool, MockBackend};
    use astra_permission::{AutoBridge, Decision};
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct CounterHook(AtomicUsize);
    #[async_trait]
    impl RuntimeShutdown for CounterHook {
        async fn shutdown(&self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    fn test_builder() -> AgentRuntimeBuilder {
        AgentRuntime::builder()
            .backend(Arc::new(MockBackend::new(vec![text_turn("答")])))
            .registry(ToolRegistry::new())
            .bridge(Arc::new(AutoBridge(Decision::Deny)))
    }

    #[tokio::test]
    async fn builder_creates_runtime_and_run_completes() {
        let log = Arc::new(std::sync::Mutex::new(Vec::new()));
        let runtime = test_builder()
            .registry(ToolRegistry::new().register(EchoTool::ok("echo", "输出", log)))
            .build()
            .unwrap();
        let thread = runtime
            .create_thread("t1", "系统提示")
            .await
            .expect("thread created");
        let (handle, mut stream) = thread.send_stream("你好");
        while stream.next_event().await.is_some() {}
        assert!(matches!(
            handle.outcome().await,
            crate::outcome::RunOutcome::Completed { .. }
        ));
    }

    #[tokio::test]
    async fn create_thread_persists_when_store_configured() {
        let store = Arc::new(crate::thread_store::InMemoryThreadStore::new());
        let runtime = test_builder()
            .store(Arc::clone(&store) as Arc<dyn ThreadStore>)
            .build()
            .unwrap();
        let thread = runtime.create_thread("t1", "系统提示").await.unwrap();
        let tid = thread.thread_id().unwrap().clone();
        assert!(store.get(&tid).await.unwrap().is_some());
    }

    #[tokio::test]
    async fn create_thread_merges_defaults_into_config() {
        let runtime = test_builder()
            .policy(ToolPolicy::strict())
            .project_root("/tmp/some-root")
            .temperature(Some(0.25))
            .max_tokens(Some(2048))
            .max_runtime(Some(std::time::Duration::from_millis(150)))
            .build()
            .unwrap();
        let thread = runtime.create_thread("t1", "系统提示").await.unwrap();
        let config = &thread.config;
        // ToolPolicy has no PartialEq: assert via its confirm_tools shape
        // (strict = empty allowlist + default confirms... compare fields).
        assert!(config.policy.allowed_readonly.is_empty());
        assert_eq!(
            config.project_root.as_deref(),
            Some(std::path::Path::new("/tmp/some-root"))
        );
        assert_eq!(config.temperature, Some(0.25));
        assert_eq!(config.max_tokens, Some(2048));
        assert_eq!(
            config.max_runtime,
            Some(std::time::Duration::from_millis(150))
        );
    }

    #[tokio::test]
    async fn runtime_max_runtime_flows_to_run_budget() {
        // SDK-boundary timeout: the builder default must reach RunConfig
        // through create_thread and stop a hung run with BudgetExceeded.
        let runtime = test_builder()
            .backend(Arc::new(crate::test_support::HangingBackend))
            .max_runtime(Some(std::time::Duration::from_millis(150)))
            .build()
            .unwrap();
        let thread = runtime
            .create_thread("t-timeout", "慢慢回复")
            .await
            .unwrap();
        let (handle, mut stream) = thread.send_stream("写一篇长文");
        while stream.next_event().await.is_some() {}
        // RunOutcome is not PartialEq (in-process contract value): match it.
        assert!(matches!(
            handle.outcome().await,
            crate::outcome::RunOutcome::BudgetExceeded {
                limit: crate::outcome::BudgetLimit::RunDeadline { .. }
            }
        ));
    }

    #[tokio::test]
    async fn shutdown_is_idempotent_runs_hooks_and_rejects_new_threads() {
        let hook = Arc::new(CounterHook(AtomicUsize::new(0)));
        let runtime = test_builder()
            .shutdown_hook(Arc::clone(&hook) as _)
            .build()
            .unwrap();
        runtime.shutdown().await;
        runtime.shutdown().await; // idempotent: hook not re-run
        assert_eq!(hook.0.load(Ordering::SeqCst), 1);
        assert!(runtime.create_thread("t2", "系统提示").await.is_err());
    }

    #[tokio::test]
    async fn build_requires_all_parts() {
        let err = match AgentRuntime::builder().build() {
            Err(err) => err,
            Ok(_) => panic!("build must fail without backend/registry/bridge"),
        };
        assert!(matches!(err, Error::Config(_)));
        let err = match AgentRuntime::builder()
            .backend(Arc::new(MockBackend::new(vec![])))
            .build()
        {
            Err(err) => err,
            Ok(_) => panic!("build must fail without registry/bridge"),
        };
        assert!(matches!(err, Error::Config(_)));
    }
}
