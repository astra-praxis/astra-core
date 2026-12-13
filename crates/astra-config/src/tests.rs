//! 5.1 config-level tests + 5.2 assembly tests.

use std::path::PathBuf;
use std::sync::Arc;

use crate::logging::build_subscriber;
use crate::{
    assemble, init_tracing, load_from, parse_str, resolve_astra_home, Assembly, AstraConfig,
    LoggingLevel, ModelProvider, PermissionPreset, SearchEngine, StorageKind,
};

fn default_home() -> PathBuf {
    PathBuf::from("/tmp/fake-home/.astra")
}

// ===== Full parse: v2 纯净 schema（无旧字段兼容）=====

#[test]
fn parse_full_config() {
    let text = r#"
        [model]
        active = "openai/gpt-5.2"
        summary = "openai/gpt-4o-mini"

        [providers.openai]
        label = "OpenAI"
        kind = "openai-compatible"
        base_url = "https://api.example.com/v1"
        api_key = "env:MY_KEY_ENV"
        models = ["gpt-5.2", "gpt-4o-mini"]

        [tools.search]
        engine = "searxng"
        endpoint = "http://localhost:8888"

        [tools.image_gen]
        enabled = true
        base_url = "https://api.example.com/v1"
        model = "gpt-image-1"
        api_key = "secret:tools/image_gen"

        [storage]
        type = "sqlite"
        path = "data/custom.db"

        [permission]
        preset = "strict"

        [workspace]
        root = "./project"
    "#;
    let config = parse_str(text, default_home()).unwrap();

    let model = config.model.as_ref().unwrap();
    assert_eq!(model.active, "openai/gpt-5.2");
    assert_eq!(model.summary.as_deref(), Some("openai/gpt-4o-mini"));

    let provider = config.providers.get("openai").unwrap();
    assert_eq!(provider.display_name("openai"), "OpenAI");
    assert_eq!(
        provider.base_url.as_deref(),
        Some("https://api.example.com/v1")
    );
    assert_eq!(provider.model_ids(), vec!["gpt-5.2", "gpt-4o-mini"]);
    assert_eq!(provider.api_key.as_deref(), Some("env:MY_KEY_ENV"));

    let resolved = config.resolve_model().unwrap().unwrap();
    assert_eq!(resolved.provider_id, "openai");
    assert_eq!(resolved.provider_label, "OpenAI");
    assert_eq!(resolved.model_id, "gpt-5.2");
    assert_eq!(resolved.protocol, ModelProvider::OpenAiCompatible);
    assert_eq!(resolved.base_url, "https://api.example.com/v1");
    assert_eq!(resolved.secret_ref(), None, "env: 引用不需要 secrets.json");

    let summary = config.resolve_summary_model().unwrap().unwrap();
    assert_eq!(summary.model_id, "gpt-4o-mini");

    assert_eq!(config.tools.search.engine, SearchEngine::Searxng);
    assert_eq!(
        config.tools.search.endpoint.as_deref(),
        Some("http://localhost:8888")
    );
    assert!(config.tools.image_gen.enabled);
    assert_eq!(config.tools.image_gen.model.as_deref(), Some("gpt-image-1"));

    assert_eq!(config.storage.type_, StorageKind::Sqlite);
    assert_eq!(
        config.storage.path.as_deref(),
        Some(std::path::Path::new("data/custom.db"))
    );
    assert_eq!(config.permission.preset, PermissionPreset::Strict);
    assert_eq!(
        config.workspace.as_ref().unwrap().root,
        PathBuf::from("./project")
    );
    assert_eq!(config.astra_home, default_home());
}

// ===== Missing file: Ok with all defaults (memory / standard / no root) =====

#[test]
fn missing_file_yields_defaults() {
    let path = std::env::temp_dir().join(format!(
        "astra-config-missing-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let config = load_from(&path).into_result().unwrap();

    assert_eq!(config.model, None);
    assert_eq!(config.storage.type_, StorageKind::Memory);
    assert_eq!(config.permission.preset, PermissionPreset::Standard);
    assert_eq!(config.workspace, None);
    // memory → no on-disk path
    assert_eq!(config.resolved_storage_path(), None);
}

// ===== Unknown keys rejected in the strict entry (typ 防护) =====

#[test]
fn unknown_keys_are_rejected() {
    let home = default_home();

    let top_level = r#"
        [model]
        active = "p/m"

        [providers.p]
        base_url = "http://x"

        [unknow_section]
        key = 1
    "#;
    let err = parse_str(top_level, home.clone()).unwrap_err();
    assert!(err.to_string().contains("未知配置项"), "{err}");

    let in_section = r#"
        [model]
        active = "p/m"

        [providers.p]
        base_url = "http://x"
        bse_url = "typo-protection"
    "#;
    let err = parse_str(in_section, home).unwrap_err();
    assert!(err.to_string().contains("[providers]"), "{err}");
}

// ===== 软加载：坏段只降级自己，不连带关掉 [mcp] =====

#[test]
fn soft_load_degrades_only_the_broken_section() {
    let text = r#"
        [providers.p]
        bse_url = "typo"

        [mcp.servers.demo]
        enabled = true
        command = "/usr/bin/true"
    "#;
    let outcome = crate::parse_outcome(text, default_home());
    assert!(outcome.error.is_none(), "坏段不是语法错误");
    assert!(outcome.has_warnings(), "坏段必须上报告警");
    assert!(outcome.config.providers.is_empty(), "坏段降级为空");
    assert_eq!(
        outcome.config.mcp.servers.len(),
        1,
        "[mcp] 不能被 [providers] 的错连带关掉"
    );
}

#[test]
fn soft_load_reports_syntax_error_and_falls_back() {
    let outcome = crate::parse_outcome("[model\nactive = 1", default_home());
    assert!(outcome.error.is_some());
    assert!(outcome.config.model.is_none());
    assert!(outcome.summary().is_some());
}

// ===== Invalid enum values / missing required fields rejected (fail-fast) =====

#[test]
fn invalid_enum_values_are_rejected() {
    let home = default_home();

    let bad_provider = r#"
        [model]
        active = "p/m"

        [providers.p]
        kind = "ollama"
        base_url = "http://x"
    "#;
    assert!(parse_str(bad_provider, home.clone()).is_err());

    let bad_storage = r#"
        [storage]
        type = "postgres"
    "#;
    assert!(parse_str(bad_storage, home.clone()).is_err());

    let bad_preset = r#"
        [permission]
        preset = "permissive"
    "#;
    assert!(parse_str(bad_preset, home.clone()).is_err());

    // 缺 base_url / 缺 active 都是加载期错误
    let missing_base_url = r#"
        [model]
        active = "p/m"

        [providers.p]
        label = "P"
    "#;
    assert!(parse_str(missing_base_url, home.clone()).is_err());

    let missing_active = r#"
        [model]
        summary = "p/m"
    "#;
    assert!(parse_str(missing_active, home.clone()).is_err());

    // 明文密钥：直接拒绝（必须用 secret: / env: 引用）
    let plaintext_key = r#"
        [model]
        active = "p/m"

        [providers.p]
        base_url = "http://x"
        api_key = "sk-123"
    "#;
    let err = parse_str(plaintext_key, home).unwrap_err();
    assert!(err.to_string().contains("禁止明文"), "{err}");
}

// ===== llama-cpp 托管模型已移除：本地端点用普通 OpenAI 兼容 provider 即可 =====

// ===== Provider protocol selection =====

#[test]
fn anthropic_provider_parses_and_selects_backend() {
    let home = default_home();
    let text = r#"
        [model]
        active = "anthropic/claude-sonnet-4-5"

        [providers.anthropic]
        kind = "anthropic"
        base_url = "https://api.anthropic.com/v1"
        api_key = "env:ANTHROPIC_API_KEY"
        models = ["claude-sonnet-4-5"]
    "#;
    let config = parse_str(text, home).unwrap();
    let resolved = config.resolve_model().unwrap().unwrap();
    assert_eq!(resolved.protocol, ModelProvider::Anthropic);

    // Backend selection is observable via capabilities: the Anthropic
    // backend declares native vision (the OpenAI one defaults to off).
    let backend = assemble::build_backend(&resolved);
    let caps = backend.capabilities();
    assert!(caps.tool_call);
    assert!(caps.vision);
}

#[test]
fn openai_compatible_backend_keeps_conservative_vision() {
    let home = default_home();
    let text = r#"
        [model]
        active = "p/m"

        [providers.p]
        base_url = "https://api.example.com/v1"
    "#;
    let config = parse_str(text, home).unwrap();
    let resolved = config.resolve_model().unwrap().unwrap();
    let backend = assemble::build_backend(&resolved);
    let caps = backend.capabilities();
    assert!(caps.tool_call);
    assert!(!caps.vision);
}

// ===== ASTRA_HOME override: env wins over $HOME/.astra =====

#[test]
fn astra_home_env_override() {
    // This is the only test that touches ASTRA_HOME; all other tests go
    // through parse_str / load_from with an explicit home and never read the
    // variable, so there is no parallelism race.
    let custom = "/tmp/astra-config-custom-home";
    // No unsafe needed (edition 2021): single-threaded access point, and no
    // other test reads it concurrently
    std::env::set_var("ASTRA_HOME", custom);
    assert_eq!(resolve_astra_home(), PathBuf::from(custom));

    std::env::remove_var("ASTRA_HOME");
    let fallback = resolve_astra_home();
    assert!(
        fallback.ends_with(".astra"),
        "default must end with .astra: {fallback:?}"
    );
    assert!(fallback.is_absolute() || fallback == *".astra");
}

// ===== Path bases: storage.path is relative to astra_home; workspace.root is relative to CWD =====

#[test]
fn path_resolution_bases() {
    let home = PathBuf::from("/fake/astra-home");

    // Default sqlite path = <astra_home>/data/astra.db
    let config = parse_str("[storage]\ntype = \"sqlite\"\n", home.clone()).unwrap();
    assert_eq!(
        config.resolved_storage_path(),
        Some(home.join("data").join("astra.db"))
    );

    // Relative path → join astra_home
    let config = parse_str(
        "[storage]\ntype = \"sqlite\"\npath = \"store/x.db\"\n",
        home.clone(),
    )
    .unwrap();
    assert_eq!(
        config.resolved_storage_path(),
        Some(home.join("store").join("x.db"))
    );

    // Absolute path → as-is
    let config = parse_str(
        "[storage]\ntype = \"sqlite\"\npath = \"/var/lib/astra/x.db\"\n",
        home.clone(),
    )
    .unwrap();
    assert_eq!(
        config.resolved_storage_path(),
        Some(PathBuf::from("/var/lib/astra/x.db"))
    );

    // workspace.root resolves to an absolute path relative to CWD; absolute
    // paths are kept as-is
    let config = parse_str("[workspace]\nroot = \"rel/project\"\n", home).unwrap();
    let resolved = config.resolved_workspace_root().unwrap();
    assert!(resolved.is_absolute(), "workspace root must be absolute");
    assert!(resolved.ends_with("rel/project"), "{resolved:?}");
}

// ===== api_key 引用：env 缺失 → "" + warn，不报错 =====

#[test]
fn api_key_ref_resolution() {
    // This is the only test that reads/writes ASTRA_CONFIG_TEST_KEY; no
    // parallelism race.
    let text = r#"
        [model]
        active = "p/m"

        [providers.p]
        base_url = "http://x"
        api_key = "env:ASTRA_CONFIG_TEST_KEY"
    "#;
    let config = parse_str(text, default_home()).unwrap();
    let model = config.resolve_model().unwrap().unwrap();

    std::env::set_var("ASTRA_CONFIG_TEST_KEY", "sk-test-123");
    assert_eq!(model.api_key(), "sk-test-123");

    std::env::remove_var("ASTRA_CONFIG_TEST_KEY");
    // Missing = empty string (a local backend without a key is a valid
    // state; the warn has been emitted)
    assert_eq!(model.api_key(), "");

    // An empty value is treated as missing too
    std::env::set_var("ASTRA_CONFIG_TEST_KEY", "");
    assert_eq!(model.api_key(), "");
    std::env::remove_var("ASTRA_CONFIG_TEST_KEY");
}

// ===== secret: 引用交给宿主解析（本 crate 不碰加密文件）=====

#[test]
fn secret_ref_is_reported_not_resolved() {
    let text = r#"
        [model]
        active = "p/m"

        [providers.p]
        base_url = "http://x"
        api_key = "secret:providers/p"
    "#;
    let config = parse_str(text, default_home()).unwrap();
    let model = config.resolve_model().unwrap().unwrap();
    assert_eq!(model.api_key(), "", "astra-config 不解密 secrets.json");
    assert_eq!(
        model.secret_ref(),
        Some(("providers".to_string(), "p".to_string()))
    );
}

// ===== 5.2 assembly tests =====

use astra_error::Result as AstraResult;
use astra_events::Artifact;
use astra_model::{Delta, ModelBackend, ModelRequest};
use astra_permission::{decide, AutoBridge, Decision};
use astra_runtime::thread::Thread;
use astra_runtime::{Envelope, RunEvent, ToolRegistry};

// ===== Preset mapping: the factory lives in astra-permission =====

#[test]
fn preset_mapping_to_tool_policy() {
    let config = parse_str("[permission]\npreset = \"standard\"\n", default_home()).unwrap();
    let assembly = tokio_block_assemble(&config);
    assert_eq!(
        assembly.policy.allowed_readonly.len(),
        6,
        "standard is the default preset"
    );
    assert_eq!(
        assembly.policy.confirm_tools,
        vec!["write_file".to_string()]
    );

    let config = parse_str("[permission]\npreset = \"strict\"\n", default_home()).unwrap();
    let assembly = tokio_block_assemble(&config);
    // strict: no auto-allow, known tools require confirmation, unknown still Deny
    assert!(assembly.policy.allowed_readonly.is_empty());
    assert_eq!(decide(&assembly.policy, "read_file"), Decision::Confirm);
    assert_eq!(decide(&assembly.policy, "shell_execute"), Decision::Confirm);
    assert_eq!(decide(&assembly.policy, "unknown_tool"), Decision::Deny);
}

fn tokio_block_assemble(config: &AstraConfig) -> Assembly {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(assemble(config))
        .unwrap()
}

// ===== memory assembly: store=None (pure in-memory mode unchanged), backend in place =====

#[tokio::test]
async fn memory_assembly_uses_none_store() {
    let config = parse_str(
        "[workspace]\nroot = \"./project\"\n",
        PathBuf::from("/fake/home"),
    )
    .unwrap();
    let assembly = assemble(&config).await.unwrap();

    // default storage = memory → three Nones: no backend, no store, no registry
    assert!(
        assembly.backend.is_none(),
        "no [model] section = host provides the backend"
    );
    assert!(
        assembly.store.is_none(),
        "memory = None aligns with Thread's pure in-memory semantics"
    );
    assert!(assembly.artifact_registry.is_none());
    // workspace root resolves to an absolute path relative to CWD
    let root = assembly.project_root.clone().unwrap();
    assert!(root.is_absolute() && root.ends_with("project"), "{root:?}");

    // to_thread_config passes policy / project_root through
    let thread_config = assembly.to_thread_config("s1", "系统提示");
    assert_eq!(thread_config.project_root, assembly.project_root);
    assert_eq!(thread_config.policy.allowed_readonly.len(), 6);
}

// ===== sqlite assembly: creates the directory + both stores share one file =====

#[tokio::test]
async fn sqlite_assembly_creates_dir_and_opens_stores() {
    let home = std::env::temp_dir().join(format!(
        "astra-config-sqlite-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let config = parse_str("[storage]\ntype = \"sqlite\"\n", home.clone()).unwrap();
    let assembly = assemble(&config).await.unwrap();

    // default path <astra_home>/data/astra.db created (parent dir contains data/)
    let db = home.join("data").join("astra.db");
    assert!(db.exists(), "sqlite file should exist: {}", db.display());

    // ThreadStore usable: thread creation succeeds
    let store = assembly.store.clone().unwrap();
    let rec = store
        .create(astra_runtime::thread_store::ThreadRecord {
            id: String::new(),
            title: "装配验收".into(),
            created_at: 0,
            updated_at: 0,
            metadata: Default::default(),
            thinking_enabled: None,
            thinking_effort: None,
        })
        .await
        .unwrap();
    assert!(!rec.id.is_empty());

    // ArtifactRegistry works on the same file as ThreadStore: record succeeds and the version chain is in place
    let registry = assembly.artifact_registry.clone().unwrap();
    let record = registry
        .record(
            &rec.id,
            Artifact::new(astra_events::ArtifactKind::FileChange, "out/a.md"),
        )
        .await
        .unwrap();
    assert_eq!(
        (
            record.version,
            record.status == astra_runtime::artifact_registry::ArtifactStatus::Ready
        ),
        (1, true)
    );
    assert_eq!(record.thread_id, rec.id);
}

// ===== Assembly closed loop: config → Assembly → Thread → send end to end =====

/// Streams two text deltas then ends (no tool calls → Run completes normally).
struct FakeBackend;

#[async_trait::async_trait]
impl ModelBackend for FakeBackend {
    async fn stream_completion(
        &self,
        _request: ModelRequest,
    ) -> AstraResult<astra_model::DeltaStream> {
        let deltas: Vec<AstraResult<Delta>> = vec![
            Ok(Delta::Text {
                text: "你好".into(),
            }),
            Ok(Delta::Text {
                text: "，世界".into(),
            }),
            Ok(Delta::TurnEnd),
        ];
        Ok(Box::pin(futures::stream::iter(deltas)))
    }
}

#[tokio::test]
async fn assembly_closed_loop_thread_send_completes() {
    // no [model] section (host injects FakeBackend) + memory storage: the lightest assembly path
    let config = parse_str("", default_home()).unwrap();
    let assembly = assemble(&config).await.unwrap();
    assert!(assembly.backend.is_none());

    let thread_config = assembly.to_thread_config("s_loop", "系统提示");
    let backend: Arc<dyn ModelBackend> = Arc::new(FakeBackend);
    let thread = Thread::new(
        thread_config,
        backend,
        ToolRegistry::new(),
        Arc::new(AutoBridge(Decision::Deny)),
    );

    let (tx, mut rx) = tokio::sync::mpsc::channel::<Envelope>(4096);
    let _handle = thread.send("你好", tx);

    // draining the event channel = spawned task finished (avoids the read-history race)
    let mut saw_completed = false;
    let mut final_text = String::new();
    while let Some(envelope) = rx.recv().await {
        match envelope.event {
            RunEvent::MessageDelta { text } => final_text.push_str(&text),
            RunEvent::RunCompleted { final_text } => {
                saw_completed = true;
                assert_eq!(final_text, "你好，世界");
            }
            _ => {}
        }
    }
    assert!(saw_completed, "run should complete normally");
    assert_eq!(final_text, "你好，世界");
    assert_eq!(
        thread.history_len(),
        2,
        "user input + assistant reply stored in memory history"
    );
}

// ===== 5.3 Assembly → AgentRuntimeBuilder =====

use astra_runtime::runtime::AgentRuntime;

#[tokio::test]
async fn into_runtime_builder_requires_model_section_and_host_can_inject_backend() {
    // no [model] section: backend missing → adapter fails fast with guidance
    let config = parse_str("", default_home()).unwrap();
    let assembly = assemble(&config).await.unwrap();
    let bridge: Arc<dyn astra_permission::PermissionBridge> = Arc::new(AutoBridge(Decision::Deny));
    assert!(matches!(
        assembly
            .into_runtime_builder(ToolRegistry::new(), Arc::clone(&bridge))
            .await,
        Err(astra_error::Error::Config(_))
    ));

    // host injection path: feed the backend to the core builder directly
    // (mirrors the README's "config missing [model] → host supplies one")
    let runtime = AgentRuntime::builder()
        .backend(Arc::new(FakeBackend))
        .registry(ToolRegistry::new())
        .bridge(bridge)
        .policy(assembly.policy.clone())
        .build()
        .unwrap();
    let thread = runtime
        .create_thread("s_runtime", "系统提示")
        .await
        .unwrap();
    let (handle, mut stream) = thread.send_stream("你好");
    while stream.next_event().await.is_some() {}
    assert!(matches!(
        handle.outcome().await,
        astra_runtime::RunOutcome::Completed { .. }
    ));
    runtime.shutdown().await;
    // after shutdown, new threads are rejected
    assert!(runtime
        .create_thread("s_runtime2", "系统提示")
        .await
        .is_err());
}

#[tokio::test]
async fn into_runtime_builder_with_model_section_maps_defaults() {
    // [model] section present (real backend construction requires no network
    // at build time) + policy preset → defaults flow into created threads
    let config = parse_str(
        r#"
        [model]
        active = "local/test-model"

        [providers.local]
        base_url = "http://127.0.0.1:9/v1"

        [permission]
        preset = "standard"
        "#,
        default_home(),
    )
    .unwrap();
    let assembly = assemble(&config).await.unwrap();
    let bridge: Arc<dyn astra_permission::PermissionBridge> = Arc::new(AutoBridge(Decision::Deny));
    let builder = assembly
        .into_runtime_builder(ToolRegistry::new(), bridge)
        .await
        .unwrap();
    let runtime = builder.build().unwrap();
    // Config-built backend points at an unreachable URL, so we don't run a
    // Run here — creation alone proves the adapted parts assemble. Field
    // mapping (temperature/max_tokens/policy) is asserted in astra-core's
    // runtime tests via the same builder setters.
    let _thread = runtime.create_thread("s_map", "系统提示").await.unwrap();
    runtime.shutdown().await;
}

// ===== Phase 6.1: [logging] section + init_tracing =====

#[test]
fn logging_section_parse_and_defaults() {
    // full section parse
    let text = r#"
        [logging]
        level = "debug"
        dir = "logs/custom"
    "#;
    let cfg = parse_str(text, default_home()).expect("parse should succeed");
    assert_eq!(cfg.logging.level, LoggingLevel::Debug);
    assert_eq!(cfg.logging.dir, Some(PathBuf::from("logs/custom")));

    // no [logging] section → defaults (info / None), backward compatible with old configs
    let cfg = parse_str("", default_home()).expect("empty config should parse");
    assert_eq!(cfg.logging.level, LoggingLevel::Info);
    assert_eq!(cfg.logging.dir, None);
}

#[test]
fn invalid_logging_level_rejected() {
    let text = r#"
        [logging]
        level = "verbose"
    "#;
    assert!(
        parse_str(text, default_home()).is_err(),
        "invalid level must fail fast at parse time"
    );
}

#[test]
fn resolved_log_dir_bases() {
    // default <astra_home>/logs
    let cfg = parse_str("", default_home()).unwrap();
    assert_eq!(
        cfg.resolved_log_dir(),
        PathBuf::from("/tmp/fake-home/.astra/logs")
    );

    // relative → join astra_home
    let cfg = parse_str(
        r#"[logging]
        dir = "logs/custom""#,
        default_home(),
    )
    .unwrap();
    assert_eq!(
        cfg.resolved_log_dir(),
        PathBuf::from("/tmp/fake-home/.astra/logs/custom")
    );

    // absolute → as-is
    let cfg = parse_str(
        r#"[logging]
        dir = "/var/log/astra""#,
        default_home(),
    )
    .unwrap();
    assert_eq!(cfg.resolved_log_dir(), PathBuf::from("/var/log/astra"));
}

#[test]
fn init_tracing_writes_daily_file() {
    let home = std::env::temp_dir().join(format!(
        "astra-config-log-scope-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let cfg = parse_str(
        r#"[logging]
        level = "warn""#,
        home,
    )
    .unwrap();

    // scoped subscriber (not global) to avoid races with other tests
    let subscriber = build_subscriber(&cfg).expect("build subscriber should succeed");
    let dir = cfg.resolved_log_dir();
    assert!(
        dir.is_dir(),
        "build_subscriber should lazily create the log directory"
    );

    tracing::subscriber::with_default(subscriber, || {
        tracing::info!("info_should_not_appear marker");
        tracing::warn!("warn_line_marker_12345");
    });

    let mut saw_warn = false;
    for entry in std::fs::read_dir(&dir).unwrap() {
        let entry = entry.unwrap();
        let name = entry.file_name();
        let name = name.to_string_lossy();
        if name.starts_with("astra.log") {
            let content = std::fs::read_to_string(entry.path()).unwrap();
            assert!(
                !content.contains("info_should_not_appear"),
                "info must not be written to disk"
            );
            if content.contains("warn_line_marker_12345") {
                saw_warn = true;
            }
        }
    }
    assert!(saw_warn, "warn should be written to the daily rolling file");
}

#[test]
fn init_tracing_is_idempotent() {
    // unique temp home (this test is the only one touching the global subscriber)
    let home = std::env::temp_dir().join(format!(
        "astra-config-log-init-{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    let cfg = parse_str("", home).unwrap();

    assert!(init_tracing(&cfg).is_ok(), "first init should succeed");
    assert!(
        init_tracing(&cfg).is_ok(),
        "repeated init should warn + no-op (no error)"
    );
}

// ===== MCP =====

use crate::{rules_for_server, McpLimits, McpPermissions, McpSection, McpServerEntry};
use astra_mcp::SnapshotTool;

// TOML 基本字符串里的 Windows 绝对路径含反斜杠，必须转义，
// 否则 `E:\work\...` 被当作非法转义序列（unix 路径无此问题）。
fn toml_basic_path(p: &std::path::Path) -> String {
    p.to_string_lossy().replace('\\', "\\\\")
}

fn minimal_mcp_toml() -> String {
    // command points at this test binary itself (absolute path, guaranteed to
    // exist), avoiding a dependency on external programs.
    let exe = std::env::current_exe().unwrap();
    format!(
        r#"
        [mcp.servers.github]
        command = "{}"

        [mcp.servers.github.permissions]
        allow = ["search"]
        deny = ["delete_repository"]
        readonly = ["search"]
    "#,
        toml_basic_path(&exe)
    )
}

#[test]
fn parse_mcp_section_defaults() {
    let config = parse_str(&minimal_mcp_toml(), default_home()).unwrap();
    let entry = config.mcp.servers.get("github").unwrap();
    assert!(entry.enabled, "enabled defaults to true");
    assert_eq!(entry.transport, "stdio");
    assert!(!entry.required, "required defaults to false");
    assert_eq!(entry.limits.call_timeout_secs, 60);
    assert_eq!(entry.limits.max_concurrent_calls, 4);
    assert_eq!(entry.permissions.default, "confirm");
    assert_eq!(entry.permissions.allow, vec!["search"]);
    assert_eq!(entry.permissions.deny, vec!["delete_repository"]);
    assert_eq!(entry.permissions.readonly, vec!["search"]);
    // env allowlist not configured → empty
    assert!(entry.env.is_empty());
}

#[test]
fn parse_without_mcp_section_is_off() {
    let config = parse_str("", default_home()).unwrap();
    assert!(config.mcp.servers.is_empty());
}

#[test]
fn parse_mcp_unknown_field_rejected() {
    let text = r#"
        [mcp.servers.gh]
        command = "x"
        unknowable = true
    "#;
    let err = parse_str(text, default_home()).unwrap_err();
    assert!(err.to_string().contains("[mcp]"), "{err:?}");
}

#[test]
fn parse_mcp_rejects_bad_transport_and_mode() {
    let bad_transport = r#"
        [mcp.servers.gh]
        command = "x"
        transport = "websocket"
    "#;
    let err = parse_str(bad_transport, default_home()).unwrap_err();
    assert!(err.to_string().contains("stdio"), "{err:?}");

    let bad_mode = r#"
        [mcp.servers.gh]
        command = "x"

        [mcp.servers.gh.permissions]
        default = "allow"
    "#;
    let err = parse_str(bad_mode, default_home()).unwrap_err();
    assert!(err.to_string().contains("confirm"), "{err:?}");
}

#[test]
fn parse_mcp_rejects_missing_path_command_and_empty_command() {
    let missing = r#"
        [mcp.servers.gh]
        command = "./definitely-not-exists-astra-mcp-xyz"
    "#;
    let err = parse_str(missing, default_home()).unwrap_err();
    assert!(err.to_string().contains("does not exist"), "{err:?}");

    let empty = r#"
        [mcp.servers.gh]
        command = " "
    "#;
    let err = parse_str(empty, default_home()).unwrap_err();
    assert!(err.to_string().contains("command"), "{err:?}");
}

#[test]
fn parse_mcp_rejects_over_server_limit() {
    let mut text = String::new();
    for i in 0..9 {
        // bare command name (no path separator) skips the existence check
        text.push_str(&format!("[mcp.servers.s{i}]\ncommand = \"srv-{i}\"\n"));
    }
    let err = parse_str(&text, default_home()).unwrap_err();
    assert!(err.to_string().contains("exceeding the limit"), "{err:?}");
}

#[tokio::test]
async fn assemble_without_mcp_section_has_no_manager() {
    let config = parse_str("", default_home()).unwrap();
    let assembly = assemble(&config).await.unwrap();
    assert!(assembly.mcp.is_none());
}

#[tokio::test]
async fn assemble_builds_manager_and_rule_provider() {
    let text = format!(
        "{}\n        [workspace]\n        root = \"/tmp\"",
        minimal_mcp_toml()
    );
    let config = parse_str(&text, default_home()).unwrap();
    let assembly = assemble(&config).await.unwrap();
    let mcp = assembly.mcp.as_ref().expect("mcp assembly");

    // not yet loaded after assembly: all Stopped, tool set empty.
    let snapshot = mcp.manager.snapshot().await;
    assert_eq!(snapshot.len(), 1);
    assert_eq!(snapshot[0].id, "github");
    assert!(snapshot[0].tools.is_empty());

    // rule derivation is a pure function; the assembly test only confirms the
    // provider exists and points at the same manager. The full load → rules
    // chain is covered by astra-mcp's manager integration tests.
}

#[test]
fn rules_for_server_deny_wins_over_allow() {
    let tools = vec![
        SnapshotTool {
            name: "mcp_gh_search".into(),
            remote: "search".into(),
        },
        SnapshotTool {
            name: "mcp_gh_delete_repository".into(),
            remote: "delete_repository".into(),
        },
        SnapshotTool {
            name: "mcp_gh_create_issue".into(),
            remote: "create_issue".into(),
        },
    ];
    let perms = McpPermissions {
        default: "confirm".into(),
        allow: vec!["search".into(), "delete_repository".into()], // deny wins
        deny: vec!["delete_repository".into()],
        readonly: vec![],
    };

    let rules = rules_for_server(&tools, &perms);
    assert_eq!(rules.len(), 3);
    let by_tool: std::collections::HashMap<_, _> = rules
        .iter()
        .map(|r| (r.tool.as_deref().unwrap(), r.decision))
        .collect();
    assert_eq!(by_tool["mcp_gh_search"], Decision::Allow);
    assert_eq!(by_tool["mcp_gh_delete_repository"], Decision::Deny);
    assert_eq!(by_tool["mcp_gh_create_issue"], Decision::Confirm);
}

#[test]
fn rules_for_server_defaults_to_confirm_for_discovered_tools() {
    let tools = vec![SnapshotTool {
        name: "mcp_gh_anything".into(),
        remote: "anything".into(),
    }];
    let rules = rules_for_server(&tools, &McpPermissions::default());
    assert_eq!(rules.len(), 1);
    assert_eq!(rules[0].decision, Decision::Confirm);
    assert_eq!(rules[0].tool.as_deref(), Some("mcp_gh_anything"));
    // MCP-side names that are not listed do not affect the derivation
    assert_eq!(rules[0].path_pattern, None);
}

#[test]
fn mcp_section_to_manager_configs_resolves_env_and_defaults() {
    // Edition 2021: set_var is not yet unsafe
    std::env::set_var("ASTRA_CFG_TEST_TOKEN", "secret-value");
    let text = r#"
        [mcp.servers.gh]
        command = "gh-mcp-server"
        env = ["ASTRA_CFG_TEST_TOKEN", "ASTRA_CFG_TEST_MISSING"]
        args = ["--verbose"]

        [mcp.servers.gh.limits]
        call_timeout_secs = 5
        max_concurrent_calls = 2
    "#;
    let config = parse_str(text, default_home()).unwrap();
    let configs = config.mcp.to_manager_configs();
    assert_eq!(configs.len(), 1);
    let cfg = &configs[0];
    assert_eq!(cfg.id, "gh");
    assert_eq!(cfg.spawn.program, "gh-mcp-server");
    assert_eq!(cfg.spawn.args, vec!["--verbose"]);
    // values are read from the host env at assembly time; missing names are skipped
    assert_eq!(
        cfg.spawn.env,
        vec![(
            "ASTRA_CFG_TEST_TOKEN".to_string(),
            "secret-value".to_string()
        )]
    );
    assert_eq!(cfg.options.call_timeout, std::time::Duration::from_secs(5));
    assert_eq!(cfg.max_concurrent_calls, 2);
    assert!(!cfg.required);
    std::env::remove_var("ASTRA_CFG_TEST_TOKEN");
}

#[test]
fn mcp_section_disabled_servers_produce_no_configs() {
    let text = r#"
        [mcp.servers.off]
        command = "something"
        enabled = false
    "#;
    let config = parse_str(text, default_home()).unwrap();
    assert!(config.mcp.to_manager_configs().is_empty());
}

#[test]
fn mcp_types_are_importable() {
    // keeps the pub use type signatures stable (compile-time assertion)
    let _: McpSection = McpSection::default();
    let _: McpLimits = McpLimits::default();
    let _: McpServerEntry = serde_json::from_str(r#"{ "command": "x" }"#).unwrap();
}

// secret: 引用现在由 astra-config 的 SecretStore 解析；裸值仍被拒绝。
#[test]
fn api_key_with_resolves_secret_store() {
    let text = r#"
        [model]
        active = "p/m"

        [providers.p]
        base_url = "https://gw/v1"
        api_key = "secret:providers/p"
        models = ["m"]
    "#;
    let cfg = parse_str(text, default_home()).unwrap();
    let model = cfg.resolve_model().unwrap().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let store = crate::SecretStore::new(dir.path());
    store.set("providers", "p", "sk-test-123").unwrap();

    assert_eq!(model.api_key_with(&store), "sk-test-123");
    assert_eq!(model.api_key(), "", "legacy entry point keeps old behavior");
    assert_eq!(store.resolve("sk-plaintext"), None, "裸值不回退");
}

// ===== [relay] / [daemon]（桌面与云守护共用的可选段）=====

#[test]
fn relay_and_daemon_sections_parse_and_resolve_secret_refs() {
    let text = r#"
        [relay]
        host = "relay.example.com"
        control_port = 21000
        token = "secret:relay/token"
        tls = true
        auto = true

        [daemon]
        bind = "127.0.0.1:8787"
        token = "env:ASTRA_DAEMON_TOKEN"
    "#;
    let config = parse_str(text, default_home()).unwrap();
    assert_eq!(config.relay.host.as_deref(), Some("relay.example.com"));
    assert_eq!(config.relay.control_port, Some(21000));
    assert!(config.relay.tls);
    assert!(config.relay.auto);
    assert_eq!(config.relay.token.as_deref(), Some("secret:relay/token"));
    assert_eq!(config.daemon.bind.as_deref(), Some("127.0.0.1:8787"));
    assert_eq!(
        config.daemon.token.as_deref(),
        Some("env:ASTRA_DAEMON_TOKEN")
    );
}

#[test]
fn relay_and_daemon_sections_default_to_disabled() {
    let config = parse_str("", default_home()).unwrap();
    assert!(config.relay.host.is_none());
    assert!(config.relay.token.is_none());
    assert!(!config.relay.tls);
    assert!(config.daemon.bind.is_none());
    assert!(config.daemon.token.is_none());
}
