use std::{
    sync::{Arc, Mutex},
    time::Duration,
};

use astra_config::{AstraConfig, StorageKind};
use astra_model::{Delta, DeltaStream, ModelBackend, ModelCapability, ModelRequest};
use clap::Parser;

use crate::{
    args::{Args, CheckpointOp},
    checkpoints, host,
    output::{self, Outcome},
    terminal::Terminal,
    texts,
};

#[derive(Default)]
struct Fake {
    requests: Mutex<Vec<ModelRequest>>,
    pending: bool,
}

#[async_trait::async_trait]
impl ModelBackend for Fake {
    async fn stream_completion(&self, request: ModelRequest) -> astra_error::Result<DeltaStream> {
        self.requests
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(request);
        if self.pending {
            return Ok(Box::pin(futures::stream::pending()));
        }
        Ok(Box::pin(futures::stream::iter([
            Ok(Delta::Text {
                text: "fake answer".into(),
            }),
            Ok(Delta::TurnEnd),
        ])))
    }

    fn capabilities(&self) -> ModelCapability {
        ModelCapability {
            tool_call: true,
            ..ModelCapability::default()
        }
    }
}

async fn run(thread: &astra_runtime::thread::Thread, prompt: &str) -> Vec<u8> {
    let mut out = Vec::new();
    let outcome = tokio::time::timeout(
        Duration::from_secs(5),
        output::turn(
            thread,
            prompt.into(),
            &mut out,
            &mut Vec::new(),
            std::future::pending(),
            Duration::from_secs(1),
        ),
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(outcome, Outcome::Completed);
    out
}

#[tokio::test]
async fn fake_backend_runs_and_restores_sqlite_history() {
    let dir = tempfile::tempdir().unwrap();
    let mut config = AstraConfig::default();
    config.storage.type_ = StorageKind::Sqlite;
    config.storage.path = Some(dir.path().join("threads.db"));
    let assembly = astra_config::assemble(&config).await.unwrap();
    let args = Args::try_parse_from([
        "astra",
        "chat",
        "--thinking",
        "on",
        "--thinking-effort",
        "high",
    ])
    .unwrap();
    let backend = Arc::new(Fake::default());
    let thread = host::build_thread(
        assembly.clone(),
        &args,
        Arc::new(Terminal::new()),
        backend.clone(),
    )
    .await
    .unwrap();
    assert_eq!(run(&thread, "first").await, b"fake answer\n");
    let id = thread.thread_id().unwrap().clone();
    let args =
        Args::try_parse_from(["astra", "chat", "--thread", &id, "--thinking", "off"]).unwrap();
    let restored = host::build_thread(assembly, &args, Arc::new(Terminal::new()), backend.clone())
        .await
        .unwrap();
    assert_eq!(restored.thinking(), (Some(false), Some("high".into())));
    assert!(restored.history_len() >= 2);
    run(&restored, "second").await;
    let requests = backend
        .requests
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    assert!(requests[1].messages.len() > requests[0].messages.len());
    assert_eq!(requests[1].thinking.enabled, Some(false));
}

#[tokio::test]
async fn memory_resume_is_rejected() {
    let assembly = astra_config::assemble(&AstraConfig::default())
        .await
        .unwrap();
    let args = Args::try_parse_from(["astra", "chat", "--thread", "missing"]).unwrap();
    assert!(host::build_thread(
        assembly,
        &args,
        Arc::new(Terminal::new()),
        Arc::new(Fake::default())
    )
    .await
    .is_err());
}

#[tokio::test]
async fn interrupt_cancels_and_drains_pending_backend() {
    let assembly = astra_config::assemble(&AstraConfig::default())
        .await
        .unwrap();
    let args = Args::try_parse_from(["astra", "run", "test"]).unwrap();
    let backend = Arc::new(Fake {
        pending: true,
        ..Fake::default()
    });
    let thread = host::build_thread(assembly, &args, Arc::new(Terminal::new()), backend)
        .await
        .unwrap();
    let outcome = tokio::time::timeout(
        Duration::from_secs(3),
        output::turn(
            &thread,
            "test".into(),
            &mut Vec::new(),
            &mut Vec::new(),
            async {
                tokio::time::sleep(Duration::from_millis(30)).await;
                Ok(())
            },
            Duration::from_secs(1),
        ),
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(outcome, Outcome::Cancelled);
}

#[test]
fn config_workspace_override_and_explicit_missing_file() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("config.toml");
    std::fs::write(&path, "[workspace]\nroot = '/nonexistent-astra-cli-test'\n").unwrap();
    let args = Args::try_parse_from([
        "astra",
        "--config",
        path.to_str().unwrap(),
        "--workspace",
        dir.path().to_str().unwrap(),
        "run",
        "test",
    ])
    .unwrap();
    assert_eq!(
        host::load_config(&args).unwrap().workspace.unwrap().root,
        dir.path().canonicalize().unwrap()
    );
    std::fs::remove_file(path).unwrap();
    assert!(host::load_config(&args).is_err());
}

#[tokio::test]
async fn checkpoint_create_list_restore_rewinds_history() {
    let dir = tempfile::tempdir().unwrap();
    let mut config = AstraConfig::default();
    config.storage.type_ = StorageKind::Sqlite;
    config.storage.path = Some(dir.path().join("threads.db"));
    let assembly = astra_config::assemble(&config).await.unwrap();
    assert!(assembly.checkpoint_store.is_some());
    let backend = Arc::new(Fake::default());
    // Checkpoint operations assemble their own Thread from the Assembly; the
    // fake backend must live inside it (the real binary bails earlier when
    // no [model] section is configured).
    let op_assembly = astra_config::Assembly {
        backend: Some(backend.clone()),
        ..assembly.clone()
    };

    // First turn, then mark a manual checkpoint node.
    let args = Args::try_parse_from(["astra", "chat"]).unwrap();
    let thread = host::build_thread(
        assembly.clone(),
        &args,
        Arc::new(Terminal::new()),
        backend.clone(),
    )
    .await
    .unwrap();
    run(&thread, "first").await;
    let id = thread.thread_id().unwrap().clone();
    let mut err = Vec::new();
    checkpoints::execute(
        op_assembly.clone(),
        &args,
        &id,
        &CheckpointOp::Create,
        &mut Vec::new(),
        &mut err,
    )
    .await
    .unwrap();
    assert!(String::from_utf8(err)
        .unwrap()
        .contains("Checkpoint created"));

    // Second turn grows the history, then restore rewinds it.
    run(&thread, "second").await;
    let grown = thread.history_len();
    let checkpoints = assembly.checkpoint_store.clone().unwrap();
    let records = checkpoints.list(&id).await.unwrap();
    assert_eq!(records.len(), 1);
    assert_eq!(
        records[0].state,
        astra_runtime::checkpoint::CheckpointState::Created
    );

    let mut out = Vec::new();
    checkpoints::execute(
        op_assembly,
        &args,
        &id,
        &CheckpointOp::Restore {
            checkpoint_id: records[0].id.clone(),
        },
        &mut out,
        &mut Vec::new(),
    )
    .await
    .unwrap();
    let mut expected = records[0].id.as_bytes().to_vec();
    expected.push(b'\n');
    assert_eq!(out, expected);

    // Restore ran on a freshly loaded thread instance inside execute; the
    // rewind is durable — a new load must see the shrunken history.
    let resumed = host::build_thread_for(
        assembly.clone(),
        &args,
        Arc::new(Terminal::new()),
        backend,
        Some(&id),
    )
    .await
    .unwrap();
    assert!(resumed.history_len() < grown);
}

#[tokio::test]
async fn checkpoint_ops_require_sqlite_store() {
    let assembly = astra_config::assemble(&AstraConfig::default())
        .await
        .unwrap();
    let args = Args::try_parse_from(["astra", "checkpoint", "--thread", "t1", "list"]).unwrap();
    let error = checkpoints::execute(
        assembly,
        &args,
        "t1",
        &CheckpointOp::List,
        &mut Vec::new(),
        &mut Vec::new(),
    )
    .await
    .unwrap_err();
    assert_eq!(error.to_string(), crate::texts::RESUME_REQUIRES_STORE);
}

// ===== MCP wiring =====

fn mcp_config(id: &str, command: &str, required: bool) -> AstraConfig {
    let mut config = AstraConfig::default();
    // Hand-built (bypasses TOML): matches the structure parse_str produces
    let entry = astra_config::McpServerEntry {
        enabled: true,
        transport: "stdio".into(),
        command: command.into(),
        args: vec![],
        env: vec![],
        required,
        limits: astra_config::McpLimits::default(),
        permissions: astra_config::McpPermissions::default(),
    };
    config.mcp.servers.insert(id.to_string(), entry);
    config
}

#[tokio::test]
async fn optional_mcp_failure_degrades_and_thread_builds() {
    // Command guaranteed to fail to spawn (bare name resolved via PATH;
    // validation does not intercept it)
    let config = mcp_config("ghost", "/nonexistent/astra-mcp-ghost-cmd", false);
    let assembly = astra_config::assemble(&config).await.unwrap();
    assert!(assembly.mcp.is_some());
    let args = Args::try_parse_from(["astra", "run", "hello"]).unwrap();
    // required=false: load failure degrades and the thread still builds
    let thread = host::build_thread(
        assembly,
        &args,
        Arc::new(Terminal::new()),
        Arc::new(Fake::default()),
    )
    .await
    .unwrap();
    assert_eq!(run(&thread, "hello").await, b"fake answer\n");
}

#[tokio::test]
async fn required_mcp_failure_blocks_thread_build() {
    let config = mcp_config("vital", "/nonexistent/astra-mcp-vital-cmd", true);
    let assembly = astra_config::assemble(&config).await.unwrap();
    let args = Args::try_parse_from(["astra", "run", "hello"]).unwrap();
    let err = host::build_thread(
        assembly,
        &args,
        Arc::new(Terminal::new()),
        Arc::new(Fake::default()),
    )
    .await;
    let err = match err {
        Ok(_) => panic!("required mcp failure must block thread build"),
        Err(err) => err,
    };
    assert!(
        err.to_string().contains(texts::MCP_REQUIRED_FAILED),
        "{err:#}"
    );
}

#[tokio::test]
async fn checkpoint_command_skips_mcp_load() {
    // checkpoint subcommands never invoke tools: no spawn, and required
    // failures do not block
    let dir = tempfile::tempdir().unwrap();
    let mut config = mcp_config("ghost", "/nonexistent/astra-mcp-ghost-cmd", true);
    config.storage.type_ = StorageKind::Sqlite;
    config.storage.path = Some(dir.path().join("threads.db"));

    // Build a real thread with a non-MCP config first, so the checkpoint
    // path can load it
    let mut bare = config.clone();
    bare.mcp.servers.clear();
    let bare_assembly = astra_config::assemble(&bare).await.unwrap();
    let backend = Arc::new(Fake::default());
    let terminal = Arc::new(Terminal::new());
    let chat_args = Args::try_parse_from(["astra", "chat"]).unwrap();
    let thread = host::build_thread(bare_assembly, &chat_args, terminal.clone(), backend.clone())
        .await
        .unwrap();
    let thread_id = thread.thread_id().unwrap().clone();
    drop(thread);

    // required=true MCP points at a nonexistent command; the checkpoint path
    // must skip loading
    let assembly = astra_config::assemble(&config).await.unwrap();
    let args =
        Args::try_parse_from(["astra", "checkpoint", "--thread", &thread_id, "list"]).unwrap();
    let restored = host::build_thread_for(assembly, &args, terminal, backend, Some(&thread_id))
        .await
        .unwrap();
    assert_eq!(restored.thread_id().unwrap().as_str(), thread_id);
}
