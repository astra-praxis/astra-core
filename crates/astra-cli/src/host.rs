use std::sync::Arc;

use anyhow::{bail, Context, Result};
use astra_config::{Assembly, AstraConfig, WorkspaceSection};
use astra_model::ModelBackend;
use astra_runtime::thread::Thread;
use astra_tools::{ask_tool::AskUserTool, ToolRegistry};

use crate::{
    args::{Args, Command, Thinking},
    terminal::Terminal,
    texts,
};

pub fn load_config(args: &Args) -> Result<AstraConfig> {
    let mut config = match &args.config {
        Some(path) => {
            if !path.is_file() {
                bail!(texts::MISSING_CONFIG);
            }
            load_outcome(astra_config::load_from(path))?
        }
        None => load_outcome(astra_config::load())?,
    };
    if let Some(root) = &args.workspace {
        config.workspace = Some(WorkspaceSection { root: root.clone() });
    }
    if let Some(workspace) = &mut config.workspace {
        workspace.root = workspace
            .root
            .canonicalize()
            .context(texts::INVALID_WORKSPACE)?;
        if !workspace.root.is_dir() {
            bail!(texts::INVALID_WORKSPACE);
        }
    }
    Ok(config)
}

/// 软加载结果 → CLI 语义：告警落日志，硬错误直接失败（CLI 必须拿到正确配置）。
fn load_outcome(outcome: astra_config::LoadOutcome) -> Result<AstraConfig> {
    for warning in &outcome.warnings {
        tracing::warn!("{warning}");
    }
    outcome.into_result().map_err(anyhow::Error::from)
}

pub async fn build_thread(
    assembly: Assembly,
    args: &Args,
    terminal: Arc<Terminal>,
    backend: Arc<dyn ModelBackend>,
) -> Result<Thread> {
    let resume = match &args.command {
        Command::Chat { thread } => thread.as_ref(),
        Command::Checkpoint { thread, .. } => Some(thread),
        Command::Run { .. } => None,
    };
    build_thread_for(assembly, args, terminal, backend, resume).await
}

/// Build a thread for the given args, with an explicit resume target (used by
/// checkpoint operations, which address an existing persisted thread directly).
/// Build the tool registry from the assembly (shared by all host commands).
/// `load_externals` mirrors the checkpoint discipline: external MCP servers
/// are only spawned for commands that can actually invoke tools.
pub async fn build_registry(
    assembly: &Assembly,
    args: &Args,
    terminal: Arc<Terminal>,
) -> Result<(ToolRegistry, Vec<String>)> {
    let load_externals = !matches!(args.command, Command::Checkpoint { .. });
    let mut registry = ToolRegistry::new().register(AskUserTool::new(terminal.clone()));
    // Skill libraries: project `.astra/skills` shadows `<astra_home>/skills`
    // (same layering as desktop and daemon).
    let skill_dirs = astra_tools::skill_tools::layered_dirs(
        assembly.project_root.as_deref(),
        &assembly.astra_home,
    );
    registry = astra_tools::skill_tools::register_dirs(registry, &skill_dirs);
    if let Some(root) = &assembly.project_root {
        // One shared file-state cache: read_file registers content baselines
        // that edit_file / write_file validate against (stale-write protection).
        let file_state = Arc::new(astra_tools::FileStateCache::default());
        // Default TextPack (English); hosts with their own pack pass it here.
        let texts = Arc::new(astra_permission::TextPack::default());
        registry = astra_tools::fs_basic::register_with_cache(
            registry,
            root,
            file_state.clone(),
            texts.clone(),
        );
        registry = astra_tools::fs_tools::register_with_cache(registry, root, file_state, texts);
        registry = astra_tools::shell_tool::register(registry, root);
    }
    // MCP: the host loads external servers into the
    // registry before the Thread exists. Checkpoint subcommands never invoke
    // tools, so they skip the load (no subprocess spawn, no failure surface).
    if let Some(mcp) = &assembly.mcp {
        if load_externals {
            // Session workspace for MCP subprocesses: relative paths inside
            // external servers must resolve against the host's workspace root,
            // not wherever the CLI binary was started (GUI host precedent:
            // desktop registry.rs attaches with_default_cwd at assembly).
            if let Some(root) = &assembly.project_root {
                mcp.manager.set_default_cwd(root);
            }
            let (loaded, report) = mcp.manager.load_and_register(registry).await;
            registry = loaded;
            for failed in &report.failed {
                if failed.required {
                    bail!(
                        "{}: {} ({})",
                        texts::MCP_REQUIRED_FAILED,
                        failed.id,
                        failed.error
                    );
                }
                eprintln!(
                    "{}: {} ({})",
                    texts::MCP_SERVER_FAILED,
                    failed.id,
                    failed.error
                );
            }
            for dropped in &report.dropped_tools {
                eprintln!(
                    "{}: {}/{} ({})",
                    texts::MCP_TOOLS_DROPPED,
                    dropped.server,
                    dropped.tool,
                    dropped.reason
                );
            }
        }
    }
    Ok((registry, Vec::new()))
}

pub async fn build_thread_for(
    assembly: Assembly,
    args: &Args,
    terminal: Arc<Terminal>,
    backend: Arc<dyn ModelBackend>,
    resume: Option<&String>,
) -> Result<Thread> {
    let mut config = assembly.to_thread_config(uuid::Uuid::new_v4().to_string(), "");
    config.thinking_enabled = args.thinking.map(|value| matches!(value, Thinking::On));
    config.thinking_effort = args.thinking_effort.clone();
    let (registry, _external_confirm_tools) =
        build_registry(&assembly, args, terminal.clone()).await?;
    let thread = match (assembly.store, resume) {
        (Some(store), Some(id)) => {
            Thread::load(store, id, config, backend, registry, terminal).await?
        }
        (Some(store), None) => Thread::create(store, config, backend, registry, terminal).await?,
        (None, Some(_)) => bail!(texts::RESUME_REQUIRES_STORE),
        (None, None) => Thread::new(config, backend, registry, terminal),
    };
    if resume.is_some() && (args.thinking.is_some() || args.thinking_effort.is_some()) {
        let (enabled, effort) = thread.thinking();
        thread
            .set_thinking(
                args.thinking
                    .map(|value| matches!(value, Thinking::On))
                    .or(enabled),
                args.thinking_effort.clone().or(effort),
            )
            .await?;
    }
    Ok(thread)
}
