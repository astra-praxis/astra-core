//! Checkpoint subcommands: list / create / restore on a
//! persisted thread. Thin host wiring only — all semantics live in the core
//! checkpoint runtime.

use std::io::Write;
use std::sync::Arc;

use anyhow::{bail, Result};
use astra_runtime::checkpoint::{CheckpointKind, WorkspaceCheckpoint};

use crate::{
    args::{Args, CheckpointOp},
    host,
    terminal::Terminal,
    texts,
};

pub async fn execute(
    assembly: astra_config::Assembly,
    args: &Args,
    thread_id: &str,
    op: &CheckpointOp,
    out: &mut impl Write,
    err: &mut impl Write,
) -> Result<()> {
    if assembly.store.is_none() {
        bail!(texts::RESUME_REQUIRES_STORE);
    }
    let Some(checkpoints) = assembly.checkpoint_store.clone() else {
        bail!(texts::CHECKPOINT_REQUIRES_STORE);
    };
    // Model assembly is required by Thread::load even though checkpoint
    // operations never stream from the model.
    let backend = assembly.backend.clone().expect("model presence checked");
    let terminal = Arc::new(Terminal::new());
    let resume = thread_id.to_owned();
    let thread = host::build_thread_for(assembly, args, terminal, backend, Some(&resume)).await?;

    // The git provider only captures state; it never touches user-owned git
    // state (index, branch, HEAD). Without a workspace the thread cursor is
    // still checkpointed and restore simply skips the workspace step.
    let workspace: Option<Arc<dyn WorkspaceCheckpoint>> = thread
        .project_root()
        .map(|_| Arc::new(astra_workspace::GitWorkspaceCheckpointProvider::new()) as _);

    match op {
        CheckpointOp::List => {
            list(&checkpoints, thread_id, out).await?;
        }
        CheckpointOp::Create => {
            let record = thread
                .create_checkpoint(
                    checkpoints.clone(),
                    workspace,
                    CheckpointKind::Manual,
                    None,
                    None,
                )
                .await?;
            writeln!(
                err,
                "{}: {} (seq {}, {})",
                texts::CHECKPOINT_MARKED,
                texts::safe(&record.id),
                record.thread_seq,
                record
                    .workspace
                    .as_ref()
                    .map_or_else(|| texts::WORKSPACE_NONE.to_owned(), workspace_label,),
            )?;
            writeln!(out, "{}", record.id)?;
        }
        CheckpointOp::Restore { checkpoint_id } => {
            let report = thread
                .restore_checkpoint(checkpoints.clone(), checkpoint_id, workspace, None)
                .await?;
            writeln!(
                err,
                "{}: {} ({} {}, {} {})",
                texts::CHECKPOINT_RESTORED,
                texts::safe(&report.checkpoint_id),
                texts::THREAD_SEQ_LABEL,
                report.thread_seq,
                texts::WORKSPACE_LABEL,
                if report.workspace_restored {
                    texts::WORKSPACE_RESTORED
                } else {
                    texts::WORKSPACE_SKIPPED
                },
            )?;
            for entry in &report.artifact_report {
                writeln!(
                    err,
                    "{}: {} v{} ({:?})",
                    texts::ARTIFACT,
                    texts::safe(&entry.artifact_key),
                    entry.snapshot_version,
                    entry.status,
                )?;
            }
            writeln!(out, "{}", report.checkpoint_id)?;
        }
    }
    Ok(())
}

async fn list(
    checkpoints: &Arc<dyn astra_runtime::checkpoint::CheckpointStore>,
    thread_id: &str,
    out: &mut impl Write,
) -> Result<()> {
    let records = checkpoints.list(&thread_id.to_owned()).await?;
    if records.is_empty() {
        writeln!(out, "{}", texts::NO_CHECKPOINTS)?;
        return Ok(());
    }
    for record in records {
        writeln!(
            out,
            "{}\t{}\t{:?}\t{}\t{}",
            record.id,
            record.created_at,
            record.state,
            record.thread_seq,
            record
                .workspace
                .as_ref()
                .map_or_else(|| texts::WORKSPACE_NONE.to_owned(), workspace_label,),
        )?;
    }
    Ok(())
}

/// Short human label for a workspace snapshot handle (CLI display only).
fn workspace_label(snapshot: &astra_runtime::checkpoint::WorkspaceSnapshot) -> String {
    match snapshot {
        astra_runtime::checkpoint::WorkspaceSnapshot::Git { commit, .. } => {
            let short: String = commit.chars().take(8).collect();
            format!("git {short}")
        }
    }
}
