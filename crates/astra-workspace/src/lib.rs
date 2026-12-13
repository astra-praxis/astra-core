//! # astra-workspace
//!
//! Workspace snapshot providers for the Astra checkpoint runtime.
//!
//! The [`astra_runtime::checkpoint::WorkspaceCheckpoint`] trait lives in
//! `astra-core`; this crate hosts concrete providers (git today, S3 /
//! local / container later). The frozen boundary every provider must
//! respect:
//!
//! - The workspace snapshot is the **single content authority** for paths
//!   inside `project_root`: restore may overwrite any file under the root,
//!   and no other component may double-write those paths.
//! - User-owned git state is read-only, forever: the user's index, branch
//!   refs, HEAD and stash are never modified. Capture works through a
//!   temp index (`GIT_INDEX_FILE`) and produces **detached** commits that
//!   live on no branch.
//! - Capture failure must not block checkpoint creation  —
//!   callers translate errors into `workspace = None`; the provider
//!   itself surfaces every failure as a typed [`astra_error::Error`].

use std::path::Path;

use astra_error::{Error, Result};
use astra_runtime::checkpoint::{WorkspaceCheckpoint, WorkspaceSnapshot};
use async_trait::async_trait;

mod git;

/// Provider-side schema anchor of the `WorkspaceSnapshot::Git` format.
/// Bump only with a migration story for stored rows.
pub const SNAPSHOT_VERSION: u32 = 1;

/// Git-backed workspace snapshot provider.
///
/// Capture builds a commit **off-branch**: a temp index seeded from HEAD
/// (never the user's index) receives tracked modifications plus a curated
/// selection of untracked files, then `write-tree` + `commit-tree` produce
/// a detached commit. Restore applies `git restore --source {sha}
/// --worktree` against the *passed* root.
///
/// Known v1 limitations:
/// restore does **not** delete agent-created untracked files (`git clean -d`
/// would also destroy deliberately excluded large/binary files) and does
/// **not** restore the index.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct GitWorkspaceCheckpointProvider;

impl GitWorkspaceCheckpointProvider {
    pub fn new() -> Self {
        Self
    }
}

#[async_trait]
impl WorkspaceCheckpoint for GitWorkspaceCheckpointProvider {
    async fn capture(&self, root: &Path) -> Result<WorkspaceSnapshot> {
        let commit = git::capture(root).await?;
        tracing::debug!(commit = %commit, root = %root.display(), "workspace snapshot captured");
        Ok(WorkspaceSnapshot::Git {
            version: SNAPSHOT_VERSION,
            commit,
            root: root.to_string_lossy().into_owned(),
        })
    }

    async fn restore(&self, root: &Path, snapshot: &WorkspaceSnapshot) -> Result<()> {
        let WorkspaceSnapshot::Git {
            version, commit, ..
        } = snapshot;
        if *version != SNAPSHOT_VERSION {
            return Err(Error::Other(format!(
                "unsupported workspace snapshot version: {version}"
            )));
        }
        // The snapshot's stored `root` is informational; the host may have
        // relocated the project, so the PASSED root drives every command.
        git::restore(root, commit).await?;
        tracing::debug!(commit = %commit, root = %root.display(), "workspace snapshot restored");
        Ok(())
    }

    // diff_summary: v1 default (unsupported) is inherited from the trait —
    // spec keeps it a no-op until the "restore changed-state" UX lands.
}
