//! TaskBackend abstraction.
//!
//! Backends are stateless protocol/execution adapters: all task state lives
//! in the [`crate::TaskManager`]. A backend never writes the store and never
//! emits events (D2/D5) — its entire surface is start/status/result/cancel.
//!
//! v1.1 additions are additive-with-defaults so existing backends (shell,
//! mcp) keep compiling unchanged: [`TaskBackend::start_outcome`] /
//! [`TaskBackend::resolve`] model generation-style ambiguous submissions,
//! and [`TaskBackend::cancel_detailed`] distinguishes confirmed vs requested
//! vs unsupported cancellation.

use crate::task::{Task, TaskHandle, TaskResult, TaskStatus};
use astra_error::{Error, Result};
use async_trait::async_trait;
use serde::{Deserialize, Serialize};

/// Outcome of a start attempt.
#[derive(Debug, Clone)]
pub enum StartOutcome {
    /// The task started; tracking proceeds via the handle.
    Started(TaskHandle),
    /// The submission outcome is unknown (e.g. a network timeout after the
    /// provider may have accepted the request). No handle exists. The task
    /// parks in [`TaskStatus::SubmissionUnknown`] and is resolved through
    /// [`TaskBackend::resolve`] — it must never be collapsed into `Failed`,
    /// because the request may have been accepted and billed.
    SubmissionUnknown {
        /// Why the outcome could not be determined (no secrets).
        reason: String,
    },
}

/// How a cancellation landed.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CancelOutcome {
    /// The provider (or the local execution itself) confirmed the stop; the
    /// task transitions to `Cancelled` locally and nothing bills further.
    Confirmed,
    /// The cancellation was accepted but cannot be confirmed yet. With a
    /// live handle the task moves to `Cancelling` and keeps being tracked
    /// until the provider reports a terminal phase; for ambiguous
    /// submissions (no handle) local tracking stops while the remote task,
    /// if any, may still exist and bill.
    Requested,
    /// The provider cannot cancel this task (e.g. already terminal, or
    /// cancellation unsupported). No local transition happens — the task
    /// keeps running/billing and the caller decides (retry later, or let
    /// it finish and fetch the result).
    Unsupported,
}

/// One execution adapter for a [`crate::task::TaskSource`] family.
#[async_trait]
pub trait TaskBackend: Send + Sync {
    /// Key the manager routes by; must match `TaskSource::backend_kind`.
    fn kind(&self) -> &'static str;

    /// Begin execution. Called once, between `Created` and `Running`.
    /// `Err` here means the task lands in `Failed` — the record is kept
    /// for observability (the caller sees the error, nothing is dropped).
    async fn start(&self, task: &Task) -> Result<TaskHandle>;

    /// Current status as the backend sees it. The manager applies the
    /// frozen transition table to whatever this returns.
    async fn status(&self, handle: &TaskHandle) -> Result<TaskStatus>;

    /// Terminal result. Managers only call this on terminal statuses;
    /// backends may `Err` if the result is gone (e.g. TTL eviction).
    async fn result(&self, handle: &TaskHandle) -> Result<TaskResult>;

    /// Best-effort stop. The manager applies `Cancelled` after this returns;
    /// backends must not block long on cleanup.
    async fn cancel(&self, handle: &TaskHandle) -> Result<()>;

    /// Start with explicit submission semantics. Backends
    /// without ambiguity-aware submission use the default, which defers to
    /// [`TaskBackend::start`]. The manager always calls this instead of
    /// `start`.
    async fn start_outcome(&self, task: &Task) -> Result<StartOutcome> {
        Ok(StartOutcome::Started(self.start(task).await?))
    }

    /// Attempt to resolve an ambiguous submission parked in
    /// [`TaskStatus::SubmissionUnknown`]. Called by the manager's `refresh`:
    ///
    /// - `Ok(Some(handle))` — resolved; normal tracking resumes;
    /// - `Ok(None)` — still unknown (transient provider outage); keep
    ///   waiting, the state stays `SubmissionUnknown`;
    /// - `Err` — definitively failed (the request was rejected or invalid);
    ///   the task lands in `Failed` with the reason cached.
    ///
    /// Resolution must reuse the original client request id (idempotent
    /// query-by-client-id); it must never blindly resubmit.
    async fn resolve(&self, task: &Task) -> Result<Option<TaskHandle>> {
        let _ = task;
        Err(Error::Other(format!(
            "backend '{}' cannot resolve ambiguous submissions",
            self.kind()
        )))
    }

    /// Cancellation with explicit outcome semantics. The
    /// default maps a plain `cancel` ack to [`CancelOutcome::Confirmed`],
    /// preserving the pre-v1.1 behavior of existing backends.
    async fn cancel_detailed(&self, handle: &TaskHandle) -> Result<CancelOutcome> {
        self.cancel(handle).await?;
        Ok(CancelOutcome::Confirmed)
    }
}
