//! Host-level permission precheck.
//!
//! The precheck runs **after** the hardcoded security veto and **before** the
//! rule table / `ToolPolicy` fallback. It exists so hosts can auto-allow
//! repeatable, already-approved operations (session-scoped allowlists,
//! strictly read-only shell commands) without emitting a `PermissionRequested`
//! card first and then immediately resolving it.
//!
//! Safety rule: a precheck can only return `Allow` or `Deny`. The hardcoded
//! veto always wins, and `Confirm` is not accepted here (it falls through to
//! the normal rule chain).

use std::path::Path;
use std::sync::Arc;

use async_trait::async_trait;
use serde_json::Value;

use astra_events::Decision;

#[async_trait]
pub trait PermissionPrecheck: Send + Sync {
    /// `Some(Allow | Deny)` decides immediately; `None` falls through to the
    /// normal rule table and `ToolPolicy` default.
    async fn precheck(
        &self,
        tool_name: &str,
        arguments: &Value,
        project_root: Option<&Path>,
    ) -> Option<Decision>;
}

/// Runs several prechecks in order and returns the first decisive answer
/// (`Allow` or `Deny`). Later steps only see the request when every earlier
/// step fell through with `None`.
///
/// This is the host-side composition point for session allowlists followed by
/// the strictly read-only shell whitelist: both only ever narrow, so the first
/// decisive answer is also the safest one (the hardcoded security veto still
/// runs before any precheck in `run.rs`).
#[derive(Default)]
pub struct CompositePrecheck {
    steps: Vec<Arc<dyn PermissionPrecheck>>,
}

impl CompositePrecheck {
    pub fn new(steps: Vec<Arc<dyn PermissionPrecheck>>) -> Self {
        Self { steps }
    }

    pub fn push(mut self, step: Arc<dyn PermissionPrecheck>) -> Self {
        self.steps.push(step);
        self
    }

    pub fn is_empty(&self) -> bool {
        self.steps.is_empty()
    }
}

#[async_trait]
impl PermissionPrecheck for CompositePrecheck {
    async fn precheck(
        &self,
        tool_name: &str,
        arguments: &Value,
        project_root: Option<&Path>,
    ) -> Option<Decision> {
        for step in &self.steps {
            if let Some(decision) = step.precheck(tool_name, arguments, project_root).await {
                return Some(decision);
            }
        }
        None
    }
}
