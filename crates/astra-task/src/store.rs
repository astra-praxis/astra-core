//! TaskStore abstraction.
//!
//! Persistence is a write-through of the manager's record snapshots; the
//! trait is deliberately tiny (`save` / `get` / `load_all`, plus an optional
//! bounded `load_for_restore` override for SQLite). Only [`crate::TaskManager`]
//! writes; backends never touch the store (D2/D5).
//!
//! On restart the manager advances its numeric counter past all historical
//! task IDs, marks every non-terminal record `Failed` (except
//! `SubmissionUnknown`, which is preserved in the active set), and caches only
//! the newest `max_terminal_cache` terminal records in memory while older
//! history remains queryable via `get` read-through.

use crate::manager::TaskRecord;
use crate::task::TaskId;
use astra_error::Result;
use async_trait::async_trait;

/// Targeted startup snapshot loaded by [`crate::TaskManager::restore`].
/// Separates three distinct scopes:
/// 1. `max_numeric_id`: maximum numeric suffix across ALL persisted `task_<N>`
///    rows so IDs are never reused;
/// 2. `non_terminal`: ALL persisted non-terminal rows so no interrupted or
///    `SubmissionUnknown` task is ever missed;
/// 3. `recent_terminal`: at most `terminal_limit` newest terminal rows so
///    startup does not pull full historical `result_json` payloads into RAM.
#[derive(Debug, Default)]
pub struct RestoreSnapshot {
    pub max_numeric_id: u64,
    pub non_terminal: Vec<TaskRecord>,
    pub recent_terminal: Vec<TaskRecord>,
}

/// Extract numeric suffix from `task_<N>` identifiers.
pub fn parse_numeric_task_id(id: &TaskId) -> Option<u64> {
    id.0.strip_prefix("task_")
        .and_then(|s| s.parse::<u64>().ok())
}

#[async_trait]
pub trait TaskStore: Send + Sync {
    /// Upsert one record snapshot (keyed by task id).
    async fn save(&self, record: &TaskRecord) -> Result<()>;

    /// Look up one persisted record by task id (`Ok(None)` = absent; `Err(_)`
    /// = storage failure, kept distinct from not-found).
    async fn get(&self, id: &TaskId) -> Result<Option<TaskRecord>>;

    /// All persisted records, oldest first (`created_at` order).
    async fn load_all(&self) -> Result<Vec<TaskRecord>>;

    /// Load the targeted snapshot needed for [`crate::TaskManager::restore`].
    /// Default implementation falls back to [`TaskStore::load_all`]; durable
    /// stores (e.g. SQLite) override this to avoid loading unbounded terminal
    /// payloads into memory during startup.
    async fn load_for_restore(&self, terminal_limit: usize) -> Result<RestoreSnapshot> {
        let records = self.load_all().await?;
        let mut max_numeric_id: u64 = 0;
        let mut non_terminal = Vec::new();
        let mut terminal = Vec::new();
        for rec in records {
            if let Some(n) = parse_numeric_task_id(&rec.task.id) {
                max_numeric_id = max_numeric_id.max(n);
            }
            if rec.task.status.is_terminal() {
                terminal.push(rec);
            } else {
                non_terminal.push(rec);
            }
        }
        terminal.sort_by_key(|r| std::cmp::Reverse(r.task.updated_at_ms));
        terminal.truncate(terminal_limit);
        Ok(RestoreSnapshot {
            max_numeric_id,
            non_terminal,
            recent_terminal: terminal,
        })
    }
}
