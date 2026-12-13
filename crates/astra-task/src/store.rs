//! TaskStore abstraction.
//!
//! Persistence is a write-through of the manager's record snapshots; the
//! trait is deliberately tiny (`save` / `load_all`) — richer history queries
//! stay with the host's own SQL. Only [`crate::TaskManager`] writes; backends
//! never touch the store (D2/D5).
//!
//! On restart the manager loads everything, marks non-terminal records
//! `Failed` (the runtime restarted; cross-restart resumption is not
//! guaranteed) and keeps terminal results retrievable. The live in-memory set
//! is bounded to the newest `max_tasks` records (D7); older history remains
//! queryable in the store itself.

use crate::manager::TaskRecord;
use astra_error::Result;
use async_trait::async_trait;

#[async_trait]
pub trait TaskStore: Send + Sync {
    /// Upsert one record snapshot (keyed by task id).
    async fn save(&self, record: &TaskRecord) -> Result<()>;

    /// All persisted records, oldest first (`created_at` order).
    async fn load_all(&self) -> Result<Vec<TaskRecord>>;
}
