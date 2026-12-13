//! # astra-store-sqlite
//!
//! SQLite implementation of the `ThreadStore` trait.
//!
//! Boundary invariants:
//! - Persistence only: save / query / restore. No scheduling, skills,
//!   permissions, tools, or events.
//! - `message` is stored as the full `ChatMessage` JSON — the persisted shape
//!   always equals the model request shape, zero semantic conversion.
//! - Semantic conventions (NotFound on missing thread for append/messages/
//!   update, idempotent delete, updated_at refresh, list ordering) mirror
//!   `InMemoryThreadStore` and are enforced by the shared trait suite.
//!
//! Schema lives in `migrations/` (embedded via `sqlx::migrate!`); queries are
//! runtime queries (no compile-time macros) so builds need no DATABASE_URL.

use std::path::Path;
use std::str::FromStr;
use std::sync::Arc;

use async_trait::async_trait;
use sqlx::sqlite::{SqliteConnectOptions, SqliteJournalMode, SqlitePoolOptions};
use sqlx::SqlitePool;

use astra_error::{Error, Result};
use astra_model::ChatMessage;
use astra_runtime::thread_store::{
    generate_thread_id, unix_millis_now, MessageRecord, ThreadId, ThreadQuery, ThreadRecord,
    ThreadStore,
};

const MIGRATOR: sqlx::migrate::Migrator = sqlx::migrate!("./migrations");

fn storage(e: impl std::fmt::Display) -> Error {
    Error::Storage(e.to_string())
}

fn ser(e: serde_json::Error) -> Error {
    Error::Storage(format!("json: {e}"))
}

/// SQLite-backed `ThreadStore`. Cheap to clone via `Arc`; one pool serves the
/// whole process (WAL mode: concurrent readers, single writer).
#[derive(Clone)]
pub struct SqliteThreadStore {
    pool: SqlitePool,
}

impl SqliteThreadStore {
    /// Open (and migrate) a database file. Parent directories must exist;
    /// the file is created when missing.
    pub async fn open(path: &Path) -> Result<Self> {
        let url = format!("sqlite:{}", path.display());
        let options = SqliteConnectOptions::from_str(&url)
            .map_err(storage)?
            .create_if_missing(true)
            .journal_mode(SqliteJournalMode::Wal)
            .foreign_keys(true);
        Self::connect_with(options).await
    }

    /// Open an in-memory database (single connection: separate connections
    /// would see separate `:memory:` databases).
    pub async fn open_in_memory() -> Result<Self> {
        let options = SqliteConnectOptions::from_str("sqlite::memory:")
            .map_err(storage)?
            .foreign_keys(true);
        Self::connect_with(options).await
    }

    async fn connect_with(options: SqliteConnectOptions) -> Result<Self> {
        let pool = SqlitePoolOptions::new()
            .max_connections(4)
            .connect_with(options)
            .await
            .map_err(storage)?;
        MIGRATOR.run(&pool).await.map_err(storage)?;
        tracing::debug!("sqlite thread store ready");
        Ok(Self { pool })
    }

    // Reserve the writer before reading: a deferred WAL snapshot cannot always
    // upgrade to a writer (SQLITE_BUSY / SQLITE_BUSY_SNAPSHOT). Keep this managed
    // by sqlx so errors and cancellation roll back before connection reuse.
    async fn begin_write(&self) -> Result<sqlx::Transaction<'static, sqlx::Sqlite>> {
        self.pool
            .begin_with("BEGIN IMMEDIATE")
            .await
            .map_err(storage)
    }

    /// Close the pool (release file locks; tests flush WAL before delete).
    pub async fn close(&self) {
        self.pool.close().await;
    }

    /// Test-only accessor for direct schema assertions (FK cascade check).
    #[doc(hidden)]
    pub fn pool(&self) -> &SqlitePool {
        &self.pool
    }
}

impl std::fmt::Debug for SqliteThreadStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SqliteThreadStore").finish_non_exhaustive()
    }
}

fn row_to_record(
    id: String,
    title: String,
    created_at: i64,
    updated_at: i64,
    metadata: String,
    thinking_enabled: Option<i64>,
    thinking_effort: Option<String>,
) -> Result<ThreadRecord> {
    Ok(ThreadRecord {
        id,
        title,
        created_at: created_at as u64,
        updated_at: updated_at as u64,
        metadata: serde_json::from_str(&metadata).map_err(ser)?,
        thinking_enabled: thinking_enabled.map(|v| v != 0),
        thinking_effort,
    })
}

#[async_trait]
impl ThreadStore for SqliteThreadStore {
    async fn create(&self, mut record: ThreadRecord) -> Result<ThreadRecord> {
        if record.id.is_empty() {
            record.id = generate_thread_id();
        }
        let now = unix_millis_now() as i64;
        let metadata = serde_json::to_string(&record.metadata).map_err(ser)?;
        let result = sqlx::query(
            "INSERT INTO threads (id, title, created_at, updated_at, metadata, thinking_enabled, thinking_effort) \
             VALUES (?, ?, ?, ?, ?, ?, ?)",
        )
        .bind(&record.id)
        .bind(&record.title)
        .bind(now)
        .bind(now)
        .bind(&metadata)
        .bind(record.thinking_enabled.map(|v| v as i64))
        .bind(&record.thinking_effort)
        .execute(&self.pool)
        .await;
        match result {
            // UNIQUE violation on a host-supplied id → duplicate create.
            Err(e) => Err(storage(e)),
            Ok(_) => {
                record.created_at = now as u64;
                record.updated_at = now as u64;
                Ok(record)
            }
        }
    }

    async fn get(&self, id: &ThreadId) -> Result<Option<ThreadRecord>> {
        let row = sqlx::query_as::<_, (String, String, i64, i64, String, Option<i64>, Option<String>)>(
            "SELECT id, title, created_at, updated_at, metadata, thinking_enabled, thinking_effort \
             FROM threads WHERE id = ?",
        )
        .bind(id)
        .fetch_optional(&self.pool)
        .await
        .map_err(storage)?;
        row.map(|(id, title, c, u, m, te, tf)| row_to_record(id, title, c, u, m, te, tf))
            .transpose()
    }

    async fn update(&self, record: ThreadRecord) -> Result<()> {
        let mut tx = self.begin_write().await?;
        let exists: Option<i64> = sqlx::query_scalar("SELECT 1 FROM threads WHERE id = ?")
            .bind(&record.id)
            .fetch_optional(&mut *tx)
            .await
            .map_err(storage)?;
        if exists.is_none() {
            return Err(Error::NotFound(format!("thread: {}", record.id)));
        }
        let metadata = serde_json::to_string(&record.metadata).map_err(ser)?;
        sqlx::query(
            "UPDATE threads SET title = ?, metadata = ?, thinking_enabled = ?, thinking_effort = ?, updated_at = ? WHERE id = ?",
        )
        .bind(&record.title)
        .bind(&metadata)
        .bind(record.thinking_enabled.map(|v| v as i64))
        .bind(&record.thinking_effort)
        .bind(unix_millis_now() as i64)
        .bind(&record.id)
        .execute(&mut *tx)
        .await
        .map_err(storage)?;
        tx.commit().await.map_err(storage)
    }

    async fn append_message(
        &self,
        thread_id: &ThreadId,
        message: ChatMessage,
    ) -> Result<MessageRecord> {
        let message_json = serde_json::to_string(&message).map_err(ser)?;
        let mut tx = self.begin_write().await?;

        let exists: Option<i64> = sqlx::query_scalar("SELECT 1 FROM threads WHERE id = ?")
            .bind(thread_id)
            .fetch_optional(&mut *tx)
            .await
            .map_err(storage)?;
        if exists.is_none() {
            return Err(Error::NotFound(format!("thread: {thread_id}")));
        }

        // Monotonic seq from the explicit high-water mark (threads.last_seq):
        // physical rewind deletes rows, so MAX(seq) would reuse seq.
        // The immediate transaction serializes allocation across connections;
        // UNIQUE(thread_id, seq) remains a defensive constraint.
        let last_seq: i64 = sqlx::query_scalar("SELECT last_seq FROM threads WHERE id = ?")
            .bind(thread_id)
            .fetch_one(&mut *tx)
            .await
            .map_err(storage)?;
        let seq = last_seq as u64 + 1;
        let id = format!("msg_{thread_id}_{seq}");
        let created_at = unix_millis_now() as i64;

        sqlx::query(
            "INSERT INTO messages (seq, thread_id, id, message, created_at) \
             VALUES (?, ?, ?, ?, ?)",
        )
        .bind(seq as i64)
        .bind(thread_id)
        .bind(&id)
        .bind(&message_json)
        .bind(created_at)
        .execute(&mut *tx)
        .await
        .map_err(storage)?;

        sqlx::query("UPDATE threads SET last_seq = ?, updated_at = ? WHERE id = ?")
            .bind(seq as i64)
            .bind(created_at)
            .bind(thread_id)
            .execute(&mut *tx)
            .await
            .map_err(storage)?;

        tx.commit().await.map_err(storage)?;

        Ok(MessageRecord {
            seq,
            id,
            thread_id: thread_id.clone(),
            message,
            created_at: created_at as u64,
        })
    }

    async fn messages(&self, thread_id: &ThreadId) -> Result<Vec<MessageRecord>> {
        let mut tx = self.pool.begin().await.map_err(storage)?;
        let exists: Option<i64> = sqlx::query_scalar("SELECT 1 FROM threads WHERE id = ?")
            .bind(thread_id)
            .fetch_optional(&mut *tx)
            .await
            .map_err(storage)?;
        if exists.is_none() {
            return Err(Error::NotFound(format!("thread: {thread_id}")));
        }
        let rows = sqlx::query_as::<_, (i64, String, String, i64)>(
            "SELECT seq, id, message, created_at FROM messages WHERE thread_id = ? \
             ORDER BY seq ASC",
        )
        .bind(thread_id)
        .fetch_all(&mut *tx)
        .await
        .map_err(storage)?;
        tx.commit().await.map_err(storage)?;

        rows.into_iter()
            .map(|(seq, id, message, created_at)| {
                Ok(MessageRecord {
                    seq: seq as u64,
                    id,
                    thread_id: thread_id.clone(),
                    message: serde_json::from_str(&message).map_err(ser)?,
                    created_at: created_at as u64,
                })
            })
            .collect()
    }

    async fn rewind_messages_to(&self, thread_id: &ThreadId, seq: u64) -> Result<()> {
        let mut tx = self.begin_write().await?;
        let exists: Option<i64> = sqlx::query_scalar("SELECT 1 FROM threads WHERE id = ?")
            .bind(thread_id)
            .fetch_optional(&mut *tx)
            .await
            .map_err(storage)?;
        if exists.is_none() {
            return Err(Error::NotFound(format!("thread: {thread_id}")));
        }
        // Cursor row must exist (seq = 0 = empty thread is always legal);
        // physical rewind means a stale cursor is NotFound.
        if seq != 0 {
            let cursor: Option<i64> =
                sqlx::query_scalar("SELECT 1 FROM messages WHERE thread_id = ? AND seq = ?")
                    .bind(thread_id)
                    .bind(seq as i64)
                    .fetch_optional(&mut *tx)
                    .await
                    .map_err(storage)?;
            if cursor.is_none() {
                return Err(Error::NotFound(format!(
                    "message seq {seq} in thread {thread_id}"
                )));
            }
        }
        // Physical delete: threads.last_seq keeps the high-water mark, so the
        // next append never reuses a rewound seq.
        sqlx::query("DELETE FROM messages WHERE thread_id = ? AND seq > ?")
            .bind(thread_id)
            .bind(seq as i64)
            .execute(&mut *tx)
            .await
            .map_err(storage)?;
        tx.commit().await.map_err(storage)
    }

    async fn delete(&self, id: &ThreadId) -> Result<()> {
        // Idempotent by contract: FK ON DELETE CASCADE removes the messages.
        sqlx::query("DELETE FROM threads WHERE id = ?")
            .bind(id)
            .execute(&self.pool)
            .await
            .map_err(storage)?;
        Ok(())
    }

    async fn list(&self, query: ThreadQuery) -> Result<Vec<ThreadRecord>> {
        // keyword via instr (not LIKE) to avoid wildcard escaping issues;
        // semantics = case-insensitive substring, matching MemoryStore.
        let rows = match &query.keyword {
            Some(kw) => {
                let pattern = kw.to_lowercase();
                sqlx::query_as::<_, (String, String, i64, i64, String, Option<i64>, Option<String>)>(
                    "SELECT id, title, created_at, updated_at, metadata, thinking_enabled, thinking_effort FROM threads \
                     WHERE instr(lower(title), lower(?)) > 0 \
                     ORDER BY updated_at DESC, id ASC LIMIT ?",
                )
                .bind(pattern)
                .bind(query.limit.map(i64::from).unwrap_or(-1))
                .fetch_all(&self.pool)
                .await
                .map_err(storage)?
            }
            None => sqlx::query_as::<_, (String, String, i64, i64, String, Option<i64>, Option<String>)>(
                "SELECT id, title, created_at, updated_at, metadata, thinking_enabled, thinking_effort FROM threads \
                     ORDER BY updated_at DESC, id ASC LIMIT ?",
            )
            .bind(query.limit.map(i64::from).unwrap_or(-1))
            .fetch_all(&self.pool)
            .await
            .map_err(storage)?,
        };
        rows.into_iter()
            .map(|(id, title, c, u, m, te, tf)| row_to_record(id, title, c, u, m, te, tf))
            .collect()
    }
}

/// Re-export for hosts wiring `Arc<dyn ThreadStore>`.
pub fn shared(store: SqliteThreadStore) -> Arc<dyn ThreadStore> {
    Arc::new(store)
}

mod artifact_store;
mod checkpoint_store;
mod task_store;

pub use artifact_store::{shared as shared_artifact_registry, SqliteArtifactRegistry};
pub use checkpoint_store::{shared as shared_checkpoint_store, SqliteCheckpointStore};
pub use task_store::{shared as shared_task_store, SqliteTaskStore};

#[cfg(test)]
mod tests;
