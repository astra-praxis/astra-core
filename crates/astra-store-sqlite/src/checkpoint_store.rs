//! SQLite implementation of the `CheckpointStore` trait.
//!
//! Boundary invariants (mirrors `artifact_store.rs`):
//! - Persistence only: type mapping + SQL. No state-transition judgment, no
//!   restore protocol — the coordinator owns those.
//! - Error mapping mirrors the in-memory store: duplicate create →
//!   `Error::Other`, missing `set_state` target → `Error::NotFound`,
//!   everything else → `Error::Storage`. Missing delete is never an error.
//! - Enum values (`kind`, `state`) roundtrip through
//!   `serde_json::Value::String` so the serde representation is single-sourced.
//! - `workspace` persists as a nullable JSON string carrying its provider tag.
//!
//! Schema lives in `migrations/0006_checkpoints.sql`; no thread FK — the
//! checkpoint store is decoupled from ThreadStore.

use std::path::Path;
use std::str::FromStr;
use std::sync::Arc;

use async_trait::async_trait;
use sqlx::sqlite::{SqliteConnectOptions, SqliteJournalMode, SqlitePoolOptions};
use sqlx::SqlitePool;

use astra_error::{Error, Result};
use astra_runtime::checkpoint::{
    CheckpointArtifactRef, CheckpointId, CheckpointKind, CheckpointRecord, CheckpointState,
    CheckpointStore, WorkspaceSnapshot,
};
use astra_runtime::thread_store::{unix_millis_now, ThreadId, UnixMillis};

const MIGRATOR: sqlx::migrate::Migrator = sqlx::migrate!("./migrations");

fn storage(e: impl std::fmt::Display) -> Error {
    Error::Storage(e.to_string())
}

fn is_unique_violation(e: &sqlx::Error) -> bool {
    matches!(
        e.as_database_error().map(|d| d.kind()),
        Some(sqlx::error::ErrorKind::UniqueViolation)
    )
}

/// SQLite-backed `CheckpointStore`. Cheap to clone via `Arc`; share the same
/// database file with `SqliteThreadStore` / `SqliteArtifactRegistry` so a host
/// can run all stores over one storage location.
#[derive(Clone)]
pub struct SqliteCheckpointStore {
    pool: SqlitePool,
}

impl SqliteCheckpointStore {
    /// Open (and migrate) a database file. Parent directories must exist;
    /// the file is created when missing.
    pub async fn open(path: &Path) -> Result<Self> {
        let url = format!("sqlite:{}", path.display());
        let options = SqliteConnectOptions::from_str(&url)
            .map_err(storage)?
            .create_if_missing(true)
            .journal_mode(SqliteJournalMode::Wal);
        Self::connect_with(options).await
    }

    /// Open an in-memory database (single connection: separate connections
    /// would see separate `:memory:` databases).
    pub async fn open_in_memory() -> Result<Self> {
        let options = SqliteConnectOptions::from_str("sqlite::memory:").map_err(storage)?;
        Self::connect_with(options).await
    }

    async fn connect_with(options: SqliteConnectOptions) -> Result<Self> {
        let pool = SqlitePoolOptions::new()
            .max_connections(4)
            .connect_with(options)
            .await
            .map_err(storage)?;
        MIGRATOR.run(&pool).await.map_err(storage)?;
        tracing::debug!("sqlite checkpoint store ready");
        Ok(Self { pool })
    }

    /// Close the pool (release file locks; tests flush WAL before delete).
    pub async fn close(&self) {
        self.pool.close().await;
    }

    /// Test-only accessor for direct schema assertions.
    #[doc(hidden)]
    pub fn pool(&self) -> &SqlitePool {
        &self.pool
    }
}

impl std::fmt::Debug for SqliteCheckpointStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SqliteCheckpointStore")
            .finish_non_exhaustive()
    }
}

type MainRow = (
    String,         // id
    String,         // thread_id
    String,         // kind
    String,         // state
    Option<String>, // parent_id
    i64,            // thread_seq
    Option<String>, // workspace_json
    Option<String>, // prompt_hash
    i64,            // created_at
    Option<i64>,    // deleted_at
);

const SELECT_COLUMNS: &str = "id, thread_id, kind, state, parent_id, thread_seq, \
     workspace_json, prompt_hash, created_at, deleted_at";

fn enum_to_text<T: serde::Serialize>(value: &T) -> Result<String> {
    match serde_json::to_value(value) {
        Ok(serde_json::Value::String(s)) => Ok(s),
        other => Err(storage(format!("enum encode failed: {other:?}"))),
    }
}

fn workspace_to_json(workspace: &Option<WorkspaceSnapshot>) -> Result<Option<String>> {
    match workspace {
        None => Ok(None),
        Some(snap) => serde_json::to_string(snap)
            .map(Some)
            .map_err(|e| storage(format!("workspace encode failed: {e}"))),
    }
}

fn workspace_from_json(json: Option<String>) -> Result<Option<WorkspaceSnapshot>> {
    match json {
        None => Ok(None),
        Some(s) => serde_json::from_str(&s)
            .map(Some)
            .map_err(|e| storage(format!("workspace decode failed: {e}"))),
    }
}

type ArtifactRow = (
    Option<String>, // record_id
    Option<String>, // artifact_key
    Option<i64>,    // version
    Option<String>, // location
    Option<i64>,    // in_workspace
);

async fn load_artifacts(
    pool: &SqlitePool,
    checkpoint_id: &str,
) -> Result<Vec<CheckpointArtifactRef>> {
    let rows: Vec<ArtifactRow> = sqlx::query_as(
        "SELECT record_id, artifact_key, version, location, in_workspace \
             FROM checkpoint_artifacts WHERE checkpoint_id = ? ORDER BY rowid ASC",
    )
    .bind(checkpoint_id)
    .fetch_all(pool)
    .await
    .map_err(storage)?;
    Ok(rows
        .into_iter()
        .map(
            |(record_id, artifact_key, version, location, in_workspace)| CheckpointArtifactRef {
                record_id: record_id.unwrap_or_default(),
                artifact_key: artifact_key.unwrap_or_default(),
                version: version.unwrap_or(0) as u32,
                location: location.unwrap_or_default(),
                in_workspace: in_workspace.unwrap_or(0) != 0,
            },
        )
        .collect())
}

async fn fetch_record(pool: &SqlitePool, id: &CheckpointId) -> Result<Option<CheckpointRecord>> {
    let row: Option<MainRow> = sqlx::query_as(&format!(
        "SELECT {SELECT_COLUMNS} FROM checkpoints WHERE id = ?"
    ))
    .bind(id)
    .fetch_optional(pool)
    .await
    .map_err(storage)?;
    let Some((
        id,
        thread_id,
        kind,
        state,
        parent_id,
        thread_seq,
        workspace_json,
        prompt_hash,
        created_at,
        deleted_at,
    )) = row
    else {
        return Ok(None);
    };
    let kind: CheckpointKind =
        serde_json::from_value(serde_json::Value::String(kind)).map_err(storage)?;
    let state: CheckpointState =
        serde_json::from_value(serde_json::Value::String(state)).map_err(storage)?;
    let artifacts = load_artifacts(pool, &id).await?;
    Ok(Some(CheckpointRecord {
        id,
        thread_id,
        kind,
        state,
        thread_seq: thread_seq as u64,
        workspace: workspace_from_json(workspace_json)?,
        artifacts,
        parent_id,
        prompt_hash,
        created_at: created_at as UnixMillis,
        deleted_at: deleted_at.map(|t| t as UnixMillis),
    }))
}

#[async_trait]
impl CheckpointStore for SqliteCheckpointStore {
    async fn create(&self, mut record: CheckpointRecord) -> Result<CheckpointRecord> {
        if record.id.is_empty() {
            record.id = astra_runtime::checkpoint::generate_checkpoint_id();
        }
        record.created_at = unix_millis_now();
        record.state = CheckpointState::Created;
        record.deleted_at = None;
        let kind = enum_to_text(&record.kind)?;
        let workspace = workspace_to_json(&record.workspace)?;
        let mut tx = self.pool.begin().await.map_err(storage)?;
        sqlx::query(
            "INSERT INTO checkpoints \
             (id, thread_id, kind, state, parent_id, thread_seq, workspace_json, \
              prompt_hash, created_at, deleted_at) \
             VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)",
        )
        .bind(&record.id)
        .bind(&record.thread_id)
        .bind(&kind)
        .bind(enum_to_text(&record.state)?)
        .bind(&record.parent_id)
        .bind(record.thread_seq as i64)
        .bind(&workspace)
        .bind(&record.prompt_hash)
        .bind(record.created_at as i64)
        .execute(&mut *tx)
        .await
        .map_err(|e| {
            if is_unique_violation(&e) {
                Error::Other(format!("checkpoint already exists: {}", record.id))
            } else {
                storage(e)
            }
        })?;
        for artifact in &record.artifacts {
            sqlx::query(
                "INSERT INTO checkpoint_artifacts \
                 (checkpoint_id, record_id, artifact_key, version, location, in_workspace) \
                 VALUES (?, ?, ?, ?, ?, ?)",
            )
            .bind(&record.id)
            .bind(&artifact.record_id)
            .bind(&artifact.artifact_key)
            .bind(artifact.version as i64)
            .bind(&artifact.location)
            .bind(artifact.in_workspace)
            .execute(&mut *tx)
            .await
            .map_err(storage)?;
        }
        tx.commit().await.map_err(storage)?;
        Ok(record)
    }

    async fn get(&self, id: &CheckpointId) -> Result<Option<CheckpointRecord>> {
        // Soft-deleted rows are still returned — the restore coordinator
        // checks `deleted_at` itself.
        fetch_record(&self.pool, id).await
    }

    async fn set_state(&self, id: &CheckpointId, state: CheckpointState) -> Result<()> {
        let result = sqlx::query("UPDATE checkpoints SET state = ? WHERE id = ?")
            .bind(enum_to_text(&state)?)
            .bind(id)
            .execute(&self.pool)
            .await
            .map_err(storage)?;
        if result.rows_affected() == 0 {
            return Err(Error::NotFound(format!("checkpoint: {id}")));
        }
        Ok(())
    }

    async fn list(&self, thread_id: &ThreadId) -> Result<Vec<CheckpointRecord>> {
        let rows: Vec<MainRow> = sqlx::query_as(&format!(
            "SELECT {SELECT_COLUMNS} FROM checkpoints \
                 WHERE thread_id = ? AND deleted_at IS NULL \
                 ORDER BY created_at ASC, id ASC"
        ))
        .bind(thread_id)
        .fetch_all(&self.pool)
        .await
        .map_err(storage)?;
        let mut listed = Vec::with_capacity(rows.len());
        for (
            id,
            thread_id,
            kind,
            state,
            parent_id,
            thread_seq,
            workspace_json,
            prompt_hash,
            created_at,
            deleted_at,
        ) in rows
        {
            let kind: CheckpointKind =
                serde_json::from_value(serde_json::Value::String(kind)).map_err(storage)?;
            let state: CheckpointState =
                serde_json::from_value(serde_json::Value::String(state)).map_err(storage)?;
            let artifacts = load_artifacts(&self.pool, &id).await?;
            listed.push(CheckpointRecord {
                id,
                thread_id,
                kind,
                state,
                thread_seq: thread_seq as u64,
                workspace: workspace_from_json(workspace_json)?,
                artifacts,
                parent_id,
                prompt_hash,
                created_at: created_at as UnixMillis,
                deleted_at: deleted_at.map(|t| t as UnixMillis),
            });
        }
        Ok(listed)
    }

    async fn delete(&self, id: &CheckpointId) -> Result<()> {
        sqlx::query("UPDATE checkpoints SET deleted_at = ? WHERE id = ? AND deleted_at IS NULL")
            .bind(unix_millis_now() as i64)
            .bind(id)
            .execute(&self.pool)
            .await
            .map_err(storage)?;
        Ok(())
    }

    async fn delete_thread(&self, thread_id: &ThreadId) -> Result<()> {
        sqlx::query(
            "UPDATE checkpoints SET deleted_at = ? \
             WHERE thread_id = ? AND deleted_at IS NULL",
        )
        .bind(unix_millis_now() as i64)
        .bind(thread_id)
        .execute(&self.pool)
        .await
        .map_err(storage)?;
        Ok(())
    }
}

/// Re-export for hosts wiring `Arc<dyn CheckpointStore>`.
pub fn shared(store: SqliteCheckpointStore) -> Arc<dyn CheckpointStore> {
    Arc::new(store)
}
