//! SQLite implementation of the `ArtifactRegistry` trait.
//!
//! Boundary invariants:
//! - Persistence only: type mapping + SQL. No status judgment, no business
//!   rules, no references to Permission / Skill / Run types.
//! - Version chain semantics are carried by the schema
//!   (`UNIQUE(thread_id, artifact_key, version)`) plus `MAX+1` allocation —
//!   never by Rust-side rules.
//! - Error mapping mirrors `InMemoryArtifactRegistry`: duplicate id →
//!   `Error::Other`, chain-constraint violation → `Error::Other`, everything
//!   else → `Error::Storage`. Missing data is never an error (Option / empty).
//!
//! Schema lives in `migrations/0002_artifact_records.sql`; no thread FK —
//! the registry is decoupled from ThreadStore.

use std::path::Path;
use std::str::FromStr;
use std::sync::Arc;

use async_trait::async_trait;
use sqlx::sqlite::{SqliteConnectOptions, SqliteJournalMode, SqlitePoolOptions};
use sqlx::SqlitePool;

use astra_error::{Error, Result};
use astra_events::{Artifact, ArtifactKind};
use astra_runtime::artifact_registry::{ArtifactRecord, ArtifactRegistry, ArtifactStatus};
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

/// SQLite-backed `ArtifactRegistry`. Cheap to clone via `Arc`; one pool
/// serves the whole process (WAL mode: concurrent readers, single writer).
/// Share the same database file with `SqliteThreadStore` so a host can run
/// both stores over one storage location.
#[derive(Clone)]
pub struct SqliteArtifactRegistry {
    pool: SqlitePool,
}

impl SqliteArtifactRegistry {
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
        tracing::debug!("sqlite artifact registry ready");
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

impl std::fmt::Debug for SqliteArtifactRegistry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SqliteArtifactRegistry")
            .finish_non_exhaustive()
    }
}

type Row = (
    String,         // id
    String,         // thread_id
    String,         // artifact_key
    String,         // kind
    String,         // location
    Option<String>, // metadata
    Option<String>, // preview
    i64,            // version
    Option<String>, // previous_id
    String,         // status
    Option<String>, // checksum
    i64,            // created_at
);

const SELECT_COLUMNS: &str = "id, thread_id, artifact_key, kind, location, metadata, preview, \
     version, previous_id, status, checksum, created_at";

fn row_to_record(row: Row) -> Result<ArtifactRecord> {
    let (
        id,
        thread_id,
        artifact_key,
        kind,
        location,
        metadata,
        preview,
        version,
        previous_id,
        status,
        checksum,
        created_at,
    ) = row;
    let kind: ArtifactKind =
        serde_json::from_value(serde_json::Value::String(kind)).map_err(storage)?;
    let status: ArtifactStatus =
        serde_json::from_value(serde_json::Value::String(status)).map_err(storage)?;
    Ok(ArtifactRecord {
        id,
        thread_id,
        artifact_key,
        kind,
        location,
        metadata: metadata
            .map(|m| serde_json::from_str(&m).map_err(storage))
            .transpose()?
            .unwrap_or(serde_json::Value::Null),
        preview,
        version: version as u32,
        previous_id,
        status,
        checksum,
        created_at: created_at as UnixMillis,
    })
}

async fn fetch_rows(
    pool: &SqlitePool,
    thread_id: &ThreadId,
    key: Option<&str>,
) -> Result<Vec<ArtifactRecord>> {
    // seq is selected purely as an ORDER BY tie-break anchor; it is not part
    // of the record. The two call sites differ only in WHERE shape, so the
    // shared projection keeps the column list single-sourced.
    let sql = format!(
        "SELECT {SELECT_COLUMNS}, seq FROM artifact_records {where_clause} ORDER BY {order}",
        where_clause = if key.is_some() {
            "WHERE thread_id = ? AND artifact_key = ?"
        } else {
            "WHERE thread_id = ?"
        },
        order = if key.is_some() {
            "version ASC"
        } else {
            "created_at ASC, seq ASC"
        },
    );
    let mut q = sqlx::query_as::<_, RowWithSeq>(&sql).bind(thread_id);
    if let Some(k) = key {
        q = q.bind(k);
    }
    let rows = q.fetch_all(pool).await.map_err(storage)?;
    rows.into_iter()
        .map(|r| row_to_record((r.0, r.1, r.2, r.3, r.4, r.5, r.6, r.7, r.8, r.9, r.10, r.11)))
        .collect()
}

type RowWithSeq = (
    String,
    String,
    String,
    String,
    String,
    Option<String>,
    Option<String>,
    i64,
    Option<String>,
    String,
    Option<String>,
    i64,
    i64,
);

#[async_trait]
impl ArtifactRegistry for SqliteArtifactRegistry {
    async fn record(&self, thread_id: &ThreadId, artifact: Artifact) -> Result<ArtifactRecord> {
        let mut tx = self.pool.begin().await.map_err(storage)?;

        // Version = next per (thread_id, artifact_key); seq = next per thread.
        // Both allocated in-transaction; UNIQUE constraints are the defensive
        // net against concurrent same-key writers (single-writer-per-thread is
        // the runtime assumption — violations surface as errors, no silent retry).
        let version: i64 = sqlx::query_scalar(
            "SELECT COALESCE(MAX(version), 0) FROM artifact_records \
             WHERE thread_id = ? AND artifact_key = ?",
        )
        .bind(thread_id)
        .bind(&artifact.location) // v1: key = location
        .fetch_one(&mut *tx)
        .await
        .map_err(storage)?;
        let version = version as u32 + 1;

        let seq: i64 = sqlx::query_scalar(
            "SELECT COALESCE(MAX(seq), 0) FROM artifact_records WHERE thread_id = ?",
        )
        .bind(thread_id)
        .fetch_one(&mut *tx)
        .await
        .map_err(storage)?;
        let seq = seq as u64 + 1;

        let previous_id: Option<String> = if version > 1 {
            sqlx::query_scalar(
                "SELECT id FROM artifact_records \
                 WHERE thread_id = ? AND artifact_key = ? AND version = ?",
            )
            .bind(thread_id)
            .bind(&artifact.location)
            .bind((version - 1) as i64)
            .fetch_optional(&mut *tx)
            .await
            .map_err(storage)?
        } else {
            None
        };

        let kind = serde_json::to_value(artifact.kind)
            .map_err(storage)?
            .as_str()
            .unwrap_or_default()
            .to_string();
        let status = serde_json::to_value(ArtifactStatus::Ready)
            .map_err(storage)?
            .as_str()
            .unwrap_or_default()
            .to_string();
        let metadata = if artifact.metadata.is_null() {
            None
        } else {
            Some(serde_json::to_string(&artifact.metadata).map_err(storage)?)
        };
        let created_at = unix_millis_now() as i64;

        let result = sqlx::query(
            "INSERT INTO artifact_records \
             (id, thread_id, artifact_key, kind, location, metadata, preview, version, \
              previous_id, status, checksum, created_at, seq) \
             VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        )
        .bind(&artifact.id)
        .bind(thread_id)
        .bind(&artifact.location) // v1: key = location
        .bind(&kind)
        .bind(&artifact.location)
        .bind(&metadata)
        .bind(&artifact.preview)
        .bind(version as i64)
        .bind(&previous_id)
        .bind(&status)
        .bind(Option::<String>::None) // checksum reserved
        .bind(created_at)
        .bind(seq as i64)
        .execute(&mut *tx)
        .await;

        if let Err(e) = result {
            if is_unique_violation(&e) {
                // Mirror the Memory contract: duplicate ids are rejected.
                return Err(Error::Other(format!(
                    "duplicate artifact id: {}",
                    artifact.id
                )));
            }
            return Err(storage(e));
        }
        tx.commit().await.map_err(storage)?;

        Ok(ArtifactRecord {
            id: artifact.id,
            thread_id: thread_id.clone(),
            artifact_key: artifact.location.clone(),
            kind: artifact.kind,
            location: artifact.location,
            metadata: artifact.metadata,
            preview: artifact.preview,
            version,
            previous_id,
            status: ArtifactStatus::Ready,
            checksum: None,
            created_at: created_at as UnixMillis,
        })
    }

    async fn list(&self, thread_id: &ThreadId) -> Result<Vec<ArtifactRecord>> {
        fetch_rows(&self.pool, thread_id, None).await
    }

    async fn history(&self, thread_id: &ThreadId, key: &str) -> Result<Vec<ArtifactRecord>> {
        fetch_rows(&self.pool, thread_id, Some(key)).await
    }

    async fn get(&self, id: &str) -> Result<Option<ArtifactRecord>> {
        let row = sqlx::query_as::<_, Row>(
            "SELECT id, thread_id, artifact_key, kind, location, metadata, preview, version,              previous_id, status, checksum, created_at FROM artifact_records WHERE id = ?",
        )
        .bind(id)
        .fetch_optional(&self.pool)
        .await
        .map_err(storage)?;
        row.map(|r| row_to_record((r.0, r.1, r.2, r.3, r.4, r.5, r.6, r.7, r.8, r.9, r.10, r.11)))
            .transpose()
    }

    async fn delete_thread(&self, thread_id: &ThreadId) -> Result<()> {
        // Single statement = atomic; idempotent by contract (missing thread Ok).
        sqlx::query("DELETE FROM artifact_records WHERE thread_id = ?")
            .bind(thread_id)
            .execute(&self.pool)
            .await
            .map_err(storage)?;
        Ok(())
    }
}

/// Re-export for hosts wiring `Arc<dyn ArtifactRegistry>`.
pub fn shared(registry: SqliteArtifactRegistry) -> Arc<dyn ArtifactRegistry> {
    Arc::new(registry)
}
