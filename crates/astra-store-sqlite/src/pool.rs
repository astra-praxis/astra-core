//! Crate-internal SQLite pool initialization for `astra-store-sqlite`.
//!
//! Keeps connection/pool policy consistent across all four stores while
//! leaving domain queries and transaction logic inside each store.

use std::path::Path;
use std::str::FromStr;
use std::time::Duration;

use sqlx::sqlite::{SqliteConnectOptions, SqliteJournalMode, SqlitePoolOptions};
use sqlx::SqlitePool;

use astra_error::{Error, Result};

const MIGRATOR: sqlx::migrate::Migrator = sqlx::migrate!("./migrations");
const FILE_MAX_CONNECTIONS: u32 = 4;
// Matches sqlx-sqlite's default (5s), stated explicitly as a storage contract.
const BUSY_TIMEOUT: Duration = Duration::from_secs(5);

enum DatabaseMode<'a> {
    File(&'a Path),
    InMemory,
}

fn storage(e: impl std::fmt::Display) -> Error {
    Error::Storage(e.to_string())
}

async fn open(mode: DatabaseMode<'_>) -> Result<SqlitePool> {
    let (options, pool_options) = match mode {
        DatabaseMode::File(path) => {
            let url = format!("sqlite:{}", path.display());
            let options = SqliteConnectOptions::from_str(&url)
                .map_err(storage)?
                .create_if_missing(true)
                .journal_mode(SqliteJournalMode::Wal)
                .foreign_keys(true)
                .busy_timeout(BUSY_TIMEOUT);
            let pool_options = SqlitePoolOptions::new().max_connections(FILE_MAX_CONNECTIONS);
            (options, pool_options)
        }
        DatabaseMode::InMemory => {
            // SQLite `:memory:` databases are connection-scoped: separate
            // connections see separate databases, and closing the last
            // connection destroys the schema and data. Pin a single persistent
            // connection for the lifetime of the pool.
            let options = SqliteConnectOptions::from_str("sqlite::memory:")
                .map_err(storage)?
                .foreign_keys(true)
                .busy_timeout(BUSY_TIMEOUT);
            let pool_options = SqlitePoolOptions::new()
                .max_connections(1)
                .min_connections(1)
                .idle_timeout(None)
                .max_lifetime(None);
            (options, pool_options)
        }
    };

    let pool = pool_options.connect_with(options).await.map_err(storage)?;
    MIGRATOR.run(&pool).await.map_err(storage)?;
    Ok(pool)
}

pub(crate) async fn open_file(path: &Path) -> Result<SqlitePool> {
    open(DatabaseMode::File(path)).await
}

pub(crate) async fn open_in_memory() -> Result<SqlitePool> {
    open(DatabaseMode::InMemory).await
}
