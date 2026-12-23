//! SQLite implementation of the `TaskStore` trait.
//!
//! Boundary invariants (mirrors `checkpoint_store.rs`):
//! - Persistence only: upsert record snapshots, load all. No state judgment,
//!   no Failed-on-restart marking — the TaskManager owns the state machine
//!   and the restore protocol (D5).
//! - `source` / `handle` / `result` persist as JSON strings so the serde
//!   shape stays single-sourced in astra-task; `status` round-trips through
//!   its serde representation (snake_case text).
//!
//! Schema lives in `migrations/0007_tasks.sql`; no thread FK — task history
//! is decoupled from thread deletion.

use std::path::Path;
use std::sync::Arc;

use async_trait::async_trait;
use sqlx::SqlitePool;

use astra_error::{Error, Result};
use astra_task::manager::TaskRecord;
use astra_task::{parse_numeric_task_id, RestoreSnapshot, Task, TaskId, TaskStore};

fn storage(e: impl std::fmt::Display) -> Error {
    Error::Storage(e.to_string())
}

fn to_json<T: serde::Serialize>(value: &T) -> Result<String> {
    serde_json::to_string(value).map_err(|e| storage(format!("json: {e}")))
}

fn from_json<T: serde::de::DeserializeOwned>(text: &str) -> Result<T> {
    serde_json::from_str(text).map_err(|e| storage(format!("json: {e}")))
}

/// SQLite-backed `TaskStore`. Cheap to clone via `Arc`; share the same
/// database file with `SqliteThreadStore` / `SqliteCheckpointStore` so a host
/// can run all stores over one storage location.
#[derive(Clone)]
pub struct SqliteTaskStore {
    pool: SqlitePool,
}

impl SqliteTaskStore {
    /// Open (and migrate) a database file. Parent directories must exist;
    /// the file is created when missing.
    pub async fn open(path: &Path) -> Result<Self> {
        let pool = crate::pool::open_file(path).await?;
        tracing::debug!("sqlite task store ready");
        Ok(Self { pool })
    }

    /// Open an in-memory database (single connection: separate connections
    /// would see separate `:memory:` databases).
    pub async fn open_in_memory() -> Result<Self> {
        let pool = crate::pool::open_in_memory().await?;
        tracing::debug!("sqlite task store ready");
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

impl std::fmt::Debug for SqliteTaskStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SqliteTaskStore").finish_non_exhaustive()
    }
}

type Row = (
    String,         // id
    String,         // run_id
    String,         // source_json
    String,         // status
    Option<String>, // handle_json
    Option<String>, // result_json
    i64,            // created_at
    i64,            // updated_at
);

fn row_to_record(row: Row) -> Result<TaskRecord> {
    let (id, run_id, source_json, status, handle_json, result_json, created_at, updated_at) = row;
    Ok(TaskRecord {
        task: Task {
            id: TaskId(id),
            run_id,
            source: from_json(&source_json)?,
            status: from_json(&status)?,
            created_at_ms: created_at as u64,
            updated_at_ms: updated_at as u64,
            // scope 是宿主进程内的运行期归属标签（G2），不持久化；恢复的
            // 任务视为 detached。当前宿主未启用 restore，仅保证可编译。
            scope: None,
        },
        handle: handle_json.map(|h| from_json(&h)).transpose()?,
        result: result_json.map(|r| from_json(&r)).transpose()?,
    })
}

#[async_trait]
impl TaskStore for SqliteTaskStore {
    async fn save(&self, record: &TaskRecord) -> Result<()> {
        let task = &record.task;
        let source = to_json(&task.source)?;
        let status = to_json(&task.status)?;
        let handle = record.handle.as_ref().map(to_json).transpose()?;
        let result = record.result.as_ref().map(to_json).transpose()?;
        sqlx::query(
            "INSERT INTO tasks (id, run_id, source_json, status, handle_json, result_json, created_at, updated_at) \
             VALUES (?, ?, ?, ?, ?, ?, ?, ?) \
             ON CONFLICT(id) DO UPDATE SET \
             run_id = excluded.run_id, source_json = excluded.source_json, status = excluded.status, \
             handle_json = excluded.handle_json, result_json = excluded.result_json, updated_at = excluded.updated_at",
        )
        .bind(&task.id.0)
        .bind(&task.run_id)
        .bind(&source)
        .bind(&status)
        .bind(&handle)
        .bind(&result)
        .bind(task.created_at_ms as i64)
        .bind(task.updated_at_ms as i64)
        .execute(&self.pool)
        .await
        .map_err(storage)?;
        Ok(())
    }

    async fn get(&self, id: &TaskId) -> Result<Option<TaskRecord>> {
        let row = sqlx::query_as::<_, Row>(
            "SELECT id, run_id, source_json, status, handle_json, result_json, created_at, updated_at FROM tasks \
             WHERE id = ?",
        )
        .bind(&id.0)
        .fetch_optional(&self.pool)
        .await
        .map_err(storage)?;
        row.map(row_to_record).transpose()
    }

    async fn load_all(&self) -> Result<Vec<TaskRecord>> {
        let rows = sqlx::query_as::<_, Row>(
            "SELECT id, run_id, source_json, status, handle_json, result_json, created_at, updated_at FROM tasks \
             ORDER BY created_at ASC, id ASC",
        )
        .fetch_all(&self.pool)
        .await
        .map_err(storage)?;
        rows.into_iter().map(row_to_record).collect()
    }

    async fn load_for_restore(&self, terminal_limit: usize) -> Result<RestoreSnapshot> {
        // 1. Full numeric ID scan (id column only — avoids reading historical result_json).
        let ids: Vec<(String,)> = sqlx::query_as("SELECT id FROM tasks")
            .fetch_all(&self.pool)
            .await
            .map_err(storage)?;
        let mut max_numeric_id: u64 = 0;
        for (id,) in ids {
            if let Some(n) = parse_numeric_task_id(&TaskId(id)) {
                max_numeric_id = max_numeric_id.max(n);
            }
        }

        // 2. ALL non-terminal records (never truncated).
        let non_terminal_rows = sqlx::query_as::<_, Row>(
            "SELECT id, run_id, source_json, status, handle_json, result_json, created_at, updated_at FROM tasks \
             WHERE status NOT IN ('\"completed\"', '\"failed\"', '\"cancelled\"', '\"expired\"') \
             ORDER BY updated_at DESC, id DESC",
        )
        .fetch_all(&self.pool)
        .await
        .map_err(storage)?;
        let non_terminal = non_terminal_rows
            .into_iter()
            .map(row_to_record)
            .collect::<Result<Vec<_>>>()?;

        // 3. Only the newest `terminal_limit` terminal records.
        let recent_terminal = if terminal_limit == 0 {
            Vec::new()
        } else {
            let terminal_rows = sqlx::query_as::<_, Row>(
                "SELECT id, run_id, source_json, status, handle_json, result_json, created_at, updated_at FROM tasks \
                 WHERE status IN ('\"completed\"', '\"failed\"', '\"cancelled\"', '\"expired\"') \
                 ORDER BY updated_at DESC, id DESC \
                 LIMIT ?",
            )
            .bind(terminal_limit as i64)
            .fetch_all(&self.pool)
            .await
            .map_err(storage)?;
            terminal_rows
                .into_iter()
                .map(row_to_record)
                .collect::<Result<Vec<_>>>()?
        };

        Ok(RestoreSnapshot {
            max_numeric_id,
            non_terminal,
            recent_terminal,
        })
    }
}

/// Re-export for hosts wiring `Arc<dyn TaskStore>`.
pub fn shared(store: SqliteTaskStore) -> Arc<dyn TaskStore> {
    Arc::new(store)
}

#[cfg(test)]
mod tests {
    use super::*;
    use astra_task::{TaskHandle, TaskResult, TaskSource, TaskStatus};

    fn record(id: &str, status: TaskStatus, result: Option<TaskResult>) -> TaskRecord {
        TaskRecord {
            task: Task {
                id: TaskId(id.into()),
                run_id: "run_1".into(),
                source: TaskSource::Shell {
                    command: "cargo build --release".into(),
                },
                status,
                created_at_ms: 1_000,
                updated_at_ms: 2_000,
                scope: None,
            },
            handle: Some(TaskHandle {
                kind: "shell".into(),
                external_id: format!("sh_{id}"),
            }),
            result,
        }
    }

    #[tokio::test]
    async fn save_and_load_roundtrip() {
        let store = SqliteTaskStore::open_in_memory().await.expect("open");
        let done = record(
            "task_1",
            TaskStatus::Completed,
            Some(TaskResult::ok("built")),
        );
        store.save(&done).await.expect("save");

        let loaded = store.load_all().await.expect("load");
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].task.id.0, "task_1");
        assert_eq!(loaded[0].task.status, TaskStatus::Completed);
        assert_eq!(loaded[0].task.source, done.task.source);
        assert_eq!(loaded[0].handle, done.handle);
        assert_eq!(loaded[0].result, done.result);

        let by_id = store
            .get(&TaskId("task_1".into()))
            .await
            .expect("get")
            .expect("present");
        assert_eq!(by_id.task.status, TaskStatus::Completed);
        assert_eq!(by_id.result, done.result);
        assert!(store
            .get(&TaskId("task_missing".into()))
            .await
            .expect("get missing")
            .is_none());
        store.close().await;
    }

    #[tokio::test]
    async fn save_upserts_latest_snapshot() {
        let store = SqliteTaskStore::open_in_memory().await.expect("open");
        store
            .save(&record("task_1", TaskStatus::Running, None))
            .await
            .expect("save running");
        let done = record(
            "task_1",
            TaskStatus::Completed,
            Some(TaskResult::ok("built")),
        );
        store.save(&done).await.expect("save completed");

        let loaded = store.load_all().await.expect("load");
        assert_eq!(loaded.len(), 1, "upsert, not append");
        assert_eq!(loaded[0].task.status, TaskStatus::Completed);
        assert!(loaded[0].result.is_some());
        store.close().await;
    }

    #[tokio::test]
    async fn load_all_orders_by_creation() {
        let store = SqliteTaskStore::open_in_memory().await.expect("open");
        for i in 1..=3 {
            let mut r = record(&format!("task_{i}"), TaskStatus::Running, None);
            r.task.created_at_ms = i * 100;
            store.save(&r).await.expect("save");
        }
        let loaded = store.load_all().await.expect("load");
        let ids: Vec<&str> = loaded.iter().map(|r| r.task.id.0.as_str()).collect();
        assert_eq!(ids, ["task_1", "task_2", "task_3"]);
        store.close().await;
    }

    /// Full D5 loop with the real TaskManager: write-through → restore marks
    /// non-terminal Failed, terminal results stay retrievable.
    #[tokio::test]
    async fn manager_write_through_and_restore_marks_failed() {
        use astra_task::manager::StartRequest;
        use astra_task::{LocalBackend, TaskManager};

        let store = SqliteTaskStore::open_in_memory().await.expect("open");
        let shared_store: Arc<dyn TaskStore> = Arc::new(store);

        // Session 1: one Completed, one long-running (interrupted by "restart").
        {
            let mgr = TaskManager::new(16, None)
                .with_store(Arc::clone(&shared_store))
                .with_backend(Arc::new(LocalBackend::default()));
            let done = mgr
                .start(StartRequest {
                    run_id: "run_1".into(),
                    source: TaskSource::Internal {
                        name: "sleep_10:ok-text".into(),
                    },
                })
                .await
                .expect("start done");
            // Poll to completion so the terminal result is cached + persisted.
            for _ in 0..100 {
                if mgr.refresh(&done.id).await.unwrap().is_terminal() {
                    break;
                }
                tokio::time::sleep(std::time::Duration::from_millis(5)).await;
            }
            mgr.start(StartRequest {
                run_id: "run_1".into(),
                source: TaskSource::Internal {
                    name: "sleep_10000:never".into(),
                },
            })
            .await
            .expect("start interrupted");
            // Drop without cancelling: simulates a host crash/restart.
        }

        // The write channel is fire-and-forget (D5: persistence problems
        // never fail task operations), so wait for the writer to drain
        // before "restarting" — a real host gets durability from the DB file
        // itself; the in-memory pool here is shared via Arc.
        let deadline = tokio::time::Instant::now() + std::time::Duration::from_secs(2);
        loop {
            let n = shared_store.load_all().await.expect("load").len();
            if n == 2 {
                break;
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "write-through did not converge: {n} records"
            );
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }

        // Session 2: restore from the same store (backends are registered by
        // host assembly after restore, mirroring a real restart).
        let mgr2 = TaskManager::restore(16, None, Arc::clone(&shared_store))
            .await
            .expect("restore")
            .with_backend(Arc::new(LocalBackend::default()));
        let mut views = mgr2.list().await;
        views.sort_by(|a, b| a.id.0.cmp(&b.id.0));
        assert_eq!(views.len(), 2);

        // task_1 was Completed: status + cached result survive.
        let done = mgr2.status(&views[0].id).await.expect("status done");
        assert_eq!(done, TaskStatus::Completed);
        let r = mgr2.result(&views[0].id).await.expect("result survives");
        assert!(r.ok);
        assert_eq!(r.text, "ok-text");

        // task_2 was Running: D5 marks it Failed (runtime restart).
        assert_eq!(views[1].status, TaskStatus::Failed);
        let r = mgr2.result(&views[1].id).await.expect("failure reason");
        assert!(!r.ok);
        assert!(r.text.contains("runtime restarted"));

        // Counter continues past restored ids: no id reuse.
        let next = mgr2
            .start(StartRequest {
                run_id: "run_2".into(),
                source: TaskSource::Internal {
                    name: "sleep_5:fresh".into(),
                },
            })
            .await
            .expect("start after restore");
        assert_eq!(next.id.0, "task_3");
    }

    #[tokio::test]
    async fn load_for_restore_bounds_terminals_without_missing_old_non_terminals_or_max_id() {
        let store = SqliteTaskStore::open_in_memory().await.expect("open");

        // An older Running task and an older SubmissionUnknown task.
        let mut old_running = record("task_1", TaskStatus::Running, None);
        old_running.task.created_at_ms = 10;
        old_running.task.updated_at_ms = 10;
        store.save(&old_running).await.unwrap();

        let mut old_unknown = record("task_2", TaskStatus::SubmissionUnknown, None);
        old_unknown.handle = None;
        old_unknown.task.created_at_ms = 20;
        old_unknown.task.updated_at_ms = 20;
        store.save(&old_unknown).await.unwrap();

        // 10 newer terminal tasks, plus one very high numeric id.
        for i in 3..=12u64 {
            let mut done = record(
                &format!("task_{i}"),
                TaskStatus::Completed,
                Some(TaskResult::ok(format!("res-{i}"))),
            );
            done.task.created_at_ms = i * 100;
            done.task.updated_at_ms = i * 100;
            store.save(&done).await.unwrap();
        }
        let mut oldest_high_id = record(
            "task_999",
            TaskStatus::Completed,
            Some(TaskResult::ok("high-id-old-ts")),
        );
        oldest_high_id.task.created_at_ms = 5;
        oldest_high_id.task.updated_at_ms = 5;
        store.save(&oldest_high_id).await.unwrap();

        let snap = store.load_for_restore(3).await.expect("load_for_restore");
        assert_eq!(snap.max_numeric_id, 999, "must scan full ID space");
        assert_eq!(
            snap.non_terminal.len(),
            2,
            "all older non-terminal tasks must be returned"
        );
        assert_eq!(
            snap.recent_terminal.len(),
            3,
            "terminal rows must be bounded by terminal_limit"
        );
        let term_ids: Vec<&str> = snap
            .recent_terminal
            .iter()
            .map(|r| r.task.id.0.as_str())
            .collect();
        assert_eq!(term_ids, vec!["task_12", "task_11", "task_10"]);
        store.close().await;
    }
}
