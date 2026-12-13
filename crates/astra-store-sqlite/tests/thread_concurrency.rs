//! M0-C L2: real file-backed ThreadStore isolation under concurrent access.
//! This is not tenant authorization, multi-process, or crash-recovery coverage.
//! No application-level write serialization or retry hides SQLite contention errors.

use std::{
    path::PathBuf,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc,
    },
    time::Duration,
};

use astra_model::{ChatMessage, MessageContent, Role};
use astra_runtime::thread_store::{ThreadRecord, ThreadStore};
use astra_store_sqlite::SqliteThreadStore;
use tokio::{sync::Barrier, task::JoinSet, time::timeout};

const WORKERS: usize = 8;
const MESSAGES: usize = 12;
const DEADLINE: Duration = Duration::from_secs(30);

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        // Atomic creation avoids reusing or deleting another run's resources.
        for attempt in 0..1000 {
            let path = std::env::temp_dir()
                .join(format!("astra-l2-sqlite-{}-{attempt}", std::process::id()));
            match std::fs::create_dir(&path) {
                Ok(()) => return Self(path),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => panic!("create temp directory: {e}"),
            }
        }
        panic!("temp directory namespace exhausted");
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn record(worker: usize) -> ThreadRecord {
    ThreadRecord {
        id: format!("thread-{worker}"),
        title: format!("owner-{worker}"),
        created_at: 0,
        updated_at: 0,
        metadata: serde_json::from_value(serde_json::json!({"owner": worker})).unwrap(),
        thinking_enabled: Some(worker.is_multiple_of(2)),
        thinking_effort: None,
    }
}

fn message(worker: usize, index: usize) -> ChatMessage {
    ChatMessage {
        role: Role::User,
        content: vec![MessageContent::text(format!(
            "owner-{worker}/message-{index}"
        ))],
    }
}

async fn check_messages(store: &dyn ThreadStore, worker: usize, expected: usize) {
    let id = record(worker).id;
    let rows = store.messages(&id).await.expect("read isolated messages");
    assert_eq!(rows.len(), expected, "thread {id}");
    for (index, row) in rows.iter().enumerate() {
        assert_eq!(row.thread_id, id);
        assert_eq!(row.seq, index as u64 + 1);
        assert_eq!(row.id, format!("msg_{id}_{}", row.seq));
        assert_eq!(
            serde_json::to_value(&row.message).unwrap(),
            serde_json::to_value(message(worker, index)).unwrap()
        );
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_thread_writes_and_reads_remain_isolated_after_reopen() {
    let temp = TempDir::new();
    timeout(DEADLINE, async {
        let path = temp.0.join("threads.sqlite");
        let store = Arc::new(SqliteThreadStore::open(&path).await.expect("open database"));
        // Setup is serial; workers exercise all read-then-write ThreadStore transactions.
        for worker in 0..WORKERS {
            store.create(record(worker)).await.expect("create thread");
        }
        let committed = Arc::new(
            (0..WORKERS)
                .map(|_| AtomicUsize::new(0))
                .collect::<Vec<_>>(),
        );
        let barrier = Arc::new(Barrier::new(WORKERS));
        let mut tasks = JoinSet::new();
        for worker in 0..WORKERS {
            let store = store.clone();
            let barrier = barrier.clone();
            let committed = committed.clone();
            tasks.spawn(async move {
                barrier.wait().await;
                for index in 0..MESSAGES {
                    let row = store
                        .append_message(&record(worker).id, message(worker, index))
                        .await
                        .unwrap_or_else(|e| panic!("worker {worker}, append {index}: {e}"));
                    committed[worker].store(index + 1, Ordering::SeqCst);
                    assert_eq!(row.seq, index as u64 + 1);
                    check_messages(store.as_ref(), worker, index + 1).await;
                    store.update(record(worker)).await.expect("concurrent update");
                    store
                        .rewind_messages_to(&record(worker).id, row.seq)
                        .await
                        .expect("concurrent rewind to current cursor");
                    let peer = (worker + 1) % WORKERS;
                    let peer_record = store.get(&record(peer).id).await.unwrap().unwrap();
                    assert_eq!(peer_record.title, record(peer).title);
                    assert_eq!(peer_record.metadata, record(peer).metadata);
                }
            });
        }
        // Drain every worker before closing, including when a worker panics.
        let mut failures = Vec::new();
        while let Some(result) = tasks.join_next().await {
            if let Err(error) = result {
                failures.push(error.to_string());
            }
        }
        store.close().await;
        // Verify committed prefixes even on contention; failed writes must not leak rows.

        let reopened = SqliteThreadStore::open(&path)
            .await
            .expect("reopen database");
        for worker in 0..WORKERS {
            check_messages(&reopened, worker, committed[worker].load(Ordering::SeqCst)).await;
        }
        // Delete the fullest conversation so contention does not reduce this to an empty delete.
        let deleted = (0..WORKERS)
            .max_by_key(|worker| committed[*worker].load(Ordering::SeqCst))
            .unwrap();
        assert!(committed[deleted].load(Ordering::SeqCst) > 0);
        reopened
            .delete(&record(deleted).id)
            .await
            .expect("delete one thread");
        assert!(reopened.get(&record(deleted).id).await.unwrap().is_none());
        assert!(matches!(reopened.messages(&record(deleted).id).await, Err(astra_error::Error::NotFound(_))));
        for worker in (0..WORKERS).filter(|worker| *worker != deleted) {
            check_messages(&reopened, worker, committed[worker].load(Ordering::SeqCst)).await;
        }
        reopened.close().await;
        let counts: Vec<_> = committed.iter().map(|count| count.load(Ordering::SeqCst)).collect();
        eprintln!("Committed-prefix isolation, reopen, and delete isolation passed; committed counts: {counts:?}");
        assert!(failures.is_empty(), "concurrent workers failed: {failures:#?}");
        assert_eq!(counts, vec![MESSAGES; WORKERS]);
    })
    .await
    .expect("SQLite concurrency regression exceeded 30 seconds");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn same_thread_appends_have_unique_contiguous_sequences_across_pools() {
    let temp = TempDir::new();
    timeout(DEADLINE, async {
        let path = temp.0.join("same-thread.sqlite");
        let first = SqliteThreadStore::open(&path).await.unwrap();
        let second = SqliteThreadStore::open(&path).await.unwrap();
        let id = first.create(record(0)).await.unwrap().id;
        let barrier = Arc::new(Barrier::new(WORKERS));
        let mut tasks = JoinSet::new();
        for worker in 0..WORKERS {
            let store = if worker % 2 == 0 {
                first.clone()
            } else {
                second.clone()
            };
            let id = id.clone();
            let barrier = barrier.clone();
            tasks.spawn(async move {
                barrier.wait().await;
                let mut rows = Vec::new();
                for index in 0..MESSAGES {
                    rows.push(
                        store
                            .append_message(&id, message(worker, index))
                            .await
                            .unwrap(),
                    );
                }
                rows
            });
        }
        let mut returned = Vec::new();
        let mut failures = Vec::new();
        while let Some(result) = tasks.join_next().await {
            match result {
                Ok(rows) => returned.extend(rows),
                Err(error) => failures.push(error.to_string()),
            }
        }
        assert!(failures.is_empty(), "{failures:#?}");
        returned.sort_by_key(|row| row.seq);
        assert_eq!(returned.len(), WORKERS * MESSAGES);
        for (index, row) in returned.iter().enumerate() {
            assert_eq!(row.seq, index as u64 + 1);
            assert_eq!(row.id, format!("msg_{id}_{}", row.seq));
        }
        first.close().await;
        second.close().await;
        let reopened = SqliteThreadStore::open(&path).await.unwrap();
        let persisted = reopened.messages(&id).await.unwrap();
        assert_eq!(persisted.len(), returned.len());
        for (actual, expected) in persisted.iter().zip(&returned) {
            assert_eq!(actual.seq, expected.seq);
            assert_eq!(actual.id, expected.id);
            assert_eq!(actual.thread_id, id);
            assert_eq!(
                serde_json::to_value(&actual.message).unwrap(),
                serde_json::to_value(&expected.message).unwrap()
            );
        }
        reopened.close().await;
    })
    .await
    .expect("same-thread concurrency exceeded deadline");
}

// Hold every pool connection at once, then verify each can start a managed
// write transaction. This detects leaked transactions hidden by pool rotation.
async fn assert_pool_reusable(store: &SqliteThreadStore) {
    use sqlx::Connection;
    let mut connections = Vec::new();
    for _ in 0..store.pool().options().get_max_connections() {
        connections.push(store.pool().acquire().await.unwrap());
    }
    for connection in &mut connections {
        let tx = connection.begin_with("BEGIN IMMEDIATE").await.unwrap();
        tx.rollback().await.unwrap();
    }
}

#[tokio::test]
async fn not_found_paths_release_transactions_without_changing_data() {
    let temp = TempDir::new();
    timeout(DEADLINE, async {
        let store = SqliteThreadStore::open(&temp.0.join("missing.sqlite"))
            .await
            .unwrap();
        let id = store.create(record(0)).await.unwrap().id;
        store.append_message(&id, message(0, 0)).await.unwrap();
        let missing = record(99);
        for _ in 0..WORKERS {
            assert!(matches!(
                store.update(missing.clone()).await,
                Err(astra_error::Error::NotFound(_))
            ));
            assert!(matches!(
                store.append_message(&missing.id, message(99, 0)).await,
                Err(astra_error::Error::NotFound(_))
            ));
            assert!(matches!(
                store.rewind_messages_to(&missing.id, 0).await,
                Err(astra_error::Error::NotFound(_))
            ));
            assert!(matches!(
                store.rewind_messages_to(&id, 99).await,
                Err(astra_error::Error::NotFound(_))
            ));
            assert!(matches!(
                store.messages(&missing.id).await,
                Err(astra_error::Error::NotFound(_))
            ));
            assert_pool_reusable(&store).await;
        }
        check_messages(&store, 0, 1).await;
        assert!(store.get(&missing.id).await.unwrap().is_none());
        assert_eq!(
            store.append_message(&id, message(0, 1)).await.unwrap().seq,
            2
        );
        store.close().await;
    })
    .await
    .expect("NotFound rollback exceeded deadline");
}

#[tokio::test]
async fn failed_writes_roll_back_messages_metadata_and_sequence_allocation() {
    let temp = TempDir::new();
    timeout(DEADLINE, async {
        let store = SqliteThreadStore::open(&temp.0.join("rollback.sqlite")).await.unwrap();
        let original = store.create(record(0)).await.unwrap();
        let id = &original.id;
        store.append_message(id, message(0, 0)).await.unwrap();
        let before = store.get(id).await.unwrap().unwrap();
        // FAIL preserves statement changes until the enclosing transaction rolls
        // back. The append also inserts a message before updating the thread.
        sqlx::query("CREATE TRIGGER fail_update AFTER UPDATE ON threads BEGIN SELECT RAISE(FAIL, 'injected update failure'); END")
            .execute(store.pool()).await.unwrap();
        assert!(matches!(store.append_message(id, message(0, 1)).await, Err(astra_error::Error::Storage(_))));
        assert_pool_reusable(&store).await;
        let mut changed = original.clone();
        changed.title = "must roll back".into();
        assert!(matches!(store.update(changed).await, Err(astra_error::Error::Storage(_))));
        assert_pool_reusable(&store).await;
        let after = store.get(id).await.unwrap().unwrap();
        assert_eq!(serde_json::to_value(&after).unwrap(), serde_json::to_value(&before).unwrap());
        check_messages(&store, 0, 1).await;
        let last_seq: i64 = sqlx::query_scalar("SELECT last_seq FROM threads WHERE id = ?")
            .bind(id).fetch_one(store.pool()).await.unwrap();
        assert_eq!(last_seq, 1);
        sqlx::query("DROP TRIGGER fail_update").execute(store.pool()).await.unwrap();
        assert_eq!(store.append_message(id, message(0, 1)).await.unwrap().seq, 2);
        sqlx::query("CREATE TRIGGER fail_delete AFTER DELETE ON messages BEGIN SELECT RAISE(FAIL, 'injected delete failure'); END")
            .execute(store.pool()).await.unwrap();
        assert!(matches!(store.rewind_messages_to(id, 0).await, Err(astra_error::Error::Storage(_))));
        assert_pool_reusable(&store).await;
        check_messages(&store, 0, 2).await;
        sqlx::query("DROP TRIGGER fail_delete").execute(store.pool()).await.unwrap();
        store.rewind_messages_to(id, 1).await.unwrap();
        check_messages(&store, 0, 1).await;
        assert_eq!(store.append_message(id, message(0, 2)).await.unwrap().seq, 3);
        store.close().await;
    }).await.expect("write rollback exceeded deadline");
}
