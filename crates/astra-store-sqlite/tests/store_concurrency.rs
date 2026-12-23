//! Batch 1 (P0) storage correctness tests:
//! - In-memory database connection isolation & visibility across all 4 stores.
//! - File-backed concurrent writes across ArtifactRegistry, CheckpointStore, and TaskStore.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use astra_events::{Artifact, ArtifactKind};
use astra_model::{ChatMessage, MessageContent, Role};
use astra_runtime::artifact_registry::ArtifactRegistry;
use astra_runtime::checkpoint::{
    CheckpointArtifactRef, CheckpointKind, CheckpointRecord, CheckpointState, CheckpointStore,
};
use astra_runtime::thread_store::{ThreadRecord, ThreadStore};
use astra_store_sqlite::{
    SqliteArtifactRegistry, SqliteCheckpointStore, SqliteTaskStore, SqliteThreadStore,
};
use astra_task::manager::TaskRecord;
use astra_task::{Task, TaskId, TaskSource, TaskStatus, TaskStore};
use tokio::{sync::Barrier, task::JoinSet, time::timeout};

const WORKERS: usize = 8;
const OPS_PER_WORKER: usize = 8;
const DEADLINE: Duration = Duration::from_secs(30);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        for attempt in 0..1000 {
            let path = std::env::temp_dir().join(format!(
                "astra-store-concurrency-{tag}-{}-{attempt}",
                std::process::id()
            ));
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

fn thread_record(id: &str) -> ThreadRecord {
    ThreadRecord {
        id: id.to_string(),
        title: format!("title-{id}"),
        created_at: 0,
        updated_at: 0,
        metadata: serde_json::from_value(serde_json::json!({"id": id})).unwrap(),
        thinking_enabled: Some(true),
        thinking_effort: None,
    }
}

fn chat_msg(text: &str) -> ChatMessage {
    ChatMessage {
        role: Role::User,
        content: vec![MessageContent::text(text.to_string())],
    }
}

fn artifact(id: &str, location: &str) -> Artifact {
    Artifact {
        id: id.to_string(),
        kind: ArtifactKind::FileChange,
        location: location.to_string(),
        metadata: serde_json::json!({"id": id}),
        preview: Some(format!("preview-{id}")),
    }
}

fn checkpoint_record(id: &str, thread_id: &str, seq: u64) -> CheckpointRecord {
    CheckpointRecord {
        id: id.to_string(),
        thread_id: thread_id.to_string(),
        kind: CheckpointKind::Manual,
        state: CheckpointState::Created,
        thread_seq: seq,
        workspace: None,
        artifacts: vec![CheckpointArtifactRef {
            record_id: format!("rec-{id}"),
            artifact_key: format!("file-{id}.txt"),
            version: 1,
            location: format!("file-{id}.txt"),
            in_workspace: true,
        }],
        parent_id: None,
        prompt_hash: None,
        created_at: 0,
        deleted_at: None,
    }
}

fn task_record(id: &str) -> TaskRecord {
    TaskRecord {
        task: Task {
            id: TaskId(id.to_string()),
            run_id: "run-1".to_string(),
            source: TaskSource::Shell {
                command: format!("echo {id}"),
            },
            status: TaskStatus::Running,
            created_at_ms: 1_000,
            updated_at_ms: 1_000,
            scope: None,
        },
        handle: None,
        result: None,
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn in_memory_thread_store_concurrent_read_write_shares_single_db() {
    timeout(DEADLINE, async {
        let store = Arc::new(SqliteThreadStore::open_in_memory().await.unwrap());
        assert_eq!(store.pool().options().get_max_connections(), 1);
        assert_eq!(store.pool().options().get_min_connections(), 1);
        assert_eq!(store.pool().options().get_idle_timeout(), None);
        assert_eq!(store.pool().options().get_max_lifetime(), None);

        let barrier = Arc::new(Barrier::new(WORKERS));
        let mut tasks = JoinSet::new();
        for w in 0..WORKERS {
            let store = Arc::clone(&store);
            let barrier = Arc::clone(&barrier);
            tasks.spawn(async move {
                barrier.wait().await;
                let tid = format!("mem-thread-{w}");
                store.create(thread_record(&tid)).await.unwrap();
                for i in 0..OPS_PER_WORKER {
                    let row = store
                        .append_message(&tid, chat_msg(&format!("w{w}-m{i}")))
                        .await
                        .unwrap();
                    assert_eq!(row.seq, i as u64 + 1);
                }
                let msgs = store.messages(&tid).await.unwrap();
                assert_eq!(msgs.len(), OPS_PER_WORKER);
            });
        }
        while let Some(res) = tasks.join_next().await {
            res.unwrap();
        }
        for w in 0..WORKERS {
            let tid = format!("mem-thread-{w}");
            assert!(store.get(&tid).await.unwrap().is_some());
            assert_eq!(store.messages(&tid).await.unwrap().len(), OPS_PER_WORKER);
        }
        store.close().await;
    })
    .await
    .expect("in-memory thread store concurrency exceeded deadline");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn in_memory_artifact_registry_concurrent_read_write_shares_single_db() {
    timeout(DEADLINE, async {
        let store = Arc::new(SqliteArtifactRegistry::open_in_memory().await.unwrap());
        assert_eq!(store.pool().options().get_max_connections(), 1);

        let barrier = Arc::new(Barrier::new(WORKERS));
        let mut tasks = JoinSet::new();
        for w in 0..WORKERS {
            let store = Arc::clone(&store);
            let barrier = Arc::clone(&barrier);
            tasks.spawn(async move {
                barrier.wait().await;
                let tid = format!("mem-art-thread-{w}");
                for i in 0..OPS_PER_WORKER {
                    let rec = store
                        .record(&tid, artifact(&format!("art-{w}-{i}"), "output.txt"))
                        .await
                        .unwrap();
                    assert_eq!(rec.version, i as u32 + 1);
                }
                assert_eq!(store.list(&tid).await.unwrap().len(), OPS_PER_WORKER);
            });
        }
        while let Some(res) = tasks.join_next().await {
            res.unwrap();
        }
        for w in 0..WORKERS {
            let tid = format!("mem-art-thread-{w}");
            assert_eq!(store.list(&tid).await.unwrap().len(), OPS_PER_WORKER);
        }
        store.close().await;
    })
    .await
    .expect("in-memory artifact registry concurrency exceeded deadline");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn in_memory_checkpoint_store_concurrent_read_write_shares_single_db() {
    timeout(DEADLINE, async {
        let store = Arc::new(SqliteCheckpointStore::open_in_memory().await.unwrap());
        assert_eq!(store.pool().options().get_max_connections(), 1);

        let barrier = Arc::new(Barrier::new(WORKERS));
        let mut tasks = JoinSet::new();
        for w in 0..WORKERS {
            let store = Arc::clone(&store);
            let barrier = Arc::clone(&barrier);
            tasks.spawn(async move {
                barrier.wait().await;
                let tid = format!("mem-cp-thread-{w}");
                for i in 0..OPS_PER_WORKER {
                    let cp_id = format!("cp-{w}-{i}");
                    store
                        .create(checkpoint_record(&cp_id, &tid, i as u64 + 1))
                        .await
                        .unwrap();
                    assert!(store.get(&cp_id).await.unwrap().is_some());
                }
            });
        }
        while let Some(res) = tasks.join_next().await {
            res.unwrap();
        }
        for w in 0..WORKERS {
            let tid = format!("mem-cp-thread-{w}");
            assert_eq!(store.list(&tid).await.unwrap().len(), OPS_PER_WORKER);
        }
        store.close().await;
    })
    .await
    .expect("in-memory checkpoint store concurrency exceeded deadline");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn in_memory_task_store_concurrent_read_write_shares_single_db() {
    timeout(DEADLINE, async {
        let store = Arc::new(SqliteTaskStore::open_in_memory().await.unwrap());
        assert_eq!(store.pool().options().get_max_connections(), 1);

        let barrier = Arc::new(Barrier::new(WORKERS));
        let mut tasks = JoinSet::new();
        for w in 0..WORKERS {
            let store = Arc::clone(&store);
            let barrier = Arc::clone(&barrier);
            tasks.spawn(async move {
                barrier.wait().await;
                for i in 0..OPS_PER_WORKER {
                    store
                        .save(&task_record(&format!("task-{w}-{i}")))
                        .await
                        .unwrap();
                }
            });
        }
        while let Some(res) = tasks.join_next().await {
            res.unwrap();
        }
        assert_eq!(
            store.load_all().await.unwrap().len(),
            WORKERS * OPS_PER_WORKER
        );
        store.close().await;
    })
    .await
    .expect("in-memory task store concurrency exceeded deadline");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn file_backed_artifact_registry_concurrent_writes_succeed_without_busy() {
    let temp = TempDir::new("artifact");
    timeout(DEADLINE, async {
        let path = temp.0.join("artifacts.sqlite");
        let store = Arc::new(SqliteArtifactRegistry::open(&path).await.unwrap());
        assert_eq!(store.pool().options().get_max_connections(), 4);

        let barrier = Arc::new(Barrier::new(WORKERS));
        let mut tasks = JoinSet::new();
        for w in 0..WORKERS {
            let store = Arc::clone(&store);
            let barrier = Arc::clone(&barrier);
            tasks.spawn(async move {
                barrier.wait().await;
                let tid = format!("file-art-thread-{w}");
                for i in 0..OPS_PER_WORKER {
                    let rec = store
                        .record(&tid, artifact(&format!("art-{w}-{i}"), "report.md"))
                        .await
                        .unwrap_or_else(|e| panic!("worker {w} op {i}: {e}"));
                    assert_eq!(rec.version, i as u32 + 1);
                }
            });
        }
        while let Some(res) = tasks.join_next().await {
            res.unwrap();
        }
        for w in 0..WORKERS {
            let tid = format!("file-art-thread-{w}");
            let rows = store.list(&tid).await.unwrap();
            assert_eq!(rows.len(), OPS_PER_WORKER);
        }
        store.close().await;
    })
    .await
    .expect("file-backed artifact registry concurrency exceeded deadline");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn file_backed_checkpoint_and_task_stores_concurrent_writes_succeed() {
    let temp = TempDir::new("cp-task");
    timeout(DEADLINE, async {
        let path = temp.0.join("shared.sqlite");
        let cp_store = Arc::new(SqliteCheckpointStore::open(&path).await.unwrap());
        let task_store = Arc::new(SqliteTaskStore::open(&path).await.unwrap());
        assert_eq!(cp_store.pool().options().get_max_connections(), 4);
        assert_eq!(task_store.pool().options().get_max_connections(), 4);

        let barrier = Arc::new(Barrier::new(WORKERS));
        let mut tasks = JoinSet::new();
        for w in 0..WORKERS {
            let cp_store = Arc::clone(&cp_store);
            let task_store = Arc::clone(&task_store);
            let barrier = Arc::clone(&barrier);
            tasks.spawn(async move {
                barrier.wait().await;
                let tid = format!("file-cp-thread-{w}");
                for i in 0..OPS_PER_WORKER {
                    cp_store
                        .create(checkpoint_record(
                            &format!("cp-{w}-{i}"),
                            &tid,
                            i as u64 + 1,
                        ))
                        .await
                        .unwrap_or_else(|e| panic!("cp worker {w} op {i}: {e}"));
                    task_store
                        .save(&task_record(&format!("task-{w}-{i}")))
                        .await
                        .unwrap_or_else(|e| panic!("task worker {w} op {i}: {e}"));
                }
            });
        }
        while let Some(res) = tasks.join_next().await {
            res.unwrap();
        }
        for w in 0..WORKERS {
            let tid = format!("file-cp-thread-{w}");
            assert_eq!(cp_store.list(&tid).await.unwrap().len(), OPS_PER_WORKER);
        }
        assert_eq!(
            task_store.load_all().await.unwrap().len(),
            WORKERS * OPS_PER_WORKER
        );
        cp_store.close().await;
        task_store.close().await;
    })
    .await
    .expect("file-backed checkpoint/task store concurrency exceeded deadline");
}
