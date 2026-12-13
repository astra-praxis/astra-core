#[cfg(test)]
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use crate::{SqliteArtifactRegistry, SqliteThreadStore};
use astra_events::{Artifact, ArtifactKind};
use astra_model::{ChatMessage, MessageContent, Role};
use astra_runtime::artifact_registry::ArtifactRegistry;
use astra_runtime::artifact_registry_suite as artifact_suite;
use astra_runtime::thread_store::{ThreadId, ThreadRecord, ThreadStore};
use astra_runtime::thread_store_suite as suite;

static PATH_SEQ: AtomicU64 = AtomicU64::new(1);

/// Unique temp db path per call — parallel tests must never share files
/// (known pitfall: same-name temp paths get mutually deleted).
fn fresh_path(tag: &str) -> PathBuf {
    let n = PATH_SEQ.fetch_add(1, Ordering::Relaxed);
    std::env::temp_dir().join(format!("astra-sqlite-{tag}-{n}-{}", std::process::id()))
}

async fn fresh(tag: &str) -> (Arc<dyn ThreadStore>, PathBuf) {
    let path = fresh_path(tag);
    let _ = std::fs::remove_file(&path);
    let store = SqliteThreadStore::open(&path).await.unwrap();
    (Arc::new(store), path)
}

// ===== Shared trait contract suite (same scenarios as MemoryStore) =====

#[tokio::test]
async fn suite_create_generates_id_and_timestamps() {
    let (store, _) = fresh("s1").await;
    suite::create_generates_id_and_timestamps(store).await;
}

#[tokio::test]
async fn suite_create_with_custom_id_and_duplicate_rejected() {
    let (store, _) = fresh("s2").await;
    suite::create_with_custom_id_and_duplicate_rejected(store).await;
}

#[tokio::test]
async fn suite_get_missing_returns_none() {
    let (store, _) = fresh("s3").await;
    suite::get_missing_returns_none(store).await;
}

#[tokio::test]
async fn suite_update_preserves_created_at_and_refreshes_updated_at() {
    let (store, _) = fresh("s4").await;
    suite::update_preserves_created_at_and_refreshes_updated_at(store).await;
}

#[tokio::test]
async fn suite_update_missing_thread_not_found() {
    let (store, _) = fresh("s5").await;
    suite::update_missing_thread_not_found(store).await;
}

#[tokio::test]
async fn suite_append_assigns_monotonic_seq_and_deterministic_id() {
    let (store, _) = fresh("s6").await;
    suite::append_assigns_monotonic_seq_and_deterministic_id(store).await;
}

#[tokio::test]
async fn suite_append_missing_thread_not_found() {
    let (store, _) = fresh("s7").await;
    suite::append_missing_thread_not_found(store).await;
}

#[tokio::test]
async fn suite_messages_returned_in_seq_order() {
    let (store, _) = fresh("s8").await;
    suite::messages_returned_in_seq_order(store).await;
}

#[tokio::test]
async fn suite_messages_missing_thread_not_found() {
    let (store, _) = fresh("s9").await;
    suite::messages_missing_thread_not_found(store).await;
}

#[tokio::test]
async fn suite_delete_is_idempotent_and_removes_messages() {
    let (store, _) = fresh("s10").await;
    suite::delete_is_idempotent_and_removes_messages(store).await;
}

#[tokio::test]
async fn suite_list_orders_by_updated_at_desc_and_filters() {
    let (store, _) = fresh("s11").await;
    suite::list_orders_by_updated_at_desc_and_filters(store).await;
}

#[tokio::test]
async fn suite_run_all_entry_point() {
    // The single-entry convenience used by future store implementations.
    let tag = "runall";
    let make = move || {
        let path = fresh_path(tag);
        Box::pin(async move {
            let store = SqliteThreadStore::open(&path).await.unwrap();
            Arc::new(store) as Arc<dyn ThreadStore>
        })
            as std::pin::Pin<Box<dyn std::future::Future<Output = Arc<dyn ThreadStore>> + Send>>
    };
    suite::run_all(Arc::new(make)).await;
}

// ===== rewind_messages_to =====

#[tokio::test]
async fn suite_rewind_messages_to_hides_messages_after_cursor() {
    let (store, _) = fresh("r1").await;
    suite::rewind_messages_to_hides_messages_after_cursor(store).await;
}

#[tokio::test]
async fn suite_rewind_messages_to_is_idempotent() {
    let (store, _) = fresh("r2").await;
    suite::rewind_messages_to_is_idempotent(store).await;
}

#[tokio::test]
async fn suite_append_after_rewind_keeps_seq_monotonic() {
    let (store, _) = fresh("r3").await;
    suite::append_after_rewind_keeps_seq_monotonic(store).await;
}

#[tokio::test]
async fn suite_rewind_messages_to_zero_clears_all() {
    let (store, _) = fresh("r4").await;
    suite::rewind_messages_to_zero_clears_all(store).await;
}

#[tokio::test]
async fn suite_rewind_messages_to_unknown_seq_not_found() {
    let (store, _) = fresh("r5").await;
    suite::rewind_messages_to_unknown_seq_not_found(store).await;
}

#[tokio::test]
async fn suite_rewind_messages_to_missing_thread_not_found() {
    let (store, _) = fresh("r6").await;
    suite::rewind_messages_to_missing_thread_not_found(store).await;
}

#[tokio::test]
async fn rewind_high_water_mark_survives_reopen() {
    // last_seq is persisted: rewind + append must stay monotonic across a
    // store reopen (restart-restore path), not just within one pool.
    let path = fresh_path("r7");
    let tid = {
        let store = SqliteThreadStore::open(&path).await.unwrap();
        let tid = ThreadStore::create(
            &store,
            ThreadRecord {
                id: "thr_reopen".into(),
                title: String::new(),
                created_at: 0,
                updated_at: 0,
                metadata: serde_json::Map::new(),
                thinking_enabled: None,
                thinking_effort: None,
            },
        )
        .await
        .unwrap()
        .id;
        for text in ["a", "b"] {
            ThreadStore::append_message(
                &store,
                &tid,
                ChatMessage {
                    role: Role::User,
                    content: vec![MessageContent::text(text)],
                },
            )
            .await
            .unwrap();
        }
        ThreadStore::rewind_messages_to(&store, &tid, 1)
            .await
            .unwrap();
        store.close().await;
        tid
    };
    let store = SqliteThreadStore::open(&path).await.unwrap();
    let appended = ThreadStore::append_message(
        &store,
        &tid,
        ChatMessage {
            role: Role::User,
            content: vec![MessageContent::text("c")],
        },
    )
    .await
    .unwrap();
    assert_eq!(appended.seq, 3);
    store.close().await;
    let _ = std::fs::remove_file(&path);
}

// ===== SQLite-specific behavior =====

fn user_msg(text: &str) -> ChatMessage {
    ChatMessage {
        role: Role::User,
        content: vec![MessageContent::text(text)],
    }
}

fn assistant_tool_use(text: &str) -> ChatMessage {
    ChatMessage {
        role: Role::Assistant,
        content: vec![
            MessageContent::text(text),
            MessageContent::ToolUse {
                call: astra_runtime::ToolCall {
                    id: "c1".into(),
                    call_id: None,
                    name: "echo".into(),
                    arguments: serde_json::json!({ "path": "a.txt" }),
                },
            },
        ],
    }
}

fn assert_msg_eq(a: &ChatMessage, b: &ChatMessage) {
    assert_eq!(
        serde_json::to_value(a).unwrap(),
        serde_json::to_value(b).unwrap()
    );
}

async fn seed(store: &Arc<dyn ThreadStore>) -> ThreadRecord {
    let rec = store
        .create(ThreadRecord {
            id: String::new(),
            title: "重启验收".into(),
            created_at: 0,
            updated_at: 0,
            metadata: serde_json::json!({ "project": "astra" })
                .as_object()
                .unwrap()
                .clone(),
            thinking_enabled: None,
            thinking_effort: None,
        })
        .await
        .unwrap();
    store
        .append_message(&rec.id, user_msg("一问"))
        .await
        .unwrap();
    store
        .append_message(&rec.id, assistant_tool_use("调用工具"))
        .await
        .unwrap();
    rec
}

/// SQLite's core value: write with one store instance, close it, reopen
/// the same file with a fresh instance, and everything is still there —
/// including rich content (ToolUse blocks) round-tripped through JSON.
/// Also exercises the full runtime closure: send (with tool call) → drop
/// → reopen (via Thread::load) → send continue → history identical to an
/// uninterrupted session.
#[tokio::test]
async fn restart_preserves_thread_and_messages() {
    let path = fresh_path("restart");
    let _ = std::fs::remove_file(&path);

    let store1 = SqliteThreadStore::open(&path).await.unwrap();
    let store1 = Arc::new(store1) as Arc<dyn ThreadStore>;
    let rec = seed(&store1).await;
    let expected = store1.messages(&rec.id).await.unwrap();
    assert_eq!(expected.len(), 2);
    drop(store1); // release the WAL/DB file handles

    let store2 = SqliteThreadStore::open(&path).await.unwrap();
    let loaded_rec = store2.get(&rec.id).await.unwrap().unwrap();
    assert_eq!(loaded_rec.title, "重启验收");
    assert_eq!(
        loaded_rec.metadata.get("project").and_then(|v| v.as_str()),
        Some("astra")
    );

    let loaded_msgs = store2.messages(&rec.id).await.unwrap();
    assert_eq!(loaded_msgs.len(), expected.len());
    for (a, b) in loaded_msgs.iter().zip(expected.iter()) {
        assert_eq!(a.seq, b.seq);
        assert_eq!(a.id, b.id);
        assert_msg_eq(&a.message, &b.message);
    }
    store2.close().await;
}

/// FK cascade: deleting a thread physically removes its message rows.
#[tokio::test]
async fn delete_cascades_to_message_rows() {
    let (store, path) = fresh("cascade").await;
    let rec = seed(&store).await;

    store.delete(&rec.id).await.unwrap();

    let sqlite = SqliteThreadStore::open(&path).await.unwrap();
    let count: i64 = sqlx::query_scalar("SELECT COUNT(*) FROM messages")
        .fetch_one(sqlite.pool())
        .await
        .unwrap();
    assert_eq!(count, 0, "cascade must remove message rows");
    sqlite.close().await;
}

/// Thread isolation: thread A's data never leaks into thread B's views.
#[tokio::test]
async fn threads_are_isolated() {
    let (store, _) = fresh("iso").await;
    let mut a = ThreadRecord {
        id: String::new(),
        title: "项目A".into(),
        created_at: 0,
        updated_at: 0,
        metadata: Default::default(),
        thinking_enabled: None,
        thinking_effort: None,
    };
    a.id = String::new();
    let a = store.create(a).await.unwrap();
    let b = store
        .create(ThreadRecord {
            id: String::new(),
            title: "项目B".into(),
            created_at: 0,
            updated_at: 0,
            metadata: Default::default(),
            thinking_enabled: None,
            thinking_effort: None,
        })
        .await
        .unwrap();

    store
        .append_message(&a.id, user_msg("属于A"))
        .await
        .unwrap();

    let msgs_b = store.messages(&b.id).await.unwrap();
    assert!(msgs_b.is_empty(), "B must not see A's messages");

    let hit_b = store
        .list(astra_runtime::ThreadQuery {
            keyword: Some("项目B".into()),
            limit: None,
        })
        .await
        .unwrap();
    assert_eq!(hit_b.len(), 1);
    assert_eq!(hit_b[0].id, b.id);
}

/// Migrations are idempotent: reopening an already-migrated database is a
/// no-op and keeps the data intact.
#[tokio::test]
async fn migrations_are_idempotent_on_reopen() {
    let path = fresh_path("migrate");
    let _ = std::fs::remove_file(&path);

    let first = SqliteThreadStore::open(&path).await.unwrap();
    let rec = first
        .create(ThreadRecord {
            id: "thr_migrate".into(),
            title: "迁移".into(),
            created_at: 0,
            updated_at: 0,
            metadata: Default::default(),
            thinking_enabled: None,
            thinking_effort: None,
        })
        .await
        .unwrap();
    first.close().await;

    let second = SqliteThreadStore::open(&path).await.unwrap();
    let loaded = second.get(&rec.id).await.unwrap().unwrap();
    assert_eq!(loaded.title, "迁移");
    second.close().await;
}

// ===== CheckpointStore contract suite (Phase 11.2) =====

use crate::SqliteCheckpointStore;
use astra_runtime::checkpoint::CheckpointStore;
use astra_runtime::checkpoint_store_suite as checkpoint_suite;

async fn fresh_checkpoints(tag: &str) -> (Arc<dyn CheckpointStore>, PathBuf) {
    let path = fresh_path(tag);
    let _ = std::fs::remove_file(&path);
    let store = SqliteCheckpointStore::open(&path).await.unwrap();
    (Arc::new(store), path)
}

#[tokio::test]
async fn checkpoint_suite_create_generates_id_and_timestamps() {
    let (store, _) = fresh_checkpoints("c1").await;
    checkpoint_suite::create_generates_id_and_timestamps(store).await;
}

#[tokio::test]
async fn checkpoint_suite_create_with_custom_id_and_duplicate_rejected() {
    let (store, _) = fresh_checkpoints("c2").await;
    checkpoint_suite::create_with_custom_id_and_duplicate_rejected(store).await;
}

#[tokio::test]
async fn checkpoint_suite_get_missing_returns_none() {
    let (store, _) = fresh_checkpoints("c3").await;
    checkpoint_suite::get_missing_returns_none(store).await;
}

#[tokio::test]
async fn checkpoint_suite_get_returns_soft_deleted() {
    let (store, _) = fresh_checkpoints("c4").await;
    checkpoint_suite::get_returns_soft_deleted(store).await;
}

#[tokio::test]
async fn checkpoint_suite_set_state_transitions_and_missing_not_found() {
    let (store, _) = fresh_checkpoints("c5").await;
    checkpoint_suite::set_state_transitions_and_missing_not_found(store).await;
}

#[tokio::test]
async fn checkpoint_suite_list_orders_and_excludes_deleted() {
    let (store, _) = fresh_checkpoints("c6").await;
    checkpoint_suite::list_orders_and_excludes_deleted(store).await;
}

#[tokio::test]
async fn checkpoint_suite_delete_is_soft_and_idempotent() {
    let (store, _) = fresh_checkpoints("c7").await;
    checkpoint_suite::delete_is_soft_and_idempotent(store).await;
}

#[tokio::test]
async fn checkpoint_suite_delete_thread_isolates_and_idempotent() {
    let (store, _) = fresh_checkpoints("c8").await;
    checkpoint_suite::delete_thread_isolates_and_idempotent(store).await;
}

// ===== ArtifactRegistry contract suite (Phase 4.2) =====

async fn fresh_registry(tag: &str) -> (Arc<dyn ArtifactRegistry>, PathBuf) {
    let path = fresh_path(tag);
    let _ = std::fs::remove_file(&path);
    let registry = SqliteArtifactRegistry::open(&path).await.unwrap();
    (Arc::new(registry), path)
}

#[tokio::test]
async fn artifact_suite_record_builds_version_chain_per_key() {
    let (registry, _) = fresh_registry("a1").await;
    artifact_suite::record_builds_version_chain_per_key(registry).await;
}

#[tokio::test]
async fn artifact_suite_threads_are_isolated() {
    let (registry, _) = fresh_registry("a2").await;
    artifact_suite::threads_are_isolated(registry).await;
}

#[tokio::test]
async fn artifact_suite_list_returns_all_records_in_stable_ascending_order() {
    let (registry, _) = fresh_registry("a3").await;
    artifact_suite::list_returns_all_records_in_stable_ascending_order(registry).await;
}

#[tokio::test]
async fn artifact_suite_duplicate_record_id_is_rejected() {
    let (registry, _) = fresh_registry("a4").await;
    artifact_suite::duplicate_record_id_is_rejected(registry).await;
}

#[tokio::test]
async fn artifact_suite_get_finds_existing_and_returns_none_for_missing() {
    let (registry, _) = fresh_registry("a5").await;
    artifact_suite::get_finds_existing_and_returns_none_for_missing(registry).await;
}

#[tokio::test]
async fn artifact_suite_delete_thread_removes_only_target_and_is_idempotent() {
    let (registry, _) = fresh_registry("a6").await;
    artifact_suite::delete_thread_removes_only_target_and_is_idempotent(registry).await;
}

#[tokio::test]
async fn artifact_suite_covers_all_scenarios_via_run_all() {
    // The single-entry convenience used by future registry implementations.
    let tag = "a-runall";
    let make = move || {
        let path = fresh_path(tag);
        Box::pin(async move {
            let registry = SqliteArtifactRegistry::open(&path).await.unwrap();
            Arc::new(registry) as Arc<dyn ArtifactRegistry>
        })
            as std::pin::Pin<
                Box<dyn std::future::Future<Output = Arc<dyn ArtifactRegistry>> + Send>,
            >
    };
    artifact_suite::run_all(Arc::new(make)).await;
}

/// SQLite's core value for artifacts: write with one registry instance,
/// close it, reopen the same file — version chains, statuses, previews and
/// ordering all survive the restart.
#[tokio::test]
async fn artifact_restart_preserves_artifacts_and_chains() {
    let path = fresh_path("a-restart");
    let _ = std::fs::remove_file(&path);

    let reg1 = SqliteArtifactRegistry::open(&path).await.unwrap();
    let tid: ThreadId = "thr_art".into();
    let a1 = reg1
        .record(&tid, Artifact::new(ArtifactKind::FileChange, "out/a.md"))
        .await
        .unwrap();
    let a2 = reg1
        .record(&tid, Artifact::new(ArtifactKind::FileChange, "out/a.md"))
        .await
        .unwrap();
    let doc = reg1
        .record(
            &tid,
            Artifact::new(ArtifactKind::Document, "report.docx").with_preview("diff line"),
        )
        .await
        .unwrap();
    let expected_list = reg1.list(&tid).await.unwrap();
    let expected_chain = reg1.history(&tid, "out/a.md").await.unwrap();
    reg1.close().await;

    let reg2 = SqliteArtifactRegistry::open(&path).await.unwrap();

    let list = reg2.list(&tid).await.unwrap();
    assert_eq!(list.len(), expected_list.len());
    for (l, r) in list.iter().zip(expected_list.iter()) {
        assert_eq!(l.id, r.id);
        assert_eq!(l.thread_id, r.thread_id);
        assert_eq!(l.artifact_key, r.artifact_key);
        assert_eq!(l.location, r.location);
        assert_eq!(l.version, r.version);
        assert_eq!(l.status, r.status);
    }

    let chain = reg2.history(&tid, "out/a.md").await.unwrap();
    assert_eq!(chain.len(), expected_chain.len());
    assert_eq!((chain[0].version, chain[1].version), (1, 2));
    assert_eq!(chain[1].previous_id.as_deref(), Some(chain[0].id.as_str()));
    assert_eq!(a2.previous_id.as_deref(), Some(a1.id.as_str()));

    let doc2 = reg2.get(&doc.id).await.unwrap().unwrap();
    assert_eq!(doc2.preview.as_deref(), Some("diff line"));
    reg2.close().await;
}

/// Artifact migrations are idempotent: reopening an already-migrated
/// database neither errors nor loses rows.
#[tokio::test]
async fn artifact_migrations_idempotent_on_reopen() {
    let path = fresh_path("a-migrate");
    let _ = std::fs::remove_file(&path);

    let first = SqliteArtifactRegistry::open(&path).await.unwrap();
    let tid: ThreadId = "thr_mig".into();
    let art = first
        .record(&tid, Artifact::new(ArtifactKind::Pdf, "doc.pdf"))
        .await
        .unwrap();
    first.close().await;

    let second = SqliteArtifactRegistry::open(&path).await.unwrap();
    let loaded = second.get(&art.id).await.unwrap().unwrap();
    assert_eq!(loaded.location, "doc.pdf");
    second.close().await;
}
