//! Shared ThreadStore contract test suite.
//!
//! Compiled only under `cfg(any(test, feature = "test-suite"))` — it never
//! ships in production builds. Every `ThreadStore` implementation must pass
//! the full suite:
//!
//! - `InMemoryThreadStore`: contract baseline (astra-runtime own tests)
//! - `SqliteThreadStore`: sqlite crate dev-dependency enables the feature
//! - future stores (Postgres / cloud): adopt the same suite
//!
//! Each scenario is a standalone `pub async fn` taking a fresh
//! `Arc<dyn ThreadStore>` so per-store test wrappers stay one-liners and
//! failures report granularly. `run_all` chains every scenario for stores
//! that prefer a single entry point.

use std::sync::Arc;

use astra_error::Error;
use astra_model::{ChatMessage, MessageContent, Role};

use crate::thread_store::{ThreadQuery, ThreadRecord, ThreadStore};

fn blank_record() -> ThreadRecord {
    ThreadRecord {
        id: String::new(),
        title: String::new(),
        created_at: 0,
        updated_at: 0,
        metadata: serde_json::Map::new(),
        thinking_enabled: None,
        thinking_effort: None,
    }
}

fn user_msg(text: &str) -> ChatMessage {
    ChatMessage {
        role: Role::User,
        content: vec![MessageContent::text(text)],
    }
}

fn assert_msg_eq(a: &ChatMessage, b: &ChatMessage) {
    assert_eq!(
        serde_json::to_value(a).unwrap(),
        serde_json::to_value(b).unwrap()
    );
}

/// Scenario 1: generated ids carry the canonical format and fresh timestamps.
pub async fn create_generates_id_and_timestamps(store: Arc<dyn ThreadStore>) {
    let rec = store.create(blank_record()).await.unwrap();
    assert!(rec.id.starts_with("thr_"));
    assert!(rec.created_at > 0);
    assert_eq!(rec.created_at, rec.updated_at);
}

/// Scenario 2: host-supplied ids are honored; duplicates are rejected.
pub async fn create_with_custom_id_and_duplicate_rejected(store: Arc<dyn ThreadStore>) {
    let mut rec = blank_record();
    rec.id = "thr_custom".into();
    let created = store.create(rec.clone()).await.unwrap();
    assert_eq!(created.id, "thr_custom");
    assert!(store.create(rec).await.is_err());
}

/// Scenario 3: get on a missing id returns None (not an error).
pub async fn get_missing_returns_none(store: Arc<dyn ThreadStore>) {
    assert!(store.get(&"thr_none".into()).await.unwrap().is_none());
}

/// Scenario 4: update preserves created_at, refreshes updated_at, and never
/// touches messages.
pub async fn update_preserves_created_at_and_refreshes_updated_at(store: Arc<dyn ThreadStore>) {
    let mut rec = store.create(blank_record()).await.unwrap();
    let created_at = rec.created_at;
    rec.title = "renamed".into();
    store.update(rec).await.unwrap();

    let listed = store.list(ThreadQuery::default()).await.unwrap();
    assert_eq!(listed.len(), 1);
    assert_eq!(listed[0].title, "renamed");
    assert_eq!(listed[0].created_at, created_at);
    assert!(listed[0].updated_at >= created_at);
}

/// Scenario 5: update on a missing thread is NotFound.
pub async fn update_missing_thread_not_found(store: Arc<dyn ThreadStore>) {
    let mut rec = blank_record();
    rec.id = "thr_missing".into();
    match store.update(rec).await {
        Err(Error::NotFound(_)) => {}
        other => panic!("expected NotFound, got {other:?}"),
    }
}

/// Scenario 6: append assigns monotonic seq (1-based) and deterministic ids.
pub async fn append_assigns_monotonic_seq_and_deterministic_id(store: Arc<dyn ThreadStore>) {
    let rec = store.create(blank_record()).await.unwrap();
    let m1 = store
        .append_message(&rec.id, user_msg("hello"))
        .await
        .unwrap();
    let m2 = store
        .append_message(&rec.id, user_msg("world"))
        .await
        .unwrap();
    assert_eq!(m1.seq, 1);
    assert_eq!(m2.seq, 2);
    assert_eq!(m1.id, format!("msg_{}_1", rec.id));
    assert_eq!(m2.id, format!("msg_{}_2", rec.id));
    assert_msg_eq(&m1.message, &user_msg("hello"));
}

/// Scenario 7: append on a missing thread is NotFound (no implicit create).
pub async fn append_missing_thread_not_found(store: Arc<dyn ThreadStore>) {
    match store
        .append_message(&"thr_none".into(), user_msg("x"))
        .await
    {
        Err(Error::NotFound(_)) => {}
        other => panic!("expected NotFound, got {other:?}"),
    }
}

/// Scenario 8: messages come back in seq order with content round-tripped.
pub async fn messages_returned_in_seq_order(store: Arc<dyn ThreadStore>) {
    let rec = store.create(blank_record()).await.unwrap();
    for i in 0..3 {
        store
            .append_message(&rec.id, user_msg(&format!("m{i}")))
            .await
            .unwrap();
    }
    let msgs = store.messages(&rec.id).await.unwrap();
    assert_eq!(msgs.len(), 3);
    assert_eq!(
        serde_json::to_value(&msgs[0].message.content[0]).unwrap(),
        serde_json::to_value(MessageContent::text("m0")).unwrap()
    );
    assert_eq!(msgs[2].seq, 3);
}

/// Scenario 9: messages on a missing thread is NotFound.
pub async fn messages_missing_thread_not_found(store: Arc<dyn ThreadStore>) {
    match store.messages(&"thr_none".into()).await {
        Err(Error::NotFound(_)) => {}
        other => panic!("expected NotFound, got {other:?}"),
    }
}

/// Scenario 10: delete is idempotent and removes the thread's messages.
pub async fn delete_is_idempotent_and_removes_messages(store: Arc<dyn ThreadStore>) {
    let rec = store.create(blank_record()).await.unwrap();
    store.append_message(&rec.id, user_msg("x")).await.unwrap();
    store.delete(&rec.id).await.unwrap();
    store.delete(&rec.id).await.unwrap(); // idempotent
    assert!(store.get(&rec.id).await.unwrap().is_none());
    assert!(store.messages(&rec.id).await.is_err());
}

/// Scenario 11: list orders by updated_at desc (stable id tiebreak), filters
/// by case-insensitive title substring, and honors limit.
pub async fn list_orders_by_updated_at_desc_and_filters(store: Arc<dyn ThreadStore>) {
    let mut a = blank_record();
    a.title = "投标项目A".into();
    let a = store.create(a).await.unwrap();
    let mut b = blank_record();
    b.title = "校园项目B".into();
    let b = store.create(b).await.unwrap();

    // Touch A afterwards → A is most recently used.
    store
        .append_message(&a.id, user_msg("later"))
        .await
        .unwrap();

    let all = store.list(ThreadQuery::default()).await.unwrap();
    assert_eq!(all.len(), 2);
    assert_eq!(all[0].id, a.id, "most recently updated first");
    assert_eq!(all[1].id, b.id);

    let hit = store
        .list(ThreadQuery {
            keyword: Some("投标".into()),
            limit: None,
        })
        .await
        .unwrap();
    assert_eq!(hit.len(), 1);
    assert_eq!(hit[0].id, a.id);

    let limited = store
        .list(ThreadQuery {
            keyword: None,
            limit: Some(1),
        })
        .await
        .unwrap();
    assert_eq!(limited.len(), 1);
    assert_eq!(limited[0].id, a.id);
}

/// Scenario 12: thinking fields round-trip through create/get/update
/// (additive ThreadRecord fields; old rows deserialize as None).
pub async fn thinking_fields_roundtrip_through_create_and_update(store: Arc<dyn ThreadStore>) {
    let mut rec = blank_record();
    rec.thinking_enabled = Some(true);
    rec.thinking_effort = Some("high".into());
    let created = store.create(rec).await.unwrap();
    assert_eq!(created.thinking_enabled, Some(true));
    let got = store.get(&created.id).await.unwrap().unwrap();
    assert_eq!(got.thinking_enabled, Some(true));
    assert_eq!(got.thinking_effort.as_deref(), Some("high"));

    let mut updated = got.clone();
    updated.thinking_enabled = Some(false);
    updated.thinking_effort = None;
    store.update(updated).await.unwrap();
    let after = store.get(&created.id).await.unwrap().unwrap();
    assert_eq!(after.thinking_enabled, Some(false));
    assert_eq!(after.thinking_effort, None);
}

/// Convenience: run the full suite against a factory that builds a fresh
/// store per scenario.
pub type StoreFactory = Arc<
    dyn Fn() -> std::pin::Pin<Box<dyn std::future::Future<Output = Arc<dyn ThreadStore>> + Send>>
        + Send
        + Sync,
>;

// ===== rewind_messages_to =====

/// Scenario: rewind makes messages after the cursor unobservable.
pub async fn rewind_messages_to_hides_messages_after_cursor(store: Arc<dyn ThreadStore>) {
    let tid = store.create(blank_record()).await.unwrap().id;
    for text in ["a", "b", "c"] {
        store.append_message(&tid, user_msg(text)).await.unwrap();
    }
    store.rewind_messages_to(&tid, 2).await.unwrap();
    let msgs = store.messages(&tid).await.unwrap();
    assert_eq!(msgs.len(), 2);
    assert_eq!(msgs.last().unwrap().seq, 2);
}

/// Scenario: rewinding to the current cursor is an Ok no-op (restore retry
/// safety depends on this).
pub async fn rewind_messages_to_is_idempotent(store: Arc<dyn ThreadStore>) {
    let tid = store.create(blank_record()).await.unwrap().id;
    for text in ["a", "b", "c"] {
        store.append_message(&tid, user_msg(text)).await.unwrap();
    }
    store.rewind_messages_to(&tid, 2).await.unwrap();
    store.rewind_messages_to(&tid, 2).await.unwrap();
    let msgs = store.messages(&tid).await.unwrap();
    assert_eq!(msgs.len(), 2);
}

/// Scenario: the next append after a rewind continues from the high-water
/// mark — seq is never reused (protects msg_{thread_id}_{seq} anchors).
pub async fn append_after_rewind_keeps_seq_monotonic(store: Arc<dyn ThreadStore>) {
    let tid = store.create(blank_record()).await.unwrap().id;
    for text in ["a", "b", "c"] {
        store.append_message(&tid, user_msg(text)).await.unwrap();
    }
    store.rewind_messages_to(&tid, 1).await.unwrap();
    let appended = store.append_message(&tid, user_msg("d")).await.unwrap();
    assert_eq!(appended.seq, 4);
    assert_eq!(appended.id, format!("msg_{tid}_4"));
    let msgs = store.messages(&tid).await.unwrap();
    let seqs: Vec<u64> = msgs.iter().map(|m| m.seq).collect();
    assert_eq!(seqs, vec![1, 4]);
}

/// Scenario: seq = 0 clears every message (checkpoint on an empty thread),
/// and the high-water mark still advances from the pre-rewind max.
pub async fn rewind_messages_to_zero_clears_all(store: Arc<dyn ThreadStore>) {
    let tid = store.create(blank_record()).await.unwrap().id;
    for text in ["a", "b"] {
        store.append_message(&tid, user_msg(text)).await.unwrap();
    }
    store.rewind_messages_to(&tid, 0).await.unwrap();
    assert!(store.messages(&tid).await.unwrap().is_empty());
    let appended = store.append_message(&tid, user_msg("c")).await.unwrap();
    assert_eq!(appended.seq, 3);
}

/// Scenario: a cursor with no message row is NotFound — including a seq that
/// was already rewound away (checkpoint unreachable once conversation rewound
/// past it) and a seq beyond the high-water mark.
pub async fn rewind_messages_to_unknown_seq_not_found(store: Arc<dyn ThreadStore>) {
    let tid = store.create(blank_record()).await.unwrap().id;
    for text in ["a", "b"] {
        store.append_message(&tid, user_msg(text)).await.unwrap();
    }
    // Beyond the high-water mark: no such row.
    let err = store.rewind_messages_to(&tid, 5).await.unwrap_err();
    assert!(matches!(err, Error::NotFound(_)));
    // Rewound away: seq 2's row is gone after rewinding to 1, so rewinding
    // back "forward" to it is NotFound (checkpoint unreachable semantics).
    store.rewind_messages_to(&tid, 1).await.unwrap();
    let err = store.rewind_messages_to(&tid, 2).await.unwrap_err();
    assert!(matches!(err, Error::NotFound(_)));
}

/// Scenario: rewinding a missing thread is NotFound (never implicitly creates).
pub async fn rewind_messages_to_missing_thread_not_found(store: Arc<dyn ThreadStore>) {
    let err = store
        .rewind_messages_to(&"thr_missing".to_owned(), 1)
        .await
        .unwrap_err();
    assert!(matches!(err, Error::NotFound(_)));
}

pub async fn run_all(make: StoreFactory) {
    create_generates_id_and_timestamps(make().await).await;
    create_with_custom_id_and_duplicate_rejected(make().await).await;
    get_missing_returns_none(make().await).await;
    update_preserves_created_at_and_refreshes_updated_at(make().await).await;
    update_missing_thread_not_found(make().await).await;
    append_assigns_monotonic_seq_and_deterministic_id(make().await).await;
    append_missing_thread_not_found(make().await).await;
    messages_returned_in_seq_order(make().await).await;
    messages_missing_thread_not_found(make().await).await;
    delete_is_idempotent_and_removes_messages(make().await).await;
    list_orders_by_updated_at_desc_and_filters(make().await).await;
    thinking_fields_roundtrip_through_create_and_update(make().await).await;
    rewind_messages_to_hides_messages_after_cursor(make().await).await;
    rewind_messages_to_is_idempotent(make().await).await;
    append_after_rewind_keeps_seq_monotonic(make().await).await;
    rewind_messages_to_zero_clears_all(make().await).await;
    rewind_messages_to_unknown_seq_not_found(make().await).await;
    rewind_messages_to_missing_thread_not_found(make().await).await;
}
