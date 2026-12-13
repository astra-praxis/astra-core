//! Shared CheckpointStore contract test suite.
//!
//! Compiled only under `cfg(any(test, feature = "test-suite"))` — it never
//! ships in production builds. Every `CheckpointStore` implementation must
//! pass the full suite:
//!
//! - `InMemoryCheckpointStore`: contract baseline (astra-core own tests)
//! - `SqliteCheckpointStore`: sqlite crate dev-dependency enables the feature
//!
//! Mirrors `thread_store_suite`: each scenario is a standalone `pub async fn`
//! taking a fresh `Arc<dyn CheckpointStore>` so per-store test wrappers stay
//! one-liners and failures report granularly.

use std::sync::Arc;

use astra_error::Error;

use crate::checkpoint::{
    CheckpointArtifactRef, CheckpointKind, CheckpointRecord, CheckpointState, CheckpointStore,
    WorkspaceSnapshot,
};

fn record(thread_id: &str) -> CheckpointRecord {
    CheckpointRecord {
        id: String::new(),
        thread_id: thread_id.to_owned(),
        kind: CheckpointKind::Manual,
        state: CheckpointState::Created,
        thread_seq: 0,
        workspace: None,
        artifacts: Vec::new(),
        parent_id: None,
        prompt_hash: None,
        created_at: 0,
        deleted_at: None,
    }
}

/// Scenario 1: generated ids carry the canonical format and fresh timestamps;
/// caller-supplied `state`/`created_at`/`deleted_at` are forced to defaults.
pub async fn create_generates_id_and_timestamps(store: Arc<dyn CheckpointStore>) {
    let mut rec = record("t1");
    rec.state = CheckpointState::Failed; // must be forced back to Created
    rec.created_at = 1; // must be overwritten
    rec.deleted_at = Some(2); // must be cleared
    let created = store.create(rec).await.unwrap();
    assert!(created.id.starts_with("ckpt_"));
    assert_eq!(created.state, CheckpointState::Created);
    assert!(created.created_at > 0);
    assert!(created.deleted_at.is_none());
}

/// Scenario 2: host-supplied ids are honored; duplicates are rejected
/// (never silently overwritten — aligns with ThreadStore).
pub async fn create_with_custom_id_and_duplicate_rejected(store: Arc<dyn CheckpointStore>) {
    let mut rec = record("t1");
    rec.id = "ckpt_custom".into();
    let created = store.create(rec.clone()).await.unwrap();
    assert_eq!(created.id, "ckpt_custom");
    match store.create(rec).await {
        Err(err) => assert!(!matches!(err, Error::NotFound(_))),
        Ok(dup) => panic!("duplicate create must fail, got {dup:?}"),
    }
}

/// Scenario 3: get on a missing id returns None (not an error).
pub async fn get_missing_returns_none(store: Arc<dyn CheckpointStore>) {
    assert!(store.get(&"ckpt_none".into()).await.unwrap().is_none());
}

/// Scenario 4: get returns soft-deleted records.
pub async fn get_returns_soft_deleted(store: Arc<dyn CheckpointStore>) {
    let mut rec = record("t1");
    rec.id = "ckpt_gone".into();
    let created = store.create(rec).await.unwrap();
    store.delete(&created.id).await.unwrap();
    let got = store.get(&created.id).await.unwrap().unwrap();
    assert!(got.deleted_at.is_some());
}

/// Scenario 5: state transitions persist; missing id is NotFound.
pub async fn set_state_transitions_and_missing_not_found(store: Arc<dyn CheckpointStore>) {
    let created = store.create(record("t1")).await.unwrap();
    for state in [
        CheckpointState::Restoring,
        CheckpointState::Restored,
        CheckpointState::Failed,
        CheckpointState::Restoring, // Failed→Restoring retry is legal
    ] {
        store.set_state(&created.id, state).await.unwrap();
        let got = store.get(&created.id).await.unwrap().unwrap();
        assert_eq!(got.state, state);
    }
    match store
        .set_state(&"ckpt_none".into(), CheckpointState::Restored)
        .await
    {
        Err(Error::NotFound(_)) => {}
        other => panic!("expected NotFound, got {other:?}"),
    }
}

/// Scenario 6: list is scoped to the thread, excludes soft-deleted rows, and
/// orders by `created_at` ascending with id as the stable tie-break.
pub async fn list_orders_and_excludes_deleted(store: Arc<dyn CheckpointStore>) {
    let mut a = record("t1");
    a.id = "ckpt_a".into();
    a.kind = CheckpointKind::BeforeTurn;
    a.thread_seq = 3;
    a.workspace = Some(WorkspaceSnapshot::Git {
        version: 1,
        commit: "abc123".into(),
        root: "/tmp/proj".into(),
    });
    a.artifacts = vec![CheckpointArtifactRef {
        record_id: "art_1".into(),
        artifact_key: "out/report.docx".into(),
        version: 2,
        location: "/tmp/proj/out/report.docx".into(),
        in_workspace: true,
    }];
    let a = store.create(a).await.unwrap();

    let mut b = record("t1");
    b.id = "ckpt_b".into();
    b.parent_id = Some(a.id.clone());
    store.create(b).await.unwrap();

    // Same-millisecond creation is legal; id tie-break must hold. Create a
    // third record for another thread to prove scoping.
    let mut other = record("t2");
    other.id = "ckpt_other".into();
    store.create(other).await.unwrap();

    let listed = store.list(&"t1".to_owned()).await.unwrap();
    assert_eq!(listed.len(), 2);
    let ids: Vec<&str> = listed.iter().map(|r| r.id.as_str()).collect();
    assert_eq!(ids, ["ckpt_a", "ckpt_b"]);
    assert_eq!(listed[0].workspace, a.workspace);
    assert_eq!(listed[0].artifacts, a.artifacts);
    assert_eq!(listed[1].parent_id.as_deref(), Some("ckpt_a"));

    // Soft-delete removes from list but the other thread is untouched.
    store.delete(&"ckpt_a".into()).await.unwrap();
    let listed = store.list(&"t1".to_owned()).await.unwrap();
    assert_eq!(listed.len(), 1);
    assert_eq!(listed[0].id, "ckpt_b");
    assert_eq!(store.list(&"t2".to_owned()).await.unwrap().len(), 1);
}

/// Scenario 7: delete is soft and idempotent (missing id is Ok — aligns with
/// ThreadStore delete tolerance).
pub async fn delete_is_soft_and_idempotent(store: Arc<dyn CheckpointStore>) {
    let created = store.create(record("t1")).await.unwrap();
    store.delete(&created.id).await.unwrap();
    store.delete(&created.id).await.unwrap(); // idempotent
    store.delete(&"ckpt_none".into()).await.unwrap(); // missing is Ok
    let got = store.get(&created.id).await.unwrap().unwrap();
    assert!(got.deleted_at.is_some());
}

/// Scenario 8: delete_thread isolates to one thread and is idempotent
/// (missing thread is Ok).
pub async fn delete_thread_isolates_and_idempotent(store: Arc<dyn CheckpointStore>) {
    store.create(record("t1")).await.unwrap();
    store.create(record("t1")).await.unwrap();
    let other = store.create(record("t2")).await.unwrap();

    store.delete_thread(&"t1".to_owned()).await.unwrap();
    store.delete_thread(&"t1".to_owned()).await.unwrap(); // idempotent
    store.delete_thread(&"t_missing".to_owned()).await.unwrap(); // missing is Ok

    assert!(store.list(&"t1".to_owned()).await.unwrap().is_empty());
    let got = store.get(&other.id).await.unwrap().unwrap();
    assert!(got.deleted_at.is_none());
}

/// Factory returning a fresh store per scenario (see module docs).
pub type StoreFactory = Arc<
    dyn Fn()
            -> std::pin::Pin<Box<dyn std::future::Future<Output = Arc<dyn CheckpointStore>> + Send>>
        + Send
        + Sync,
>;

/// Chain every scenario for stores that prefer a single entry point.
pub async fn run_all(make: StoreFactory) {
    create_generates_id_and_timestamps(make().await).await;
    create_with_custom_id_and_duplicate_rejected(make().await).await;
    get_missing_returns_none(make().await).await;
    get_returns_soft_deleted(make().await).await;
    set_state_transitions_and_missing_not_found(make().await).await;
    list_orders_and_excludes_deleted(make().await).await;
    delete_is_soft_and_idempotent(make().await).await;
    delete_thread_isolates_and_idempotent(make().await).await;
}
