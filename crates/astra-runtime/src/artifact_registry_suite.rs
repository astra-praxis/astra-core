//! Shared ArtifactRegistry contract test suite.
//!
//! Compiled only under `cfg(any(test, feature = "test-suite"))` — it never
//! ships in production builds. Every `ArtifactRegistry` implementation must
//! pass the full suite:
//!
//! - `InMemoryArtifactRegistry`: contract baseline (astra-core own tests)
//! - `SqliteArtifactRegistry`: sqlite crate dev-dependency enables the feature
//! - future stores (Postgres / cloud): adopt the same suite
//!
//! Each scenario is a standalone `pub async fn` taking a fresh
//! `Arc<dyn ArtifactRegistry>` so per-store test wrappers stay one-liners and
//! failures report granularly. `run_all` chains every scenario for stores
//! that prefer a single entry point.

use std::sync::Arc;

use astra_events::{Artifact, ArtifactKind};

use crate::artifact_registry::{ArtifactRegistry, ArtifactStatus};
use crate::thread_store::ThreadId;

fn artifact_at(location: &str) -> Artifact {
    Artifact::new(ArtifactKind::FileChange, location)
}

/// Scenario 1: version chain builds per (thread, artifact_key); v1 default
/// key = location; a different key starts its own chain.
pub async fn record_builds_version_chain_per_key(registry: Arc<dyn ArtifactRegistry>) {
    let tid: ThreadId = "thr_1".into();

    let r1 = registry
        .record(&tid, artifact_at("out/a.md"))
        .await
        .unwrap();
    let r2 = registry
        .record(&tid, artifact_at("out/a.md"))
        .await
        .unwrap();
    let r3 = registry
        .record(&tid, artifact_at("out/a.md"))
        .await
        .unwrap();

    // v1 records only successful tool output → born Ready.
    assert_eq!(r1.status, ArtifactStatus::Ready);
    assert_eq!(r1.artifact_key, "out/a.md");
    assert_eq!((r1.version, r1.previous_id.as_deref()), (1, None));
    assert_eq!(
        (r2.version, r2.previous_id.as_deref()),
        (2, Some(r1.id.as_str()))
    );
    assert_eq!(
        (r3.version, r3.previous_id.as_deref()),
        (3, Some(r2.id.as_str()))
    );

    // A different location starts its own chain at v1; the key equals the
    // location in v1.
    let other = registry
        .record(&tid, artifact_at("out/b.md"))
        .await
        .unwrap();
    assert_eq!((other.version, other.previous_id.as_deref()), (1, None));
    assert_eq!(other.artifact_key, other.location);

    let chain = registry.history(&tid, "out/a.md").await.unwrap();
    assert_eq!(chain.len(), 3);
    assert_eq!(
        chain.iter().map(|r| r.version).collect::<Vec<_>>(),
        vec![1, 2, 3]
    );
}

/// Scenario 2: threads are isolated — same key, independent chains, no
/// cross-thread visibility.
pub async fn threads_are_isolated(registry: Arc<dyn ArtifactRegistry>) {
    let a: ThreadId = "thr_a".into();
    let b: ThreadId = "thr_b".into();

    registry.record(&a, artifact_at("out/a.md")).await.unwrap();
    registry.record(&b, artifact_at("out/a.md")).await.unwrap();

    let list_a = registry.list(&a).await.unwrap();
    let list_b = registry.list(&b).await.unwrap();
    assert_eq!(list_a.len(), 1);
    assert_eq!(list_b.len(), 1);
    assert_ne!(list_a[0].id, list_b[0].id);
    assert!(registry.history(&a, "out/a.md").await.unwrap().len() == 1);
}

/// Scenario 3: list returns all records ascending; insertion order survives
/// equal timestamps (stable sort).
pub async fn list_returns_all_records_in_stable_ascending_order(
    registry: Arc<dyn ArtifactRegistry>,
) {
    let tid: ThreadId = "thr_1".into();

    let first = registry.record(&tid, artifact_at("one.md")).await.unwrap();
    let second = registry.record(&tid, artifact_at("two.md")).await.unwrap();
    let third = registry.record(&tid, artifact_at("one.md")).await.unwrap();

    let all = registry.list(&tid).await.unwrap();
    assert_eq!(
        all.iter().map(|r| r.id.as_str()).collect::<Vec<_>>(),
        vec![first.id.as_str(), second.id.as_str(), third.id.as_str()]
    );
}

/// Scenario 4: duplicate record ids are rejected, never silently overwritten.
pub async fn duplicate_record_id_is_rejected(registry: Arc<dyn ArtifactRegistry>) {
    let tid: ThreadId = "thr_1".into();
    let art = artifact_at("out/a.md");

    registry.record(&tid, art.clone()).await.unwrap();
    let err = registry.record(&tid, art).await.unwrap_err();
    assert!(err.to_string().contains("duplicate artifact id"));
}

/// Scenario 5: get finds an existing record and returns None for a missing id.
pub async fn get_finds_existing_and_returns_none_for_missing(registry: Arc<dyn ArtifactRegistry>) {
    let tid: ThreadId = "thr_1".into();

    let record = registry
        .record(&tid, artifact_at("out/a.md"))
        .await
        .unwrap();
    let found = registry.get(&record.id).await.unwrap().unwrap();
    assert_eq!(found.location, "out/a.md");
    assert!(registry.get("art_missing").await.unwrap().is_none());
}

/// Scenario 6: delete_thread removes only the target thread's records and is
/// idempotent.
pub async fn delete_thread_removes_only_target_and_is_idempotent(
    registry: Arc<dyn ArtifactRegistry>,
) {
    let a: ThreadId = "thr_a".into();
    let b: ThreadId = "thr_b".into();

    registry.record(&a, artifact_at("a.md")).await.unwrap();
    registry.record(&b, artifact_at("b.md")).await.unwrap();

    registry.delete_thread(&a).await.unwrap();
    assert!(registry.list(&a).await.unwrap().is_empty());
    assert_eq!(registry.list(&b).await.unwrap().len(), 1);

    // Idempotent: deleting again is Ok.
    registry.delete_thread(&a).await.unwrap();
    assert!(registry.list(&b).await.unwrap().len() == 1);
}

/// Factory producing a fresh store per scenario (mirrors thread_store_suite).
pub type RegistryFactory = Arc<
    dyn Fn()
            -> std::pin::Pin<Box<dyn std::future::Future<Output = Arc<dyn ArtifactRegistry>> + Send>>
        + Send
        + Sync,
>;

pub async fn run_all(make: RegistryFactory) {
    record_builds_version_chain_per_key(make().await).await;
    threads_are_isolated(make().await).await;
    list_returns_all_records_in_stable_ascending_order(make().await).await;
    duplicate_record_id_is_rejected(make().await).await;
    get_finds_existing_and_returns_none_for_missing(make().await).await;
    delete_thread_removes_only_target_and_is_idempotent(make().await).await;
}
