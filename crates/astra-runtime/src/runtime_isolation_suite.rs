//! Multi-runtime isolation suite (wrap-up plan work item 2.4): two
//! `AgentRuntime`s sharing one `ThreadStore` must never cross-contaminate
//! threads, runs, cancellation or shutdown state.
//!
//! These are the integration guarantees an embedding host relies on when it
//! hosts several runtimes (e.g. one per project window) over one database.

use crate::outcome::CancelReason;
use crate::run::RunOutcome;
use crate::runtime::AgentRuntime;
use crate::test_support::{text_turn, wait_until, HangingBackend, MockBackend};
use crate::thread::Thread;
use crate::thread::ThreadState;
use crate::thread_store::ThreadStore;
use astra_model::MessageContent;
use astra_permission::{AutoBridge, Decision};
use astra_tools::ToolRegistry;
use std::sync::Arc;

fn runtime_with(
    turns: Vec<Vec<astra_model::Delta>>,
    store: Option<Arc<dyn ThreadStore>>,
) -> AgentRuntime {
    let mut builder = AgentRuntime::builder()
        .backend(Arc::new(MockBackend::new(turns)))
        .registry(ToolRegistry::new())
        .bridge(Arc::new(AutoBridge(Decision::Allow)));
    if let Some(store) = store {
        builder = builder.store(store);
    }
    builder.build().expect("runtime built")
}

fn hanging_runtime(store: Option<Arc<dyn ThreadStore>>) -> AgentRuntime {
    let mut builder = AgentRuntime::builder()
        .backend(Arc::new(HangingBackend))
        .registry(ToolRegistry::new())
        .bridge(Arc::new(AutoBridge(Decision::Allow)));
    if let Some(store) = store {
        builder = builder.store(store);
    }
    builder.build().expect("runtime built")
}

/// Flat text of every `Text` content block in the thread history.
fn text_of(thread: &Thread) -> String {
    thread
        .messages()
        .iter()
        .flat_map(|m| m.content.iter())
        .filter_map(|c| match c {
            MessageContent::Text { text } => Some(text.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("|")
}

/// Two runtimes over one shared store run concurrent conversations; each
/// thread's history, store record and outcome stay strictly its own.
#[tokio::test]
async fn two_runtimes_shared_store_keep_threads_isolated() {
    let store = Arc::new(crate::thread_store::InMemoryThreadStore::new());
    let runtime_a = runtime_with(
        vec![text_turn("来自 A 的回复")],
        Some(Arc::clone(&store) as Arc<dyn ThreadStore>),
    );
    let runtime_b = runtime_with(
        vec![text_turn("来自 B 的回复")],
        Some(Arc::clone(&store) as Arc<dyn ThreadStore>),
    );

    let thread_a = runtime_a
        .create_thread("iso-a", "系统提示 A")
        .await
        .expect("thread A created");
    let thread_b = runtime_b
        .create_thread("iso-b", "系统提示 B")
        .await
        .expect("thread B created");

    let (run_a, mut events_a) = thread_a.send_stream("问题 A");
    let (run_b, mut events_b) = thread_b.send_stream("问题 B");
    let (outcome_a, outcome_b) = tokio::join!(
        async {
            while (events_a.next_event().await).is_some() {}
            run_a.outcome().await
        },
        async {
            while (events_b.next_event().await).is_some() {}
            run_b.outcome().await
        }
    );
    assert!(matches!(outcome_a, RunOutcome::Completed { .. }));
    assert!(matches!(outcome_b, RunOutcome::Completed { .. }));

    // Message isolation: each thread only ever saw its own conversation.
    let text_a = text_of(&thread_a);
    let text_b = text_of(&thread_b);
    assert!(text_a.contains("问题 A") && text_a.contains("来自 A 的回复"));
    assert!(!text_a.contains("来自 B 的回复"));
    assert!(text_b.contains("问题 B") && text_b.contains("来自 B 的回复"));
    assert!(!text_b.contains("来自 A 的回复"));

    // Both records persisted under distinct ids in the shared store.
    let tid_a = thread_a.thread_id().expect("thread A persisted").clone();
    let tid_b = thread_b.thread_id().expect("thread B persisted").clone();
    assert_ne!(tid_a, tid_b);
    assert!(store.get(&tid_a).await.unwrap().is_some());
    assert!(store.get(&tid_b).await.unwrap().is_some());
}

/// Cancelling a run on runtime A must not touch a concurrently running run
/// on runtime B — cancellation tokens are per-Run, never shared state.
#[tokio::test]
async fn cancel_in_one_runtime_does_not_affect_the_other() {
    let runtime_a = hanging_runtime(None);
    let runtime_b = hanging_runtime(None);

    let thread_a = runtime_a.create_thread("c-a", "会话 A").await.unwrap();
    let thread_b = runtime_b.create_thread("c-b", "会话 B").await.unwrap();

    let (run_a, mut events_a) = thread_a.send_stream("任务 A");
    let (run_b, mut events_b) = thread_b.send_stream("任务 B");

    // Both runs underway.
    wait_until(
        || thread_a.state() == ThreadState::Running && thread_b.state() == ThreadState::Running,
        "both runs reached Running",
    )
    .await;

    run_a.cancel();
    wait_until(|| thread_a.state() == ThreadState::Idle, "run A settled").await;

    // A is terminal-cancelled; B is untouched and still running.
    assert!(matches!(
        run_a.outcome().await,
        RunOutcome::Cancelled {
            reason: CancelReason::UserRequested
        }
    ));
    assert_eq!(thread_b.state(), ThreadState::Running);

    // B settles independently under its own cancel.
    run_b.cancel();
    wait_until(|| thread_b.state() == ThreadState::Idle, "run B settled").await;
    assert!(matches!(
        run_b.outcome().await,
        RunOutcome::Cancelled {
            reason: CancelReason::UserRequested
        }
    ));
    // Both streams closed cleanly (RunCancelled observed or stream closed).
    while (events_a.next_event().await).is_some() {}
    while (events_b.next_event().await).is_some() {}
}

/// Shutdown is per-runtime: draining A rejects A's new threads but leaves B
/// fully operational (its store and parts are unaffected).
#[tokio::test]
async fn shutdown_is_per_runtime() {
    let store = Arc::new(crate::thread_store::InMemoryThreadStore::new());
    let runtime_a = runtime_with(
        vec![text_turn("来自 A 的回复")],
        Some(Arc::clone(&store) as Arc<dyn ThreadStore>),
    );
    let runtime_b = runtime_with(
        vec![text_turn("来自 B 的回复")],
        Some(Arc::clone(&store) as Arc<dyn ThreadStore>),
    );

    runtime_a.shutdown().await;
    runtime_a.shutdown().await; // idempotent within A
    assert!(
        runtime_a.create_thread("a2", "系统提示").await.is_err(),
        "shut-down runtime must reject new threads"
    );

    // B still creates threads and completes runs on the same store.
    let thread_b = runtime_b
        .create_thread("b2", "系统提示 B")
        .await
        .expect("runtime B still accepts threads");
    let (run_b, mut events_b) = thread_b.send_stream("问题 B");
    while (events_b.next_event().await).is_some() {}
    assert!(matches!(
        run_b.outcome().await,
        RunOutcome::Completed { .. }
    ));
    assert!(text_of(&thread_b).contains("来自 B 的回复"));
}
