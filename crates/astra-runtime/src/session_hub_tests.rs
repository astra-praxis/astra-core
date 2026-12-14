//! SessionHub behaviour tests: lazy load, server-side queueing, ticket
//! first-wins / TTL, session allowlist suppression, replay + resync, shutdown.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering as AtomicOrdering};
use std::time::Duration;

use async_trait::async_trait;
use serde_json::json;
use tokio::sync::Notify;

use super::*;
use crate::test_support::{text_turn, tool_call_delta, EchoTool, MockBackend};
use crate::thread_store::InMemoryThreadStore;
use astra_model::{Delta, DeltaStream, ModelBackend, ModelRequest, ToolCall};
use astra_permission::{AutoBridge, ToolPolicy};
use astra_tools::tool::ToolRegistry;

// ===== fixtures =====

/// Backend that emits one text delta per turn, gated on an external signal so
/// tests can observe the "run in flight" state deterministically.
struct GatedBackend {
    open: Arc<AtomicBool>,
    notify: Arc<Notify>,
    calls: Arc<AtomicUsize>,
}

impl GatedBackend {
    fn new() -> (Arc<Self>, Arc<AtomicBool>, Arc<Notify>) {
        let open = Arc::new(AtomicBool::new(false));
        let notify = Arc::new(Notify::new());
        let backend = Arc::new(Self {
            open: Arc::clone(&open),
            notify: Arc::clone(&notify),
            calls: Arc::new(AtomicUsize::new(0)),
        });
        (backend, open, notify)
    }
}

#[async_trait]
impl ModelBackend for GatedBackend {
    // The hub always registers ask_user, so a backend without tool-call
    // capability would be rejected by the run capability guard.
    fn capabilities(&self) -> astra_model::ModelCapability {
        astra_model::ModelCapability {
            tool_call: true,
            ..astra_model::ModelCapability::default()
        }
    }

    async fn stream_completion(&self, _request: ModelRequest) -> Result<DeltaStream> {
        let open = Arc::clone(&self.open);
        let notify = Arc::clone(&self.notify);
        let calls = Arc::clone(&self.calls);
        let stream = futures::stream::once(async move {
            while !open.load(AtomicOrdering::SeqCst) {
                notify.notified().await;
            }
            let n = calls.fetch_add(1, AtomicOrdering::SeqCst) + 1;
            Ok::<Delta, Error>(Delta::Text {
                text: format!("reply {n}"),
            })
        });
        Ok(Box::pin(stream))
    }
}

fn build_hub(
    backend: Arc<dyn ModelBackend>,
    registry: ToolRegistry,
    store: Option<Arc<dyn ThreadStore>>,
    defaults: HubDefaults,
    policy: ToolPolicy,
) -> Arc<SessionHub> {
    let mut builder = AgentRuntime::builder()
        .backend(backend)
        .registry(registry)
        .bridge(Arc::new(AutoBridge(Decision::Allow)))
        .policy(policy);
    if let Some(store) = store {
        builder = builder.store(store);
    }
    let runtime = Arc::new(builder.build().unwrap());
    Arc::new(SessionHub::new(runtime, defaults))
}

fn confirm_write_file_registry(log: Arc<StdMutex<Vec<String>>>) -> ToolRegistry {
    ToolRegistry::new().register(EchoTool::ok("write_file", "wrote", log))
}

async fn recv_event(sub: &mut HubSubscription) -> HubEvent {
    tokio::time::timeout(Duration::from_secs(5), sub.next())
        .await
        .expect("event timed out")
        .expect("subscription closed")
        .event
}

async fn wait_for_ticket(sub: &mut HubSubscription) -> Ticket {
    loop {
        if let HubEvent::TicketCreated { ticket } = recv_event(sub).await {
            return ticket;
        }
    }
}

async fn wait_for_settle(sub: &mut HubSubscription) -> RunOutcome {
    loop {
        if let HubEvent::RunSettled { outcome, .. } = recv_event(sub).await {
            return outcome;
        }
    }
}

// ===== tests =====

#[tokio::test]
async fn lists_and_lazily_opens_persisted_sessions() {
    let store: Arc<dyn ThreadStore> = Arc::new(InMemoryThreadStore::new());
    store
        .create(ThreadRecord {
            id: "persisted-1".into(),
            title: "older chat".into(),
            created_at: 0,
            updated_at: 10,
            metadata: serde_json::Map::new(),
            thinking_enabled: None,
            thinking_effort: None,
        })
        .await
        .unwrap();

    let hub = build_hub(
        Arc::new(MockBackend::new(vec![text_turn("hi")])),
        ToolRegistry::new(),
        Some(Arc::clone(&store)),
        HubDefaults::new("sys"),
        ToolPolicy::default(),
    );

    let summaries = hub.list().await.unwrap();
    assert_eq!(summaries.len(), 1);
    assert_eq!(summaries[0].id, "persisted-1");
    assert_eq!(summaries[0].title, "older chat");

    let session = hub.open("persisted-1").await.unwrap();
    assert_eq!(session.id(), "persisted-1");
    assert_eq!(session.state(), ThreadState::Idle);
    // Second open reuses the same in-memory session.
    let again = hub.open("persisted-1").await.unwrap();
    assert!(Arc::ptr_eq(&session, &again));

    assert!(hub.open("missing").await.is_err());
}

#[tokio::test]
async fn submit_queues_while_running_and_relays_after_settle() {
    let (backend, open, notify) = GatedBackend::new();
    let hub = build_hub(
        Arc::clone(&backend) as Arc<dyn ModelBackend>,
        ToolRegistry::new(),
        None,
        HubDefaults::new("sys"),
        ToolPolicy::default(),
    );
    let session = hub.create().await.unwrap();
    let mut sub = hub.subscribe(HubFilter::Session(session.id().into()), None);

    assert!(matches!(
        session.submit("first").unwrap(),
        SubmitOutcome::Started
    ));

    let queued = session.submit("second").unwrap();
    match queued {
        SubmitOutcome::Queued { position, .. } => assert_eq!(position, 0),
        other => panic!("expected Queued, got {other:?}"),
    }

    // Release every turn; both runs should finish.
    open.store(true, AtomicOrdering::SeqCst);
    notify.notify_waiters();

    assert!(matches!(
        wait_for_settle(&mut sub).await,
        RunOutcome::Completed { .. }
    ));
    assert!(matches!(
        wait_for_settle(&mut sub).await,
        RunOutcome::Completed { .. }
    ));

    crate::test_support::wait_until(|| session.messages().len() == 4, "two full turns").await;
    let texts: Vec<String> = session
        .messages()
        .iter()
        .filter_map(|message| {
            message.content.iter().find_map(|part| match part {
                MessageContent::Text { text } => Some(text.clone()),
                _ => None,
            })
        })
        .collect();
    assert!(texts.contains(&"first".to_string()));
    assert!(texts.contains(&"second".to_string()));
    assert_eq!(backend.calls.load(AtomicOrdering::SeqCst), 2);
}

#[tokio::test]
async fn permission_ticket_first_decision_wins() {
    let log = Arc::new(StdMutex::new(Vec::new()));
    let backend = Arc::new(MockBackend::new(vec![
        vec![tool_call_delta("t1", "write_file")],
        text_turn("done"),
    ]));
    let hub = build_hub(
        backend,
        confirm_write_file_registry(Arc::clone(&log)),
        None,
        HubDefaults::new("sys"),
        ToolPolicy::default(),
    );
    let session = hub.create().await.unwrap();
    let mut sub = hub.subscribe(HubFilter::All, None);

    session.submit("write it").unwrap();
    let ticket = wait_for_ticket(&mut sub).await;
    assert!(ticket.kind.is_permission());

    let first = hub.decide(&ticket.id, ApprovalDecision::AllowOnce);
    let second = hub.decide(&ticket.id, ApprovalDecision::Deny);
    assert_eq!(
        first.unwrap(),
        TicketResolution::Permission(ApprovalDecision::AllowOnce)
    );
    assert!(second.is_err(), "second decision must not win");

    assert!(matches!(
        wait_for_settle(&mut sub).await,
        RunOutcome::Completed { .. }
    ));
    assert_eq!(
        log.lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .len(),
        1
    );
    assert!(hub.tickets(None).is_empty());
}

#[tokio::test]
async fn ticket_expires_into_deny() {
    let log = Arc::new(StdMutex::new(Vec::new()));
    let backend = Arc::new(MockBackend::new(vec![
        vec![tool_call_delta("t1", "write_file")],
        text_turn("after denial"),
    ]));
    let hub = build_hub(
        backend,
        confirm_write_file_registry(Arc::clone(&log)),
        None,
        HubDefaults::new("sys").with_ticket_ttl(Duration::from_millis(40)),
        ToolPolicy::default(),
    );
    let session = hub.create().await.unwrap();
    let mut sub = hub.subscribe(HubFilter::All, None);

    session.submit("write it").unwrap();
    let ticket = wait_for_ticket(&mut sub).await;

    // No decision: the ticket expires (Deny) and the run keeps going.
    assert!(matches!(
        wait_for_settle(&mut sub).await,
        RunOutcome::Completed { .. }
    ));
    assert!(
        log.lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .is_empty(),
        "denied tool must not execute"
    );
    assert!(hub.ticket(&ticket.id).is_none());
}

#[tokio::test]
async fn allow_for_session_suppresses_the_next_card() {
    let log = Arc::new(StdMutex::new(Vec::new()));
    let backend = Arc::new(MockBackend::new(vec![
        vec![tool_call_delta("t1", "write_file")],
        text_turn("done 1"),
        vec![tool_call_delta("t2", "write_file")],
        text_turn("done 2"),
    ]));
    let project = tempfile::tempdir().unwrap();
    let hub = build_hub(
        backend,
        confirm_write_file_registry(Arc::clone(&log)),
        None,
        HubDefaults::new("sys").with_project_root(project.path()),
        ToolPolicy::default(),
    );
    let session = hub.create().await.unwrap();
    let mut sub = hub.subscribe(HubFilter::All, None);

    session.submit("first").unwrap();
    let ticket = wait_for_ticket(&mut sub).await;
    hub.decide(&ticket.id, ApprovalDecision::AllowForSession)
        .unwrap();
    assert!(matches!(
        wait_for_settle(&mut sub).await,
        RunOutcome::Completed { .. }
    ));

    // The session allowlist now covers write_file inside the project root.
    assert_eq!(
        session.allowlist().scopes(),
        &[SessionAllowScope::ToolAndPaths {
            tool: "write_file".into(),
            root: project.path().to_path_buf(),
        }]
    );

    session.submit("second").unwrap();
    assert!(matches!(
        wait_for_settle(&mut sub).await,
        RunOutcome::Completed { .. }
    ));

    assert_eq!(
        log.lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .len(),
        2,
        "both writes executed"
    );
    assert!(hub.tickets(None).is_empty(), "no second card was raised");
}

#[tokio::test]
async fn allow_for_session_on_shell_degrades_to_allow_once() {
    let log = Arc::new(StdMutex::new(Vec::new()));
    let backend = Arc::new(MockBackend::new(vec![
        vec![tool_call_delta("t1", "shell_execute")],
        text_turn("done"),
    ]));
    let registry = ToolRegistry::new().register(EchoTool::ok("shell_execute", "ran", log));
    let hub = build_hub(
        backend,
        registry,
        None,
        HubDefaults::new("sys").with_read_only_shell(false),
        ToolPolicy {
            allowed_readonly: vec![],
            confirm_tools: vec!["shell_execute".into()],
        },
    );
    let session = hub.create().await.unwrap();
    let mut sub = hub.subscribe(HubFilter::All, None);

    session.submit("run").unwrap();
    let ticket = wait_for_ticket(&mut sub).await;
    let resolution = hub
        .decide(&ticket.id, ApprovalDecision::AllowForSession)
        .unwrap();
    assert_eq!(
        resolution,
        TicketResolution::Permission(ApprovalDecision::AllowOnce),
        "shell must never be remembered for the session"
    );
    assert!(session.allowlist().is_empty());
    assert!(matches!(
        wait_for_settle(&mut sub).await,
        RunOutcome::Completed { .. }
    ));
}

#[tokio::test]
async fn allow_for_session_on_generate_image_degrades_to_allow_once() {
    // Paid generation must stay per-call: one "allow for session" must not
    // silently bill every later generate_image in the session.
    let log = Arc::new(StdMutex::new(Vec::new()));
    let backend = Arc::new(MockBackend::new(vec![
        vec![tool_call_delta("t1", "generate_image")],
        text_turn("done"),
    ]));
    let registry = ToolRegistry::new().register(EchoTool::ok("generate_image", "ran", log));
    let hub = build_hub(
        backend,
        registry,
        None,
        HubDefaults::new("sys"),
        ToolPolicy {
            allowed_readonly: vec![],
            confirm_tools: vec!["generate_image".into()],
        },
    );
    let session = hub.create().await.unwrap();
    let mut sub = hub.subscribe(HubFilter::All, None);

    session.submit("draw").unwrap();
    let ticket = wait_for_ticket(&mut sub).await;
    let resolution = hub
        .decide(&ticket.id, ApprovalDecision::AllowForSession)
        .unwrap();
    assert_eq!(
        resolution,
        TicketResolution::Permission(ApprovalDecision::AllowOnce),
        "generate_image must never be remembered for the session"
    );
    assert!(session.allowlist().is_empty());
    assert!(matches!(
        wait_for_settle(&mut sub).await,
        RunOutcome::Completed { .. }
    ));
}

#[tokio::test]
async fn sessions_have_isolated_file_state_caches() {
    let project = tempfile::tempdir().unwrap();
    std::fs::write(project.path().join("a.txt"), "v1\n").unwrap();
    let base = astra_tools::fs_basic::register(ToolRegistry::new(), project.path());
    let base = astra_tools::fs_tools::register(base, project.path());
    let hub = build_hub(
        Arc::new(MockBackend::new(vec![])),
        base,
        None,
        HubDefaults::new("sys").with_project_root(project.path()),
        ToolPolicy::default(),
    );
    let session_a = hub.create().await.unwrap();
    let session_b = hub.create().await.unwrap();

    let ctx = || astra_tools::tool::ToolContext {
        project_root: Some(project.path().to_path_buf()),
        bridge: Arc::new(astra_permission::AutoBridge(
            astra_permission::Decision::Allow,
        )),
        cancelled: tokio_util::sync::CancellationToken::new(),
        deadline: None,
        run_id: None,
        tool_call_id: None,
    };

    let read_a = session_a
        .thread()
        .tool_registry()
        .get("read_file")
        .expect("read_file registered");
    let out = read_a.call(json!({"path": "a.txt"}), &ctx()).await.unwrap();
    assert!(out.content.contains("v1"), "{}", out.content);

    // Session B reads and writes the same file, advancing only its own baseline.
    let read_b = session_b.thread().tool_registry().get("read_file").unwrap();
    read_b.call(json!({"path": "a.txt"}), &ctx()).await.unwrap();
    let write_b = session_b
        .thread()
        .tool_registry()
        .get("write_file")
        .unwrap();
    write_b
        .call(json!({"path": "a.txt", "content": "v2\n"}), &ctx())
        .await
        .unwrap();
    assert_eq!(
        std::fs::read_to_string(project.path().join("a.txt")).unwrap(),
        "v2\n"
    );

    // Session A's baseline is still v1, so its stale write is refused. With a
    // shared cache, B's write would have advanced A's baseline to v2 and A's
    // overwrite would have silently succeeded.
    let write_a = session_a
        .thread()
        .tool_registry()
        .get("write_file")
        .unwrap();
    let err = write_a
        .call(json!({"path": "a.txt", "content": "v3\n"}), &ctx())
        .await
        .expect_err("stale write from another session must be refused");
    assert!(!err.to_string().is_empty());
    assert_eq!(
        std::fs::read_to_string(project.path().join("a.txt")).unwrap(),
        "v2\n",
        "session B's edit must survive"
    );
}

#[tokio::test]
async fn replay_is_available_and_old_cursors_get_resync() {
    let hub = build_hub(
        Arc::new(MockBackend::new(vec![text_turn("a"), text_turn("b")])),
        ToolRegistry::new(),
        None,
        HubDefaults::new("sys").with_ring_capacity(4),
        ToolPolicy::default(),
    );
    let session = hub.create().await.unwrap();
    let mut sub = hub.subscribe(HubFilter::All, None);

    session.submit("one").unwrap();
    wait_for_settle(&mut sub).await;
    session.submit("two").unwrap();
    wait_for_settle(&mut sub).await;

    // The ring has rolled past sequence 1 → replay must ask for a resync.
    let mut old = hub.subscribe(HubFilter::All, Some(1));
    let first = recv_event(&mut old).await;
    assert!(matches!(first, HubEvent::ResyncRequired { .. }));

    // A cursor at the ring head replays the retained tail.
    let head = hub.sequence().saturating_sub(2);
    let mut recent = hub.subscribe(HubFilter::All, Some(head));
    let replayed = recv_event(&mut recent).await;
    assert!(!matches!(replayed, HubEvent::ResyncRequired { .. }));
}

#[tokio::test]
async fn shutdown_cancels_runs_and_clears_tickets() {
    let (backend, _open, _notify) = GatedBackend::new();
    let hub = build_hub(
        Arc::clone(&backend) as Arc<dyn ModelBackend>,
        ToolRegistry::new(),
        None,
        HubDefaults::new("sys"),
        ToolPolicy::default(),
    );
    let session = hub.create().await.unwrap();
    let mut sub = hub.subscribe(HubFilter::All, None);

    session.submit("hangs").unwrap();
    crate::test_support::wait_until(|| session.state() == ThreadState::Running, "run started")
        .await;

    hub.shutdown().await;
    assert!(hub.is_shutdown());
    assert!(matches!(
        wait_for_settle(&mut sub).await,
        RunOutcome::Cancelled { .. }
    ));
    assert!(hub.tickets(None).is_empty());
    assert!(session.submit("ignored").is_err());
}

#[tokio::test]
async fn deleting_a_session_clears_its_state() {
    let (backend, _open, _notify) = GatedBackend::new();
    let hub = build_hub(
        Arc::clone(&backend) as Arc<dyn ModelBackend>,
        ToolRegistry::new(),
        None,
        HubDefaults::new("sys"),
        ToolPolicy::default(),
    );
    let session = hub.create().await.unwrap();
    let id = session.id().to_string();
    let mut sub = hub.subscribe(HubFilter::All, None);

    session.submit("hangs").unwrap();
    crate::test_support::wait_until(|| session.state() == ThreadState::Running, "run started")
        .await;

    hub.delete(&id).await.unwrap();
    loop {
        if let HubEvent::SessionRemoved { .. } = recv_event(&mut sub).await {
            break;
        }
    }
    assert!(hub.open(&id).await.is_err());
    assert!(hub.list().await.unwrap().is_empty());
}

#[tokio::test]
async fn question_ticket_round_trips() {
    let backend = Arc::new(MockBackend::new(vec![
        vec![Delta::ToolCalls {
            calls: vec![ToolCall {
                id: "q1".into(),
                call_id: None,
                name: "ask_user".into(),
                arguments: json!({"question": "continue?", "options": ["yes", "no"]}),
            }],
        }],
        text_turn("done"),
    ]));
    let mut policy = ToolPolicy::default();
    policy.allowed_readonly.push("ask_user".into());
    let hub = build_hub(
        backend,
        ToolRegistry::new(),
        None,
        HubDefaults::new("sys"),
        policy,
    );
    let session = hub.create().await.unwrap();
    let mut sub = hub.subscribe(HubFilter::All, None);

    session.submit("ask me").unwrap();
    let ticket = wait_for_ticket(&mut sub).await;
    assert!(matches!(
        &ticket.kind,
        TicketKind::Question {
            options,
            allow_free_text: false,
            ..
        } if options == &vec!["yes".to_string(), "no".to_string()]
    ));

    // Permission decisions cannot resolve a question ticket.
    assert!(hub.decide(&ticket.id, ApprovalDecision::AllowOnce).is_err());
    hub.answer(&ticket.id, "yes").unwrap();

    assert!(matches!(
        wait_for_settle(&mut sub).await,
        RunOutcome::Completed { .. }
    ));
    assert!(session.messages().iter().any(|message| {
        message.content.iter().any(|part| {
            matches!(
                part,
                MessageContent::ToolResult { content, is_error: false, .. }
                    if content.contains("yes")
            )
        })
    }));
}

#[tokio::test]
async fn interleaved_sessions_replay_on_the_global_cursor() {
    // Two sessions share one global ring. The replay cursor is the hub-wide
    // monotonic sequence, never `Envelope.sequence` (which restarts at 1 for
    // every Run and would collide across sessions).
    let hub = build_hub(
        Arc::new(MockBackend::new(vec![
            text_turn("a1"),
            text_turn("b1"),
            text_turn("a2"),
        ])),
        ToolRegistry::new(),
        None,
        HubDefaults::new("sys"),
        ToolPolicy::default(),
    );
    let session_a = hub.create().await.unwrap();
    let session_b = hub.create().await.unwrap();
    let a_id = session_a.id().to_string();
    let b_id = session_b.id().to_string();

    let mut all = hub.subscribe(HubFilter::All, None);
    session_a.submit("a1").unwrap();
    wait_for_settle(&mut all).await;
    let cursor = hub.sequence();

    // B runs entirely between A's two runs, so a naive per-Run sequence
    // comparison would mistake B's events for A's replay.
    session_b.submit("b1").unwrap();
    wait_for_settle(&mut all).await;
    session_a.submit("a2").unwrap();
    wait_for_settle(&mut all).await;

    let mut sub = hub.subscribe(HubFilter::Session(a_id.clone()), Some(cursor));
    let mut last = cursor;
    let mut saw_second_run = false;
    for _ in 0..60 {
        let envelope = tokio::time::timeout(Duration::from_secs(2), sub.next())
            .await
            .expect("replay timed out")
            .expect("subscription closed");
        assert!(
            !matches!(envelope.event, HubEvent::ResyncRequired { .. }),
            "the retained tail must replay without a resync"
        );
        assert_eq!(
            envelope.event.session_id(),
            Some(a_id.as_str()),
            "a session-filtered replay must never contain another session's event"
        );
        assert!(
            envelope.sequence > last,
            "the hub cursor must be strictly increasing"
        );
        last = envelope.sequence;

        if let HubEvent::Envelope(inner) = &envelope.event {
            // Proof the two coordinate systems are separate: A's second Run
            // restarts its own sequence at 1 while the hub cursor keeps
            // climbing past A's first-run and B's events.
            assert_eq!(
                inner.sequence, 1,
                "a fresh Run restarts its per-Run sequence"
            );
            assert!(envelope.sequence > cursor);
            saw_second_run = true;
            break;
        }
    }
    assert!(saw_second_run, "A's second run must be replayed");
    assert!(!b_id.is_empty());
}

#[test]
fn path_scopes_only_narrow() {
    let project = tempfile::tempdir().unwrap();
    std::fs::create_dir(project.path().join("src")).unwrap();
    std::fs::write(project.path().join("src/a.rs"), "x").unwrap();
    let scope = SessionAllowScope::ToolAndPaths {
        tool: "write_file".into(),
        root: project.path().to_path_buf(),
    };
    assert!(scope.allows("write_file", &json!({"path": "src/a.rs"}), None));
    assert!(!scope.allows("write_file", &json!({"path": "/etc/passwd"}), None));
    assert!(!scope.allows("write_file", &json!({"content": "no path"}), None));
    assert!(!scope.allows("edit_file", &json!({"path": "src/a.rs"}), None));
}
