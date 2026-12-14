use super::*;
use crate::test_support::{
    text_turn, tool_call_delta, user_msg, wait_until, EchoTool, MockBackend,
};
use astra_error::Error;
use astra_model::{DeltaStream, ModelRequest};
use astra_permission::{AutoBridge, Decision};
use std::sync::atomic::AtomicUsize;
use std::time::Duration;

struct AfterToolBackend {
    calls: AtomicUsize,
    pending: bool,
    entered: tokio::sync::Notify,
    requests: Mutex<Vec<Vec<ChatMessage>>>,
}

#[async_trait::async_trait]
impl ModelBackend for AfterToolBackend {
    fn capabilities(&self) -> astra_model::ModelCapability {
        astra_model::ModelCapability {
            tool_call: true,
            ..Default::default()
        }
    }

    async fn stream_completion(&self, req: ModelRequest) -> Result<DeltaStream> {
        self.requests
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(req.messages);
        match self.calls.fetch_add(1, Ordering::SeqCst) {
            0 => Ok(Box::pin(futures::stream::iter(vec![Ok(tool_call_delta(
                "c1", "echo",
            ))]))),
            1 => {
                self.entered.notify_one();
                if self.pending {
                    std::future::pending().await
                } else {
                    Err(Error::Other("model failure".into()))
                }
            }
            _ => Ok(Box::pin(futures::stream::iter(
                text_turn("new reply").into_iter().map(Ok),
            ))),
        }
    }
}

fn setup(pending: bool) -> (Thread, Arc<AfterToolBackend>) {
    let backend = Arc::new(AfterToolBackend {
        calls: AtomicUsize::new(0),
        pending,
        entered: tokio::sync::Notify::new(),
        requests: Mutex::new(vec![]),
    });
    let mut config = ThreadConfig::new("s", "system");
    config.policy.allowed_readonly = vec!["echo".into()];
    let thread = Thread::new(
        config,
        backend.clone(),
        ToolRegistry::new().register(EchoTool::ok(
            "echo",
            "completed",
            Arc::new(Mutex::new(vec![])),
        )),
        Arc::new(AutoBridge(Decision::Allow)),
    );
    (thread, backend)
}

async fn drain(mut rx: mpsc::Receiver<Envelope>) -> Vec<RunEvent> {
    tokio::time::timeout(Duration::from_secs(5), async move {
        let mut events = vec![];
        while let Some(e) = rx.recv().await {
            events.push(e.event);
        }
        events
    })
    .await
    .expect("run must close")
}

fn assert_success(messages: &[ChatMessage]) {
    assert!(matches!(&messages[1].content[0], MessageContent::ToolUse { call } if call.id == "c1"));
    assert!(
        matches!(&messages[2].content[0], MessageContent::ToolResult { call_id, content, is_error: false } if call_id == "c1" && content == "completed")
    );
}

#[tokio::test]
async fn successful_tool_survives_next_model_failure() {
    let (thread, _) = setup(false);
    let (tx, rx) = mpsc::channel(128);
    thread.send("first", tx);
    let events = drain(rx).await;
    assert!(events
        .iter()
        .any(|e| matches!(e, RunEvent::RunFailed { .. })));
    assert_success(&thread.messages());
    assert_eq!(thread.history_len(), 3);
}

#[tokio::test]
async fn successful_tool_survives_next_model_cancellation() {
    let (thread, backend) = setup(true);
    let (tx, rx) = mpsc::channel(128);
    let handle = thread.send("first", tx);
    tokio::time::timeout(Duration::from_secs(5), backend.entered.notified())
        .await
        .unwrap();
    handle.cancel();
    assert!(drain(rx)
        .await
        .iter()
        .any(|e| matches!(e, RunEvent::RunCancelled)));
    assert_success(&thread.messages());
    assert_eq!(thread.history_len(), 3);
}

#[tokio::test]
async fn old_tool_history_precedes_new_input_and_is_seen_by_new_run() {
    let (initial, backend) = setup(true);
    let store = Arc::new(crate::thread_store::InMemoryThreadStore::new());
    let thread = Thread::create(
        store.clone(),
        initial.config,
        initial.backend,
        initial.registry,
        initial.bridge,
    )
    .await
    .unwrap();
    let (tx, rx) = mpsc::channel(128);
    thread.send("first", tx);
    tokio::time::timeout(Duration::from_secs(5), backend.entered.notified())
        .await
        .unwrap();
    let (new_tx, new_rx) = mpsc::channel(128);
    thread.send("second", new_tx);
    drain(rx).await;
    drain(new_rx).await;
    let messages = thread.messages();
    assert_success(&messages);
    assert_eq!(messages.len(), 5);
    assert!(matches!(&messages[3].content[0], MessageContent::Text { text } if text == "second"));
    assert!(
        matches!(&messages[4].content[0], MessageContent::Text { text } if text == "new reply")
    );
    let stored = store.messages(thread.thread_id().unwrap()).await.unwrap();
    let stored: Vec<_> = stored.into_iter().map(|record| record.message).collect();
    assert_eq!(
        serde_json::to_value(&stored).unwrap(),
        serde_json::to_value(&messages).unwrap()
    );
    let requests = backend
        .requests
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    assert_success(&requests[2]);
    assert_eq!(requests[2].len(), 4);
}

struct PendingBridge;
#[async_trait::async_trait]
impl PermissionBridge for PendingBridge {
    async fn request(&self, _: astra_permission::PermissionRequest) -> Decision {
        std::future::pending().await
    }
}

#[tokio::test]
async fn cancelled_multi_tool_turn_has_exactly_one_result_per_call() {
    let log = Arc::new(Mutex::new(vec![]));
    let mut config = ThreadConfig::new("s", "system");
    config.policy = ToolPolicy {
        allowed_readonly: vec!["echo".into()],
        confirm_tools: vec!["wait".into()],
    };
    let thread = Thread::new(
        config,
        Arc::new(MockBackend::new(vec![vec![
            tool_call_delta("c1", "echo"),
            tool_call_delta("c2", "wait"),
            tool_call_delta("c3", "echo"),
        ]])),
        ToolRegistry::new()
            .register(EchoTool::ok("echo", "completed", log.clone()))
            .register(EchoTool::ok("wait", "unexpected", log.clone())),
        Arc::new(PendingBridge),
    );
    let (tx, mut rx) = mpsc::channel(128);
    let handle = thread.send("first", tx);
    tokio::time::timeout(Duration::from_secs(5), async {
        while let Some(e) = rx.recv().await {
            if matches!(e.event, RunEvent::PermissionRequested { .. }) {
                break;
            }
        }
    })
    .await
    .unwrap();
    handle.cancel();
    drain(rx).await;
    let messages = thread.messages();
    assert_success(&messages);
    assert_eq!(messages.len(), 5);
    let results: Vec<_> = messages
        .iter()
        .flat_map(|m| &m.content)
        .filter_map(|c| {
            if let MessageContent::ToolResult {
                call_id,
                content,
                is_error,
            } = c
            {
                Some((call_id.as_str(), content.as_str(), *is_error))
            } else {
                None
            }
        })
        .collect();
    let cancelled = Error::Cancelled.to_string();
    assert_eq!(
        results,
        vec![
            ("c1", "completed", false),
            ("c2", cancelled.as_str(), true),
            ("c3", cancelled.as_str(), true)
        ]
    );
    assert_eq!(
        log.lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .len(),
        1
    );
}

/// Concurrency: two approved calls execute concurrently (the later one is
/// released first) yet results are backfilled in call order, matching
/// tool_use order.
#[tokio::test]
async fn concurrent_tool_calls_backfill_results_in_call_order() {
    struct GatedTool {
        name: &'static str,
        output: &'static str,
        release: Arc<tokio::sync::Notify>,
        started: Arc<tokio::sync::Notify>,
    }
    #[async_trait::async_trait]
    impl astra_tools::tool::AgentTool for GatedTool {
        fn name(&self) -> &str {
            self.name
        }
        fn description(&self) -> &str {
            "Test tool gated on an external release signal"
        }
        fn parameters_schema(&self) -> serde_json::Value {
            serde_json::json!({"type": "object"})
        }
        fn category(&self) -> astra_tools::ToolCategory {
            astra_tools::ToolCategory::Filesystem
        }
        fn risk(&self) -> astra_tools::ToolRisk {
            astra_tools::ToolRisk::Low
        }
        async fn call(
            &self,
            _: serde_json::Value,
            _ctx: &astra_tools::tool::ToolContext,
        ) -> Result<astra_tools::tool::ToolOutput> {
            self.started.notify_one();
            self.release.notified().await;
            Ok(astra_tools::tool::ToolOutput::from(self.output.to_owned()))
        }
    }

    // call "c1" completes second, call "c2" completes first
    let started1 = Arc::new(tokio::sync::Notify::new());
    let started2 = Arc::new(tokio::sync::Notify::new());
    let tool1 = GatedTool {
        name: "first",
        output: "first-done",
        release: Arc::new(tokio::sync::Notify::new()),
        started: started1.clone(),
    };
    let release_first = tool1.release.clone();
    let tool2 = GatedTool {
        name: "second",
        output: "second-done",
        release: Arc::new(tokio::sync::Notify::new()),
        started: started2.clone(),
    };
    let release_second = tool2.release.clone();
    let mut config = RunConfig::new("s", "system");
    config.policy.allowed_readonly = vec!["first".into(), "second".into()];
    let (tx, mut rx) = mpsc::channel(128);
    let runner = tokio::spawn(execute_outcome(
        Arc::new(MockBackend::new(vec![
            vec![
                tool_call_delta("c1", "first"),
                tool_call_delta("c2", "second"),
            ],
            text_turn("done"),
        ])),
        ToolRegistry::new().register(tool1).register(tool2),
        config,
        None,
        Arc::new(AutoBridge(Decision::Allow)),
        vec![user_msg("go")],
        tx,
        CancellationToken::new(),
    ));

    // both dispatched (execution starts at dispatch time)
    tokio::time::timeout(Duration::from_secs(5), async {
        started1.notified().await;
        started2.notified().await;
    })
    .await
    .expect("both tools started");

    // release the SECOND call first: completions land out of call order
    release_second.notify_one();
    tokio::time::timeout(Duration::from_secs(5), async {
        while let Some(e) = rx.recv().await {
            if matches!(
                e.event,
                RunEvent::ToolCallCompleted { ref tool_call_id, .. } if tool_call_id == "c2"
            ) {
                break;
            }
        }
    })
    .await
    .expect("c2 completed first");
    release_first.notify_one();

    let outcome = runner.await.unwrap();
    assert!(outcome.result.is_ok());

    // ToolResult entries follow tool_use order (c1 before c2), regardless of
    // completion order
    let order: Vec<(&str, &str)> = outcome
        .messages
        .iter()
        .flat_map(|m| &m.content)
        .filter_map(|c| {
            if let MessageContent::ToolResult {
                call_id,
                content,
                is_error: false,
            } = c
            {
                Some((call_id.as_str(), content.as_str()))
            } else {
                None
            }
        })
        .collect();
    assert_eq!(
        order,
        vec![("c1", "first-done"), ("c2", "second-done")],
        "tool results must be backfilled in call order"
    );
}

// ===== Steering (mid-run user input) =====

/// A gate tool that blocks until released, giving the test a window to steer.
struct GateTool {
    started: Arc<tokio::sync::Notify>,
    release: Arc<tokio::sync::Notify>,
}

#[async_trait::async_trait]
impl astra_tools::tool::AgentTool for GateTool {
    fn name(&self) -> &str {
        "gate"
    }
    fn description(&self) -> &str {
        "Test tool that blocks until released"
    }
    fn parameters_schema(&self) -> serde_json::Value {
        serde_json::json!({"type": "object"})
    }
    fn category(&self) -> astra_tools::ToolCategory {
        astra_tools::ToolCategory::Filesystem
    }
    fn risk(&self) -> astra_tools::ToolRisk {
        astra_tools::ToolRisk::Low
    }
    async fn call(
        &self,
        _: serde_json::Value,
        _ctx: &astra_tools::tool::ToolContext,
    ) -> Result<astra_tools::tool::ToolOutput> {
        self.started.notify_one();
        self.release.notified().await;
        Ok(astra_tools::tool::ToolOutput::from(
            "gate opened".to_owned(),
        ))
    }
}

#[tokio::test]
async fn steer_mid_run_reaches_the_next_model_request_without_cancelling() {
    let started = Arc::new(tokio::sync::Notify::new());
    let release = Arc::new(tokio::sync::Notify::new());
    let mut config = ThreadConfig::new("s", "system");
    config.policy.allowed_readonly = vec!["gate".into()];
    let thread = Thread::new(
        config,
        Arc::new(MockBackend::new(vec![
            vec![tool_call_delta("g1", "gate")],
            text_turn("acknowledged"),
        ])),
        ToolRegistry::new().register(GateTool {
            started: started.clone(),
            release: release.clone(),
        }),
        Arc::new(AutoBridge(Decision::Allow)),
    );
    let (tx, rx) = mpsc::channel(128);
    thread.send("first", tx);

    // Wait until the gate tool is actually running, then steer mid-run
    tokio::time::timeout(Duration::from_secs(5), started.notified())
        .await
        .expect("gate tool started");
    thread
        .steer("请补充上下文：astra")
        .await
        .expect("steer accepted");

    release.notify_one();
    let events = drain(rx).await;
    assert!(
        events
            .iter()
            .any(|e| matches!(e, RunEvent::RunCompleted { .. })),
        "steering must not cancel the run"
    );

    // The steered message joined the conversation at the turn boundary: the
    // second model request carries it as a user message before the reply
    let history = thread.messages();
    let texts: Vec<String> = history
        .iter()
        .filter_map(|m| match m.content.first() {
            Some(MessageContent::Text { text }) => Some(text.clone()),
            _ => None,
        })
        .collect();
    assert!(
        texts.iter().any(|t| t.contains("请补充上下文")),
        "steered message must be in the shared history: {texts:?}"
    );
    // steering never cancelled the run: no RunCancelled event
    assert!(
        !events.iter().any(|e| matches!(e, RunEvent::RunCancelled)),
        "steer must not cancel the active run"
    );
}

#[tokio::test]
async fn steer_without_active_run_is_an_error() {
    let (thread, _) = setup(false);
    let err = thread.steer("hello").await.unwrap_err();
    assert!(
        matches!(err, Error::Other(ref m) if m.contains("no active run")),
        "实际: {err:?}"
    );
    // empty input rejected too
    let (thread2, _) = setup(false);
    let err = thread2.steer("  ").await.unwrap_err();
    assert!(matches!(err, Error::Model(_)));
}

struct CancelAfterEffectTool;

/// Never completes on its own; execute_tool_isolated aborts it on cancellation.
struct HangingTool;

#[async_trait::async_trait]
impl astra_tools::tool::AgentTool for HangingTool {
    fn name(&self) -> &str {
        "wait"
    }
    fn description(&self) -> &str {
        "Test tool that hangs until aborted"
    }
    fn parameters_schema(&self) -> serde_json::Value {
        serde_json::json!({"type": "object"})
    }
    fn category(&self) -> astra_tools::ToolCategory {
        astra_tools::ToolCategory::Filesystem
    }
    fn risk(&self) -> astra_tools::ToolRisk {
        astra_tools::ToolRisk::Low
    }
    async fn call(
        &self,
        _: serde_json::Value,
        _ctx: &astra_tools::tool::ToolContext,
    ) -> Result<astra_tools::tool::ToolOutput> {
        std::future::pending().await
    }
}

#[async_trait::async_trait]
impl astra_tools::tool::AgentTool for CancelAfterEffectTool {
    fn name(&self) -> &str {
        "effect"
    }
    fn description(&self) -> &str {
        "Test cancellation after a completed effect"
    }
    fn parameters_schema(&self) -> serde_json::Value {
        serde_json::json!({"type": "object"})
    }
    fn category(&self) -> astra_tools::ToolCategory {
        astra_tools::ToolCategory::Filesystem
    }
    fn risk(&self) -> astra_tools::ToolRisk {
        astra_tools::ToolRisk::Low
    }
    async fn call(
        &self,
        _: serde_json::Value,
        ctx: &astra_tools::tool::ToolContext,
    ) -> Result<astra_tools::tool::ToolOutput> {
        ctx.cancelled.cancel();
        Ok(astra_tools::tool::ToolOutput::from(
            "effect completed".to_owned(),
        ))
    }
}

#[tokio::test]
async fn cancellation_during_tool_keeps_success_and_closes_remaining_calls() {
    let mut config = RunConfig::new("s", "system");
    config.policy.allowed_readonly = vec!["effect".into(), "wait".into()];
    let (tx, _rx) = mpsc::channel(128);
    let outcome = execute_outcome(
        Arc::new(MockBackend::new(vec![vec![
            tool_call_delta("a", "effect"),
            tool_call_delta("b", "wait"),
        ]])),
        ToolRegistry::new()
            .register(CancelAfterEffectTool)
            .register(HangingTool),
        config,
        None,
        Arc::new(AutoBridge(Decision::Allow)),
        vec![],
        tx,
        CancellationToken::new(),
    )
    .await;
    assert!(matches!(outcome.result, Err(Error::Cancelled)));
    assert_eq!(outcome.messages.len(), 3);
    assert!(
        matches!(&outcome.messages[1].content[0], MessageContent::ToolResult { call_id, content, is_error: false } if call_id == "a" && content == "effect completed")
    );
    assert!(
        matches!(&outcome.messages[2].content[0], MessageContent::ToolResult { call_id, content, is_error: true } if call_id == "b" && content == &Error::Cancelled.to_string())
    );
}

// ===== Conversation rewind (edit & resend flows) =====

/// Persisted thread with scripted turns, one turn per entry.
async fn make_stored_thread(turns: Vec<Vec<astra_model::Delta>>) -> Thread {
    let backend: Arc<dyn ModelBackend> = Arc::new(MockBackend::new(turns));
    let config = ThreadConfig::new("t1", "system");
    Thread::create(
        Arc::new(crate::thread_store::InMemoryThreadStore::new()),
        config,
        backend,
        ToolRegistry::new(),
        Arc::new(AutoBridge(Decision::Allow)),
    )
    .await
    .unwrap()
}

async fn send_and_settle(thread: &Thread, text: &str) {
    let (tx, mut rx) = mpsc::channel(4096);
    let _handle = thread.send(text, tx);
    while rx.recv().await.is_some() {}
    wait_until(
        || thread.history_len().is_multiple_of(2),
        "Run settled (user + assistant pairs)",
    )
    .await;
}

#[tokio::test]
async fn anchor_before_user_turn_maps_last_user_message() {
    let thread = make_stored_thread(vec![text_turn("答一"), text_turn("答二")]).await;
    send_and_settle(&thread, "问一").await;
    send_and_settle(&thread, "问二").await;
    assert_eq!(thread.history_len(), 4);

    // Last user message is seq 3; the anchor is its neighbor seq 2.
    assert_eq!(thread.anchor_before_user_turn(1).await.unwrap(), 2);
    // Second-to-last user message (seq 1); anchor = empty thread.
    assert_eq!(thread.anchor_before_user_turn(2).await.unwrap(), 0);
    // Not enough user turns.
    assert!(thread.anchor_before_user_turn(3).await.is_err());
}

#[tokio::test]
async fn rewind_to_drops_turns_and_rebuilds_from_store() {
    let thread = make_stored_thread(vec![text_turn("答一"), text_turn("答二")]).await;
    send_and_settle(&thread, "问一").await;
    send_and_settle(&thread, "问二").await;
    assert_eq!(thread.history_len(), 4);

    // Rewind to before the second turn: only turn 1 remains.
    let anchor = thread.anchor_before_user_turn(1).await.unwrap();
    thread.rewind_to(anchor).await.unwrap();
    assert_eq!(thread.history_len(), 2);
    let messages = thread.messages();
    assert_eq!(messages[0].role, Role::User);
    assert!(matches!(&messages[0].content[0], MessageContent::Text { text } if text == "问一"));
    assert!(matches!(&messages[1].content[0], MessageContent::Text { text } if text == "答一"));

    // The next send continues from the rewound state (store cursor intact).
    send_and_settle(&thread, "问三").await;
    assert_eq!(thread.history_len(), 4);

    // Rewind to the empty thread.
    let anchor = thread.anchor_before_user_turn(2).await.unwrap();
    thread.rewind_to(anchor).await.unwrap();
    assert_eq!(thread.history_len(), 0);
}

#[tokio::test]
async fn rewind_to_is_idempotent() {
    let thread = make_stored_thread(vec![text_turn("答一")]).await;
    send_and_settle(&thread, "问一").await;
    thread.rewind_to(0).await.unwrap();
    assert_eq!(thread.history_len(), 0);
    thread.rewind_to(0).await.unwrap();
    assert_eq!(thread.history_len(), 0);
}

#[test]
fn concurrent_run_ids_are_uuid_v4_and_unique() {
    let workers: Vec<_> = (0..16)
        .map(|_| {
            std::thread::spawn(|| {
                (0..1000)
                    .map(|_| RunConfig::new("same-session", "").run_id)
                    .collect::<Vec<_>>()
            })
        })
        .collect();
    let ids: Vec<_> = workers
        .into_iter()
        .flat_map(|w| w.join().unwrap())
        .collect();
    for id in &ids {
        let uuid = uuid::Uuid::parse_str(id.strip_prefix("run_").unwrap()).unwrap();
        assert_eq!(uuid.get_version_num(), 4);
    }
    assert_eq!(
        ids.iter().collect::<std::collections::HashSet<_>>().len(),
        16000
    );
}
