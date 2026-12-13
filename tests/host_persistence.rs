//! Host-independent persistence acceptance test through the public facade.

use std::collections::VecDeque;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use astra_agent::astra_store_sqlite::SqliteThreadStore;
use astra_agent::model::DeltaStream;
use astra_agent::{
    AgentTool, AutoBridge, ChatMessage, Decision, Delta, Envelope, Error, MessageContent,
    ModelBackend, ModelCapability, ModelRequest, Result, Role, Thread, ThreadConfig, ThreadRecord,
    ThreadState, ThreadStore, ToolCall, ToolCategory, ToolContext, ToolOutput, ToolRegistry,
    ToolRisk,
};
use async_trait::async_trait;
use serde_json::{json, Value};
use tokio::sync::mpsc;

const SESSION_ID: &str = "host-session-persistence-001";
const FIRST_INPUT: &str = "Remember the tool output for the next request.";
const NEXT_INPUT: &str = "Continue using the saved tool output.";
const TOOL_OUTPUT: &str = "Persisted result: alpha\nsecond line";

struct TempDatabase {
    directory: PathBuf,
}

impl TempDatabase {
    fn new() -> Self {
        let nonce = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let directory = std::env::temp_dir().join(format!(
            "astra-host-persistence-{}-{nonce}",
            std::process::id()
        ));
        // Exclusive creation prevents accidentally reusing another test's database.
        std::fs::create_dir(&directory).unwrap();
        Self { directory }
    }

    fn path(&self) -> PathBuf {
        self.directory.join("thread.sqlite")
    }
}

impl Drop for TempDatabase {
    fn drop(&mut self) {
        // Remove the WAL and SHM sidecars together with the database, even on panic.
        let _ = std::fs::remove_dir_all(&self.directory);
    }
}

struct FakeBackend {
    turns: Mutex<VecDeque<Vec<Delta>>>,
    requests: Mutex<Vec<ModelRequest>>,
}

impl FakeBackend {
    fn new(turns: Vec<Vec<Delta>>) -> Self {
        Self {
            turns: Mutex::new(turns.into()),
            requests: Mutex::new(Vec::new()),
        }
    }
}

#[async_trait]
impl ModelBackend for FakeBackend {
    fn capabilities(&self) -> ModelCapability {
        ModelCapability {
            tool_call: true,
            ..ModelCapability::default()
        }
    }

    async fn stream_completion(&self, request: ModelRequest) -> Result<DeltaStream> {
        self.requests.lock().unwrap().push(request);
        let turn = self
            .turns
            .lock()
            .unwrap()
            .pop_front()
            .expect("unexpected model request");
        Ok(Box::pin(futures::stream::iter(turn.into_iter().map(Ok))))
    }
}

struct FakeTool {
    calls: Arc<Mutex<Vec<Value>>>,
}

#[async_trait]
impl AgentTool for FakeTool {
    fn name(&self) -> &str {
        "fake_echo"
    }

    fn description(&self) -> &str {
        "Return a deterministic test result without external I/O."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": { "text": { "type": "string" } },
            "required": ["text"]
        })
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Filesystem
    }

    fn risk(&self) -> ToolRisk {
        ToolRisk::Low
    }

    async fn call(&self, args: Value, _context: &ToolContext) -> Result<ToolOutput> {
        self.calls.lock().unwrap().push(args);
        Ok(ToolOutput::from(TOOL_OUTPUT.to_owned()))
    }
}

fn config() -> ThreadConfig {
    let mut config = ThreadConfig::new(SESSION_ID, "Persistence integration test.");
    config.auto_compact_tokens = None;
    config.policy.allowed_readonly = vec!["fake_echo".into()];
    config.policy.confirm_tools.clear();
    config
}

fn text_message(role: Role, text: &str) -> ChatMessage {
    ChatMessage {
        role,
        content: vec![MessageContent::text(text)],
    }
}

async fn send_and_drain(thread: &Thread, input: &str) {
    let (tx, mut rx) = mpsc::channel::<Envelope>(32);
    let _handle = thread.send(input, tx);
    // Receiving the terminal event is insufficient: channel closure also waits for persistence.
    tokio::time::timeout(Duration::from_secs(10), async {
        let mut event_count = 0;
        while let Some(envelope) = rx.recv().await {
            assert_eq!(envelope.session_id, SESSION_ID);
            event_count += 1;
        }
        assert!(event_count > 0);
    })
    .await
    .expect("event stream must close after write-through");
    assert_eq!(thread.state(), ThreadState::Idle);
}

#[tokio::test]
async fn host_can_restart_sqlite_thread_and_continue_complete_tool_history() {
    let database = TempDatabase::new();
    let calls = Arc::new(Mutex::new(Vec::new()));
    let registry = || {
        ToolRegistry::new().register(FakeTool {
            calls: Arc::clone(&calls),
        })
    };
    let thread_id = SESSION_ID.to_owned();
    let tool_call = ToolCall {
        id: "tool-call-001".into(),
        call_id: None,
        name: "fake_echo".into(),
        arguments: json!({"text": "alpha\nsecond line"}),
    };
    let expected_history = vec![
        text_message(Role::User, FIRST_INPUT),
        ChatMessage {
            role: Role::Assistant,
            content: vec![MessageContent::ToolUse {
                call: tool_call.clone(),
            }],
        },
        ChatMessage {
            role: Role::User,
            content: vec![MessageContent::ToolResult {
                call_id: tool_call.id.clone(),
                content: TOOL_OUTPUT.into(),
                is_error: false,
            }],
        },
        text_message(Role::Assistant, "First response."),
    ];

    let store: Arc<dyn ThreadStore> =
        Arc::new(SqliteThreadStore::open(&database.path()).await.unwrap());
    // The host owns the stable session identifier; Thread::create would generate a different id.
    let record = store
        .create(ThreadRecord {
            id: thread_id.clone(),
            title: "Host persistence test".into(),
            created_at: 0,
            updated_at: 0,
            metadata: serde_json::from_value(json!({"host": "integration-test"})).unwrap(),
            thinking_enabled: None,
            thinking_effort: None,
        })
        .await
        .unwrap();
    assert_eq!(record.id, SESSION_ID);
    let backend = Arc::new(FakeBackend::new(vec![
        vec![Delta::ToolCalls {
            calls: vec![tool_call.clone()],
        }],
        vec![Delta::Text {
            text: "First response.".into(),
        }],
    ]));
    let thread = Thread::load(
        Arc::clone(&store),
        &thread_id,
        config(),
        backend.clone(),
        registry(),
        Arc::new(AutoBridge(Decision::Allow)),
    )
    .await
    .unwrap();
    assert_eq!(thread.thread_id(), Some(&thread_id));
    assert_eq!(thread.state(), ThreadState::Idle);
    send_and_drain(&thread, FIRST_INPUT).await;
    assert_eq!(*calls.lock().unwrap(), vec![tool_call.arguments.clone()]);
    assert_eq!(backend.requests.lock().unwrap().len(), 2);
    assert_eq!(
        serde_json::to_value(thread.messages()).unwrap(),
        json!(expected_history)
    );
    assert!(database.path().is_file());
    drop(thread);
    drop(store);
    drop(backend);

    // A new store and backend simulate a fresh host without retaining an in-memory store.
    let store: Arc<dyn ThreadStore> =
        Arc::new(SqliteThreadStore::open(&database.path()).await.unwrap());
    let restored_record = store.get(&thread_id).await.unwrap().unwrap();
    assert_eq!(restored_record.id, record.id);
    assert_eq!(restored_record.title, record.title);
    assert_eq!(restored_record.metadata, record.metadata);
    let persisted = store.messages(&thread_id).await.unwrap();
    assert_eq!(persisted.len(), expected_history.len());
    for (index, message) in persisted.iter().enumerate() {
        assert_eq!(message.seq, (index + 1) as u64);
        assert_eq!(message.thread_id, thread_id);
        assert_eq!(json!(message.message), json!(expected_history[index]));
    }
    let backend = Arc::new(FakeBackend::new(vec![vec![Delta::Text {
        text: "Second response.".into(),
    }]]));
    let thread = Thread::load(
        Arc::clone(&store),
        &thread_id,
        config(),
        backend.clone(),
        registry(),
        Arc::new(AutoBridge(Decision::Allow)),
    )
    .await
    .unwrap();
    assert_eq!(thread.thread_id(), Some(&thread_id));
    assert_eq!(thread.state(), ThreadState::Idle);
    assert_eq!(json!(thread.messages()), json!(expected_history));

    send_and_drain(&thread, NEXT_INPUT).await;
    let mut expected_request = expected_history;
    expected_request.push(text_message(Role::User, NEXT_INPUT));
    {
        let requests = backend.requests.lock().unwrap();
        assert_eq!(requests.len(), 1);
        // Compare the entire request history, not just selected text or message counts.
        assert_eq!(json!(requests[0].messages), json!(expected_request));
    }
    assert_eq!(
        calls.lock().unwrap().len(),
        1,
        "restoration must not replay the tool"
    );
    expected_request.push(text_message(Role::Assistant, "Second response."));
    let persisted = store.messages(&thread_id).await.unwrap();
    assert_eq!(
        json!(persisted
            .iter()
            .map(|record| &record.message)
            .collect::<Vec<_>>()),
        json!(expected_request)
    );

    thread.delete().await.unwrap();
    assert!(store.get(&thread_id).await.unwrap().is_none());
    assert!(matches!(
        store.messages(&thread_id).await,
        Err(Error::NotFound(_))
    ));
    // Recreating the same id also proves that deletion left no hidden message rows.
    store.create(record).await.unwrap();
    assert!(store.messages(&thread_id).await.unwrap().is_empty());
    store.delete(&thread_id).await.unwrap();
    assert!(store.get(&thread_id).await.unwrap().is_none());
    assert!(matches!(
        store.messages(&thread_id).await,
        Err(Error::NotFound(_))
    ));
    drop(thread);
    drop(store);
}
