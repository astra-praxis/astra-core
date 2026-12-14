//! End-to-end daemon test: real HTTP server on a random port, real SQLite,
//! the real SessionHub, a scripted model and a WS client speaking the Swift
//! protocol.

use std::path::Path;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use futures_util::{SinkExt, StreamExt};
use serde_json::{json, Value};
use tokio::time::timeout;
use tokio_util::sync::CancellationToken;

use astra_daemon::auth::Auth;
use astra_daemon::projections::Projections;
use astra_daemon::{router, spawn_flusher, spawn_pump, AppState};
use astra_events::Decision;
use astra_model::{Delta, DeltaStream, ModelBackend, ModelCapability, ModelRequest, ToolCall};
use astra_permission::{AutoBridge, ToolPolicy};
use astra_relay::keys;
use astra_runtime::{AgentRuntime, HubDefaults, SessionHub, ThreadStore};
use astra_store_sqlite::SqliteThreadStore;
use astra_tools::manifest::{ToolCategory, ToolRisk};
use astra_tools::tool::{AgentTool, ToolContext, ToolOutput, ToolRegistry};

const TOKEN: &str = "integration-daemon-token-0123456789";

// ===== fixtures =====

struct ScriptedBackend {
    turns: Mutex<Vec<Vec<Delta>>>,
    calls: AtomicUsize,
}

impl ScriptedBackend {
    fn new(turns: Vec<Vec<Delta>>) -> Self {
        Self {
            turns: Mutex::new(turns),
            calls: AtomicUsize::new(0),
        }
    }
}

#[async_trait]
impl ModelBackend for ScriptedBackend {
    fn capabilities(&self) -> ModelCapability {
        ModelCapability {
            tool_call: true,
            ..ModelCapability::default()
        }
    }

    async fn stream_completion(&self, _request: ModelRequest) -> astra_error::Result<DeltaStream> {
        let index = self.calls.fetch_add(1, Ordering::SeqCst);
        let turn = self
            .turns
            .lock()
            .unwrap()
            .get(index)
            .cloned()
            .unwrap_or_else(|| {
                vec![Delta::Text {
                    text: "done".into(),
                }]
            });
        Ok(Box::pin(futures_util::stream::iter(
            turn.into_iter().map(Ok),
        )))
    }
}

struct WriteTool {
    log: Arc<Mutex<Vec<String>>>,
}

#[async_trait]
impl AgentTool for WriteTool {
    fn name(&self) -> &str {
        "write_file"
    }
    fn description(&self) -> &str {
        "test write tool"
    }
    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": { "path": { "type": "string" } },
            "required": ["path"]
        })
    }
    fn category(&self) -> ToolCategory {
        ToolCategory::Filesystem
    }
    fn risk(&self) -> ToolRisk {
        ToolRisk::Medium
    }
    async fn call(&self, args: Value, _ctx: &ToolContext) -> astra_error::Result<ToolOutput> {
        self.log
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .push(args.to_string());
        Ok(ToolOutput::from("wrote".to_string()))
    }
}

struct TestDaemon {
    base: String,
    addr: std::net::SocketAddr,
    state: Arc<AppState>,
}

async fn spawn_daemon(dir: &Path) -> TestDaemon {
    let project = dir.join("project");
    std::fs::create_dir_all(&project).unwrap();
    std::fs::write(project.join("a.txt"), "hello").unwrap();
    std::fs::write(project.join("escape-canary.txt"), "nope").unwrap();

    let store: Arc<dyn ThreadStore> = Arc::new(
        SqliteThreadStore::open(&dir.join("db.sqlite"))
            .await
            .unwrap(),
    );
    let backend = Arc::new(ScriptedBackend::new(vec![
        vec![Delta::ToolCalls {
            calls: vec![ToolCall {
                id: "t1".into(),
                call_id: None,
                name: "write_file".into(),
                arguments: json!({"path": "a.txt"}),
            }],
        }],
        vec![Delta::Text {
            text: "done".into(),
        }],
    ]));
    let log = Arc::new(Mutex::new(Vec::new()));
    let registry = ToolRegistry::new().register(WriteTool {
        log: Arc::clone(&log),
    });
    let runtime = Arc::new(
        AgentRuntime::builder()
            .backend(backend)
            .registry(registry)
            .bridge(Arc::new(AutoBridge(Decision::Deny)))
            .store(store)
            .policy(ToolPolicy::default())
            .build()
            .unwrap(),
    );
    let hub = Arc::new(SessionHub::new(
        runtime,
        HubDefaults::new("test system prompt").with_project_root(&project),
    ));
    let auth = Arc::new(Auth::new(Some(TOKEN.into()), keys::default_keys_path(dir)));
    let projections = Arc::new(Projections::new(dir.join("entries")));
    let state = Arc::new(AppState {
        hub,
        auth,
        projections,
        project_root: Some(project),
        paired: AtomicU64::new(0),
        machine_user: "tester".into(),
        machine_host: "daemon".into(),
        shutdown: CancellationToken::new(),
    });
    spawn_pump(Arc::clone(&state));
    spawn_flusher(Arc::clone(&state));

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let app = router(Arc::clone(&state));
    tokio::spawn(async move {
        axum::serve(listener, app).await.unwrap();
    });
    TestDaemon {
        base: format!("http://{addr}"),
        addr,
        state,
    }
}

// ===== test =====

#[tokio::test]
async fn end_to_end_auth_ticket_permission_entries_and_fs_guard() {
    let dir = tempfile::tempdir().unwrap();
    let daemon = spawn_daemon(dir.path()).await;
    // The sandbox may export HTTP(S)_PROXY; loopback must bypass it.
    let client = reqwest::Client::builder().no_proxy().build().unwrap();

    // 1. Unauthenticated access is rejected.
    let response = client
        .get(format!("{}/api/sessions", daemon.base))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 401);

    // No unauthenticated web UI.
    let response = client
        .get(format!("{}/m", daemon.base))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 404);

    // 2. Exchange the master token for a ticket.
    let response = client
        .post(format!("{}/api/ticket", daemon.base))
        .bearer_auth(TOKEN)
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let body: Value = response.json().await.unwrap();
    let ticket = body["ticket"].as_str().expect("ticket").to_string();
    assert_eq!(body["scope"], "all");

    // 3. Create a session.
    let response = client
        .post(format!("{}/api/sessions", daemon.base))
        .bearer_auth(&ticket)
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);
    let session: Value = response.json().await.unwrap();
    let session_id = session["id"].as_str().expect("session id").to_string();

    // 4. Send input; the scripted model asks for a confirming write.
    let response = client
        .post(format!("{}/api/session/{session_id}/send", daemon.base))
        .bearer_auth(&ticket)
        .json(&json!({ "text": "write it", "msg_id": "m1", "sender": "iPhone" }))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);

    // 5. A permission ticket appears.
    let mut permission_ticket: Option<Value> = None;
    for _ in 0..400 {
        let list: Vec<Value> = client
            .get(format!("{}/api/tickets", daemon.base))
            .bearer_auth(&ticket)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        if let Some(found) = list
            .into_iter()
            .find(|ticket| ticket["kind"]["kind"] == "permission")
        {
            permission_ticket = Some(found);
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }
    let permission_ticket = permission_ticket.expect("permission ticket");
    let permission_id = permission_ticket["id"].as_str().unwrap().to_string();

    // 6. Approve for the session.
    let response = client
        .post(format!(
            "{}/api/tickets/{permission_id}/decide",
            daemon.base
        ))
        .bearer_auth(&ticket)
        .json(&json!({ "decision": "allow", "scope": "session" }))
        .send()
        .await
        .unwrap();
    assert_eq!(response.status(), 200);

    // 7. The run settles with a completed tool card in the entries.
    let mut detail = Value::Null;
    for _ in 0..400 {
        detail = client
            .get(format!("{}/api/session/{session_id}", daemon.base))
            .bearer_auth(&ticket)
            .send()
            .await
            .unwrap()
            .json()
            .await
            .unwrap();
        let done = detail["entries"].as_array().is_some_and(|entries| {
            entries
                .iter()
                .any(|entry| entry["kind"] == "tool" && entry["status"] == "completed")
        });
        if done {
            break;
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    }

    let entries = detail["entries"].as_array().expect("entries").clone();
    assert_eq!(entries[0]["kind"], "user");
    assert_eq!(entries[0]["sender"], "iPhone");
    let tool = entries
        .iter()
        .find(|entry| entry["kind"] == "tool")
        .expect("tool entry");
    assert_eq!(tool["callId"], "t1");
    assert_eq!(tool["toolName"], "write_file");
    assert_eq!(tool["result"], "wrote");

    // 8. WS: hello + fs_read escape guard.
    let (mut socket, _) =
        tokio_tungstenite::connect_async(format!("ws://{}/api/ws?ticket={ticket}", daemon.addr))
            .await
            .unwrap();
    let hello = timeout(Duration::from_secs(5), socket.next())
        .await
        .expect("hello timed out")
        .expect("socket closed")
        .expect("ws error");
    let hello: Value = serde_json::from_str(hello.to_text().unwrap()).unwrap();
    assert_eq!(hello["type"], "hello");
    assert_eq!(hello["scope"], "all");
    assert_eq!(hello["machine"]["user"], "tester");
    assert!(hello["sessions"]
        .as_array()
        .unwrap()
        .iter()
        .any(|session| session["id"] == session_id));

    socket
        .send(tokio_tungstenite::tungstenite::Message::Text(
            json!({ "type": "fs_read", "req_id": 7, "path": "../escape-canary.txt" }).to_string(),
        ))
        .await
        .unwrap();
    let mut guarded = false;
    for _ in 0..20 {
        let frame = timeout(Duration::from_secs(5), socket.next())
            .await
            .expect("fs_read timeout")
            .expect("socket closed")
            .expect("ws error");
        let Ok(text) = frame.to_text() else { continue };
        let value: Value = serde_json::from_str(text).unwrap();
        if value["type"] == "fs_read_result" {
            assert_eq!(value["req_id"], 7);
            let error = value["error"].as_str().unwrap_or_default();
            assert!(
                error.contains("越界") || error.contains("escape"),
                "unexpected fs_read error: {error}"
            );
            guarded = true;
            break;
        }
    }
    assert!(guarded, "fs_read escape must be rejected");

    // Clean shutdown for the background tasks.
    daemon.state.shutdown.cancel();
    daemon.state.hub.shutdown().await;
}
