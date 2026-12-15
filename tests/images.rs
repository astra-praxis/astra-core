//! Independent image pipeline acceptance tests; no live gateway or GPL fixtures.
use astra_agent::{
    astra_store_sqlite::SqliteThreadStore,
    fs_basic,
    model::{DeltaStream, ImageContent, ImageEncoding},
    openai_sse::build_request_body_with_images,
    AutoBridge, ChatMessage, Decision, Delta, Envelope, MessageContent, ModelBackend,
    ModelCapability, ModelRequest, Result, Role, RunEvent, Thread, ThreadConfig, ThreadRecord,
    ThreadStore, ToolCall, ToolContext, ToolRegistry,
};
use async_trait::async_trait;
use serde_json::json;
use std::{
    collections::VecDeque,
    path::PathBuf,
    sync::{Arc, Mutex},
    time::{Duration, SystemTime, UNIX_EPOCH},
};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

const PNG: &[u8] = include_bytes!("fixtures/pixel.png");

/// In-process uniqueness: `SystemTime` nanos alone collide when two tests
/// create their temp dir within the clock's resolution (parallel runs).
static TEMP_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

struct Temp(PathBuf);
impl Temp {
    fn new() -> Self {
        let seq = TEMP_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "astra-images-{}-{}-{}",
            std::process::id(),
            seq,
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir(&path).unwrap();
        Self(path)
    }
    fn registry(&self) -> ToolRegistry {
        fs_basic::register(ToolRegistry::new(), &self.0)
    }
    fn ctx(&self) -> ToolContext {
        ToolContext {
            project_root: Some(self.0.clone()),
            bridge: Arc::new(AutoBridge(Decision::Allow)),
            cancelled: CancellationToken::new(),
            deadline: None,
            run_id: None,
            tool_call_id: None,
        }
    }
}
impl Drop for Temp {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}
fn image() -> ImageContent {
    ImageContent::from_png(PNG, 1, 1).unwrap()
}
fn call(id: &str) -> ToolCall {
    ToolCall {
        id: id.into(),
        call_id: None,
        name: "read_file".into(),
        arguments: json!({"path":"pixel.png"}),
    }
}
fn reply(id: &str, with_image: bool) -> ChatMessage {
    let mut content = vec![MessageContent::ToolResult {
        call_id: id.into(),
        content: "image/png: 1x1".into(),
        is_error: false,
    }];
    if with_image {
        content.push(MessageContent::ToolImage {
            call_id: id.into(),
            image: image(),
        });
    }
    ChatMessage {
        role: Role::User,
        content,
    }
}
fn request(messages: Vec<ChatMessage>) -> ModelRequest {
    ModelRequest {
        system: String::new(),
        messages,
        tools: vec![],
        temperature: None,
        max_tokens: None,
        thinking: Default::default(),
    }
}
fn user_image() -> ChatMessage {
    ChatMessage {
        role: Role::User,
        content: vec![MessageContent::Image { image: image() }],
    }
}

#[test]
fn user_images_encode_in_order_without_tool_labels() {
    let mut message = user_image();
    message.content.insert(0, MessageContent::text("before"));
    message.content.push(MessageContent::text("after"));
    message
        .content
        .push(MessageContent::Image { image: image() });
    let body = build_request_body_with_images(
        &request(vec![message, user_image()]),
        ImageEncoding::UserImageUrl,
    )
    .unwrap();
    assert_eq!(
        body["messages"],
        json!([
            {"role":"user","content":[
                {"type":"text","text":"before"},
                {"type":"image_url","image_url":{"url":image().data_url(),"detail":"auto"}},
                {"type":"text","text":"after"},
                {"type":"image_url","image_url":{"url":image().data_url(),"detail":"auto"}}
            ]},
            {"role":"user","content":[{"type":"image_url","image_url":{"url":image().data_url(),"detail":"auto"}}]}
        ])
    );
}

#[test]
fn user_images_require_vision_and_user_role() {
    let req = request(vec![user_image()]);
    for error in [
        build_request_body_with_images(&req, ImageEncoding::Disabled).unwrap_err(),
        astra_agent::openai_sse::build_request_body(&req).unwrap_err(),
        astra_agent::openai_sse::to_openai_messages(&req.messages).unwrap_err(),
    ] {
        assert!(error.to_string().contains("vision is disabled"));
    }
    for role in [Role::Assistant, Role::System, Role::Compaction] {
        let mut message = user_image();
        message.role = role;
        assert!(build_request_body_with_images(
            &request(vec![message]),
            ImageEncoding::UserImageUrl
        )
        .unwrap_err()
        .to_string()
        .contains("require user role"));
    }
}

#[test]
fn user_and_tool_images_share_budget_and_cannot_interrupt_tool_batches() {
    let mut req = batch();
    for _ in 0..3 {
        req.messages.push(user_image());
    }
    build_request_body_with_images(&req, ImageEncoding::UserImageUrl).unwrap();
    req.messages.push(user_image());
    assert!(
        build_request_body_with_images(&req, ImageEncoding::UserImageUrl)
            .unwrap_err()
            .to_string()
            .contains("count budget")
    );
    let mut req = batch();
    req.messages.insert(2, user_image());
    assert!(
        build_request_body_with_images(&req, ImageEncoding::UserImageUrl)
            .unwrap_err()
            .to_string()
            .contains("incomplete tool reply batch")
    );
}

#[test]
fn user_image_json_roundtrip_revalidates_untrusted_data() {
    let value = json!(user_image());
    assert_eq!(value["content"][0]["type"], "image");
    assert!(value["content"][0].get("call_id").is_none());
    let restored: ChatMessage = serde_json::from_value(value.clone()).unwrap();
    assert_eq!(json!(restored), value);
    assert!(!format!("{restored:?}").contains("iVBOR"));
    for (key, invalid) in [
        ("data", json!("not base64")),
        ("width", json!(1569)),
        ("height", json!(2)),
        ("data", json!("A".repeat(2 * 1024 * 1024 * 2))),
    ] {
        let mut bad = value.clone();
        bad["content"][0]["image"][key] = invalid;
        let restored = serde_json::from_value(bad).unwrap();
        assert!(build_request_body_with_images(
            &request(vec![restored]),
            ImageEncoding::UserImageUrl
        )
        .unwrap_err()
        .to_string()
        .contains("invalid or oversized"));
    }
}

fn batch() -> ModelRequest {
    request(vec![
        ChatMessage {
            role: Role::Assistant,
            content: vec![
                MessageContent::ToolUse { call: call("a") },
                MessageContent::ToolUse { call: call("b") },
            ],
        },
        reply("a", true),
        reply("b", false),
    ])
}

#[test]
fn payload_defers_images_until_all_tool_results_and_preserves_ids() {
    let body = build_request_body_with_images(&batch(), ImageEncoding::UserImageUrl).unwrap();
    let messages = body["messages"].as_array().unwrap();
    let roles: Vec<_> = messages
        .iter()
        .map(|m| m["role"].as_str().unwrap())
        .collect();
    assert_eq!(roles, ["assistant", "tool", "tool", "user"]);
    assert_eq!(messages[1]["tool_call_id"], "a");
    assert_eq!(messages[2]["tool_call_id"], "b");
    assert_eq!(messages[3]["content"][0]["text"], "tool_call_id: a");
    assert_eq!(
        messages[3]["content"][1]["image_url"]["url"],
        image().data_url()
    );
}

#[test]
fn disabled_or_invalid_image_payload_fails_explicitly() {
    assert!(build_request_body_with_images(&batch(), ImageEncoding::Disabled).is_err());
    assert!(astra_agent::openai_sse::build_request_body(&batch()).is_err());
    assert!(astra_agent::openai_sse::to_openai_messages(&batch().messages).is_err());
    let mut req = batch();
    req.messages.pop();
    assert!(build_request_body_with_images(&req, ImageEncoding::UserImageUrl).is_err());
    let req = request(vec![reply("orphan", true)]);
    assert!(build_request_body_with_images(&req, ImageEncoding::UserImageUrl).is_err());
    let mut req = batch();
    if let MessageContent::ToolResult { is_error, .. } = &mut req.messages[1].content[0] {
        *is_error = true;
    }
    assert!(build_request_body_with_images(&req, ImageEncoding::UserImageUrl).is_err());
}

#[test]
fn count_budget_and_old_json_compatibility() {
    let mut req = batch();
    for _ in 0..4 {
        req.messages[1].content.push(MessageContent::ToolImage {
            call_id: "a".into(),
            image: image(),
        });
    }
    assert!(
        build_request_body_with_images(&req, ImageEncoding::UserImageUrl)
            .unwrap_err()
            .to_string()
            .contains("count budget")
    );
    let old: ChatMessage = serde_json::from_value(json!({"role":"user","content":[{"type":"tool_result","call_id":"old","content":"plain text","is_error":false}]})).unwrap();
    assert!(
        matches!(&old.content[0], MessageContent::ToolResult { content, .. } if content == "plain text")
    );
    let output: astra_agent::ToolOutput =
        serde_json::from_value(json!({"content":"old","artifacts":[]})).unwrap();
    assert!(output.images.is_empty());
    assert!(!format!("{:?}", batch()).contains("iVBOR"));
}

#[tokio::test]
async fn actual_read_file_detects_magic_and_rejects_invalid_inputs() {
    let temp = Temp::new();
    std::fs::write(temp.0.join("pixel.data"), PNG).unwrap();
    let tool = temp.registry().get("read_file").unwrap();
    let output = tool
        .call(json!({"path":"pixel.data"}), &temp.ctx())
        .await
        .unwrap();
    assert_eq!(output.images.len(), 1);
    output.images[0].validate().unwrap();
    assert!(!output.content.contains("base64"));
    assert!(tool
        .call(json!({"path":"pixel.data","offset":1}), &temp.ctx())
        .await
        .is_err());
    std::fs::write(temp.0.join("broken.png"), b"bad png").unwrap();
    assert!(tool
        .call(json!({"path":"broken.png"}), &temp.ctx())
        .await
        .is_err());
    std::fs::write(temp.0.join("huge.png"), PNG).unwrap();
    std::fs::OpenOptions::new()
        .write(true)
        .open(temp.0.join("huge.png"))
        .unwrap()
        .set_len(21 * 1024 * 1024)
        .unwrap();
    assert!(tool
        .call(json!({"path":"huge.png"}), &temp.ctx())
        .await
        .unwrap_err()
        .to_string()
        .contains("byte budget"));
    let outside = Temp::new();
    std::fs::write(outside.0.join("outside.png"), PNG).unwrap();
    assert!(tool
        .call(json!({"path":outside.0.join("outside.png")}), &temp.ctx())
        .await
        .is_err());
    #[cfg(unix)]
    {
        std::os::unix::fs::symlink(outside.0.join("outside.png"), temp.0.join("escape.png"))
            .unwrap();
        assert!(tool
            .call(json!({"path":"escape.png"}), &temp.ctx())
            .await
            .is_err());
    }
}

struct Backend {
    vision: bool,
    turns: Mutex<VecDeque<Vec<Delta>>>,
    requests: Mutex<Vec<ModelRequest>>,
}
impl Backend {
    fn new(vision: bool, read: bool) -> Arc<Self> {
        let mut turns = VecDeque::new();
        if read {
            turns.push_back(vec![Delta::ToolCalls {
                calls: vec![call("read-image")],
            }]);
        }
        turns.push_back(vec![Delta::Text {
            text: "done".into(),
        }]);
        Arc::new(Self {
            vision,
            turns: Mutex::new(turns),
            requests: Mutex::new(vec![]),
        })
    }
}
#[async_trait]
impl ModelBackend for Backend {
    fn capabilities(&self) -> ModelCapability {
        ModelCapability {
            tool_call: true,
            vision: self.vision,
            ..Default::default()
        }
    }
    async fn stream_completion(&self, request: ModelRequest) -> Result<DeltaStream> {
        // Exercise the real provider serializer on every runtime request.
        build_request_body_with_images(
            &request,
            if self.vision {
                ImageEncoding::UserImageUrl
            } else {
                ImageEncoding::Disabled
            },
        )?;
        self.requests.lock().unwrap().push(request);
        let turn = self
            .turns
            .lock()
            .unwrap()
            .pop_front()
            .expect("unexpected turn");
        Ok(Box::pin(futures::stream::iter(turn.into_iter().map(Ok))))
    }
}
fn config() -> ThreadConfig {
    let mut config = ThreadConfig::new("image-test", "Image acceptance test");
    config.auto_compact_tokens = None;
    config.policy.allowed_readonly = vec!["read_file".into()];
    config.policy.confirm_tools.clear();
    config
}
async fn send(thread: &Thread) -> Vec<Envelope> {
    let (tx, rx) = mpsc::channel(32);
    let _handle = thread.send("Read the image", tx);
    drain_events(rx).await
}

async fn drain_events(mut rx: mpsc::Receiver<Envelope>) -> Vec<Envelope> {
    tokio::time::timeout(Duration::from_secs(10), async {
        let mut events = vec![];
        while let Some(event) = rx.recv().await {
            events.push(event);
        }
        events
    })
    .await
    .unwrap()
}

#[tokio::test]
async fn public_user_image_input_persists_reopens_and_continues() {
    let temp = Temp::new();
    let db = temp.0.join("input.sqlite");
    let store: Arc<dyn ThreadStore> = Arc::new(SqliteThreadStore::open(&db).await.unwrap());
    let record = store
        .create(ThreadRecord {
            id: "input".into(),
            title: "Input".into(),
            created_at: 0,
            updated_at: 0,
            metadata: Default::default(),
            thinking_enabled: None,
            thinking_effort: None,
        })
        .await
        .unwrap();
    let backend = Backend::new(true, false);
    let thread = Thread::load(
        store.clone(),
        &record.id,
        config(),
        backend.clone(),
        temp.registry(),
        Arc::new(AutoBridge(Decision::Allow)),
    )
    .await
    .unwrap();
    let content = vec![
        MessageContent::text("before"),
        MessageContent::Image { image: image() },
        MessageContent::text("after"),
    ];
    let (tx, rx) = mpsc::channel(32);
    thread.try_send_content(content.clone(), tx).unwrap();
    let events = drain_events(rx).await;
    assert!(!events
        .iter()
        .any(|e| matches!(e.event, RunEvent::RunFailed { .. })));
    assert_eq!(
        json!(backend.requests.lock().unwrap()[0].messages[0].content),
        json!(content)
    );
    let saved = json!(thread.messages());
    assert_eq!(store.messages(&record.id).await.unwrap().len(), 2);
    drop(thread);
    drop(store);
    let store: Arc<dyn ThreadStore> = Arc::new(SqliteThreadStore::open(&db).await.unwrap());
    let backend = Backend::new(true, false);
    let thread = Thread::load(
        store,
        &record.id,
        config(),
        backend.clone(),
        temp.registry(),
        Arc::new(AutoBridge(Decision::Allow)),
    )
    .await
    .unwrap();
    assert_eq!(json!(thread.messages()), saved);
    let events = send(&thread).await;
    assert!(!events
        .iter()
        .any(|e| matches!(e.event, RunEvent::RunFailed { .. })));
    assert_eq!(
        json!(backend.requests.lock().unwrap()[0].messages[0].content),
        json!(content)
    );
}

#[tokio::test]
async fn public_input_rejection_does_not_cancel_active_run_or_append_history() {
    let temp = Temp::new();
    let backend = Backend::new(true, false);
    let thread = Thread::new(
        config(),
        backend.clone(),
        temp.registry(),
        Arc::new(AutoBridge(Decision::Allow)),
    );
    // No await until all rejections are checked: the admitted Run stays queued.
    let (tx, rx) = mpsc::channel(32);
    let handle = thread.try_send_content(user_image().content, tx).unwrap();
    let before = json!(thread.messages());
    let malformed: MessageContent = serde_json::from_value(
        json!({"type":"image","image":{"data":"invalid","width":1,"height":1}}),
    )
    .unwrap();
    let invalid_inputs = vec![
        vec![],
        vec![MessageContent::ToolUse {
            call: call("injected"),
        }],
        reply("injected", false).content,
        vec![MessageContent::ToolImage {
            call_id: "injected".into(),
            image: image(),
        }],
        vec![malformed],
        vec![MessageContent::Image { image: image() }; 4],
    ];
    for content in invalid_inputs {
        let (tx, mut rejected_rx) = mpsc::channel(32);
        assert!(thread.try_send_content(content, tx).is_err());
        assert!(!handle.is_cancelled());
        assert_eq!(json!(thread.messages()), before);
        assert!(matches!(
            rejected_rx.try_recv(),
            Err(mpsc::error::TryRecvError::Disconnected)
        ));
    }
    assert!(backend.requests.lock().unwrap().is_empty());
    drain_events(rx).await;
    assert_eq!(backend.requests.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn public_image_input_requires_vision_but_text_input_still_works() {
    let temp = Temp::new();
    let backend = Backend::new(false, false);
    let thread = Thread::new(
        config(),
        backend.clone(),
        temp.registry(),
        Arc::new(AutoBridge(Decision::Allow)),
    );
    let (tx, mut rx) = mpsc::channel(32);
    let error = thread
        .try_send_content(user_image().content, tx)
        .err()
        .unwrap();
    assert!(error.to_string().contains("vision is disabled"));
    assert!(thread.messages().is_empty());
    assert!(rx.recv().await.is_none());
    let (tx, rx) = mpsc::channel(32);
    thread
        .try_send_content(vec![MessageContent::text("text only")], tx)
        .unwrap();
    drain_events(rx).await;
    assert_eq!(backend.requests.lock().unwrap().len(), 1);
}

#[tokio::test]
async fn public_image_budget_uses_compacted_view_and_counts_tool_images() {
    let temp = Temp::new();
    let store: Arc<dyn ThreadStore> = Arc::new(
        SqliteThreadStore::open(&temp.0.join("budget.sqlite"))
            .await
            .unwrap(),
    );
    let record = store
        .create(ThreadRecord {
            id: "budget".into(),
            title: "Budget".into(),
            created_at: 0,
            updated_at: 0,
            metadata: Default::default(),
            thinking_enabled: None,
            thinking_effort: None,
        })
        .await
        .unwrap();
    for _ in 0..4 {
        store
            .append_message(&record.id, user_image())
            .await
            .unwrap();
    }
    store
        .append_message(
            &record.id,
            ChatMessage {
                role: Role::Compaction,
                content: vec![MessageContent::text("summary")],
            },
        )
        .await
        .unwrap();
    for message in batch().messages {
        store.append_message(&record.id, message).await.unwrap();
    }
    let backend = Backend::new(true, false);
    let thread = Thread::load(
        store.clone(),
        &record.id,
        config(),
        backend.clone(),
        temp.registry(),
        Arc::new(AutoBridge(Decision::Allow)),
    )
    .await
    .unwrap();
    // Compaction drops the pre-compaction user images from the view, and the
    // budget-selected admission keeps the send working: fresh user uploads
    // keep priority, while the stale tool image yields in the request view
    // only — history keeps it persisted for later on-demand reads.
    let (tx, rx) = mpsc::channel(32);
    thread
        .try_send_content(vec![MessageContent::Image { image: image() }; 4], tx)
        .unwrap();
    let events = drain_events(rx).await;
    assert!(!events
        .iter()
        .any(|e| matches!(e.event, RunEvent::RunFailed { .. })));
    let (view_user_images, view_tool_images, request_count) = {
        let requests = backend.requests.lock().unwrap();
        let count_in_view = |pred: fn(&MessageContent) -> bool| {
            requests
                .iter()
                .flat_map(|r| r.messages.iter())
                .map(|m| m.content.iter().filter(|p| pred(p)).count())
                .sum::<usize>()
        };
        let user_images = count_in_view(|p| matches!(p, MessageContent::Image { .. }));
        let tool_images = count_in_view(|p| matches!(p, MessageContent::ToolImage { .. }));
        (user_images, tool_images, requests.len())
    };
    assert_eq!(request_count, 1);
    assert_eq!(
        view_user_images, 4,
        "the four fresh user uploads reach the model"
    );
    assert_eq!(
        view_tool_images, 0,
        "the stale tool image yields in the view only"
    );
    let stored = store.messages(&record.id).await.unwrap();
    assert_eq!(stored.len(), 10);
    assert_eq!(
        stored
            .iter()
            .map(|m| {
                m.message
                    .content
                    .iter()
                    .filter(|p| matches!(p, MessageContent::ToolImage { .. }))
                    .count()
            })
            .sum::<usize>(),
        1,
        "history keeps the persisted tool image"
    );
    // Genuine user-upload overflow still fails loudly: the view now holds 7
    // user images, nothing can yield for them, and no run may start.
    let before = json!(thread.messages());
    let (tx, rx) = mpsc::channel(32);
    let error = thread
        .try_send_content(vec![MessageContent::Image { image: image() }; 3], tx)
        .err()
        .unwrap();
    assert!(error.to_string().contains("count budget"));
    assert!(drain_events(rx).await.is_empty());
    assert_eq!(json!(thread.messages()), before);
    assert_eq!(store.messages(&record.id).await.unwrap().len(), 10);
}

#[tokio::test]
async fn image_read_reaches_model_and_survives_sqlite_reopen_without_source_file() {
    let temp = Temp::new();
    std::fs::write(temp.0.join("pixel.png"), PNG).unwrap();
    let db = temp.0.join("thread.sqlite");
    let store: Arc<dyn ThreadStore> = Arc::new(SqliteThreadStore::open(&db).await.unwrap());
    let record = store
        .create(ThreadRecord {
            id: "images".into(),
            title: "Images".into(),
            created_at: 0,
            updated_at: 0,
            metadata: Default::default(),
            thinking_enabled: None,
            thinking_effort: None,
        })
        .await
        .unwrap();
    // Pre-image-era JSON is stored and loaded in the same database as image records.
    let legacy: ChatMessage =
        serde_json::from_value(json!({"role":"user","content":[{"type":"text","text":"legacy"}]}))
            .unwrap();
    store.append_message(&record.id, legacy).await.unwrap();
    // Persist a user image alongside legacy text and tool images, then reopen below.
    store
        .append_message(&record.id, user_image())
        .await
        .unwrap();
    let backend = Backend::new(true, true);
    let thread = Thread::load(
        store.clone(),
        &record.id,
        config(),
        backend.clone(),
        temp.registry(),
        Arc::new(AutoBridge(Decision::Allow)),
    )
    .await
    .unwrap();
    let events = send(&thread).await;
    assert!(events
        .iter()
        .any(|e| matches!(e.event, RunEvent::ToolCallCompleted { .. })));
    assert!(!serde_json::to_string(&events).unwrap().contains("iVBOR"));
    assert_eq!(backend.requests.lock().unwrap().len(), 2);
    let saved = json!(thread.messages());
    assert!(saved.to_string().contains("tool_image"));
    assert!(thread.messages().iter().any(|m| m
        .content
        .iter()
        .any(|c| matches!(c, MessageContent::Image { .. }))));
    let payload_before =
        build_request_body_with_images(&request(thread.messages()), ImageEncoding::UserImageUrl)
            .unwrap();
    drop(thread);
    drop(store);
    drop(backend);
    std::fs::remove_file(temp.0.join("pixel.png")).unwrap();
    let store: Arc<dyn ThreadStore> = Arc::new(SqliteThreadStore::open(&db).await.unwrap());
    let backend = Backend::new(true, false);
    let thread = Thread::load(
        store.clone(),
        &record.id,
        config(),
        backend.clone(),
        temp.registry(),
        Arc::new(AutoBridge(Decision::Allow)),
    )
    .await
    .unwrap();
    assert_eq!(json!(thread.messages()), saved);
    assert_eq!(
        build_request_body_with_images(&request(thread.messages()), ImageEncoding::UserImageUrl)
            .unwrap(),
        payload_before
    );
    send(&thread).await;
    {
        let requests = backend.requests.lock().unwrap();
        assert_eq!(requests.len(), 1);
        assert!(requests[0].messages.iter().any(|m| m
            .content
            .iter()
            .any(|c| matches!(c, MessageContent::ToolImage { .. }))));
    }
    drop(thread);
    let nonvision = Backend::new(false, false);
    let thread = Thread::load(
        store,
        &record.id,
        config(),
        nonvision.clone(),
        temp.registry(),
        Arc::new(AutoBridge(Decision::Allow)),
    )
    .await
    .unwrap();
    let events = send(&thread).await;
    assert!(events
        .iter()
        .any(|e| matches!(&e.event, RunEvent::RunFailed { error } if error.contains("vision"))));
    assert!(nonvision.requests.lock().unwrap().is_empty());
}

#[tokio::test]
async fn actual_compaction_consumes_whole_image_and_keeps_raw_history() {
    let temp = Temp::new();
    std::fs::write(temp.0.join("pixel.png"), PNG).unwrap();
    let backend = Backend::new(true, true);
    backend.turns.lock().unwrap().push_back(vec![Delta::Text {
        text: "after compaction".into(),
    }]);
    let mut cfg = config();
    cfg.auto_compact_tokens = Some(1);
    let thread = Thread::new(
        cfg,
        backend.clone(),
        temp.registry(),
        Arc::new(AutoBridge(Decision::Allow)),
    );
    let events = send(&thread).await;
    assert!(events
        .iter()
        .any(|e| matches!(e.event, RunEvent::CompactionCompleted)));
    let requests = backend.requests.lock().unwrap();
    assert_eq!(requests.len(), 3);
    let has_image = |r: &ModelRequest| {
        r.messages.iter().any(|m| {
            m.content
                .iter()
                .any(|c| matches!(c, MessageContent::ToolImage { .. }))
        })
    };
    assert!(has_image(&requests[1]));
    assert!(!has_image(&requests[2]));
    assert!(json!(thread.messages()).to_string().contains("tool_image"));
}

#[tokio::test]
async fn restored_user_images_fail_before_backend_for_disabled_vision_or_budget() {
    for (vision, count, expected) in [(false, 1, "vision is disabled"), (true, 5, "count budget")] {
        let temp = Temp::new();
        let store: Arc<dyn ThreadStore> = Arc::new(
            SqliteThreadStore::open(&temp.0.join("user.sqlite"))
                .await
                .unwrap(),
        );
        let record = store
            .create(ThreadRecord {
                id: "user-images".into(),
                title: "User images".into(),
                created_at: 0,
                updated_at: 0,
                metadata: Default::default(),
                thinking_enabled: None,
                thinking_effort: None,
            })
            .await
            .unwrap();
        for _ in 0..count {
            store
                .append_message(&record.id, user_image())
                .await
                .unwrap();
        }
        let backend = Backend::new(vision, false);
        let thread = Thread::load(
            store,
            &record.id,
            config(),
            backend.clone(),
            temp.registry(),
            Arc::new(AutoBridge(Decision::Allow)),
        )
        .await
        .unwrap();
        let events = send(&thread).await;
        assert!(events.iter().any(
            |e| matches!(&e.event, RunEvent::RunFailed { error } if error.contains(expected))
        ));
        assert!(backend.requests.lock().unwrap().is_empty());
        assert!(!serde_json::to_string(&events).unwrap().contains("iVBOR"));
    }
}

#[tokio::test]
async fn nonvision_tool_read_emits_failure_not_success() {
    let temp = Temp::new();
    std::fs::write(temp.0.join("pixel.png"), PNG).unwrap();
    let backend = Backend::new(false, true);
    let thread = Thread::new(
        config(),
        backend.clone(),
        temp.registry(),
        Arc::new(AutoBridge(Decision::Allow)),
    );
    let events = send(&thread).await;
    assert!(events.iter().any(
        |e| matches!(&e.event, RunEvent::ToolCallFailed { error, .. } if error.contains("vision"))
    ));
    assert!(!events
        .iter()
        .any(|e| matches!(e.event, RunEvent::ToolCallCompleted { .. })));
    assert!(!json!(thread.messages()).to_string().contains("tool_image"));
    assert_eq!(backend.requests.lock().unwrap().len(), 2);
}
