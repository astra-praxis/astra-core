//! In-repo minimal HTTP test server for the OpenAI images adapter.
//!
//! Follows the `astra-mcp` fake-server pattern: hand-rolled on top of
//! `std::net` instead of adding a wiremock dependency, which doubles as a
//! check that the adapter speaks plain HTTP + JSON.
//!
//! One server instance serves one test. Requests are answered sequentially:
//! each scripted response is popped per incoming request; a scripted
//! [`ScriptedResponse::Stall`] accepts the connection but never answers
//! (exercising the client-side timeout path).

use std::collections::VecDeque;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

/// One request as observed by the server. Headers are lowercased names with
/// their raw values (the authorization value is recorded only in test memory
/// for assertions).
#[derive(Debug, Clone)]
pub struct RecordedRequest {
    pub method: String,
    pub path: String,
    pub authorization: Option<String>,
    pub body: serde_json::Value,
}

/// A scripted answer. `Json` sends status + body with `connection: close`;
/// `Stall` holds the connection open without answering.
pub enum ScriptedResponse {
    Json(u16, serde_json::Value),
    Stall(Duration),
}

/// Handle to a running mock server.
pub struct MockOpenAIImagesServer {
    /// Base URL ending at the version segment: `http://127.0.0.1:{port}/v1`.
    pub base_url: String,
    requests: Arc<Mutex<Vec<RecordedRequest>>>,
    next_responses: Arc<Mutex<VecDeque<ScriptedResponse>>>,
    shutdown: Arc<AtomicBool>,
    worker: Option<std::thread::JoinHandle<()>>,
}

impl MockOpenAIImagesServer {
    /// Starts the server on an ephemeral local port with no scripted
    /// responses (subsequent requests get a default empty `data` answer).
    pub fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock server");
        let port = listener.local_addr().expect("local addr").port();
        let requests = Arc::new(Mutex::new(Vec::new()));
        let next_responses = Arc::new(Mutex::new(VecDeque::new()));
        let shutdown = Arc::new(AtomicBool::new(false));

        let worker_requests = Arc::clone(&requests);
        let worker_responses = Arc::clone(&next_responses);
        let worker_shutdown = Arc::clone(&shutdown);
        let worker = std::thread::spawn(move || {
            for stream in listener.incoming() {
                if worker_shutdown.load(Ordering::SeqCst) {
                    break;
                }
                let Ok(mut stream) = stream else { break };
                serve_connection(
                    &mut stream,
                    &worker_requests,
                    &worker_responses,
                    &worker_shutdown,
                );
            }
        });

        Self {
            base_url: format!("http://127.0.0.1:{port}/v1"),
            requests,
            next_responses,
            shutdown,
            worker: Some(worker),
        }
    }

    /// Queues the next answers in order.
    pub fn script(&self, responses: Vec<ScriptedResponse>) {
        self.next_responses
            .lock()
            .expect("response queue")
            .extend(responses);
    }

    /// Convenience for a single successful generations answer.
    pub fn script_success(&self, body: serde_json::Value) {
        self.script(vec![ScriptedResponse::Json(200, body)]);
    }

    /// All requests observed so far, in arrival order.
    pub fn requests(&self) -> Vec<RecordedRequest> {
        self.requests.lock().expect("request log").clone()
    }
}

impl Drop for MockOpenAIImagesServer {
    fn drop(&mut self) {
        self.shutdown.store(true, Ordering::SeqCst);
        // The worker blocks in `accept`; a loopback connect wakes it so the
        // join below can observe the shutdown flag and return. Without this
        // the join blocks forever and a panicking test hangs the whole
        // `cargo test` process.
        if let Ok(mut wake) = TcpStream::connect(
            self.base_url
                .trim_start_matches("http://")
                .trim_end_matches("/v1"),
        ) {
            let _ = wake.write_all(b"BYE\r\n\r\n");
            let _ = wake.flush();
        }
        self.worker.take().map(std::thread::JoinHandle::join);
    }
}

fn serve_connection(
    stream: &mut TcpStream,
    requests: &Mutex<Vec<RecordedRequest>>,
    next_responses: &Mutex<VecDeque<ScriptedResponse>>,
    shutdown: &AtomicBool,
) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    // With `connection: close` answers each request arrives on its own
    // connection and this handler answers exactly once per connection.
    if let Some((head, body)) = read_request(stream) {
        if shutdown.load(Ordering::SeqCst) {
            return;
        }
        let _recorded = record_request(requests, &head, &body);
        let response = next_responses
            .lock()
            .expect("response queue")
            .pop_front()
            .unwrap_or_else(|| {
                ScriptedResponse::Json(200, serde_json::json!({ "created": 0, "data": [] }))
            });
        match response {
            ScriptedResponse::Json(status, payload) => {
                let body = payload.to_string();
                let reason = match status {
                    200 => "OK",
                    400 => "Bad Request",
                    401 => "Unauthorized",
                    403 => "Forbidden",
                    429 => "Too Many Requests",
                    500 => "Internal Server Error",
                    503 => "Service Unavailable",
                    _ => "Status",
                };
                let raw = format!(
                    "HTTP/1.1 {status} {reason}\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
                    body.len(),
                    body
                );
                if stream.write_all(raw.as_bytes()).is_err() {
                    return;
                }
                let _ = stream.flush();
            }
            ScriptedResponse::Stall(duration) => {
                // Hold the connection without answering, then close.
                std::thread::sleep(duration);
            }
        }
    }
}

/// A parsed request head: request line plus lowercase header pairs.
struct RequestHead {
    method: String,
    path: String,
    headers: Vec<(String, String)>,
}

fn read_request(stream: &mut TcpStream) -> Option<(RequestHead, Vec<u8>)> {
    let mut buffer: Vec<u8> = Vec::with_capacity(1024);
    let mut chunk = [0u8; 4096];
    let header_end = loop {
        if let Some(position) = find(&buffer, b"\r\n\r\n") {
            break position;
        }
        let read = stream.read(&mut chunk).ok()?;
        if read == 0 {
            return None;
        }
        buffer.extend_from_slice(&chunk[..read]);
    };

    let head_text = String::from_utf8_lossy(&buffer[..header_end]).into_owned();
    let mut lines = head_text.split("\r\n");
    let request_line = lines.next().unwrap_or_default();
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or_default().to_string();
    let path = parts.next().unwrap_or_default().to_string();
    let headers: Vec<(String, String)> = lines
        .filter_map(|line| line.split_once(':'))
        .map(|(name, value)| (name.trim().to_ascii_lowercase(), value.trim().to_string()))
        .collect();

    let content_length: usize = headers
        .iter()
        .find(|(name, _)| name == "content-length")
        .and_then(|(_, value)| value.parse().ok())
        .unwrap_or(0);
    let body_start = header_end + 4;
    while buffer.len() < body_start + content_length {
        let read = stream.read(&mut chunk).ok()?;
        if read == 0 {
            break;
        }
        buffer.extend_from_slice(&chunk[..read]);
    }
    let body = buffer[body_start.min(buffer.len())..].to_vec();
    Some((
        RequestHead {
            method,
            path,
            headers,
        },
        body,
    ))
}

fn record_request(
    requests: &Mutex<Vec<RecordedRequest>>,
    head: &RequestHead,
    body: &[u8],
) -> RecordedRequest {
    let parsed_body = serde_json::from_slice(body).unwrap_or(serde_json::Value::Null);
    let recorded = RecordedRequest {
        method: head.method.clone(),
        path: head.path.clone(),
        authorization: head
            .headers
            .iter()
            .find(|(name, _)| name == "authorization")
            .map(|(_, value)| value.clone()),
        body: parsed_body,
    };
    requests.lock().expect("request log").push(recorded.clone());
    recorded
}

fn find(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}
