//! M0-C L2: real local stdio transport with a deliberately reordered server.
//! The self-exec pattern follows tests/common; that server responds serially,
//! so this fixture batches requests before replying in reverse arrival order.
//! No HTTP, TLS, OAuth, identity authentication, or authorization is exercised.
//! EOF acknowledgement proves server-loop exit, not OS-level process reaping.

use std::{
    io::{BufRead, Write},
    path::PathBuf,
    sync::Arc,
    time::Duration,
};

use astra_mcp::{McpClientOptions, McpConnection, McpSpawnConfig, McpToolResult};
use serde_json::{json, Value};
use tokio::{sync::Barrier, task::JoinSet, time::timeout};

const COUNT: usize = 12;
const BOUND: Duration = Duration::from_secs(10);
const CHILD_ENV: &str = "ASTRA_L2_CONCURRENCY_DIR";
const ENTRY: &str = "concurrency_stdio_server_entry";

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        for attempt in 0..1000 {
            let path =
                std::env::temp_dir().join(format!("astra-l2-mcp-{}-{attempt}", std::process::id()));
            match std::fs::create_dir(&path) {
                Ok(()) => return Self(path),
                Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(e) => panic!("create temp directory: {e}"),
            }
        }
        panic!("temp directory namespace exhausted");
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn reply(output: &mut impl Write, id: &Value, result: Value) {
    writeln!(
        output,
        "{}",
        json!({"jsonrpc": "2.0", "id": id, "result": result})
    )
    .expect("write response");
    output.flush().expect("flush response");
}

#[test]
fn concurrency_stdio_server_entry() {
    let Some(directory) = std::env::var_os(CHILD_ENV) else {
        return;
    };
    // A broken parent cannot leave this blocking fixture alive indefinitely.
    std::thread::spawn(|| {
        std::thread::sleep(Duration::from_secs(45));
        std::process::exit(90);
    });
    let directory = PathBuf::from(directory);
    let mut output = std::io::stdout();
    let mut pending = Vec::new();
    let mut held = 0;
    for line in std::io::stdin().lock().lines() {
        let request: Value = serde_json::from_str(&line.expect("read request")).unwrap();
        let Some(id) = request.get("id") else {
            continue;
        };
        match request["method"].as_str().unwrap() {
            "initialize" => reply(
                &mut output,
                id,
                json!({
                    "protocolVersion": request["params"]["protocolVersion"],
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "l2-concurrency", "version": "1"}
                }),
            ),
            "tools/call" if request["params"]["name"] == "hold" => {
                held += 1;
                if held == COUNT {
                    // This handshake proves every request reached the server before shutdown.
                    std::fs::write(directory.join("held"), held.to_string()).unwrap();
                }
            }
            "tools/call" => {
                pending.push((id.clone(), request["params"]["arguments"]["text"].clone()));
                if pending.len() == COUNT {
                    // All requests are in flight; response order cannot match arrival order.
                    for (id, text) in pending.drain(..).rev() {
                        reply(
                            &mut output,
                            &id,
                            json!({
                                "content": [{"type": "text", "text": text}]
                            }),
                        );
                    }
                }
            }
            _ => reply(&mut output, id, json!({})),
        }
    }
    std::fs::write(directory.join("eof"), "server observed stdin EOF").unwrap();
    // Avoid libtest's completion output contaminating the protocol stream.
    std::process::exit(0);
}

async fn connect(temp: &TempDir) -> Arc<McpConnection> {
    Arc::new(
        timeout(
            BOUND,
            McpConnection::connect(
                McpSpawnConfig {
                    program: std::env::current_exe()
                        .unwrap()
                        .to_string_lossy()
                        .into_owned(),
                    args: vec!["--exact".into(), ENTRY.into()],
                    env: vec![(CHILD_ENV.into(), temp.0.to_string_lossy().into_owned())],
                    cwd: None,
                },
                McpClientOptions {
                    startup_timeout: Duration::from_secs(5),
                    // Longer than the shutdown assertion window: timeout must not masquerade as closure.
                    call_timeout: Duration::from_secs(30),
                    ..Default::default()
                },
            ),
        )
        .await
        .expect("bounded startup")
        .expect("connect real stdio server"),
    )
}

async fn wait_marker(temp: &TempDir, name: &str) {
    timeout(BOUND, async {
        while !temp.0.join(name).exists() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .unwrap_or_else(|_| panic!("server did not write {name}"));
}

fn calls(conn: &Arc<McpConnection>, tool: &'static str) -> JoinSet<()> {
    let barrier = Arc::new(Barrier::new(COUNT));
    let mut tasks = JoinSet::new();
    for index in 0..COUNT {
        let conn = conn.clone();
        let barrier = barrier.clone();
        tasks.spawn(async move {
            barrier.wait().await;
            let text = format!("request-{index}/unique-payload");
            let result = conn.call_tool(tool, json!({"text": text}), None).await;
            if tool == "hold" {
                assert!(
                    matches!(result, Err(astra_error::Error::Tool { .. })),
                    "pending call must fail on shutdown: {result:?}"
                );
            } else {
                assert_eq!(result.unwrap(), McpToolResult::Success { text });
            }
        });
    }
    tasks
}

async fn drain(mut tasks: JoinSet<()>) {
    timeout(BOUND, async {
        while let Some(result) = tasks.join_next().await {
            result.expect("concurrent request assertion");
        }
    })
    .await
    .expect("requests did not settle within 10 seconds");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn concurrent_requests_correlate_reverse_order_responses() {
    let temp = TempDir::new();
    timeout(Duration::from_secs(35), async {
        let conn = connect(&temp).await;
        // Two batches also detect stale response routing across consecutive waves.
        for _ in 0..2 {
            drain(calls(&conn, "echo")).await;
        }
        timeout(BOUND, conn.shutdown())
            .await
            .unwrap()
            .expect("exclusive shutdown");
        wait_marker(&temp, "eof").await;
    })
    .await
    .expect("correlation regression exceeded 35 seconds");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn shared_shutdown_rejects_in_flight_and_subsequent_requests() {
    let temp = TempDir::new();
    timeout(Duration::from_secs(35), async {
        let conn = connect(&temp).await;
        let tasks = calls(&conn, "hold");
        wait_marker(&temp, "held").await;
        assert_eq!(
            std::fs::read_to_string(temp.0.join("held")).unwrap(),
            COUNT.to_string()
        );
        timeout(BOUND, conn.clone().shutdown())
            .await
            .unwrap()
            .expect("shared shutdown");
        drain(tasks).await;
        let result = timeout(
            Duration::from_secs(2),
            conn.call_tool("echo", json!({"text": "late"}), None),
        )
        .await
        .expect("closed transport must fail promptly");
        assert!(
            matches!(result, Err(astra_error::Error::Tool { .. })),
            "{result:?}"
        );
        wait_marker(&temp, "eof").await;
    })
    .await
    .expect("shutdown regression exceeded 35 seconds");
}
