//! Performance baseline (timing-sensitive, release profile only).
//!
//! Ignored by default (`#[ignore]`): timing-sensitive, needs `--release`.
//! Run explicitly to record the numbers:
//!
//! ```sh
//! cargo test --release --test bench -- --ignored --nocapture --test-threads=1
//! ```
//!
//! One test, two sequential phases, public facade API only (`astra_agent::...`),
//! no network, no API key:
//!
//! 1. **100 concurrent Runs** — 100 Threads on one `AgentRuntime` run
//!    concurrently on a stateless fake model (fixed 5 ms simulated model
//!    latency). Verifies every Run completes, every event stream is
//!    sequence-contiguous (no dropped/reordered events), reports wall time,
//!    latency distribution (P50/P95/P99) and peak RSS.
//!
//! 2. **100 MB streaming tool write** — one Run whose tool streams a 100 MB
//!    file to disk in 1 MB chunks on the blocking pool (cancellation
//!    checkpoint per chunk). Verifies the event stream stays live around the
//!    long tool call and reports wall time, throughput and peak RSS.
//!
//! The phases run sequentially inside one test on purpose: peak RSS is
//! process-wide (`getrusage`), and concurrent phases would pollute each
//! other's wall-time measurements. Tunables are the constants below.

use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use async_trait::async_trait;
use serde_json::Value;

use astra_agent::events::RunEvent;
use astra_agent::model::{Delta, DeltaStream, ModelBackend, ModelCapability, ModelRequest};
use astra_agent::permissions::{AutoBridge, Decision, ToolPolicy};
use astra_agent::{
    AgentRuntime, AgentTool, RunOutcome, ToolCategory, ToolContext, ToolOutput, ToolRegistry,
};

// ===== Tunables =====

/// Simulated model latency per request, so concurrency behavior is visible
/// (a zero-delay backend completes all 100 runs sub-millisecond and the
/// latency percentiles carry no information).
const MODEL_DELAY_MS: u64 = 5;
const CONCURRENT_RUNS: usize = 100;
const STREAM_TOTAL_MB: u32 = 100;
const STREAM_CHUNK_MB: usize = 1;

// ===== Fake model backends (offline, concurrency-safe) =====

/// Stateless text backend: every model call gets the same short reply after a
/// fixed simulated latency. No shared script to race on.
struct StaticBackend {
    calls: AtomicUsize,
    text: &'static str,
}

#[async_trait]
impl ModelBackend for StaticBackend {
    fn capabilities(&self) -> ModelCapability {
        ModelCapability {
            tool_call: true,
            ..ModelCapability::default()
        }
    }

    async fn stream_completion(&self, _req: ModelRequest) -> astra_agent::Result<DeltaStream> {
        self.calls.fetch_add(1, Ordering::Relaxed);
        tokio::time::sleep(Duration::from_millis(MODEL_DELAY_MS)).await;
        Ok(Box::pin(futures::stream::iter(vec![Ok(Delta::Text {
            text: self.text.into(),
        })])))
    }
}

/// Turn 1: one tool call; turn 2: text. Per-Thread call sequencing is
/// guaranteed by the agent loop, so the shared counter is race-free.
struct ToolCallBackend {
    calls: AtomicUsize,
    text: &'static str,
}

#[async_trait]
impl ModelBackend for ToolCallBackend {
    fn capabilities(&self) -> ModelCapability {
        ModelCapability {
            tool_call: true,
            ..ModelCapability::default()
        }
    }

    async fn stream_completion(&self, _req: ModelRequest) -> astra_agent::Result<DeltaStream> {
        let n = self.calls.fetch_add(1, Ordering::Relaxed);
        let turn = if n.is_multiple_of(2) {
            Delta::ToolCalls {
                calls: vec![astra_agent::ToolCall {
                    id: format!("tc{n}"),
                    call_id: None,
                    name: "stream_write".into(),
                    arguments: serde_json::json!({}),
                }],
            }
        } else {
            Delta::Text {
                text: self.text.into(),
            }
        };
        Ok(Box::pin(futures::stream::iter(vec![Ok(turn)])))
    }
}

// ===== Streaming tool (offline) =====

/// Streams `STREAM_TOTAL_MB` of deterministic payload to a file in 1 MB
/// chunks, checking cancellation at each chunk boundary. Blocking file I/O
/// runs on the blocking pool so the async runtime and event channel stay live.
struct StreamWriteTool {
    path: std::path::PathBuf,
}

#[async_trait]
impl AgentTool for StreamWriteTool {
    fn name(&self) -> &str {
        "stream_write"
    }
    fn description(&self) -> &str {
        "Stream a large deterministic payload to a file"
    }
    fn parameters_schema(&self) -> Value {
        serde_json::json!({ "type": "object", "properties": {} })
    }
    fn category(&self) -> ToolCategory {
        ToolCategory::Filesystem
    }
    fn risk(&self) -> astra_agent::ToolRisk {
        astra_agent::ToolRisk::Medium
    }
    async fn call(&self, _args: Value, ctx: &ToolContext) -> astra_agent::Result<ToolOutput> {
        let path = self.path.clone();
        let token = ctx.cancelled.clone();
        let result = tokio::task::spawn_blocking(move || {
            let chunk = vec![b'x'; STREAM_CHUNK_MB * 1024 * 1024];
            let mut file = std::fs::File::create(&path).map_err(|e| astra_agent::Error::Tool {
                tool: "stream_write".into(),
                message: e.to_string(),
            })?;
            for _ in 0..STREAM_TOTAL_MB {
                if token.is_cancelled() {
                    let _ = std::fs::remove_file(&path);
                    return Err(astra_agent::Error::Cancelled);
                }
                file.write_all(&chunk)
                    .map_err(|e| astra_agent::Error::Tool {
                        tool: "stream_write".into(),
                        message: e.to_string(),
                    })?;
            }
            file.sync_all().map_err(|e| astra_agent::Error::Tool {
                tool: "stream_write".into(),
                message: e.to_string(),
            })?;
            Ok(())
        })
        .await
        .expect("stream_write task panicked");
        result?;
        Ok(ToolOutput::from(format!(
            "streamed {STREAM_TOTAL_MB} MB to {}",
            self.path.display()
        )))
    }
}

// ===== Measurement helpers =====

/// Peak RSS of this process in MiB. macOS reports `ru_maxrss` in bytes,
/// Linux in KiB. Cumulative peak — it never decreases within the process.
fn peak_rss_mib() -> f64 {
    #[cfg(unix)]
    {
        let mut usage: libc::rusage = unsafe { std::mem::zeroed() };
        // SAFETY: FFI call with a valid, correctly-aligned pointer to a
        // `libc::rusage`; RUSAGE_SELF == 0 on macOS and Linux.
        let rc = unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut usage) };
        assert_eq!(rc, 0, "getrusage failed");
        let kib = if cfg!(target_os = "macos") {
            usage.ru_maxrss as f64 / 1024.0
        } else {
            usage.ru_maxrss as f64
        };
        kib / 1024.0
    }
    #[cfg(not(unix))]
    {
        0.0
    }
}

fn percentile(sorted_ms: &[u128], p: f64) -> f64 {
    let idx = ((p / 100.0) * (sorted_ms.len() as f64 - 1.0)).round() as usize;
    sorted_ms[idx.min(sorted_ms.len() - 1)] as f64
}

fn temp_dir(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("astra-bench-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
#[ignore = "performance baseline; run with --release -- --ignored --nocapture"]
async fn bench_baseline() {
    phase_100_concurrent_runs().await;
    phase_100mb_streaming_write().await;
}

async fn phase_100_concurrent_runs() {
    let runtime = AgentRuntime::builder()
        .backend(Arc::new(StaticBackend {
            calls: AtomicUsize::new(0),
            text: "ok",
        }))
        .registry(ToolRegistry::new())
        .bridge(Arc::new(AutoBridge(Decision::Allow)))
        .build()
        .expect("runtime built");

    let threads = futures::future::join_all(
        (0..CONCURRENT_RUNS).map(|i| runtime.create_thread(format!("bench-{i}"), "perf baseline")),
    )
    .await
    .into_iter()
    .collect::<Result<Vec<_>, _>>()
    .expect("all threads created");

    let start = Instant::now();
    let results = futures::future::join_all(threads.into_iter().enumerate().map(
        |(i, thread)| async move {
            let t0 = Instant::now();
            let (run, mut events) = thread.send_stream(format!("question {i}"));
            let mut last_seq = 0u64;
            while let Some(env) = events.next_event().await {
                assert!(
                    env.sequence > last_seq,
                    "sequence must strictly increase within a Run (no dropped/reordered events)"
                );
                last_seq = env.sequence;
            }
            let outcome = run.outcome().await;
            assert!(
                matches!(outcome, RunOutcome::Completed { .. }),
                "run {i} must complete, got {outcome:?}"
            );
            t0.elapsed()
        },
    ))
    .await;
    let wall = start.elapsed();

    let mut latencies: Vec<u128> = results.iter().map(|d| d.as_millis()).collect();
    latencies.sort_unstable();
    println!("\n=== baseline 1: {CONCURRENT_RUNS} concurrent Runs (fake model, {MODEL_DELAY_MS} ms/call, 4 tokio workers) ===");
    println!("wall time:          {:.3} s", wall.as_secs_f64());
    println!("runs completed:     {}/{}", results.len(), CONCURRENT_RUNS);
    println!(
        "per-run latency P50/P95/P99: {:.0} / {:.0} / {:.0} ms",
        percentile(&latencies, 50.0),
        percentile(&latencies, 95.0),
        percentile(&latencies, 99.0)
    );
    println!("peak RSS (cumulative): {:.1} MiB", peak_rss_mib());
    assert_eq!(results.len(), CONCURRENT_RUNS);
    runtime.shutdown().await;
}

async fn phase_100mb_streaming_write() {
    let dir = temp_dir("stream");
    let target = dir.join("stream-100mb.bin");
    let runtime = AgentRuntime::builder()
        .backend(Arc::new(ToolCallBackend {
            calls: AtomicUsize::new(0),
            text: "done",
        }))
        .registry(ToolRegistry::new().register(StreamWriteTool {
            path: target.clone(),
        }))
        // stream_write is not in the default policy lists; an unregistered
        // tool is statically denied, so allowlist it read-only (the static
        // decision never reaches the bridge for Allow).
        .policy(ToolPolicy {
            allowed_readonly: vec!["stream_write".into()],
            confirm_tools: vec![],
        })
        .bridge(Arc::new(AutoBridge(Decision::Allow)))
        .build()
        .expect("runtime built");
    let thread = runtime
        .create_thread("bench-stream", "streaming baseline")
        .await
        .expect("thread created");

    let start = Instant::now();
    let (run, mut events) = thread.send_stream("write the big file");
    let mut status_events = 0usize;
    let mut tool_completed = false;
    while let Some(env) = events.next_event().await {
        match &env.event {
            // The event stream must stay live around the long tool call.
            RunEvent::StatusChanged { .. } => status_events += 1,
            RunEvent::ToolCallCompleted { .. } => tool_completed = true,
            _ => {}
        }
    }
    let wall = start.elapsed();
    let outcome = run.outcome().await;
    assert!(
        matches!(outcome, RunOutcome::Completed { .. }),
        "got {outcome:?}"
    );
    assert!(
        status_events >= 2 && tool_completed,
        "event stream must stay live around the tool call"
    );
    let written = std::fs::metadata(&target).expect("file exists").len();
    assert_eq!(written, STREAM_TOTAL_MB as u64 * 1024 * 1024);
    println!("\n=== baseline 2: {STREAM_TOTAL_MB} MB streaming tool write (single Run) ===");
    println!(
        "wall time: {:.3} s ({:.0} MiB/s)",
        wall.as_secs_f64(),
        STREAM_TOTAL_MB as f64 / wall.as_secs_f64()
    );
    println!("status events observed around the tool call: {status_events}");
    println!("peak RSS (cumulative): {:.1} MiB", peak_rss_mib());

    let _ = std::fs::remove_dir_all(&dir);
    runtime.shutdown().await;
}
