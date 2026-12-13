//! Execution Record (stability engineering priority 3): a minimal run record.
//!
//! Gives the host a bounded, sanitized record answering "why did it fail, why
//! was it slow, what happened": run_id correlated with tool calls, Run
//! start/end/cancel/error, model and tool durations, token usage, artifact
//! references, and a record-completeness flag. Spec:.
//!
//! Frozen boundaries (v1):
//! - Hooks only at existing event emission points (`execute_outcome` / `run_loop`
//!   in `run.rs`); does not modify the event protocol (astra-events untouched),
//!   does not introduce an EventBus, does not add a new Envelope.
//! - Sanitized: never stores raw prompts, tool arguments, file contents, or
//!   images; free text is limited to bounded summaries/error strings (same
//!   exposure level as existing events — no new disclosure surface).
//! - Record failures must not block execution: sink panics are caught and
//!   downgraded to warn; the ring buffer is immune to lock poisoning
//!   (recovers the underlying guarded data).
//! - Non-blocking: `ExecutionRecorder` is a sync trait; implementations must
//!   not block. Core-side, each hook costs a few `Instant::now` calls plus a
//!   short critical section — no awaits, no backpressure.
//! - Zero recording overhead when the sink is `None` (the default).

use std::collections::{HashMap, VecDeque};
use std::panic::AssertUnwindSafe;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};

use crate::run::RunConfig;
use crate::thread_store::unix_millis_now;
use astra_error::{Error, Result};
use astra_model::TokenUsage;

// ===== Boundedness limits (frozen at v1; exceeding truncates and sets complete=false) =====

/// Maximum tool calls recorded per Run
pub const MAX_TOOL_CALLS_PER_RUN: usize = 256;
/// Maximum total artifact references recorded per Run (RunRecord aggregate level)
pub const MAX_ARTIFACT_IDS_PER_RUN: usize = 64;
/// Maximum artifact references carried by a single tool call record
pub const MAX_ARTIFACT_IDS_PER_TOOL_CALL: usize = 16;
/// Error summary character limit
pub const MAX_ERROR_CHARS: usize = 512;
/// Tool result summary character limit (aligned with the 200-char summary of
/// the ToolCallCompleted event)
pub const MAX_SUMMARY_CHARS: usize = 200;
/// InMemoryExecutionRecorder default ring capacity (counted in runs)
pub const DEFAULT_RING_CAPACITY: usize = 128;

const RUN_ENDED_BEFORE_TOOL_COMPLETED: &str = "run ended before this tool call completed";

/// Minimal record of a single tool call (no arguments, no raw content)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCallRecord {
    pub call_id: String,
    pub tool_name: String,
    /// UNIX millisecond timestamp (moment recording started)
    pub started_at: u64,
    /// Tool execution duration (ms; includes argument validation, excludes
    /// queueing before the permission wait)
    pub duration_ms: u64,
    pub success: bool,
    /// Result summary (≤200 chars, same source and bound as the summary
    /// surfaced by the `ToolCallCompleted` event; raw tool output / file
    /// contents are never stored)
    pub result_summary: Option<String>,
    /// Summary of the failure/denial reason (≤512 chars, same source as the
    /// `ToolCallFailed` event)
    pub error_summary: Option<String>,
    /// Artifact references produced by this call (≤16; ids only, no content)
    pub artifact_ids: Vec<String>,
}

/// Run outcome
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunRecordOutcome {
    /// Run in progress (placeholder delivered with the start snapshot;
    /// replaced by the terminal delivery)
    Running,
    Completed,
    Cancelled,
    Failed,
}

/// Minimal run record for a single Run (v1)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunRecord {
    pub run_id: String,
    pub session_id: String,
    /// Owning thread (None for store-less Runs)
    pub thread_id: Option<String>,
    /// UNIX millisecond timestamp (Run start)
    pub started_at: u64,
    /// Run terminal time; None = still in progress (start snapshot)
    pub ended_at: Option<u64>,
    pub outcome: RunRecordOutcome,
    /// Run failure reason summary (≤512 chars, same source as the `RunFailed`
    /// event); None on cancel/success
    pub error_summary: Option<String>,
    /// Number of model requests (= number of turns)
    pub model_requests: u32,
    /// Cumulative model duration (ms; request setup + stream consumption
    /// until the stream ends)
    pub model_duration_ms: u64,
    /// Tool call records (≤256, in occurrence order)
    pub tool_calls: Vec<ToolCallRecord>,
    /// Artifact references produced by this Run (≤64; ids only)
    pub artifact_ids: Vec<String>,
    /// Cumulative token usage (only values reported back by the gateway;
    /// missing values are neither estimated nor backfilled)
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub total_tokens: u64,
    /// Record completeness flag: true = this record fully covers the Run's
    /// execution (no truncation occurred). Cancel/failure does not imply an
    /// incomplete record — the outcome field carries the ending; false means
    /// the record was truncated (a limit was exceeded).
    pub complete: bool,
    /// Parent Run linkage for delegated child Runs (None for ordinary Runs).
    /// Stamped from `RunConfig.parent_run_id` at Run start.
    #[serde(default)]
    pub parent_run_id: Option<String>,
}

/// Record sink (host-implemented). Sync, non-blocking contract: the
/// implementation must not block the caller for long; panics are caught by
/// core and downgraded to warn — the Run is unaffected.
pub trait ExecutionRecorder: Send + Sync {
    /// Each delivery carries a `RunRecord` snapshot: once at Run start
    /// (outcome=Running), once at the terminal state (Completed / Cancelled /
    /// Failed, with all accumulated data). The second delivery for the same
    /// run_id is the final version; implementations should replace by run_id
    /// rather than append (`InMemoryExecutionRecorder` follows this semantic).
    fn on_run_record(&self, record: &RunRecord);
}

/// Default in-memory implementation: a bounded ring buffer (segmented by run,
/// oldest evicted beyond capacity). Deliveries for the same run_id follow
/// upsert semantics (the terminal record replaces the Running snapshot).
/// Recovers the underlying guarded data on lock poisoning (a sink panic must
/// not poison subsequent recording).
pub struct InMemoryExecutionRecorder {
    records: Mutex<VecDeque<RunRecord>>,
    capacity: usize,
}

impl InMemoryExecutionRecorder {
    pub fn new(capacity: usize) -> Self {
        Self {
            records: Mutex::new(VecDeque::new()),
            capacity: capacity.max(1),
        }
    }

    /// All record snapshots (old → new; after dedup by run_id, a Running
    /// snapshot and its terminal record coexist as one entry)
    pub fn records(&self) -> Vec<RunRecord> {
        self.lock_records().iter().cloned().collect()
    }

    /// Most recent record (current version of the newest run)
    pub fn latest(&self) -> Option<RunRecord> {
        self.lock_records().back().cloned()
    }

    pub fn last_run_record(&self, run_id: &str) -> Option<RunRecord> {
        self.lock_records()
            .iter()
            .find(|r| r.run_id == run_id)
            .cloned()
    }

    pub fn len(&self) -> usize {
        self.lock_records().len()
    }

    pub fn is_empty(&self) -> bool {
        self.lock_records().is_empty()
    }

    fn lock_records(&self) -> MutexGuard<'_, VecDeque<RunRecord>> {
        self.records.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl Default for InMemoryExecutionRecorder {
    fn default() -> Self {
        Self::new(DEFAULT_RING_CAPACITY)
    }
}

impl ExecutionRecorder for InMemoryExecutionRecorder {
    fn on_run_record(&self, record: &RunRecord) {
        let mut records = self.lock_records();
        if let Some(slot) = records.iter_mut().find(|r| r.run_id == record.run_id) {
            *slot = record.clone();
            return;
        }
        if records.len() >= self.capacity {
            records.pop_front();
        }
        records.push_back(record.clone());
    }
}

/// Recording session for a single Run (driven by run.rs; does not exist when
/// no sink is configured — zero overhead).
pub(crate) struct RecordSession {
    sink: Arc<dyn ExecutionRecorder>,
    record: RunRecord,
    /// Tool calls started but not yet closed (call_id → start info); all are
    /// closed together when the Run reaches a terminal state
    open_calls: HashMap<String, OpenCall>,
}

struct OpenCall {
    tool_name: String,
    started_at: u64,
    started: Instant,
}

impl RecordSession {
    /// Run start: build the initial record and deliver one snapshot with
    /// outcome=Running. Returns None when no sink is configured (run.rs then
    /// skips all hooks).
    pub(crate) fn start(config: &RunConfig) -> Option<Self> {
        let sink = config.execution_recorder.clone()?;
        let record = RunRecord {
            run_id: config.run_id.clone(),
            session_id: config.session_id.clone(),
            thread_id: config.thread_id.clone(),
            started_at: unix_millis_now(),
            ended_at: None,
            outcome: RunRecordOutcome::Running,
            error_summary: None,
            model_requests: 0,
            model_duration_ms: 0,
            tool_calls: Vec::new(),
            artifact_ids: Vec::new(),
            input_tokens: 0,
            output_tokens: 0,
            total_tokens: 0,
            complete: true,
            parent_run_id: config.parent_run_id.clone(),
        };
        let session = Self {
            sink,
            record,
            open_calls: HashMap::new(),
        };
        session.deliver();
        Some(session)
    }

    /// Close out one model request: accumulate duration and usage (missing
    /// usage is not estimated).
    pub(crate) fn note_model_request(&mut self, duration: Duration, usage: Option<&TokenUsage>) {
        self.record.model_requests += 1;
        self.record.model_duration_ms += duration.as_millis() as u64;
        if let Some(usage) = usage {
            self.record.input_tokens += usage.prompt_tokens.unwrap_or(0);
            self.record.output_tokens += usage.completion_tokens.unwrap_or(0);
            self.record.total_tokens += usage.total_tokens.unwrap_or(0);
        }
    }

    /// Tool call started (covers all paths: unregistered / denied / success /
    /// execution failure).
    pub(crate) fn note_tool_started(&mut self, call_id: &str, tool_name: &str) {
        self.open_calls.insert(
            call_id.to_string(),
            OpenCall {
                tool_name: tool_name.to_string(),
                started_at: unix_millis_now(),
                started: Instant::now(),
            },
        );
    }

    /// Tool call finished. Shared by four paths:
    /// success (success=true, result_summary=event-sourced summary),
    /// execution failure / unregistered / denied (success=false,
    /// error_summary=event-sourced reason).
    pub(crate) fn note_tool_finished(
        &mut self,
        call_id: &str,
        success: bool,
        result_summary: Option<&str>,
        error_summary: Option<&str>,
        artifact_ids: &[String],
    ) {
        self.close_call(
            call_id,
            success,
            result_summary,
            error_summary,
            artifact_ids,
        );
    }

    /// Run terminal state: close all still-open calls (tool calls cancelled
    /// mid-flight are recorded as unsuccessful, without claiming side effects
    /// occurred), write the outcome, and make the final delivery.
    pub(crate) fn finish(mut self, result: &Result<()>) {
        let open_ids: Vec<String> = self.open_calls.keys().cloned().collect();
        for id in open_ids {
            self.close_call(&id, false, None, Some(RUN_ENDED_BEFORE_TOOL_COMPLETED), &[]);
        }
        self.record.ended_at = Some(unix_millis_now());
        match result {
            Ok(()) => self.record.outcome = RunRecordOutcome::Completed,
            Err(Error::Cancelled) => self.record.outcome = RunRecordOutcome::Cancelled,
            Err(e) => {
                self.record.outcome = RunRecordOutcome::Failed;
                self.record.error_summary = Some(cap_chars(&e.to_string(), MAX_ERROR_CHARS));
            }
        }
        self.deliver();
    }

    fn close_call(
        &mut self,
        call_id: &str,
        success: bool,
        result_summary: Option<&str>,
        error_summary: Option<&str>,
        artifact_ids: &[String],
    ) {
        let open = match self.open_calls.remove(call_id) {
            Some(open) => open,
            None => return,
        };
        let entry = ToolCallRecord {
            call_id: call_id.to_string(),
            tool_name: open.tool_name,
            started_at: open.started_at,
            duration_ms: open.started.elapsed().as_millis() as u64,
            success,
            result_summary: result_summary.map(|s| cap_chars(s, MAX_SUMMARY_CHARS)),
            error_summary: error_summary.map(|s| cap_chars(s, MAX_ERROR_CHARS)),
            artifact_ids: artifact_ids
                .iter()
                .take(MAX_ARTIFACT_IDS_PER_TOOL_CALL)
                .cloned()
                .collect(),
        };
        if self.record.tool_calls.len() < MAX_TOOL_CALLS_PER_RUN {
            self.record.tool_calls.push(entry);
        } else {
            self.record.complete = false;
        }
        for id in artifact_ids {
            if self.record.artifact_ids.len() >= MAX_ARTIFACT_IDS_PER_RUN {
                self.record.complete = false;
                break;
            }
            self.record.artifact_ids.push(id.clone());
        }
    }

    /// Deliver a snapshot. Sink panics are caught and downgraded to warn —
    /// a recording failure must not block execution.
    fn deliver(&self) {
        let sink = Arc::clone(&self.sink);
        let record = self.record.clone();
        let delivered =
            std::panic::catch_unwind(AssertUnwindSafe(move || sink.on_run_record(&record)));
        if delivered.is_err() {
            tracing::warn!(
                run_id = %self.record.run_id,
                "execution recorder panicked; record delivery skipped (run unaffected)"
            );
        }
    }
}

/// Truncate by character count (never splits a character; no ellipsis suffix —
/// summary length means the limit exactly)
fn cap_chars(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        return s.to_string();
    }
    s.chars().take(max).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::run::RunConfig;

    fn recorder() -> Arc<InMemoryExecutionRecorder> {
        Arc::new(InMemoryExecutionRecorder::default())
    }

    fn session_with(sink: Arc<InMemoryExecutionRecorder>) -> RecordSession {
        let mut config = RunConfig::new("s1", "sys");
        config.execution_recorder = Some(sink);
        config.thread_id = Some("t1".to_string());
        RecordSession::start(&config).expect("sink configured")
    }

    fn sample_record(run_id: &str) -> RunRecord {
        RunRecord {
            run_id: run_id.to_string(),
            session_id: "s1".to_string(),
            thread_id: None,
            started_at: 1,
            ended_at: Some(2),
            outcome: RunRecordOutcome::Completed,
            error_summary: None,
            model_requests: 1,
            model_duration_ms: 5,
            tool_calls: Vec::new(),
            artifact_ids: Vec::new(),
            input_tokens: 0,
            output_tokens: 0,
            total_tokens: 0,
            complete: true,
            parent_run_id: None,
        }
    }

    #[test]
    fn record_bounded() {
        let sink = recorder();
        let mut session = session_with(sink.clone());
        for i in 0..300 {
            let id = format!("call_{i}");
            session.note_tool_started(&id, "read_file");
            session.note_tool_finished(&id, true, Some("ok"), None, &[]);
        }
        let ok: Result<()> = Ok(());
        session.finish(&ok);
        let record = sink.latest().expect("terminal record delivered");
        assert_eq!(
            record.tool_calls.len(),
            MAX_TOOL_CALLS_PER_RUN,
            "call count is bounded"
        );
        assert!(
            record.tool_calls.iter().all(|c| c.tool_name == "read_file"),
            "the earliest calls are kept (first in, first recorded)"
        );
        assert!(!record.complete, "truncation must set complete=false");
        assert!(matches!(record.outcome, RunRecordOutcome::Completed));
    }

    #[test]
    fn record_artifact_ids_bounded() {
        let sink = recorder();
        let mut session = session_with(sink.clone());
        let ids: Vec<String> = (0..100).map(|i| format!("art_{i}")).collect();
        session.note_tool_started("c1", "tool");
        session.note_tool_finished("c1", true, None, None, &ids);
        let ok: Result<()> = Ok(());
        session.finish(&ok);
        let record = sink.latest().unwrap();
        assert_eq!(record.artifact_ids.len(), MAX_ARTIFACT_IDS_PER_RUN);
        assert!(!record.complete);
    }

    #[test]
    fn record_bounded_ring_and_upsert() {
        let recorder = InMemoryExecutionRecorder::new(2);
        let mut running = sample_record("run_1");
        running.outcome = RunRecordOutcome::Running;
        recorder.on_run_record(&running);
        recorder.on_run_record(&sample_record("run_1"));
        assert_eq!(
            recorder.len(),
            1,
            "terminal record for the same run_id should replace the Running snapshot"
        );
        assert!(matches!(
            recorder.last_run_record("run_1").unwrap().outcome,
            RunRecordOutcome::Completed
        ));
        recorder.on_run_record(&sample_record("run_2"));
        recorder.on_run_record(&sample_record("run_3"));
        assert_eq!(recorder.len(), 2, "ring capacity limit");
        assert!(
            recorder.last_run_record("run_1").is_none(),
            "oldest evicted"
        );
        assert!(recorder.last_run_record("run_2").is_some());
        assert_eq!(recorder.latest().unwrap().run_id, "run_3");
    }

    #[test]
    fn record_open_call_closed_as_unsuccessful_on_finish() {
        let sink = recorder();
        let mut session = session_with(sink.clone());
        session.note_tool_started("c1", "long_tool");
        let cancelled: Result<()> = Err(Error::Cancelled);
        session.finish(&cancelled);
        let record = sink.latest().unwrap();
        assert!(matches!(record.outcome, RunRecordOutcome::Cancelled));
        assert_eq!(record.tool_calls.len(), 1);
        assert!(
            !record.tool_calls[0].success,
            "an unclosed call must not be recorded as successful"
        );
        assert_eq!(
            record.tool_calls[0].error_summary.as_deref(),
            Some(RUN_ENDED_BEFORE_TOOL_COMPLETED)
        );
    }

    #[test]
    fn record_error_summary_capped() {
        let long = "x".repeat(2000);
        let sink = recorder();
        let mut session = session_with(sink.clone());
        session.note_tool_started("c1", "tool");
        session.note_tool_finished("c1", false, None, Some(&long), &[]);
        let err: Result<()> = Err(Error::Other(long));
        session.finish(&err);
        let record = sink.latest().unwrap();
        assert_eq!(
            record.tool_calls[0].error_summary.as_deref().map(str::len),
            Some(MAX_ERROR_CHARS)
        );
        assert_eq!(
            record.error_summary.as_deref().map(str::len),
            Some(MAX_ERROR_CHARS)
        );
    }
}
