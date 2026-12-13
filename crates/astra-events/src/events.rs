//! Event model: a single typed event stream describing "what actually happened".
//!
//! Revision history (finalized after review):
//! - Removed reasoning_delta (model-private reasoning is not a formal event;
//!   only an optional status hint)
//! - Events carry session_id / run_id / monotonically increasing sequence to
//!   prevent out-of-order delivery and support recovery
//! - Tool state split into started/completed/failed; artifacts are structured
//! - 1.2: Envelope gains schema_version; JSON shapes of all variants are locked
//!   by snapshot tests (`events_testdata/`; a breaking change means version +1
//!   and a rewritten snapshot).
//! - 1.3: ToolCallCompleted directly carries structured Artifacts
//!   (id/kind/location/metadata/preview); ArtifactRef removed → schema_version 2
//! - Revision 2 (additive, no bump): Envelope gains event_id (derived from
//!   run_id+sequence, replay-stable) and timestamp (ms).
//! - 3: TaskCreated / TaskStatusChanged. Tasks are
//!   initiated by the astra-task runtime (the Run does not suspend, D1); the
//!   events carry task_id/source/status so hosts can track async tasks;
//!   schema_version 2 → 3

use serde::{Deserialize, Serialize};

/// Event protocol version (Envelope.schema_version).
/// Breaking JSON shape changes must +1 this and rewrite the snapshot
/// (`cargo test -p astra-events write_event_snapshot -- --ignored`).
pub const EVENT_SCHEMA_VERSION: u32 = 3;

fn default_schema_version() -> u32 {
    EVENT_SCHEMA_VERSION
}

/// Monotonically increasing sequence (starts at 1 within each Run)
pub type Sequence = u64;

/// Run-scoped events (span turns).
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum RunEvent {
    /// Reply text currently being generated (delta)
    MessageDelta { text: String },

    /// Model thinking-process delta (reasoning_content of reasoning models).
    /// Rendered by the frontend as a collapsible "thinking" block (cf. Zed's
    /// thinking block).
    ThinkingDelta { text: String },

    /// Streaming delta of tool-call arguments (lets the frontend show large
    /// file writes in real time, cf. Zed's streaming diff). `fragment` is a
    /// raw JSON argument fragment; concatenating fragments with the same
    /// tool_call_id yields the complete argument JSON.
    ToolCallArgsDelta {
        tool_call_id: String,
        tool_name: String,
        fragment: String,
    },

    /// Run status change ( analyzing / executing_tool / awaiting_permission / ... )
    StatusChanged { status: RunStatus },

    /// Task plan update (structured state maintained by the Agent runtime,
    /// not model-generated markdown)
    PlanUpdated { plan: Plan },

    /// Tool call started (arguments already validated; emitted on Confirm
    /// before waiting for the user). `args` holds the full arguments (long
    /// strings truncated) so the frontend can render file content / full
    /// command previews.
    ToolCallStarted {
        tool_call_id: String,
        tool_name: String,
        args_summary: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        args: Option<serde_json::Value>,
    },

    /// Tool succeeded (with structured artifacts)
    ToolCallCompleted {
        tool_call_id: String,
        tool_name: String,
        result_summary: String,
        #[serde(default, skip_serializing_if = "Vec::is_empty")]
        artifacts: Vec<crate::Artifact>,
        /// Dual view (additive, 2026-10): the full untruncated tool output
        /// for the UI. The model context only receives the capped view;
        /// `None` = output not truncated (model view is the full output).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        raw_output: Option<String>,
    },

    /// Tool failed (the error string is also fed back to the model)
    ToolCallFailed {
        tool_call_id: String,
        tool_name: String,
        error: String,
    },

    /// Waiting for user confirmation (frontend shows a confirmation card;
    /// the decision is returned via a channel)
    PermissionRequested {
        tool_call_id: String,
        tool_name: String,
        summary: String,
    },

    /// Permission decided (Allow/Deny; lets the frontend update the
    /// confirmation card state)
    PermissionDecided {
        tool_call_id: String,
        decision: crate::Decision,
    },

    /// Current task completed
    RunCompleted { final_text: String },

    /// Automatic context compaction finished (a summary message was inserted
    /// into history; subsequent requests are trimmed automatically)
    CompactionCompleted,

    /// Real token usage reported by the model side (usage_updated). Emitted
    /// only when the gateway returns parseable usage; on parse failure no
    /// estimation, no backfill, no event. `max_tokens` is only carried when
    /// the context budget (auto_compact threshold) is known. Additive protocol
    /// revision; schema_version is not bumped.
    UsageUpdated {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        input_tokens: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        output_tokens: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        total_tokens: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        max_tokens: Option<u64>,
        /// Prompt-cache accounting (additive, 2026-10): only reported by
        /// backends whose protocol carries it (Anthropic cache fields, OpenAI
        /// cached_tokens detail). None = not reported.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cache_creation_input_tokens: Option<u64>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cache_read_input_tokens: Option<u64>,
    },

    /// Checkpoint created (additive, no schema_version bump). `run_id` carries
    /// the checkpoint id (an orchestration event with
    /// no Run attachment; event sequence is fixed at 1).
    CheckpointCreated {
        checkpoint_id: String,
        thread_id: String,
        kind: String,
        thread_seq: u64,
    },

    /// Checkpoint restore finished (conversation back at the anchor +
    /// workspace restored).
    CheckpointRestored {
        checkpoint_id: String,
        thread_id: String,
    },

    /// Current task failed
    RunFailed { error: String },

    /// Current task cancelled
    RunCancelled,

    /// Async task accepted: task initiation is an ordinary
    /// tool call; this event tells the host a background task has started.
    /// `run_id`/`sequence` carry the Run attribution at initiation time;
    /// completion is a Thread-level notification (does not suspend the Run).
    TaskCreated {
        task_id: String,
        /// backend kind (internal/shell, mcp-triggered): see TaskSource::backend_kind
        source: String,
        /// Human-readable description (e.g. command or tool name) for UI display
        description: String,
    },

    /// Async task status change (emitted by the TaskManager aggregator;
    /// backends must not emit it directly — D2). On terminal states
    /// `done=true`; hosts can trigger a Thread-level notification → new Run
    /// accordingly (D1).
    TaskStatusChanged {
        task_id: String,
        /// Lifecycle status tags (snake_case, TaskStatus serde): `created` /
        /// `running` / `waiting` / `submission_unknown` / `cancelling` /
        /// `completed` / `failed` / `cancelled` / `expired`.
        /// `submission_unknown` and `cancelling` are non-terminal; `done`
        /// stays false on them.
        status: String,
        /// true only on terminal states
        done: bool,
        /// Reason summary when a terminal state failed (empty otherwise)
        #[serde(default, skip_serializing_if = "Option::is_none")]
        error: Option<String>,
    },
}

impl RunEvent {
    pub fn with_meta(self, session_id: &str, run_id: &str, sequence: Sequence) -> Envelope {
        self.with_meta_at(session_id, run_id, sequence, now_ms())
    }

    /// Same as `with_meta` but with an explicit timestamp — used by tests
    /// (deterministic snapshots) and hosts that carry their own clock.
    pub fn with_meta_at(
        self,
        session_id: &str,
        run_id: &str,
        sequence: Sequence,
        timestamp_ms: u64,
    ) -> Envelope {
        // Derived composite id: stable under replay (same event → same id,
        // unlike a counter), unique across runs by construction.
        let event_id = format!("evt_{run_id}_{sequence}");
        Envelope {
            schema_version: EVENT_SCHEMA_VERSION,
            event_id,
            timestamp: timestamp_ms,
            session_id: session_id.to_string(),
            run_id: run_id.to_string(),
            sequence,
            event: self,
        }
    }
}

/// Wall-clock milliseconds since UNIX epoch (0 if clock is before epoch).
fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

/// Event envelope with metadata (Tauri event payload)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Envelope {
    /// Event protocol version; missing → treated as the current version
    /// (legacy payloads still deserialize)
    #[serde(default = "default_schema_version")]
    pub schema_version: u32,
    /// Global event id (`evt_{run_id}_{sequence}`): replay-stable, unique
    /// across Runs; used for WebSocket reconnect dedup / log tracing / replay
    /// positioning
    #[serde(default)]
    pub event_id: String,
    /// Time produced on the runtime side (ms since epoch); defaults to 0 for
    /// legacy payloads. Used for performance analysis and Agent Trace, so
    /// consumers need not rely on their own receive-time clock
    #[serde(default)]
    pub timestamp: u64,
    pub session_id: String,
    pub run_id: String,
    pub sequence: Sequence,
    // NOTE: agent_id field slot reserved — add when multi-agent scheduling
    // (Phase 5) actually introduces agent identity, not before.
    #[serde(flatten)]
    pub event: RunEvent,
}

/// Run status (payload of status_changed)
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RunStatus {
    /// Analyzing / model thinking
    Analyzing,
    /// Executing a tool
    ExecutingTool,
    /// Waiting for user confirmation
    AwaitingPermission,
    /// Compacting context (generating history summary)
    Compacting,
    /// Finalizing
    Finalizing,
}

/// Task plan: a lightweight structured state machine (not a workflow editor).
/// Maintained by the Run loop: the model may update the plan after each turn
/// (via a dedicated lightweight mechanism or pre/post tool-call hooks); step
/// states are driven by real backend events.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Plan {
    pub steps: Vec<PlanStep>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PlanStep {
    pub id: String,
    pub title: String,
    pub state: PlanStepState,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PlanStepState {
    Pending,
    InProgress,
    Completed,
    Failed,
}

impl Plan {
    pub fn empty() -> Self {
        Self { steps: vec![] }
    }

    /// Insert or update (idempotent: re-upserting the same id only changes
    /// title and state)
    pub fn upsert(
        &mut self,
        id: impl Into<String>,
        title: impl Into<String>,
        state: PlanStepState,
    ) {
        let id = id.into();
        if let Some(step) = self.steps.iter_mut().find(|s| s.id == id) {
            step.title = title.into();
            step.state = state;
        } else {
            self.steps.push(PlanStep {
                id,
                title: title.into(),
                state,
            });
        }
    }

    /// Query a step state by step id (used by the Run loop to drive step
    /// transitions)
    pub fn state_of(&self, id: &str) -> Option<PlanStepState> {
        self.steps.iter().find(|s| s.id == id).map(|s| s.state)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plan_upsert_inserts_then_updates_in_place() {
        let mut plan = Plan::empty();
        plan.upsert("step1", "读取文件", PlanStepState::InProgress);
        assert_eq!(plan.steps.len(), 1);
        assert_eq!(plan.state_of("step1"), Some(PlanStepState::InProgress));

        // Re-upsert with the same id: updates instead of appending
        plan.upsert("step1", "读取文件", PlanStepState::Completed);
        assert_eq!(plan.steps.len(), 1);
        assert_eq!(plan.state_of("step1"), Some(PlanStepState::Completed));
        // Title is updated too
        assert_eq!(plan.steps[0].title, "读取文件");
    }

    #[test]
    fn plan_upsert_appends_new_steps_in_order() {
        let mut plan = Plan::empty();
        plan.upsert("a", "一", PlanStepState::Pending);
        plan.upsert("b", "二", PlanStepState::InProgress);
        plan.upsert("c", "三", PlanStepState::Pending);
        let ids: Vec<&str> = plan.steps.iter().map(|s| s.id.as_str()).collect();
        assert_eq!(ids, vec!["a", "b", "c"]);
    }

    #[test]
    fn plan_state_of_unknown_id_is_none() {
        let mut plan = Plan::empty();
        plan.upsert("a", "一", PlanStepState::Pending);
        assert_eq!(plan.state_of("missing"), None);
        assert_eq!(Plan::empty().state_of("a"), None);
    }

    #[test]
    fn envelope_carries_meta_and_event_tag() {
        let env = RunEvent::MessageDelta {
            text: "你好".into(),
        }
        .with_meta_at("sess-1", "run-1", 3, 1_700_000_000_000);
        assert_eq!(env.schema_version, EVENT_SCHEMA_VERSION);
        assert_eq!(env.session_id, "sess-1");
        assert_eq!(env.run_id, "run-1");
        assert_eq!(env.sequence, 3);
        assert_eq!(env.timestamp, 1_700_000_000_000);
        assert_eq!(env.event_id, "evt_run-1_3");
    }

    #[test]
    fn envelope_event_id_is_replay_stable() {
        // Same (run_id, sequence) must yield the same event_id — dedup on
        // reconnect/replay depends on it.
        let a = RunEvent::RunCancelled.with_meta_at("s", "run_x", 7, 1);
        let b = RunEvent::RunFailed { error: "e".into() }.with_meta_at("s", "run_x", 7, 2);
        assert_eq!(a.event_id, b.event_id);
        assert_ne!(
            a.event_id,
            RunEvent::RunCancelled
                .with_meta_at("s", "run_x", 8, 1)
                .event_id
        );
    }

    #[test]
    fn envelope_tolerates_legacy_payload_without_v2_fields() {
        // v1 payloads have no event_id/timestamp — must deserialize with
        // defaults (contract for old hosts).
        let legacy = r#"{"schema_version":1,"session_id":"s","run_id":"r","sequence":2,"type":"run_cancelled"}"#;
        let env: Envelope = serde_json::from_str(legacy).unwrap();
        assert_eq!(env.schema_version, 1);
        assert_eq!(env.sequence, 2);
        assert_eq!(env.event_id, "");
        assert_eq!(env.timestamp, 0);
        assert!(matches!(env.event, RunEvent::RunCancelled));
    }

    #[test]
    fn envelope_ignores_unknown_fields() {
        // Forward compatibility: extra fields from future versions are
        // silently ignored (locked as a contract here).
        let future = r#"{
            "schema_version": 2,
            "event_id": "evt_r_1",
            "timestamp": 42,
            "session_id": "s",
            "run_id": "r",
            "sequence": 1,
            "type": "message_delta",
            "text": "hi",
            "future_field": {"nested": true}
        }"#;
        let env: Envelope = serde_json::from_str(future).unwrap();
        assert_eq!(env.sequence, 1);
        assert!(matches!(env.event, RunEvent::MessageDelta { .. }));
    }

    #[test]
    fn envelope_serializes_with_snake_case_type_tag() {
        // The frontend depends on this JSON shape: type field + flattened
        // event payload + schema_version
        let env = RunEvent::MessageDelta { text: "hi".into() }.with_meta_at("s", "r", 1, 42);
        let v = serde_json::to_value(&env).unwrap();
        assert_eq!(v["type"], "message_delta");
        assert_eq!(v["schema_version"], EVENT_SCHEMA_VERSION);
        assert_eq!(v["event_id"], "evt_r_1");
        assert_eq!(v["timestamp"], 42);
        assert_eq!(v["text"], "hi");
        assert_eq!(v["session_id"], "s");
        assert_eq!(v["run_id"], "r");
        assert_eq!(v["sequence"], 1);
    }

    // ===== Snapshot contract: JSON shapes of all variants locked =====

    /// Exhaustive mapping: adding a new RunEvent variant breaks compilation
    /// here, reminding us to update `all_events` and the snapshot file.
    fn tag_of(ev: &RunEvent) -> &'static str {
        match ev {
            RunEvent::MessageDelta { .. } => "message_delta",
            RunEvent::ThinkingDelta { .. } => "thinking_delta",
            RunEvent::ToolCallArgsDelta { .. } => "tool_call_args_delta",
            RunEvent::StatusChanged { .. } => "status_changed",
            RunEvent::PlanUpdated { .. } => "plan_updated",
            RunEvent::ToolCallStarted { .. } => "tool_call_started",
            RunEvent::ToolCallCompleted { .. } => "tool_call_completed",
            RunEvent::ToolCallFailed { .. } => "tool_call_failed",
            RunEvent::PermissionRequested { .. } => "permission_requested",
            RunEvent::PermissionDecided { .. } => "permission_decided",
            RunEvent::RunCompleted { .. } => "run_completed",
            RunEvent::CompactionCompleted => "compaction_completed",
            RunEvent::UsageUpdated { .. } => "usage_updated",
            RunEvent::CheckpointCreated { .. } => "checkpoint_created",
            RunEvent::CheckpointRestored { .. } => "checkpoint_restored",
            RunEvent::RunFailed { .. } => "run_failed",
            RunEvent::RunCancelled => "run_cancelled",
            RunEvent::TaskCreated { .. } => "task_created",
            RunEvent::TaskStatusChanged { .. } => "task_status_changed",
        }
    }

    const ALL_EVENT_TAGS: &[&str] = &[
        "message_delta",
        "thinking_delta",
        "tool_call_args_delta",
        "status_changed",
        "plan_updated",
        "tool_call_started",
        "tool_call_completed",
        "tool_call_failed",
        "permission_requested",
        "permission_decided",
        "run_completed",
        "compaction_completed",
        "usage_updated",
        "checkpoint_created",
        "checkpoint_restored",
        "run_failed",
        "run_cancelled",
        "task_created",
        "task_status_changed",
    ];

    /// Snapshot samples: one representative payload per variant.
    /// New variants must be added here too, otherwise
    /// all_events_covers_every_variant fails.
    fn all_events() -> Vec<RunEvent> {
        vec![
            RunEvent::MessageDelta {
                text: "增量文本".into(),
            },
            RunEvent::ThinkingDelta {
                text: "思考增量".into(),
            },
            RunEvent::ToolCallArgsDelta {
                tool_call_id: "tc1".into(),
                tool_name: "write_file".into(),
                fragment: "{\"path\":".into(),
            },
            RunEvent::StatusChanged {
                status: RunStatus::Analyzing,
            },
            RunEvent::PlanUpdated {
                plan: Plan {
                    steps: vec![PlanStep {
                        id: "s1".into(),
                        title: "示例步骤".into(),
                        state: PlanStepState::InProgress,
                    }],
                },
            },
            RunEvent::ToolCallStarted {
                tool_call_id: "tc1".into(),
                tool_name: "write_file".into(),
                args_summary: "path=a.txt".into(),
                args: Some(serde_json::json!({"path": "a.txt"})),
            },
            RunEvent::ToolCallCompleted {
                tool_call_id: "tc1".into(),
                tool_name: "write_file".into(),
                result_summary: "已写入 a.txt".into(),
                raw_output: None,
                artifacts: vec![crate::Artifact {
                    id: "art_fix_1".into(),
                    kind: crate::ArtifactKind::FileChange,
                    location: "a.txt".into(),
                    metadata: serde_json::json!({"mode": "create", "bytes": 128}),
                    preview: None,
                }],
            },
            RunEvent::ToolCallFailed {
                tool_call_id: "tc1".into(),
                tool_name: "read_file".into(),
                error: "文件不存在".into(),
            },
            RunEvent::PermissionRequested {
                tool_call_id: "tc1".into(),
                tool_name: "write_file".into(),
                summary: "写入 a.txt".into(),
            },
            RunEvent::PermissionDecided {
                tool_call_id: "tc1".into(),
                decision: crate::Decision::Allow,
            },
            RunEvent::RunCompleted {
                final_text: "任务完成".into(),
            },
            RunEvent::CompactionCompleted,
            RunEvent::UsageUpdated {
                input_tokens: Some(1200),
                output_tokens: Some(340),
                total_tokens: Some(1540),
                max_tokens: Some(60_000),
                cache_creation_input_tokens: None,
                cache_read_input_tokens: None,
            },
            RunEvent::CheckpointCreated {
                checkpoint_id: "ckpt_1700000000_1".into(),
                thread_id: "thr_1".into(),
                kind: "manual".into(),
                thread_seq: 12,
            },
            RunEvent::CheckpointRestored {
                checkpoint_id: "ckpt_1700000000_1".into(),
                thread_id: "thr_1".into(),
            },
            RunEvent::RunFailed {
                error: "网关超时".into(),
            },
            RunEvent::RunCancelled,
            RunEvent::TaskCreated {
                task_id: "task_1".into(),
                source: "shell".into(),
                description: "cargo build --release".into(),
            },
            RunEvent::TaskStatusChanged {
                task_id: "task_1".into(),
                status: "completed".into(),
                done: true,
                error: None,
            },
        ]
    }

    fn render_snapshot() -> String {
        let envelopes: Vec<Envelope> = all_events()
            .into_iter()
            .enumerate()
            .map(|(i, ev)| ev.with_meta_at("sess-1", "run-1", (i + 1) as u64, 1_700_000_000_000))
            .collect();
        let mut json = serde_json::to_string_pretty(&envelopes).unwrap();
        json.push('\n');
        json
    }

    #[test]
    fn all_events_covers_every_variant() {
        let tags: std::collections::HashSet<&str> = all_events().iter().map(tag_of).collect();
        assert_eq!(
            tags.len(),
            ALL_EVENT_TAGS.len(),
            "all_events() does not cover every variant; new variants must be added to the snapshot construction"
        );
        for t in ALL_EVENT_TAGS {
            assert!(
                tags.contains(t),
                "snapshot construction is missing event {t}"
            );
        }
    }

    #[test]
    fn event_envelope_json_matches_schema_v3_snapshot() {
        for ev in all_events() {
            let _ = tag_of(&ev); // compile-time exhaustiveness guarantee
        }
        let actual = render_snapshot();
        let expected = include_str!("events_testdata/events_schema_v3.snapshot.json");
        // Compare as parsed JSON Values, not raw strings: object key order is
        // not part of the event contract, and it *does* vary between build
        // graphs — any dependency enabling serde_json's `preserve_order`
        // switches Map from alphabetical to insertion order.
        let actual_json: serde_json::Value =
            serde_json::from_str(&actual).expect("rendered snapshot must be valid JSON");
        let expected_json: serde_json::Value =
            serde_json::from_str(expected).expect("snapshot file must be valid JSON");
        assert_eq!(
            actual_json, expected_json,
            "event JSON shape changed — this is a breaking contract change: \
             schema_version +1 → cargo test -p astra-events write_event_snapshot -- --ignored \
             to rewrite the snapshot → notify frontend consumers"
        );
    }

    /// Regenerate the snapshot after a breaking change:
    /// `cargo test -p astra-events write_event_snapshot -- --ignored`
    #[test]
    #[ignore]
    fn write_event_snapshot() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("src")
            .join("events_testdata");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("events_schema_v3.snapshot.json");
        std::fs::write(&path, render_snapshot()).unwrap();
        println!("wrote {}", path.display());
    }

    #[test]
    fn run_status_serializes_snake_case() {
        assert_eq!(
            serde_json::to_value(RunStatus::Analyzing).unwrap(),
            "analyzing"
        );
        assert_eq!(
            serde_json::to_value(RunStatus::AwaitingPermission).unwrap(),
            "awaiting_permission"
        );
        assert_eq!(
            serde_json::to_value(RunStatus::ExecutingTool).unwrap(),
            "executing_tool"
        );
        assert_eq!(
            serde_json::to_value(RunStatus::Finalizing).unwrap(),
            "finalizing"
        );
        assert_eq!(
            serde_json::to_value(RunStatus::Compacting).unwrap(),
            "compacting"
        );
    }

    #[test]
    fn empty_artifacts_are_skipped_in_completed_event() {
        let with = serde_json::to_value(&RunEvent::ToolCallCompleted {
            tool_call_id: "t".into(),
            tool_name: "w".into(),
            result_summary: "".into(),
            raw_output: None,
            artifacts: vec![crate::Artifact {
                id: "art_fix_2".into(),
                kind: crate::ArtifactKind::FileChange,
                location: "a.txt".into(),
                metadata: serde_json::Value::Null,
                preview: None,
            }],
        })
        .unwrap();
        assert!(with["artifacts"].is_array());
        assert_eq!(with["artifacts"][0]["location"], "a.txt");
        assert_eq!(with["artifacts"][0]["kind"], "file_change");

        let without = serde_json::to_value(&RunEvent::ToolCallCompleted {
            tool_call_id: "t".into(),
            tool_name: "w".into(),
            result_summary: "".into(),
            raw_output: None,
            artifacts: vec![],
        })
        .unwrap();
        assert!(
            without.get("artifacts").is_none(),
            "empty artifacts should omit the field"
        );
    }

    #[test]
    fn plan_step_state_serializes_snake_case() {
        assert_eq!(
            serde_json::to_value(PlanStepState::InProgress).unwrap(),
            "in_progress"
        );
    }

    #[test]
    fn usage_updated_fields_are_optional_and_skipped_when_none() {
        // All additive fields are Option: missing fields are omitted (no
        // estimation; None fields are not emitted)
        let partial = serde_json::to_value(RunEvent::UsageUpdated {
            input_tokens: Some(10),
            output_tokens: None,
            total_tokens: None,
            max_tokens: None,
            cache_creation_input_tokens: None,
            cache_read_input_tokens: None,
        })
        .unwrap();
        assert_eq!(partial["type"], "usage_updated");
        assert_eq!(partial["input_tokens"], 10);
        assert!(partial.get("output_tokens").is_none());
        assert!(partial.get("total_tokens").is_none());
        assert!(partial.get("max_tokens").is_none());
        assert!(partial.get("cache_creation_input_tokens").is_none());
        assert!(partial.get("cache_read_input_tokens").is_none());

        // Legacy payload deserialization: payloads without usage_updated
        // fields are unaffected (serde default)
        let empty = serde_json::to_value(RunEvent::UsageUpdated {
            input_tokens: None,
            output_tokens: None,
            total_tokens: None,
            max_tokens: None,
            cache_creation_input_tokens: None,
            cache_read_input_tokens: None,
        })
        .unwrap();
        assert_eq!(empty["type"], "usage_updated");
        assert_eq!(empty.as_object().unwrap().len(), 1);
    }
}
