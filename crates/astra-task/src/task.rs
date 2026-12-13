//! Task model and status state machine.
//!
//! The state machine is the contract: [`TaskStatus::transition`] is the only
//! way statuses change and it rejects every path not listed in the spec.
//! Terminal statuses are absorbing.

use astra_generation::GenerationOutput;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

/// Bounded result text. Longer results are truncated with a
/// marker rather than dropped — the model sees that output existed.
pub const MAX_RESULT_BYTES: usize = 256 * 1024;

/// Host-defined ownership scope for tasks (tenant/user tag), generic across
/// hosts: a desktop host may bind the logged-in user/account id, a server
/// host may bind a tenant id. The core never interprets the value — it only
/// stamps tasks at creation and verifies access against the current scope.
///
/// v1 model: ONE active scope per process (desktop-style single active
/// user). `None` = detached (no isolation): tasks created and read under
/// `None` all see each other, so tests and single-user hosts are unaffected.
/// Mismatched scope ⇒ task behaves as not-found (no existence leak).
/// Per-request multi-scope is intentionally out of v1.
///
/// The handle is cheap to clone and shared: hosts construct one, attach it
/// to their managers at assembly, and update the active value on user
/// switch — the managers observe updates immediately.
#[derive(Clone, Default)]
pub struct ScopeHandle(Arc<std::sync::RwLock<Option<String>>>);

impl ScopeHandle {
    pub fn new() -> Self {
        Self::default()
    }

    /// Update the active scope (host calls on user/tenant switch). Passing
    /// `None` detaches isolation (existing tasks of any scope become hidden
    /// until a scope is set again).
    pub fn set(&self, scope: Option<String>) {
        *self.0.write().expect("scope lock") = scope;
    }

    /// Snapshot of the current scope.
    pub fn current(&self) -> Option<String> {
        self.0.read().expect("scope lock").clone()
    }
}

impl std::fmt::Debug for ScopeHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_tuple("ScopeHandle").field(&self.current()).finish()
    }
}

/// Visibility rule: a task is visible iff the current scope and the task's
/// creation-time scope are both `None` or equal.
pub fn scope_visible(current: &Option<String>, task: &Option<String>) -> bool {
    match (current, task) {
        (None, None) => true,
        (Some(a), Some(b)) => a == b,
        _ => false,
    }
}

/// Unique task id, minted by [`crate::TaskManager`] (`task_{n}`).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TaskId(pub String);

/// Where a task came from. One variant per backend kind; adding a source
/// never changes the state machine.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum TaskSource {
    /// Trigger-gated: rmcp 3.5.1 has no client task API.
    Mcp { server: String, tool: String },
    /// Local long-running command (existing shell-background semantics).
    Shell { command: String },
    /// In-process work: tests and host built-ins.
    Internal { name: String },
    /// Delegated child Run: the parent Run delegated a
    /// one-shot subtask via `delegate_task`. The parent linkage is trace-only
    /// attribution (D1); the child Run itself is ephemeral — it never becomes
    /// a Thread and its conversation is not persisted.
    Subagent {
        /// Run that admitted the delegating tool call (parent).
        parent_run_id: String,
    },
    /// Multimodal generation task. Attribution lives here — not in `run_id` — because generation
    /// tasks outlive the initiating Run and may be user-initiated entirely.
    ///
    /// `request_ref` is the client request id under which the validated
    /// request record ([`astra_generation::SubmittedRequestRecord`]) is
    /// durably persisted *before* submission; it is the anchor for resolving
    /// ambiguous submissions. The manager stores only this reference, never
    /// the request itself.
    Generation {
        /// Owning session/thread.
        session_id: String,
        /// Bound model id. Informational here; the persisted request record
        /// is authoritative.
        model_id: String,
        /// Operation name, e.g. `image_generation` (snake_case
        /// `astra_model::capability::OperationKind`).
        operation: String,
        /// Client request id of the persisted request record.
        request_ref: String,
    },
}

impl TaskSource {
    /// Backend kind key this source routes to (the manager's backend map key).
    pub fn backend_kind(&self) -> &'static str {
        match self {
            TaskSource::Mcp { .. } => "mcp",
            TaskSource::Shell { .. } => "shell",
            TaskSource::Internal { .. } => "internal",
            TaskSource::Subagent { .. } => "subagent",
            TaskSource::Generation { .. } => "generation",
        }
    }
}

/// Lifecycle status. Terminal statuses (`is_terminal`) are absorbing —
/// the transition table  is the only legal path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskStatus {
    /// Accepted by the manager; backend not yet confirmed started.
    Created,
    /// Backend is executing.
    Running,
    /// Backend-reported external wait (user input, rate-limit backoff,
    /// asset-download retry, …).
    Waiting,
    /// Submission outcome unknown: the
    /// request may or may not have been accepted by the provider (e.g. a
    /// timeout after the request was sent). Non-terminal. It must **never**
    /// be collapsed into `Failed` — the request may have been accepted and
    /// billed. Resolution re-submits with the original client request id
    /// (idempotent) via [`crate::backend::TaskBackend::resolve`], or an
    /// explicit local cancel stops tracking.
    SubmissionUnknown,
    /// A cancellation was requested and accepted but not yet confirmed by
    /// the provider. The task may
    /// still complete (and bill) — `refresh` keeps tracking until the
    /// provider reports a terminal phase.
    Cancelling,
    /// Terminal: succeeded; cached result is retrievable. For generation
    /// tasks this additionally means every artifact is reliably stored
    /// locally.
    Completed,
    /// Terminal: failed; reason retrievable via result.
    Failed,
    /// Terminal: cancelled by request.
    Cancelled,
    /// Terminal: TTL expiry (MCP Task semantics; reserved in v1) or the
    /// provider no longer knows the task (generation retention expiry).
    Expired,
}

impl TaskStatus {
    pub fn is_terminal(self) -> bool {
        matches!(
            self,
            TaskStatus::Completed
                | TaskStatus::Failed
                | TaskStatus::Cancelled
                | TaskStatus::Expired
        )
    }

    /// Apply the frozen transition table.
    /// `Err` on any path not listed there — the manager never invents
    /// transitions.
    pub fn transition(self, to: TaskStatus) -> Result<TaskStatus, TaskStatus> {
        let legal = match self {
            TaskStatus::Created => matches!(
                to,
                TaskStatus::Running | TaskStatus::Failed | TaskStatus::SubmissionUnknown
            ),
            TaskStatus::SubmissionUnknown => {
                matches!(
                    to,
                    TaskStatus::Running | TaskStatus::Failed | TaskStatus::Cancelled
                )
            }
            TaskStatus::Running => matches!(
                to,
                TaskStatus::Waiting
                    | TaskStatus::Cancelling
                    | TaskStatus::Completed
                    | TaskStatus::Failed
                    | TaskStatus::Cancelled
                    | TaskStatus::Expired
            ),
            TaskStatus::Waiting => matches!(
                to,
                TaskStatus::Running
                    | TaskStatus::Cancelling
                    | TaskStatus::Completed
                    | TaskStatus::Failed
                    | TaskStatus::Cancelled
                    | TaskStatus::Expired
            ),
            // The provider may ignore the cancel and finish the work (and
            // bill it) — the observed terminal phase wins.
            TaskStatus::Cancelling => matches!(
                to,
                TaskStatus::Completed
                    | TaskStatus::Failed
                    | TaskStatus::Cancelled
                    | TaskStatus::Expired
            ),
            // Terminal statuses are absorbing.
            TaskStatus::Completed
            | TaskStatus::Failed
            | TaskStatus::Cancelled
            | TaskStatus::Expired => false,
        };
        if legal {
            Ok(to)
        } else {
            Err(to)
        }
    }
}

/// A task in flight or at rest. Pure data; the manager owns all mutation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Task {
    pub id: TaskId,
    /// Run that admitted the initiating tool call. Trace-only
    /// Resumption is Thread-level. Generation tasks may
    /// be user-initiated — an empty string means no Run was involved.
    pub run_id: String,
    pub source: TaskSource,
    pub status: TaskStatus,
    /// Millis since the Unix epoch (std time only; no chrono dependency).
    pub created_at_ms: u64,
    pub updated_at_ms: u64,
    /// Opaque host-defined ownership tag, stamped by the manager from its
    /// [`ScopeHandle`] at creation and verified before every access.
    /// `None` = created under a detached (no-scope) host.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scope: Option<String>,
}

/// Backend-opaque handle for one started task. The manager persists this
/// verbatim (D5); backends parse it back.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TaskHandle {
    /// Backend kind that minted this handle (routes later calls back).
    /// `String` (not `&'static str`) so a handle survives a serde round trip
    /// through the store (D5 restore).
    pub kind: String,
    /// Backend-internal identifier (opaque to the manager).
    pub external_id: String,
}

/// Bounded textual result of a terminal task.
///
/// `artifacts`  carries the ordered generation
/// outputs as asset references — the text summary is bounded and may be
/// truncated, but the artifact references are never affected. Binaries never
/// flow through task JSON: artifacts hold [`astra_generation::MediaRef`]
/// references only.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TaskResult {
    /// Success flag: `Completed → true`, `Failed/Cancelled/Expired → false`.
    pub ok: bool,
    pub text: String,
    /// Set when `text` was truncated to [`MAX_RESULT_BYTES`].
    pub truncated: bool,
    /// Ordered generation outputs (asset references; empty for
    /// non-generation tasks). `default` + `skip_serializing_if` keep the
    /// serialized shape byte-compatible with pre-v1.1 records.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub artifacts: Vec<GenerationOutput>,
}

impl TaskResult {
    pub fn ok(text: impl Into<String>) -> Self {
        Self::new(true, text)
    }

    pub fn failed(text: impl Into<String>) -> Self {
        Self::new(false, text)
    }

    /// Attach the ordered generation outputs (builder style).
    pub fn with_artifacts(mut self, artifacts: Vec<GenerationOutput>) -> Self {
        self.artifacts = artifacts;
        self
    }

    fn new(ok: bool, text: impl Into<String>) -> Self {
        let text: String = text.into();
        let artifacts = Vec::new();
        if text.len() <= MAX_RESULT_BYTES {
            Self {
                ok,
                text,
                truncated: false,
                artifacts,
            }
        } else {
            let mut cut = MAX_RESULT_BYTES;
            while !text.is_char_boundary(cut) {
                cut -= 1;
            }
            Self {
                ok,
                text: format!(
                    "{}\n…[result truncated, original length {} bytes]",
                    &text[..cut],
                    text.len()
                ),
                truncated: true,
                artifacts,
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn all() -> [TaskStatus; 9] {
        [
            TaskStatus::Created,
            TaskStatus::Running,
            TaskStatus::Waiting,
            TaskStatus::SubmissionUnknown,
            TaskStatus::Cancelling,
            TaskStatus::Completed,
            TaskStatus::Failed,
            TaskStatus::Cancelled,
            TaskStatus::Expired,
        ]
    }

    #[test]
    fn terminal_statuses_are_absorbing() {
        for from in all().into_iter().filter(|s| s.is_terminal()) {
            for to in all() {
                assert!(
                    from.transition(to).is_err(),
                    "{from:?} → {to:?} must be illegal"
                );
            }
        }
    }

    #[test]
    fn frozen_transition_table() {
        // Created: → Running / Failed / SubmissionUnknown only.
        assert!(TaskStatus::Created.transition(TaskStatus::Running).is_ok());
        assert!(TaskStatus::Created.transition(TaskStatus::Failed).is_ok());
        assert!(TaskStatus::Created
            .transition(TaskStatus::SubmissionUnknown)
            .is_ok());
        assert!(TaskStatus::Created.transition(TaskStatus::Waiting).is_err());
        assert!(TaskStatus::Created
            .transition(TaskStatus::Cancelling)
            .is_err());
        assert!(TaskStatus::Created
            .transition(TaskStatus::Completed)
            .is_err());
        assert!(TaskStatus::Created
            .transition(TaskStatus::Cancelled)
            .is_err());
        assert!(TaskStatus::Created.transition(TaskStatus::Expired).is_err());

        // SubmissionUnknown: → Running (resolved), Failed (definitively
        // rejected), or Cancelled (explicit local stop). Never Completed
        // (local artifacts are not available) and never back to Created.
        assert!(TaskStatus::SubmissionUnknown
            .transition(TaskStatus::Running)
            .is_ok());
        assert!(TaskStatus::SubmissionUnknown
            .transition(TaskStatus::Failed)
            .is_ok());
        assert!(TaskStatus::SubmissionUnknown
            .transition(TaskStatus::Cancelled)
            .is_ok());
        assert!(TaskStatus::SubmissionUnknown
            .transition(TaskStatus::Waiting)
            .is_err());
        assert!(TaskStatus::SubmissionUnknown
            .transition(TaskStatus::Cancelling)
            .is_err());
        assert!(TaskStatus::SubmissionUnknown
            .transition(TaskStatus::Completed)
            .is_err());
        assert!(TaskStatus::SubmissionUnknown
            .transition(TaskStatus::Expired)
            .is_err());
        assert!(TaskStatus::SubmissionUnknown
            .transition(TaskStatus::Created)
            .is_err());

        // Running: everything except Created, SubmissionUnknown and self.
        for to in all() {
            let legal = matches!(
                to,
                TaskStatus::Waiting
                    | TaskStatus::Cancelling
                    | TaskStatus::Completed
                    | TaskStatus::Failed
                    | TaskStatus::Cancelled
                    | TaskStatus::Expired
            );
            assert_eq!(
                TaskStatus::Running.transition(to).is_ok(),
                legal,
                "Running → {to:?}"
            );
        }

        // Waiting: back to Running, into Cancelling, or any terminal.
        assert!(TaskStatus::Waiting.transition(TaskStatus::Running).is_ok());
        assert!(TaskStatus::Waiting
            .transition(TaskStatus::Cancelling)
            .is_ok());
        assert!(TaskStatus::Waiting
            .transition(TaskStatus::Completed)
            .is_ok());
        assert!(TaskStatus::Waiting.transition(TaskStatus::Created).is_err());
        assert!(TaskStatus::Waiting
            .transition(TaskStatus::SubmissionUnknown)
            .is_err());

        // Cancelling: terminal only — a pending cancel never resumes
        // execution; if the provider finishes the work, Completed wins.
        for to in all() {
            let legal = matches!(
                to,
                TaskStatus::Completed
                    | TaskStatus::Failed
                    | TaskStatus::Cancelled
                    | TaskStatus::Expired
            );
            assert_eq!(
                TaskStatus::Cancelling.transition(to).is_ok(),
                legal,
                "Cancelling → {to:?}"
            );
        }
    }

    #[test]
    fn source_routes_to_backend_kind() {
        assert_eq!(
            TaskSource::Mcp {
                server: "s".into(),
                tool: "t".into()
            }
            .backend_kind(),
            "mcp"
        );
        assert_eq!(
            TaskSource::Shell {
                command: "x".into()
            }
            .backend_kind(),
            "shell"
        );
        assert_eq!(
            TaskSource::Internal { name: "n".into() }.backend_kind(),
            "internal"
        );
        assert_eq!(
            TaskSource::Generation {
                session_id: "sess".into(),
                model_id: "m".into(),
                operation: "image_generation".into(),
                request_ref: "client-1".into(),
            }
            .backend_kind(),
            "generation"
        );
    }

    #[test]
    fn result_bounding_truncates_on_char_boundary() {
        let big = "星".repeat(200_000); // 3 bytes each, multi-byte boundary check
        let r = TaskResult::ok(big.clone());
        assert!(r.truncated);
        assert!(r.text.len() <= MAX_RESULT_BYTES + 64);
        assert!(r.text.contains("result truncated"));

        let small = TaskResult::ok("done");
        assert!(!small.truncated);
        assert_eq!(small.text, "done");
    }

    /// Pre-v1.1 records must deserialize unchanged: no `artifacts` on the result, old status vocabulary,
    /// old source shapes.
    #[test]
    fn pre_v1_1_record_json_still_deserializes() {
        let json = r#"{
            "task": {
                "id": "task_7",
                "run_id": "run_3",
                "source": { "kind": "shell", "command": "cargo build --release" },
                "status": "completed",
                "created_at_ms": 1000,
                "updated_at_ms": 2000
            },
            "handle": { "kind": "shell", "external_id": "p-42" },
            "result": { "ok": true, "text": "built", "truncated": false }
        }"#;
        let rec: crate::manager::TaskRecord = serde_json::from_str(json).expect("old record");
        assert_eq!(rec.task.id.0, "task_7");
        assert_eq!(rec.task.status, TaskStatus::Completed);
        assert_eq!(rec.task.source.backend_kind(), "shell");
        let result = rec.result.expect("result present");
        assert!(result.ok);
        assert!(result.artifacts.is_empty(), "default empty artifacts");
    }

    /// The v1.1 shapes round trip: Generation source, new statuses, and a
    /// result carrying ordered artifact references.
    #[test]
    fn v1_1_shapes_round_trip() {
        let task = Task {
            id: TaskId("task_1".into()),
            run_id: String::new(), // user-initiated generation: no Run
            source: TaskSource::Generation {
                session_id: "sess-1".into(),
                model_id: "mock-image".into(),
                operation: "image_generation".into(),
                request_ref: "client-9".into(),
            },
            status: TaskStatus::SubmissionUnknown,
            created_at_ms: 1,
            updated_at_ms: 2,
            scope: None,
        };
        let json = serde_json::to_string(&task).expect("serialize");
        let back: Task = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back, task);

        // New statuses serialize as snake_case tags.
        assert_eq!(
            serde_json::to_value(TaskStatus::SubmissionUnknown).unwrap(),
            serde_json::json!("submission_unknown")
        );
        assert_eq!(
            serde_json::to_value(TaskStatus::Cancelling).unwrap(),
            serde_json::json!("cancelling")
        );

        let media = astra_generation::MediaRef::stored(
            "asset-1",
            astra_generation::MediaKind::Image,
            "image/png",
            2048,
        );
        let result = TaskResult::ok("2 images").with_artifacts(vec![
            astra_generation::GenerationOutput::Media { media },
            astra_generation::GenerationOutput::Text {
                text: "caption".into(),
            },
        ]);
        let json = serde_json::to_string(&result).expect("serialize");
        let back: TaskResult = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back, result);
        assert_eq!(back.artifacts.len(), 2);
    }
}
