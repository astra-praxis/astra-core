//! Plan tools: update_plan + the shared PlanTracker.
//!
//! Positioning (PLAN 1.5 / 5th review round): the Plan is a **state display
//! layer, not a Planner** — the runtime does not call an LLM to generate a
//! plan; the model declares steps and progress via the `update_plan` tool.
//! This module only performs state-machine validation and storage; the Run
//! loop watches for version changes and broadcasts a `PlanUpdated` event.
//!
//! State machine (forward-only, to prevent the model from faking progress):
//!
//! ```text
//! from\to      Pending  InProgress  Completed  Failed
//! Pending        =         ✓           ✗        ✗
//! InProgress     ✗         =           ✓        ✓
//! Completed      ✗         ✗           =        ✗
//! Failed         ✗         ✓           ✓        =
//! ```
//!
//! Other rules: full-replacement semantics (each call submits the complete
//! step list; positions are pinned by first occurrence); new steps may only
//! start as Pending/InProgress; at most one InProgress step at a time; the
//! plan must not be empty. Validation failures are returned to the model as
//! tool errors (self-recoverable, the Run is not interrupted).

use std::sync::Mutex;

use astra_error::{Error, Result};
use astra_events::{Plan, PlanStep, PlanStepState};
use async_trait::async_trait;
use serde_json::{json, Value};

use crate::manifest::{ToolCategory, ToolRisk};
use crate::tool::{AgentTool, ToolContext, ToolOutput};

const TOOL_NAME: &str = "update_plan";

/// A single step submission (intermediate form after deserializing the tool args)
#[derive(Debug, Clone)]
pub struct PlanStepInput {
    pub id: String,
    pub title: String,
    pub state: PlanStepState,
}

/// Shared plan state: written by UpdatePlanTool; RunConfig holds the same Arc
/// so the Run loop can watch the version and broadcast events. The version
/// number is only incremented on successful changes.
#[derive(Default)]
pub struct PlanTracker {
    inner: Mutex<PlanTrackerInner>,
}

#[derive(Default)]
struct PlanTrackerInner {
    plan: Option<Plan>,
    version: u64,
}

impl PlanTracker {
    pub fn new() -> Self {
        Self::default()
    }

    /// Current version number (used by the Run loop for change detection)
    pub fn version(&self) -> u64 {
        self.inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .version
    }

    /// Snapshot of the current plan (returns an empty plan when none exists)
    pub fn plan(&self) -> Plan {
        self.inner
            .lock()
            .unwrap()
            .plan
            .clone()
            .unwrap_or_else(Plan::empty)
    }

    /// Submit the full step list: validate the state machine → store → version +1.
    /// On validation failure, returns an error description (passed back to the
    /// model); the state is unchanged.
    pub fn apply(&self, steps: Vec<PlanStepInput>) -> std::result::Result<Plan, String> {
        if steps.is_empty() {
            return Err("the plan must not be empty: submit at least one step".into());
        }
        let mut inner = self
            .inner
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let old = inner.plan.clone().unwrap_or_else(Plan::empty);

        // Positions are pinned by first occurrence; same id updates, new ids append
        let mut next: Vec<PlanStep> = Vec::with_capacity(steps.len());
        for input in &steps {
            if next.iter().any(|s| s.id == input.id) {
                return Err(format!("duplicate step id: {}", input.id));
            }
            let state = match old.state_of(&input.id) {
                None => {
                    // New steps may only start as Pending/InProgress
                    if !matches!(
                        input.state,
                        PlanStepState::Pending | PlanStepState::InProgress
                    ) {
                        return Err(format!(
                            "new step '{}' cannot be created in the {:?} state (only pending/in_progress are allowed)",
                            input.id, input.state
                        ));
                    }
                    input.state
                }
                Some(prev) => {
                    transition(prev, input.state, &input.id)?;
                    input.state
                }
            };
            next.push(PlanStep {
                id: input.id.clone(),
                title: input.title.clone(),
                state,
            });
        }

        let in_progress = next
            .iter()
            .filter(|s| s.state == PlanStepState::InProgress)
            .count();
        if in_progress > 1 {
            return Err(format!(
                "at most one step may be in_progress at a time, currently {in_progress}"
            ));
        }

        inner.plan = Some(Plan { steps: next });
        inner.version += 1;
        Ok(inner.plan.clone().unwrap())
    }
}

/// Forward-only state transition validation (see the transition table in the module docs)
fn transition(from: PlanStepState, to: PlanStepState, id: &str) -> std::result::Result<(), String> {
    use PlanStepState::*;
    let ok = match (from, to) {
        (a, b) if a == b => true,
        (Pending, InProgress) => true,
        (InProgress, Completed) | (InProgress, Failed) => true,
        (Failed, InProgress) | (Failed, Completed) => true,
        _ => false,
    };
    if ok {
        Ok(())
    } else {
        Err(format!(
            "step '{id}' cannot move backward/jump from {from:?} to {to:?} (forward-only)"
        ))
    }
}

/// The update_plan tool: lets the model declare/advance plan steps. Pure
/// in-memory bookkeeping with no side effects, so the default policy lists it
/// under allowed_readonly (does not trigger a confirmation dialog).
pub struct UpdatePlanTool {
    tracker: std::sync::Arc<PlanTracker>,
}

impl UpdatePlanTool {
    pub fn new(tracker: std::sync::Arc<PlanTracker>) -> Self {
        Self { tracker }
    }
}

#[async_trait]
impl AgentTool for UpdatePlanTool {
    fn name(&self) -> &str {
        TOOL_NAME
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Plan
    }

    fn risk(&self) -> ToolRisk {
        ToolRisk::Low
    }

    fn description(&self) -> &str {
        "Update the task plan: submit the full list of steps (full replacement each \
         time). Use it to show the user the overall goal, current progress, and next \
         steps. Rules: steps can only move forward, never backward (pending → \
         in_progress → completed/failed), and at most one step may be in_progress at \
         a time. Set a step to in_progress before starting work on it, and to \
         completed when done."
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "steps": {
                    "type": "array",
                    "description": "The complete list of steps (full replacement; display order follows list order)",
                    "items": {
                        "type": "object",
                        "properties": {
                            "id": { "type": "string", "description": "Unique step id (English with dashes, e.g. fetch-data)" },
                            "title": { "type": "string", "description": "Step title (human-readable)" },
                            "state": {
                                "type": "string",
                                "enum": ["pending", "in_progress", "completed", "failed"],
                                "description": "The step state"
                            }
                        },
                        "required": ["id", "title", "state"]
                    }
                }
            },
            "required": ["steps"]
        })
    }

    async fn call(&self, args: Value, _ctx: &ToolContext) -> Result<ToolOutput> {
        let steps_value = args
            .get("steps")
            .ok_or_else(|| Error::tool(TOOL_NAME, "missing required parameter: steps"))?;
        let arr = steps_value
            .as_array()
            .ok_or_else(|| Error::tool(TOOL_NAME, "steps must be an array"))?;

        let mut steps = Vec::with_capacity(arr.len());
        for item in arr {
            let id = item
                .get("id")
                .and_then(Value::as_str)
                .ok_or_else(|| Error::tool(TOOL_NAME, "step is missing id"))?;
            let title = item
                .get("title")
                .and_then(Value::as_str)
                .ok_or_else(|| Error::tool(TOOL_NAME, format!("step '{id}' is missing title")))?;
            let state_str = item
                .get("state")
                .and_then(Value::as_str)
                .ok_or_else(|| Error::tool(TOOL_NAME, format!("step '{id}' is missing state")))?;
            let state = parse_state(state_str).ok_or_else(|| {
                Error::tool(
                    TOOL_NAME,
                    format!("unknown state '{state_str}' (step '{id}')"),
                )
            })?;
            steps.push(PlanStepInput {
                id: id.to_string(),
                title: title.to_string(),
                state,
            });
        }

        let plan = self
            .tracker
            .apply(steps)
            .map_err(|msg| Error::tool(TOOL_NAME, msg))?;

        let done = plan
            .steps
            .iter()
            .filter(|s| s.state == PlanStepState::Completed)
            .count();
        let content = format!(
            "Plan updated: {} steps ({done} completed)",
            plan.steps.len()
        );
        Ok(ToolOutput::from(content))
    }
}

fn parse_state(s: &str) -> Option<PlanStepState> {
    match s {
        "pending" => Some(PlanStepState::Pending),
        "in_progress" => Some(PlanStepState::InProgress),
        "completed" => Some(PlanStepState::Completed),
        "failed" => Some(PlanStepState::Failed),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn step(id: &str, state: PlanStepState) -> PlanStepInput {
        PlanStepInput {
            id: id.into(),
            title: id.into(),
            state,
        }
    }

    #[test]
    fn apply_accepts_forward_transitions_and_bumps_version() {
        let tracker = PlanTracker::new();
        tracker
            .apply(vec![
                step("a", PlanStepState::InProgress),
                step("b", PlanStepState::Pending),
            ])
            .expect("initial submission should succeed");
        assert_eq!(tracker.version(), 1);

        tracker
            .apply(vec![
                step("a", PlanStepState::Completed),
                step("b", PlanStepState::InProgress),
            ])
            .expect("forward transition should succeed");
        assert_eq!(tracker.version(), 2);
        assert_eq!(tracker.plan().state_of("a"), Some(PlanStepState::Completed));
    }

    #[test]
    fn apply_rejects_backward_transition_without_state_change() {
        let tracker = PlanTracker::new();
        // Legitimately build and advance to completed (new steps cannot be created as completed)
        tracker
            .apply(vec![step("a", PlanStepState::InProgress)])
            .unwrap();
        tracker
            .apply(vec![step("a", PlanStepState::Completed)])
            .unwrap();
        let err = tracker
            .apply(vec![step("a", PlanStepState::Pending)])
            .expect_err("completed → pending should be rejected");
        assert!(err.contains("forward-only"), "{err}");
        // Neither state nor version changes (two valid submissions → version=2)
        assert_eq!(tracker.version(), 2);
        assert_eq!(tracker.plan().state_of("a"), Some(PlanStepState::Completed));
    }

    #[test]
    fn apply_rejects_two_in_progress_and_empty_plan() {
        let tracker = PlanTracker::new();
        let err = tracker
            .apply(vec![
                step("a", PlanStepState::InProgress),
                step("b", PlanStepState::InProgress),
            ])
            .expect_err("two in_progress steps should be rejected");
        assert!(err.contains("in_progress"), "{err}");

        assert!(
            tracker.apply(vec![]).is_err(),
            "empty plan should be rejected"
        );
        assert_eq!(
            tracker.version(),
            0,
            "failed submission must not bump the version"
        );
    }

    #[test]
    fn apply_rejects_new_step_created_as_completed_and_duplicate_ids() {
        let tracker = PlanTracker::new();
        assert!(tracker
            .apply(vec![step("a", PlanStepState::Completed)])
            .is_err());
        assert!(tracker
            .apply(vec![
                step("a", PlanStepState::Pending),
                step("a", PlanStepState::Pending)
            ])
            .is_err());
    }

    #[test]
    fn apply_allows_failed_retry_and_keeps_position() {
        let tracker = PlanTracker::new();
        tracker
            .apply(vec![
                step("a", PlanStepState::InProgress),
                step("b", PlanStepState::Pending),
            ])
            .unwrap();
        tracker
            .apply(vec![
                step("a", PlanStepState::Failed),
                step("b", PlanStepState::Pending),
            ])
            .unwrap();
        // Retry after failure
        tracker
            .apply(vec![
                step("a", PlanStepState::InProgress),
                step("b", PlanStepState::Pending),
            ])
            .unwrap();
        let plan = tracker.plan();
        assert_eq!(
            plan.steps[0].id, "a",
            "position is pinned by first occurrence"
        );
        assert_eq!(plan.state_of("a"), Some(PlanStepState::InProgress));
    }

    #[tokio::test]
    async fn tool_rejects_unknown_state_and_returns_model_recoverable_error() {
        let tool = UpdatePlanTool::new(Arc::new(PlanTracker::new()));
        let ctx = ToolContext {
            project_root: None,
            bridge: Arc::new(astra_permission::AutoBridge(Decision::Allow)),
            cancelled: tokio_util::sync::CancellationToken::new(),
            deadline: None,
            run_id: None,
            tool_call_id: None,
        };
        use astra_permission::Decision;

        let ok = tool
            .call(
                json!({"steps": [{"id": "a", "title": "A", "state": "in_progress"}]}),
                &ctx,
            )
            .await
            .expect("valid submission should succeed");
        assert!(ok.content.contains("Plan updated"));

        let err = tool
            .call(
                json!({"steps": [{"id": "a", "title": "A", "state": "done"}]}),
                &ctx,
            )
            .await
            .expect_err("unknown state should error");
        match err {
            Error::Tool { tool, .. } => assert_eq!(tool, "update_plan"),
            other => panic!("expected a tool error, got: {other:?}"),
        }
    }
}
