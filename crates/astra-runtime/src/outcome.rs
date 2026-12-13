//! Run terminal outcome: the public, awaitable end-state of one Run.
//!
//! The event stream carries *process* (`RunCompleted` / `RunFailed` /
//! `RunCancelled`), while a closed stream alone never proved success. The
//! outcome is the authoritative terminal contract: every Run settles into
//! exactly one variant, written once, as the LAST action of its run task
//! (after event-stream close, history merge and write-through). Hosts must
//! judge success via `RunHandle::outcome`, never by inferring from the
//! event stream.
//!
//! Not serializable by design: this is an in-process handle value, not an
//! event (events live in `astra-events`).

use astra_error::Error;
use astra_model::ChatMessage;

/// Terminal state of one Run. Initial watch value is `None` (still running);
/// the terminal value is written exactly once.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum RunOutcome {
    /// All turns finished. `final_message` is the last assistant message of
    /// the Run (`None` when the Run produced no assistant message, e.g. a
    /// pre-cancelled or early-rejected Run that still reports success).
    Completed { final_message: Option<ChatMessage> },
    /// The Run was cancelled. Distinct from failure by contract: timeouts
    /// and budgets are [`RunOutcome::BudgetExceeded`], errors are
    /// [`RunOutcome::Failed`].
    Cancelled { reason: CancelReason },
    /// A budget / deadline / limit was exhausted — a bounded stop ("task
    /// incomplete"), not a failure. The retry posture differs from
    /// [`RunOutcome::Failed`]: raise the budget or split the task.
    BudgetExceeded { limit: BudgetLimit },
    /// The Run failed: model / tool / permission / storage errors. Inspect
    /// `error` for the specific cause (`Error::Cancelled` never appears here;
    /// it is reported as [`RunOutcome::Cancelled`]).
    Failed { error: Error },
}

/// Why a Run was cancelled. Only causes that exist today are modeled
/// (YAGNI); `#[non_exhaustive]` leaves room for future ones (e.g. shutdown).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum CancelReason {
    /// Explicit host/user request: `Thread::cancel`, `RunHandle::cancel`,
    /// rewind, or `Thread::delete`.
    UserRequested,
    /// A newer Run was admitted on the same Thread (cancellation-first race
    /// rule: the new send cancels the in-flight Run).
    SupersededByNewRun,
}

/// Which budget boundary stopped the Run. One-to-one with the budget-class
/// variants of `astra_error::Error` (enforced by the exhaustive match in
/// `classify_terminal`: a new budget-class Error variant fails to compile
/// until classified here).
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum BudgetLimit {
    /// Idle timeout between model/tool activity
    /// (`Error::BudgetExceeded`).
    IdleTimeout { budget_secs: u64 },
    /// Whole-Run wall-clock deadline (`Error::RunDeadlineExceeded`).
    RunDeadline { max_runtime_secs: u64 },
    /// Agent turn budget (`Error::MaxTurnsExceeded`).
    MaxTurns { max_turns: u32 },
    /// Tool-call budget (`Error::MaxToolCallsExceeded`).
    MaxToolCalls { max_tool_calls: u32 },
}

/// Maps the internal run tail result to the public terminal outcome.
///
/// The match over `Error` variants is deliberately **exhaustive without a
/// wildcard**: `Error` is a frozen flat enum (CORE_FREEZE — new scenarios
/// must add named variants), and any new variant must be consciously
/// classified here or compilation fails. This is the same drift-as-compile-
/// error discipline as the tool manifest policy tests.
pub(crate) fn classify_terminal(
    result: astra_error::Result<()>,
    final_message: Option<ChatMessage>,
) -> RunOutcome {
    match result {
        Ok(()) => RunOutcome::Completed { final_message },
        Err(error) => match error {
            Error::Cancelled => RunOutcome::Cancelled {
                reason: CancelReason::UserRequested,
            },
            Error::BudgetExceeded { budget_secs } => RunOutcome::BudgetExceeded {
                limit: BudgetLimit::IdleTimeout { budget_secs },
            },
            Error::RunDeadlineExceeded { max_runtime_secs } => RunOutcome::BudgetExceeded {
                limit: BudgetLimit::RunDeadline { max_runtime_secs },
            },
            Error::MaxTurnsExceeded { max_turns } => RunOutcome::BudgetExceeded {
                limit: BudgetLimit::MaxTurns { max_turns },
            },
            Error::MaxToolCallsExceeded { max_tool_calls } => RunOutcome::BudgetExceeded {
                limit: BudgetLimit::MaxToolCalls { max_tool_calls },
            },
            Error::Model(_)
            | Error::Tool { .. }
            | Error::PermissionDenied { .. }
            | Error::NotFound(_)
            | Error::Storage(_)
            | Error::Config(_)
            | Error::PathEscape(_)
            | Error::CompactionFailed(_)
            | Error::Other(_) => RunOutcome::Failed { error },
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn classify_err(error: Error) -> RunOutcome {
        classify_terminal(Err(error), None)
    }

    /// Every Error variant must map to exactly the intended terminal kind.
    /// Adding an Error variant breaks compilation of `classify_terminal`
    /// (no wildcard), and this table locks the classification of each one.
    #[test]
    fn error_to_outcome_mapping_is_exhaustive_and_correct() {
        // Budget class → BudgetExceeded with the matching limit.
        assert!(matches!(
            classify_err(Error::BudgetExceeded { budget_secs: 30 }),
            RunOutcome::BudgetExceeded {
                limit: BudgetLimit::IdleTimeout { budget_secs: 30 }
            }
        ));
        assert!(matches!(
            classify_err(Error::RunDeadlineExceeded {
                max_runtime_secs: 600
            }),
            RunOutcome::BudgetExceeded {
                limit: BudgetLimit::RunDeadline {
                    max_runtime_secs: 600
                }
            }
        ));
        assert!(matches!(
            classify_err(Error::MaxTurnsExceeded { max_turns: 25 }),
            RunOutcome::BudgetExceeded {
                limit: BudgetLimit::MaxTurns { max_turns: 25 }
            }
        ));
        assert!(matches!(
            classify_err(Error::MaxToolCallsExceeded { max_tool_calls: 10 }),
            RunOutcome::BudgetExceeded {
                limit: BudgetLimit::MaxToolCalls { max_tool_calls: 10 }
            }
        ));

        // Cancellation is never Failed.
        assert!(matches!(
            classify_err(Error::Cancelled),
            RunOutcome::Cancelled {
                reason: CancelReason::UserRequested
            }
        ));

        // Everything else → Failed, error preserved intact.
        let failures = vec![
            Error::Model("m".into()),
            Error::tool("echo", "t"),
            Error::PermissionDenied {
                message: "p".into(),
            },
            Error::NotFound("n".into()),
            Error::Storage("s".into()),
            Error::Config("c".into()),
            Error::PathEscape("pe".into()),
            Error::CompactionFailed("cf".into()),
            Error::Other("o".into()),
        ];
        for error in failures {
            assert!(
                matches!(&classify_err(error), RunOutcome::Failed { .. }),
                "non-budget error must map to Failed"
            );
        }
    }

    /// Success carries the final assistant message through untouched.
    #[test]
    fn completed_carries_final_message() {
        let reply = ChatMessage {
            role: astra_model::Role::Assistant,
            content: vec![astra_model::MessageContent::text("done")],
        };
        let outcome = classify_terminal(Ok(()), Some(reply.clone()));
        match outcome {
            RunOutcome::Completed { final_message } => {
                assert_eq!(
                    final_message.map(|m| m.role),
                    Some(astra_model::Role::Assistant)
                );
            }
            other => panic!("expected Completed, got {other:?}"),
        }
    }
}
