use std::{
    future::Future,
    io::{self, Write},
    time::Duration,
};

use anyhow::{bail, Result};
use astra_events::{Envelope, RunEvent};
use astra_runtime::thread::Thread;
use tokio::{sync::mpsc, time::Instant};

use crate::texts;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Outcome {
    Completed,
    Failed,
    Cancelled,
}

#[derive(Default)]
struct Renderer {
    has_text: bool,
    terminal: Option<Outcome>,
}

impl Renderer {
    fn event(
        &mut self,
        event: RunEvent,
        out: &mut impl Write,
        err: &mut impl Write,
    ) -> io::Result<()> {
        match event {
            RunEvent::MessageDelta { text } => {
                self.has_text |= !text.is_empty();
                out.write_all(text.as_bytes())?;
                out.flush()?;
            }
            RunEvent::RunCompleted { final_text } => {
                self.terminal = Some(Outcome::Completed);
                if !self.has_text && !final_text.is_empty() {
                    out.write_all(final_text.as_bytes())?;
                    self.has_text = true;
                }
            }
            RunEvent::RunFailed { error } => {
                self.terminal = Some(Outcome::Failed);
                writeln!(err, "{}: {}", texts::FAILED, texts::safe(&error))?;
            }
            RunEvent::RunCancelled => {
                self.terminal = Some(Outcome::Cancelled);
                writeln!(err, "{}", texts::CANCELLED)?;
            }
            RunEvent::StatusChanged { status } => writeln!(err, "{}: {status:?}", texts::PROGRESS)?,
            RunEvent::ToolCallStarted { tool_name, .. } => {
                writeln!(err, "{}: {}", texts::TOOL, texts::safe(&tool_name))?
            }
            RunEvent::ToolCallFailed {
                tool_name, error, ..
            } => writeln!(
                err,
                "{}: {}: {}",
                texts::FAILED,
                texts::safe(&tool_name),
                texts::safe(&error)
            )?,
            RunEvent::ToolCallCompleted { artifacts, .. } => {
                for artifact in artifacts {
                    writeln!(
                        err,
                        "{}: {}",
                        texts::ARTIFACT,
                        texts::safe(&artifact.location)
                    )?;
                }
            }
            RunEvent::CheckpointCreated {
                checkpoint_id,
                kind,
                thread_seq,
                ..
            } => writeln!(
                err,
                "{}: {} ({kind}, seq {thread_seq})",
                texts::CHECKPOINT_MARKED,
                texts::safe(&checkpoint_id)
            )?,
            RunEvent::CheckpointRestored { checkpoint_id, .. } => {
                writeln!(
                    err,
                    "{}: {}",
                    texts::CHECKPOINT_RESTORED,
                    texts::safe(&checkpoint_id)
                )?
            }
            RunEvent::CompactionCompleted => writeln!(err, "{}", texts::COMPACTION)?,
            RunEvent::UsageUpdated {
                input_tokens,
                output_tokens,
                total_tokens,
                max_tokens,
                cache_creation_input_tokens,
                cache_read_input_tokens,
            } => writeln!(
                err,
                "{}: in={input_tokens:?} out={output_tokens:?} total={total_tokens:?} max={max_tokens:?} cache_new={cache_creation_input_tokens:?} cache_read={cache_read_input_tokens:?}",
                texts::USAGE_LABEL
            )?,
            RunEvent::PlanUpdated { plan } => {
                let done = plan
                    .steps
                    .iter()
                    .filter(|step| matches!(step.state, astra_events::PlanStepState::Completed))
                    .count();
                writeln!(
                    err,
                    "{}: {}/{} {}",
                    texts::PLAN_LABEL,
                    done,
                    plan.steps.len(),
                    plan.steps
                        .iter()
                        .find(|step| !matches!(step.state, astra_events::PlanStepState::Completed))
                        .map_or_else(
                            || texts::PLAN_DONE.to_owned(),
                            |step| texts::safe(&step.title)
                        ),
                )?
            }
            _ => {}
        }
        Ok(())
    }
}

/// Consume the same receiver through close, including after terminal events.
/// Close is not a persistence acknowledgement in the current Thread API.
pub async fn turn(
    thread: &Thread,
    prompt: String,
    out: &mut impl Write,
    err: &mut impl Write,
    interrupt: impl Future<Output = io::Result<()>>,
    drain_timeout: Duration,
) -> Result<Outcome> {
    let (tx, rx) = mpsc::channel::<Envelope>(128);
    let handle = thread.try_send(prompt, tx)?;
    consume(rx, || handle.cancel(), out, err, interrupt, drain_timeout).await
}

async fn consume(
    mut rx: mpsc::Receiver<Envelope>,
    cancel: impl Fn(),
    out: &mut impl Write,
    err: &mut impl Write,
    interrupt: impl Future<Output = io::Result<()>>,
    drain_timeout: Duration,
) -> Result<Outcome> {
    let mut renderer = Renderer::default();
    let mut deadline = None;
    let mut interrupted = false;
    let mut output_error = None;
    tokio::pin!(interrupt);
    loop {
        tokio::select! {
            biased;
            signal = &mut interrupt, if deadline.is_none() => {
                cancel();
                interrupted = true;
                deadline = Some(Instant::now() + drain_timeout);
                if let Err(error) = signal { output_error = Some(error); }
                if let Err(error) = writeln!(err, "{}", texts::CANCEL_DRAIN) { output_error = Some(error); }
            }
            _ = async { if let Some(at) = deadline { tokio::time::sleep_until(at).await } }, if deadline.is_some() => {
                bail!(texts::DRAIN_TIMEOUT);
            }
            envelope = rx.recv() => {
                let Some(envelope) = envelope else { break; };
                if output_error.is_none() {
                    if let Err(error) = renderer.event(envelope.event, out, err) {
                        output_error = Some(error);
                        cancel();
                        deadline = Some(Instant::now() + drain_timeout);
                    }
                }
            }
        }
    }
    if let Some(error) = output_error {
        return Err(error.into());
    }
    if renderer.has_text {
        writeln!(out)?;
        out.flush()?;
    }
    if interrupted {
        return Ok(Outcome::Cancelled);
    }
    renderer
        .terminal
        .ok_or_else(|| anyhow::anyhow!(texts::MISSING_TERMINAL))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routes_output_and_never_duplicates_final_text() {
        let mut renderer = Renderer::default();
        let (mut out, mut err) = (Vec::new(), Vec::new());
        for event in [
            RunEvent::ThinkingDelta {
                text: "private".into(),
            },
            RunEvent::MessageDelta {
                text: "answer".into(),
            },
            RunEvent::RunCompleted {
                final_text: "answer".into(),
            },
            RunEvent::RunFailed {
                error: "failure".into(),
            },
        ] {
            renderer.event(event, &mut out, &mut err).unwrap();
        }
        assert_eq!(out, b"answer");
        assert!(String::from_utf8(err).unwrap().contains("failure"));
    }

    #[tokio::test]
    async fn drain_deadline_reports_failure_when_sender_stays_open() {
        let (_tx, rx) = mpsc::channel(1);
        let cancelled = std::cell::Cell::new(false);
        let error = consume(
            rx,
            || cancelled.set(true),
            &mut Vec::new(),
            &mut Vec::new(),
            async { Ok(()) },
            Duration::from_millis(10),
        )
        .await
        .unwrap_err();
        assert!(cancelled.get());
        assert_eq!(error.to_string(), texts::DRAIN_TIMEOUT);
    }

    #[tokio::test]
    async fn closed_stream_without_terminal_is_failure() {
        let (tx, rx) = mpsc::channel(1);
        drop(tx);
        assert!(consume(
            rx,
            || {},
            &mut Vec::new(),
            &mut Vec::new(),
            std::future::pending(),
            Duration::from_secs(1)
        )
        .await
        .is_err());
    }

    #[test]
    fn final_only_backend_has_output() {
        let mut out = Vec::new();
        Renderer::default()
            .event(
                RunEvent::RunCompleted {
                    final_text: "answer".into(),
                },
                &mut out,
                &mut Vec::new(),
            )
            .unwrap();
        assert_eq!(out, b"answer");
    }

    #[test]
    fn checkpoint_and_progress_events_route_to_stderr() {
        let mut renderer = Renderer::default();
        let (mut out, mut err) = (Vec::new(), Vec::new());
        for event in [
            RunEvent::CheckpointCreated {
                checkpoint_id: "ckpt_1".into(),
                thread_id: "thr_1".into(),
                kind: "manual".into(),
                thread_seq: 4,
            },
            RunEvent::CheckpointRestored {
                checkpoint_id: "ckpt_1".into(),
                thread_id: "thr_1".into(),
            },
            RunEvent::CompactionCompleted,
            RunEvent::UsageUpdated {
                input_tokens: Some(1),
                output_tokens: Some(2),
                total_tokens: Some(3),
                max_tokens: None,
                cache_creation_input_tokens: None,
                cache_read_input_tokens: None,
            },
            RunEvent::PlanUpdated {
                plan: astra_events::Plan {
                    steps: vec![astra_events::PlanStep {
                        id: "s1".into(),
                        title: "step".into(),
                        state: astra_events::PlanStepState::InProgress,
                    }],
                },
            },
        ] {
            renderer.event(event, &mut out, &mut err).unwrap();
        }
        assert!(out.is_empty());
        let err = String::from_utf8(err).unwrap();
        assert!(err.contains("Checkpoint created: ckpt_1 (manual, seq 4)"));
        assert!(err.contains("Checkpoint restored: ckpt_1"));
        assert!(err.contains("Context compacted"));
        assert!(err.contains("Usage"));
        assert!(err.contains("Plan: 0/1 step"));
    }
}
