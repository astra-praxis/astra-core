//! LocalBackend: in-process fake backend.
//!
//! Execution = a tokio sleep followed by a shared-state transition to
//! `Completed`. Exists to exercise the full manager lifecycle in tests and
//! to give hosts a deterministic backend before Shell/MCP land. The sleep
//! duration and result text come from the `Internal` source name:
//! `sleep::<ms>:<result-text>` (e.g. `sleep_50:hello`).

use crate::backend::TaskBackend;
use crate::task::{Task, TaskHandle, TaskResult, TaskStatus};
use astra_error::{Error, Result};
use async_trait::async_trait;
use std::sync::Arc;
use std::time::Duration;
use tokio::sync::Mutex;

/// Shared execution state one local task drives.
struct LocalState {
    status: Mutex<TaskStatus>,
    result: Mutex<Option<TaskResult>>,
}

pub struct LocalBackend {
    /// Per-task state keyed by the external id minted in `start`.
    state: Mutex<std::collections::HashMap<String, Arc<LocalState>>>,
}

impl Default for LocalBackend {
    fn default() -> Self {
        Self {
            state: Mutex::new(std::collections::HashMap::new()),
        }
    }
}

impl LocalBackend {
    fn parse_spec(name: &str) -> Result<(Duration, String)> {
        let rest = name.strip_prefix("sleep_").ok_or_else(|| {
            Error::Other(format!(
                "local backend: spec must be sleep_<ms>:<text>, got '{name}'"
            ))
        })?;
        let (ms, text) = rest.split_once(':').ok_or_else(|| {
            Error::Other(format!(
                "local backend: missing result segment (sleep_<ms>:<text>), got '{name}'"
            ))
        })?;
        let ms: u64 = ms.parse().map_err(|e| {
            Error::Other(format!("local backend: invalid milliseconds '{ms}': {e}"))
        })?;
        Ok((Duration::from_millis(ms), text.to_string()))
    }
}

#[async_trait]
impl TaskBackend for LocalBackend {
    fn kind(&self) -> &'static str {
        "internal"
    }

    async fn start(&self, task: &Task) -> Result<TaskHandle> {
        let name = match &task.source {
            crate::task::TaskSource::Internal { name } => name.clone(),
            other => {
                return Err(Error::Other(format!(
                    "local backend: unsupported source {other:?} (Internal only)"
                )))
            }
        };
        let (duration, text) = Self::parse_spec(&name)?;

        let state = Arc::new(LocalState {
            status: Mutex::new(TaskStatus::Running),
            result: Mutex::new(None),
        });
        let external_id = format!("local_{}", task.id.0);
        self.state
            .lock()
            .await
            .insert(external_id.clone(), Arc::clone(&state));

        // Failure injection for tests: `sleep_<ms>:fail:<text>` lands Failed.
        let (fail, text) = match text.strip_prefix("fail:") {
            Some(real) => (true, real.to_string()),
            None => (false, text),
        };

        // Detached worker: runs to completion independently; completion is
        // observed via `status`, never via JoinHandle. A cancel that lands
        // first sets `Cancelled`, and the worker below refuses to overwrite
        // non-`Running` statuses (terminal states are absorbing).
        let worker_state = Arc::clone(&state);
        tokio::spawn(async move {
            tokio::time::sleep(duration).await;
            let mut st = worker_state.status.lock().await;
            if *st == TaskStatus::Running {
                *st = if fail {
                    TaskStatus::Failed
                } else {
                    TaskStatus::Completed
                };
                *worker_state.result.lock().await = Some(if fail {
                    TaskResult::failed(text)
                } else {
                    TaskResult::ok(text)
                });
            }
        });

        Ok(TaskHandle {
            kind: self.kind().to_string(),
            external_id,
        })
    }

    async fn status(&self, handle: &TaskHandle) -> Result<TaskStatus> {
        let state = self
            .state
            .lock()
            .await
            .get(&handle.external_id)
            .cloned()
            .ok_or_else(|| Error::NotFound(format!("local task {}", handle.external_id)))?;
        let st = *state.status.lock().await;
        Ok(st)
    }

    async fn result(&self, handle: &TaskHandle) -> Result<TaskResult> {
        let state = self
            .state
            .lock()
            .await
            .get(&handle.external_id)
            .cloned()
            .ok_or_else(|| Error::NotFound(format!("local task {}", handle.external_id)))?;
        let found = state.result.lock().await.clone();
        found.ok_or_else(|| Error::Other("local backend: result not ready yet".into()))
    }

    async fn cancel(&self, handle: &TaskHandle) -> Result<()> {
        let state = self
            .state
            .lock()
            .await
            .get(&handle.external_id)
            .cloned()
            .ok_or_else(|| Error::NotFound(format!("local task {}", handle.external_id)))?;
        let mut st = state.status.lock().await;
        *st = TaskStatus::Cancelled;
        Ok(())
    }
}
