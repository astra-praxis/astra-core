//! ShellTaskBackend: bridges astra-task's `TaskBackend` onto the host-shared
//! [`ProcessManager`].
//!
//! Semantics collected from shell_background:
//! - start = `ProcessManager::spawn` in the backend's fixed project root
//!   (workspace root, injected at host assembly time — a task carries no cwd);
//! - status: exit code 0 → `Completed`, non-zero / signal-killed → `Failed`;
//! - result = the task's retained (tail-capped) log, bounded again by
//!   `TaskResult` (D4);
//! - cancel = process-group kill; the TaskManager applies `Cancelled` itself.
//!
//! The backend stays stateless: the ProcessManager owns the
//! process, the TaskManager owns the task record. Sharing one
//! `Arc<ProcessManager>` between this backend and the shell_background tools
//! means tool-spawned and task-spawned processes live in one supervised pool
//! with one bound (`MAX_TASKS` → bounded failure, D7).

use crate::shell_background::{ProcessExit, ProcessManager};
use astra_error::{Error, Result};
use astra_task::task::{Task, TaskHandle, TaskResult, TaskStatus};
use astra_task::TaskBackend;
use async_trait::async_trait;
use std::path::PathBuf;
use std::sync::Arc;

pub struct ShellTaskBackend {
    root: PathBuf,
    manager: Arc<ProcessManager>,
}

impl ShellTaskBackend {
    /// Backend over the host's shared process pool, rooted at `root`.
    pub fn new(root: PathBuf, manager: Arc<ProcessManager>) -> Self {
        Self { root, manager }
    }

    fn parse_id(&self, handle: &TaskHandle) -> Result<u64> {
        handle.external_id.parse::<u64>().map_err(|_| {
            Error::tool(
                "shell_task",
                format!("invalid handle {}", handle.external_id),
            )
        })
    }
}

#[async_trait]
impl TaskBackend for ShellTaskBackend {
    fn kind(&self) -> &'static str {
        "shell"
    }

    async fn start(&self, task: &Task) -> Result<TaskHandle> {
        let command = match &task.source {
            astra_task::task::TaskSource::Shell { command } => command.clone(),
            other => {
                return Err(Error::tool(
                    "shell_task",
                    format!("unsupported task source {other:?} (only Shell is accepted)"),
                ))
            }
        };
        let id = self.manager.spawn(&command, &self.root)?;
        Ok(TaskHandle {
            kind: self.kind().to_string(),
            external_id: id.to_string(),
        })
    }

    async fn status(&self, handle: &TaskHandle) -> Result<TaskStatus> {
        let id = self.parse_id(handle)?;
        match self
            .manager
            .exit_status(id)
            .ok_or_else(|| Error::NotFound(format!("shell task {id}")))?
        {
            ProcessExit::Running => Ok(TaskStatus::Running),
            ProcessExit::Exited(Some(0)) => Ok(TaskStatus::Completed),
            // Non-zero exit, signal kill, or unknown exit state: the run
            // ended abnormally. (A manager-initiated cancel lands `Cancelled`
            // before the backend is polled again — terminal states absorb.)
            ProcessExit::Exited(_) => Ok(TaskStatus::Failed),
        }
    }

    async fn result(&self, handle: &TaskHandle) -> Result<TaskResult> {
        let id = self.parse_id(handle)?;
        let text = self
            .manager
            .full_log(id)
            .ok_or_else(|| Error::NotFound(format!("shell task {id}")))?;
        let ok = matches!(
            self.manager.exit_status(id),
            Some(ProcessExit::Exited(Some(0)))
        );
        if ok {
            Ok(TaskResult::ok(text))
        } else {
            Ok(TaskResult::failed(if text.is_empty() {
                format!("shell task {id} exited with a non-zero status (no output)")
            } else {
                text
            }))
        }
    }

    async fn cancel(&self, handle: &TaskHandle) -> Result<()> {
        let id = self.parse_id(handle)?;
        if self.manager.kill(id) {
            Ok(())
        } else {
            Err(Error::NotFound(format!("shell task {id}")))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use astra_task::task::{TaskId, TaskSource};
    use std::time::Duration;

    fn shell_task(id: &str, command: &str) -> Task {
        Task {
            id: TaskId(id.into()),
            run_id: "run_test".into(),
            source: TaskSource::Shell {
                command: command.into(),
            },
            status: TaskStatus::Created,
            created_at_ms: 0,
            updated_at_ms: 0,
            scope: None,
        }
    }

    fn backend() -> ShellTaskBackend {
        ShellTaskBackend::new(std::env::temp_dir(), Arc::new(ProcessManager::new()))
    }

    async fn wait_terminal(backend: &ShellTaskBackend, handle: &TaskHandle) -> TaskStatus {
        for _ in 0..200 {
            match backend.status(handle).await.expect("status") {
                TaskStatus::Running => {
                    tokio::time::sleep(Duration::from_millis(25)).await;
                }
                terminal => return terminal,
            }
        }
        panic!("task did not reach terminal state in time");
    }

    #[tokio::test]
    async fn successful_command_completes_with_log() {
        let backend = backend();
        let handle = backend
            .start(&shell_task("task_1", "echo shell-task-ok"))
            .await
            .expect("start");
        assert_eq!(handle.kind, "shell");

        assert_eq!(
            wait_terminal(&backend, &handle).await,
            TaskStatus::Completed
        );
        let r = backend.result(&handle).await.expect("result");
        assert!(r.ok);
        assert!(r.text.contains("shell-task-ok"), "log: {}", r.text);
    }

    #[tokio::test]
    async fn failing_command_lands_failed_with_output() {
        let backend = backend();
        // cmd 里 `;` 不是命令分隔符，用 `&&` + `exit /b`
        let command = if cfg!(windows) {
            "echo bad-news >&2 && exit /b 3"
        } else {
            "echo bad-news >&2; exit 3"
        };
        let handle = backend
            .start(&shell_task("task_1", command))
            .await
            .expect("start");
        assert_eq!(wait_terminal(&backend, &handle).await, TaskStatus::Failed);
        let r = backend.result(&handle).await.expect("result");
        assert!(!r.ok);
        assert!(r.text.contains("bad-news"), "log: {}", r.text);
    }

    #[tokio::test]
    async fn cancel_kills_a_long_running_process() {
        let backend = backend();
        let handle = backend
            .start(&shell_task("task_1", "sleep 30"))
            .await
            .expect("start");
        assert_eq!(
            backend.status(&handle).await.expect("status"),
            TaskStatus::Running
        );
        backend.cancel(&handle).await.expect("cancel");
        // The kill is SIGKILL on the group; the reaper records the exit soon.
        let st = wait_terminal(&backend, &handle).await;
        assert_ne!(st, TaskStatus::Running, "process must be dead after cancel");
    }

    #[tokio::test]
    async fn non_shell_source_is_rejected() {
        let backend = backend();
        let err = backend
            .start(&shell_task_with_source(TaskSource::Internal {
                name: "sleep_1:x".into(),
            }))
            .await
            .expect_err("must reject");
        assert!(err.to_string().contains("only Shell is accepted"));
    }

    #[tokio::test]
    async fn unknown_handle_is_not_found() {
        let backend = backend();
        let handle = TaskHandle {
            kind: "shell".into(),
            external_id: "999".into(),
        };
        let err = backend
            .status(&handle)
            .await
            .expect_err("unknown id must fail");
        assert!(matches!(err, Error::NotFound(_)));
    }

    fn shell_task_with_source(source: TaskSource) -> Task {
        Task {
            id: TaskId("task_x".into()),
            run_id: "run_test".into(),
            source,
            status: TaskStatus::Created,
            created_at_ms: 0,
            updated_at_ms: 0,
            scope: None,
        }
    }

    /// Full chain through the real TaskManager: start → poll
    /// → terminal → bounded result, driven by the manager's transition table.
    #[tokio::test]
    async fn task_manager_drives_shell_backend_end_to_end() {
        use astra_task::manager::{StartRequest, TaskManager};

        let mgr = TaskManager::new(16, None).with_backend(Arc::new(backend()));
        let view = mgr
            .start(StartRequest {
                run_id: "run_1".into(),
                source: TaskSource::Shell {
                    command: "echo via-task-manager".into(),
                },
            })
            .await
            .expect("start");
        assert_eq!(view.status, TaskStatus::Running);

        let mut final_status = TaskStatus::Running;
        for _ in 0..200 {
            final_status = mgr.refresh(&view.id).await.expect("refresh");
            if final_status.is_terminal() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        assert_eq!(final_status, TaskStatus::Completed);

        let r = mgr.result(&view.id).await.expect("result");
        assert!(r.ok);
        assert!(r.text.contains("via-task-manager"), "log: {}", r.text);
    }
}
