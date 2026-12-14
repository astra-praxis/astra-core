//! Whole-process-tree termination (P0-3).
//!
//! A background task (`npm run dev` → node → vite → esbuild) is a tree, not a
//! single process. Terminating only the direct child leaves orphans holding
//! ports and file locks.
//!
//! - **Unix**: callers spawn the shell with `process_group(0)`, making it the
//!   group leader; [`ProcessGroup::kill`] signals `-pgid` with `SIGKILL`,
//!   which reaches every descendant in the group.
//! - **Windows**: the child is assigned to a Job Object right after spawn and
//!   [`ProcessGroup::kill`] calls `TerminateJobObject`, which kills the whole
//!   tree — including grandchildren a direct-child `kill()` would miss.
//!   Background groups are created with `JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE`,
//!   so leftovers are also cleaned up when Astra exits (the OS closes the
//!   handle) or the task entry is evicted.
//!
//! Known Windows limitation: `AssignProcessToJobObject` fails when the host
//! process is inside a job that forbids breakaway (some CI runners). `attach`
//! then returns `None` and callers fall back to killing the direct child.

use std::sync::atomic::{AtomicUsize, Ordering};

/// A handle to a spawned process tree. `Drop` releases OS resources.
pub struct ProcessGroup {
    inner: Inner,
    /// Windows: terminate the tree when the handle closes (background tasks).
    #[cfg(windows)]
    kill_on_close: bool,
}

struct Inner {
    /// Job Object handle (windows, as `usize`) or process-group id (unix).
    handle: AtomicUsize,
}

// The stored handle is only used through Win32/Kernel APIs that accept it on
// any thread; nothing here mutates Rust memory.
#[cfg(windows)]
unsafe impl Send for Inner {}
#[cfg(windows)]
unsafe impl Sync for Inner {}

impl ProcessGroup {
    /// Attach to a child that leads its own process group (unix) / will be
    /// assigned to a job (windows). Survivors are left alone on drop.
    pub fn attach(child: &tokio::process::Child) -> Option<Self> {
        #[cfg(windows)]
        {
            let handle = child.raw_handle()?;
            Self::attach_raw(handle, false)
        }
        #[cfg(unix)]
        {
            let pid = child.id()?;
            Some(Self::unix_group(pid))
        }
    }

    /// Like [`attach`](Self::attach) but, on Windows, also terminates any
    /// surviving descendants when this handle is dropped (`KILL_ON_JOB_CLOSE`).
    /// Use for background tasks, where orphaned grandchildren are the bug.
    pub fn attach_owned(child: &tokio::process::Child) -> Option<Self> {
        #[cfg(windows)]
        {
            let handle = child.raw_handle()?;
            Self::attach_raw(handle, true)
        }
        #[cfg(unix)]
        {
            // Unix has no kill-on-drop group semantics; drop is a no-op.
            Self::attach(child)
        }
    }

    /// Attach to a `std::process::Child` (the Tauri host's `run_command`).
    /// Unix callers must have spawned it with `process_group(0)`.
    pub fn attach_std(child: &std::process::Child) -> Option<Self> {
        #[cfg(windows)]
        {
            use std::os::windows::io::AsRawHandle;
            let handle = child.as_raw_handle();
            Self::attach_raw(handle, false)
        }
        #[cfg(unix)]
        {
            Some(Self::unix_group(child.id()))
        }
    }

    #[cfg(unix)]
    fn unix_group(pid: u32) -> Self {
        Self {
            inner: Inner {
                handle: AtomicUsize::new(pid as usize),
            },
        }
    }

    /// Terminate every process in the tree. Best-effort and idempotent.
    pub fn kill(&self) {
        #[cfg(unix)]
        {
            let pgid = self.inner.handle.load(Ordering::Relaxed) as i32;
            if pgid > 0 {
                // Negative pid targets the process group. SIGKILL matches the
                // previous `/bin/kill -9 -<pid>` behavior without a subprocess.
                unsafe {
                    libc::kill(-pgid, libc::SIGKILL);
                }
            }
        }
        #[cfg(windows)]
        {
            let job = self.inner.handle.load(Ordering::Relaxed);
            if job != 0 {
                unsafe {
                    windows_sys::Win32::System::JobObjects::TerminateJobObject(
                        job as windows_sys::Win32::Foundation::HANDLE,
                        1,
                    );
                }
            }
        }
    }

    #[cfg(windows)]
    fn attach_raw(handle: std::os::windows::io::RawHandle, kill_on_close: bool) -> Option<Self> {
        use windows_sys::Win32::Foundation::CloseHandle;
        use windows_sys::Win32::System::JobObjects::{
            AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
            SetInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
            JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
        };

        unsafe {
            let job = CreateJobObjectW(std::ptr::null(), std::ptr::null());
            if job.is_null() {
                tracing::warn!("ProcessGroup: CreateJobObjectW failed; direct-child kill only");
                return None;
            }
            let mut info: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = std::mem::zeroed();
            if kill_on_close {
                info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
            }
            let ok = SetInformationJobObject(
                job,
                JobObjectExtendedLimitInformation,
                &info as *const _ as *const core::ffi::c_void,
                std::mem::size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
            );
            if ok == 0 {
                tracing::warn!(
                    "ProcessGroup: SetInformationJobObject failed; direct-child kill only"
                );
                CloseHandle(job);
                return None;
            }
            let assigned = AssignProcessToJobObject(job, handle as _);
            if assigned == 0 {
                // Nested-job restriction (pre-Win8 or restrictive parent job).
                tracing::warn!(
                    "ProcessGroup: AssignProcessToJobObject failed (nested job?); direct-child kill only"
                );
                CloseHandle(job);
                return None;
            }
            Some(Self {
                inner: Inner {
                    handle: AtomicUsize::new(job as usize),
                },
                kill_on_close,
            })
        }
    }
}

#[cfg(windows)]
impl Drop for ProcessGroup {
    fn drop(&mut self) {
        let job = self.inner.handle.load(Ordering::Relaxed);
        if job != 0 {
            unsafe {
                // With KILL_ON_JOB_CLOSE this also terminates surviving
                // descendants of a background task.
                windows_sys::Win32::Foundation::CloseHandle(
                    job as windows_sys::Win32::Foundation::HANDLE,
                );
            }
        }
        let _ = self.kill_on_close;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(unix)]
    #[tokio::test]
    async fn kills_grandchildren_on_unix() {
        use std::process::Stdio;
        let mut cmd = tokio::process::Command::new("sh");
        cmd.args(["-c", "sh -c 'sleep 30' & wait"])
            .process_group(0)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        let mut child = cmd.spawn().expect("spawn sh");
        let group = ProcessGroup::attach(&child).expect("unix group");
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
        group.kill();
        let status = tokio::time::timeout(std::time::Duration::from_secs(5), child.wait())
            .await
            .expect("shell exits after group kill")
            .expect("wait");
        assert!(!status.success(), "killed by signal");
    }
}
