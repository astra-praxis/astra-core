//! Process launcher: [`command()`] resolves the program through
//! [`crate::resolver`] and builds a [`tokio::process::Command`] on the
//! result, repairing the child `PATH` so shebang re-resolution
//! (`#!/usr/bin/env node`) and child-side lookups work on GUI-launched
//! hosts. Unresolved names surface as [`ProcessError::NotFound`] with the
//! searched locations, not as a generic ENOENT.

use crate::error::ProcessError;
use crate::resolver::{child_path, resolve};

/// Spawn an external program by name (or absolute path). See
/// [`CommandBuilder`] for the builder surface.
pub fn command(program: impl Into<String>) -> CommandBuilder {
    CommandBuilder {
        program: program.into(),
        args: Vec::new(),
        envs: Vec::new(),
        env_clear: false,
        cwd: None,
    }
}

/// Builder for an external process spawn. The program is resolved lazily at
/// [`CommandBuilder::output`] / [`CommandBuilder::spawn`] time (resolution
/// can probe the user's shell, so it is async).
#[derive(Debug, Clone)]
pub struct CommandBuilder {
    program: String,
    args: Vec<std::ffi::OsString>,
    envs: Vec<(std::ffi::OsString, std::ffi::OsString)>,
    env_clear: bool,
    cwd: Option<std::path::PathBuf>,
}

impl CommandBuilder {
    pub fn arg(mut self, arg: impl AsRef<std::ffi::OsStr>) -> Self {
        self.args.push(arg.as_ref().to_owned());
        self
    }

    pub fn args<I, S>(mut self, args: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<std::ffi::OsStr>,
    {
        self.args
            .extend(args.into_iter().map(|a| a.as_ref().to_owned()));
        self
    }

    pub fn env(
        mut self,
        key: impl AsRef<std::ffi::OsStr>,
        value: impl AsRef<std::ffi::OsStr>,
    ) -> Self {
        self.envs
            .push((key.as_ref().to_owned(), value.as_ref().to_owned()));
        self
    }

    /// Clear the inherited environment before applying [`CommandBuilder::env`]
    /// entries (the child then only sees what is set explicitly).
    pub fn env_clear(mut self) -> Self {
        self.env_clear = true;
        self
    }

    pub fn current_dir(mut self, dir: impl AsRef<std::path::Path>) -> Self {
        self.cwd = Some(dir.as_ref().to_path_buf());
        self
    }

    /// Resolve + spawn + wait, returning the full output.
    pub async fn output(self) -> Result<std::process::Output, ProcessError> {
        let (mut cmd, program) = self.build().await?;
        cmd.output()
            .await
            .map_err(|source| map_spawn_error(&program, source))
    }

    /// Resolve + spawn without waiting.
    pub async fn spawn(self) -> Result<tokio::process::Child, ProcessError> {
        let (mut cmd, program) = self.build().await?;
        cmd.spawn()
            .map_err(|source| map_spawn_error(&program, source))
    }

    /// Resolve + spawn with piped stdout/stderr, `kill_on_drop(true)`, and an
    /// isolated process group / Job Object so timeout or cancellation can
    /// terminate the entire process tree.
    pub async fn spawn_piped_in_group(
        self,
    ) -> Result<(tokio::process::Child, Option<crate::ProcessGroup>), ProcessError> {
        let (mut cmd, program) = self.build().await?;
        cmd.kill_on_drop(true)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped());
        #[cfg(unix)]
        cmd.process_group(0);
        let child = cmd
            .spawn()
            .map_err(|source| map_spawn_error(&program, source))?;
        let group = crate::ProcessGroup::attach(&child);
        Ok((child, group))
    }

    async fn build(self) -> Result<(tokio::process::Command, String), ProcessError> {
        let resolved = resolve(&self.program).await;
        let mut cmd = tokio::process::Command::new(&resolved.program);
        cmd.args(&self.args);
        if self.env_clear {
            cmd.env_clear();
        }
        // Repaired child PATH: resolved bin dir leads (shebang re-resolution),
        // then the host PATH (or the fallback list when the host has none).
        cmd.env("PATH", child_path(resolved.path_prepend.as_deref()));
        for (key, value) in self.envs {
            cmd.env(key, value);
        }
        if let Some(cwd) = self.cwd {
            cmd.current_dir(cwd);
        }
        crate::hide_console_window(&mut cmd);
        Ok((cmd, resolved.program))
    }
}

/// Spawn-failure classification: when the resolution tiers all missed and a
/// bare name was kept as-is, an ENOENT means "not found anywhere" (not
/// "binary vanished"), so it becomes the structured `NotFound` with the
/// searched-scope summary.
fn map_spawn_error(program: &str, source: std::io::Error) -> ProcessError {
    if source.kind() == std::io::ErrorKind::NotFound && !program.contains('/') {
        ProcessError::NotFound {
            program: program.to_owned(),
            searched: "host PATH, common install locations and version-manager shims".to_owned(),
        }
    } else {
        ProcessError::Spawn {
            program: program.to_owned(),
            source,
        }
    }
}
