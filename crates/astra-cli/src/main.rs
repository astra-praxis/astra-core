mod args;
mod checkpoints;
mod host;
mod output;
mod terminal;
mod texts;

#[cfg(test)]
mod tests;

use std::{
    io::{self, Write},
    process::ExitCode,
    sync::Arc,
    time::Duration,
};

use anyhow::{Context, Result};
use clap::Parser;

use args::{Args, Command};
use output::Outcome;
use terminal::Terminal;

#[tokio::main]
async fn main() -> ExitCode {
    let args = Args::parse();
    match execute(args).await {
        Ok(code) => ExitCode::from(code),
        Err(error) => {
            let _ = writeln!(
                io::stderr(),
                "{}: {}",
                texts::FAILED,
                texts::safe(&format!("{error:#}"))
            );
            ExitCode::FAILURE
        }
    }
}

async fn execute(args: Args) -> Result<u8> {
    let config = host::load_config(&args)?;
    let level = match config.logging.level {
        astra_config::LoggingLevel::Error => tracing_subscriber::filter::LevelFilter::ERROR,
        astra_config::LoggingLevel::Warn => tracing_subscriber::filter::LevelFilter::WARN,
        astra_config::LoggingLevel::Info => tracing_subscriber::filter::LevelFilter::INFO,
        astra_config::LoggingLevel::Debug => tracing_subscriber::filter::LevelFilter::DEBUG,
        astra_config::LoggingLevel::Trace => tracing_subscriber::filter::LevelFilter::TRACE,
    };
    tracing_subscriber::fmt()
        .with_writer(io::stderr)
        .with_ansi(false)
        .with_max_level(level)
        .try_init()
        .map_err(|e| anyhow::anyhow!(e))?;
    if config.model.is_none() {
        anyhow::bail!(texts::MISSING_MODEL);
    }
    let assembly = astra_config::assemble(&config).await?;
    let backend = assembly.backend.clone().context(texts::MISSING_MODEL)?;
    let terminal = Arc::new(Terminal::new());
    let thread = host::build_thread(assembly.clone(), &args, terminal.clone(), backend).await?;
    let (mut out, mut err) = (io::stdout(), io::stderr());
    if let Some(id) = thread.thread_id() {
        writeln!(err, "{}: {}", texts::THREAD_LABEL, texts::safe(id))?;
    }
    let timeout = Duration::from_secs(args.drain_timeout);
    // Run/Checkpoint fall through to the shared drain; Chat returns early so
    // every exit path passes through `finish`.
    let exit: Result<u8> = match &args.command {
        Command::Run { prompt } => {
            let outcome = output::turn(
                &thread,
                prompt.clone(),
                &mut out,
                &mut err,
                tokio::signal::ctrl_c(),
                timeout,
            )
            .await?;
            Ok(exit_code(outcome))
        }
        Command::Checkpoint { thread, op } => {
            checkpoints::execute(assembly.clone(), &args, thread, op, &mut out, &mut err).await?;
            Ok(0)
        }
        Command::Chat { .. } => loop {
            let line = tokio::select! {
                biased;
                signal = tokio::signal::ctrl_c() => { signal?; return finish(assembly, 130).await; }
                line = terminal.line(texts::CHAT_PROMPT.into()) => line?,
            };
            let Some(line) = line else {
                return finish(assembly, 0).await;
            };
            if line.trim() == "/exit" {
                return finish(assembly, 0).await;
            }
            if line.trim().is_empty() {
                continue;
            }
            let outcome = output::turn(
                &thread,
                line,
                &mut out,
                &mut err,
                tokio::signal::ctrl_c(),
                timeout,
            )
            .await?;
            if outcome != Outcome::Completed {
                return finish(assembly, exit_code(outcome)).await;
            }
        },
    };
    finish(assembly, exit?).await
}

/// Bounded drain of MCP server subprocesses before process exit;
/// dropping without it is best-effort (children see stdin EOF). Never masks
/// the command's exit code.
async fn finish(assembly: astra_config::Assembly, code: u8) -> Result<u8> {
    if let Some(mcp) = &assembly.mcp {
        mcp.manager.clone().shutdown_all().await;
    }
    Ok(code)
}

fn exit_code(outcome: Outcome) -> u8 {
    match outcome {
        Outcome::Completed => 0,
        Outcome::Failed => 1,
        Outcome::Cancelled => 130,
    }
}
