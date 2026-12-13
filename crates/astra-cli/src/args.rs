use std::path::PathBuf;

use clap::{Parser, Subcommand, ValueEnum};

#[derive(Debug, Clone, Parser)]
#[command(name = "astra", version, about = "Astra terminal host")]
pub struct Args {
    #[arg(long, global = true)]
    pub config: Option<PathBuf>,
    #[arg(long, global = true)]
    pub workspace: Option<PathBuf>,
    #[arg(long, global = true, value_enum)]
    pub thinking: Option<Thinking>,
    #[arg(long, global = true, value_parser = nonempty)]
    pub thinking_effort: Option<String>,
    #[arg(long, global = true, default_value = "10", value_parser = clap::value_parser!(u64).range(1..))]
    pub drain_timeout: u64,
    #[command(subcommand)]
    pub command: Command,
}

#[derive(Debug, Clone, Copy, ValueEnum)]
pub enum Thinking {
    On,
    Off,
}

#[derive(Debug, Clone, Subcommand)]
pub enum Command {
    Run {
        #[arg(value_parser = nonempty)]
        prompt: String,
    },
    Chat {
        #[arg(long, value_parser = nonempty)]
        thread: Option<String>,
    },
    /// Checkpoint operations on a persisted thread.
    Checkpoint {
        #[arg(long, value_parser = nonempty)]
        thread: String,
        #[command(subcommand)]
        op: CheckpointOp,
    },
}

#[derive(Debug, Clone, Subcommand)]
pub enum CheckpointOp {
    /// List visible checkpoints of the thread (created_at ascending).
    List,
    /// Mark the current conversation state as a manual checkpoint.
    Create,
    /// Rewind the conversation (and workspace snapshot, if configured).
    Restore {
        #[arg(value_parser = nonempty)]
        checkpoint_id: String,
    },
}

fn nonempty(value: &str) -> Result<String, String> {
    if value.trim().is_empty() {
        Err(super::texts::EMPTY_ARGUMENT.into())
    } else {
        Ok(value.to_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_global_options_and_resume() {
        let args = Args::try_parse_from([
            "astra",
            "chat",
            "--thread",
            "abc",
            "--workspace",
            ".",
            "--thinking",
            "off",
        ])
        .unwrap();
        assert!(matches!(args.command, Command::Chat { thread: Some(id) } if id == "abc"));
        assert!(matches!(args.thinking, Some(Thinking::Off)));
    }

    #[test]
    fn rejects_invalid_arguments() {
        for args in [
            vec!["astra", "run"],
            vec!["astra", "run", "  "],
            vec!["astra", "chat", "--thread", ""],
            vec!["astra", "run", "ok", "--thread", "id"],
            vec!["astra", "run", "ok", "--drain-timeout", "0"],
            vec!["astra", "run", "ok", "--thinking", "auto"],
        ] {
            assert!(Args::try_parse_from(args).is_err());
        }
    }

    #[test]
    fn accepts_dash_prompt_after_separator() {
        let args = Args::try_parse_from(["astra", "run", "--", "--hello"]).unwrap();
        assert!(matches!(args.command, Command::Run { prompt } if prompt == "--hello"));
    }

    #[test]
    fn parses_checkpoint_subcommands() {
        let args = Args::try_parse_from(["astra", "checkpoint", "--thread", "t1", "list"]).unwrap();
        assert!(matches!(
            args.command,
            Command::Checkpoint { thread, op: CheckpointOp::List } if thread == "t1"
        ));
        let args = Args::try_parse_from([
            "astra",
            "--workspace",
            ".",
            "checkpoint",
            "--thread",
            "t1",
            "create",
        ])
        .unwrap();
        assert!(matches!(
            args.command,
            Command::Checkpoint {
                op: CheckpointOp::Create,
                ..
            }
        ));
        let args =
            Args::try_parse_from(["astra", "checkpoint", "--thread", "t1", "restore", "ckpt_1"])
                .unwrap();
        assert!(matches!(
            args.command,
            Command::Checkpoint {
                op: CheckpointOp::Restore { checkpoint_id },
                ..
            } if checkpoint_id == "ckpt_1"
        ));
    }

    #[test]
    fn rejects_checkpoint_without_thread_or_with_empty_id() {
        for args in [
            vec!["astra", "checkpoint", "list"],
            vec!["astra", "checkpoint", "--thread", " ", "list"],
            vec!["astra", "checkpoint", "--thread", "t1", "restore", ""],
            vec!["astra", "checkpoint", "--thread", "t1"],
        ] {
            assert!(Args::try_parse_from(args).is_err());
        }
    }
}
