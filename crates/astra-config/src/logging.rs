//! Logging wiring: `[logging]` config section
//! plus opt-in `init_tracing`.
//!
//! Boundary invariants:
//! - tracing = internal diagnostics stream; events (RunEvent) = business
//!   observation stream. Never double-write event content into logs.
//! - Zero-footprint: no init call → no log directory, no output at all.
//! - `init_tracing` is a convenience layer, never a requirement: hosts may
//!   install their own subscriber; repeated calls are warn + no-op.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};

use astra_error::{Error, Result};
use serde::Deserialize;
use tracing_subscriber::layer::{Layer as _, SubscriberExt};
use tracing_subscriber::util::SubscriberInitExt;

use crate::AstraConfig;

/// Log verbosity. Serializes as the
/// lowercase name; invalid strings fail at config parse time (fail-fast).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LoggingLevel {
    Error,
    Warn,
    #[default]
    Info,
    Debug,
    Trace,
}

impl LoggingLevel {
    fn level_filter(self) -> tracing_subscriber::filter::LevelFilter {
        match self {
            LoggingLevel::Error => tracing_subscriber::filter::LevelFilter::ERROR,
            LoggingLevel::Warn => tracing_subscriber::filter::LevelFilter::WARN,
            LoggingLevel::Info => tracing_subscriber::filter::LevelFilter::INFO,
            LoggingLevel::Debug => tracing_subscriber::filter::LevelFilter::DEBUG,
            LoggingLevel::Trace => tracing_subscriber::filter::LevelFilter::TRACE,
        }
    }
}

/// `[logging]` section. Absent section = defaults (info / `<astra_home>/logs`);
/// old config files without it keep parsing (serde default).
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LoggingSection {
    #[serde(default)]
    pub level: LoggingLevel,
    pub dir: Option<PathBuf>,
}

static TRACING_INITIALIZED: AtomicBool = AtomicBool::new(false);

/// Install the global tracing subscriber. Idempotent: repeat calls are warn + no-op; a
/// subscriber already installed by the host is never overridden.
pub fn init_tracing(config: &AstraConfig) -> Result<()> {
    if TRACING_INITIALIZED.swap(true, Ordering::SeqCst) {
        tracing::warn!("tracing already initialized; ignoring repeated init_tracing call");
        return Ok(());
    }
    let subscriber = build_subscriber(config)?;
    if subscriber.try_init().is_err() {
        tracing::warn!("global subscriber already set by host; init_tracing does not override");
    }
    Ok(())
}

/// Build (but do not install) the subscriber: stdout layer + daily rolling
/// file layer under `<log_dir>/astra.log.<date>`, both filtered to the
/// configured level. Creates the log directory lazily (zero-footprint until
/// called). Exposed for scoped-subscriber tests only.
pub(crate) fn build_subscriber(
    config: &AstraConfig,
) -> Result<impl tracing::Subscriber + Send + Sync> {
    let dir = config.resolved_log_dir();
    std::fs::create_dir_all(&dir).map_err(|e| {
        Error::Config(format!(
            "failed to create log directory {}: {e}",
            dir.display()
        ))
    })?;
    let filter = config.logging.level.level_filter();

    let file_appender = tracing_appender::rolling::daily(&dir, "astra.log");
    let stdout_layer = tracing_subscriber::fmt::layer()
        .with_writer(std::io::stdout)
        .with_ansi(false)
        .with_filter(filter);
    let file_layer = tracing_subscriber::fmt::layer()
        .with_writer(file_appender)
        .with_ansi(false)
        .with_filter(filter);

    Ok(tracing_subscriber::registry()
        .with(stdout_layer)
        .with(file_layer))
}

impl AstraConfig {
    /// Log directory (same path rules as `storage.path`): relative → join
    /// `astra_home`, absolute → as-is, default `<astra_home>/logs`.
    pub fn resolved_log_dir(&self) -> PathBuf {
        match &self.logging.dir {
            Some(p) if p.is_absolute() => p.clone(),
            Some(p) => self.astra_home.join(p),
            None => self.astra_home.join("logs"),
        }
    }
}
