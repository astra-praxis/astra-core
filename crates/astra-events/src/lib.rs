//! # astra-events
//!
//! Event protocol: a single typed event stream describing "what actually
//! happened". This crate is the only contract between the runtime and hosts
//! (Tauri UI / CLI / WebSocket). It depends on nothing but serde — the
//! dependency direction is always `core → events`, never the reverse.
//!
//! Besides the `Envelope`/`RunEvent` stream, it also owns the data shapes the
//! protocol embeds: `Artifact` (tool products) and `Decision` (permission
//! outcome). JSON shapes of all envelope variants are locked by snapshot
//! tests in `src/events_testdata/`; a breaking shape change must bump
//! `EVENT_SCHEMA_VERSION`, rewrite the snapshot and update.

pub mod artifact;
pub mod decision;
mod events;

pub use artifact::{Artifact, ArtifactKind};
pub use decision::Decision;
pub use events::*;
