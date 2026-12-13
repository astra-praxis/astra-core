//! # astra-relay
//!
//! Transport and protocol layer shared by the desktop host and the headless
//! cloud daemon:
//!
//! - [`relay`] — out-bound relay client (`REGISTER` / `PIPE` pool, TLS,
//!   keepalive, reconnect). No Tauri, no HTTP server.
//! - [`protocol`] — the frozen phone wire protocol (server frames, phone
//!   commands) plus the `hello` / history builders.
//! - [`entries`] — [`EntryProjector`]: runtime events and message history →
//!   the Swift app's camelCase entry list.
//!
//! The Swift app and `astra/src-tauri/src/mobile_bridge.rs` define the wire
//! shape; this crate mirrors it so one binary can serve the same phone with
//! zero protocol change.

pub mod entries;
pub mod keys;
pub mod protocol;
pub mod relay;

pub use entries::{history_entries, Entry, EntryImage, EntryProjector, FileChange};
pub use keys::{BridgeKey, KeyScope};
pub use protocol::{agent_event, agent_question, hello, run_settled, ClientCommand, QueueWire};
pub use relay::{RelayClient, RelayEndpoint, RelayEntry};
