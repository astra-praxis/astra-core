//! # astra-agent
//!
//! Umbrella crate of the Astra Agent Runtime. The implementation lives in the
//! workspace layer crates (`astra-error` / `astra-events` / `astra-model` /
//! `astra-permission` / `astra-tools` / `astra-core`, see `crates/`); this
//! crate re-exports `astra-core` wholesale plus the host-facing support
//! crates (`astra-config` for user configuration, `astra-store-sqlite` for
//! hosts that open their own database file, `astra-workspace` for the git
//! checkpoint provider) so downstream hosts (Tauri app,
//! examples) keep importing `astra_agent::...` unchanged.
//!
//! Layering (dependency direction, bottom → top):
//!
//! ```text
//! astra-error
//!   ├── astra-events     (event protocol, pure serde)
//!   ├── astra-model      (ModelBackend / SSE / tool wire types)
//!   └── astra-permission (policy decisions / approval bridge / TextPack)
//!         └── astra-tools (AgentTool / registry / built-in tools)
//!               └── astra-runtime (agent loop + thread session)
//! ```

pub use astra_config;
pub use astra_generation;
pub use astra_runtime::*;
pub use astra_store_sqlite;
pub use astra_workspace;
