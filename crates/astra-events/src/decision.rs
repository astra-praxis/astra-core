//! Permission decision — part of the event contract.
//!
//! `PermissionDecided` embeds the decision, so the enum lives in the protocol
//! crate (per the refactoring guide: agent-events/types/permission.rs) and is re-exported
//! by astra-permission.

use serde::{Deserialize, Serialize};

/// Static permission decision outcome.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Decision {
    Allow,
    Confirm,
    Deny,
}
