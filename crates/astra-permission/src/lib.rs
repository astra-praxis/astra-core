//! # astra-permission
//!
//! Permission layer: pure static decisions (Allow/Confirm/Deny), host approval
//! bridge (`PermissionBridge`), path containment (`ensure_within_root`) and
//! argument validation against tool schemas. The bilingual `TextPack` (copy
//! templates) lives in the dedicated `astra-local` crate and is re-exported
//! here so `astra_permission::texts::TextPack` keeps resolving.
//!
//! Hard rules stay hardcoded and non-overridable; host policy only ever
//! restricts, never loosens.

pub mod permissions;
pub mod policy;
pub mod precheck;
pub mod readonly_shell;

pub use astra_events::Decision;
pub use astra_local as texts;
pub use permissions::{
    decide, ensure_within_root, ensure_within_root_with, validate_args, validate_args_with,
    AutoBridge, PermissionBridge, PermissionCorrelation, PermissionOrigin, PermissionRequest,
    ToolPolicy,
};
pub use policy::{
    decide_rules, security_veto, security_veto_with, shell_veto_reason, shell_veto_reason_with,
    PermissionRule, PolicyContext, RuleProvider,
};
pub use precheck::{CompositePrecheck, PermissionPrecheck};
pub use readonly_shell::{strict_readonly_shell, ReadOnlyShellMatch, ReadOnlyShellPrecheck};
pub use texts::{SharedTextPack, TextPack};
