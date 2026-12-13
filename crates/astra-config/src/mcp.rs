//! MCP configuration  and its assembly into a
//! [`McpManager`] plus a permission [`RuleProvider`].
//!
//! Boundary invariants:
//! - astra-config is the *host assembly layer*: it may depend on astra-mcp
//!   and astra-permission; astra-mcp still depends on neither.
//! - Secrets never live in the config file: `env` lists variable *names*,
//!   values are read from the host environment at assemble time.
//! - Parse errors are fail-fast ([`Error::Config`]); a disabled or empty
//!   section produces no manager at all.

use std::collections::{BTreeMap, HashMap};
use std::time::Duration;

use astra_error::{Error, Result};
use astra_mcp::{McpClientOptions, McpManager, McpServerConfig, McpSpawnConfig};
use astra_permission::{Decision, PermissionRule, RuleProvider};
use serde::Deserialize;

/// Default MCP call timeout in seconds.
fn default_call_timeout_secs() -> u64 {
    60
}

fn default_max_concurrent_calls() -> usize {
    astra_mcp::DEFAULT_MAX_CONCURRENT_CALLS
}

fn default_enabled() -> bool {
    true
}

fn default_transport() -> String {
    "stdio".to_string()
}

fn default_permission_mode() -> String {
    "confirm".to_string()
}

/// `[mcp]` section: absent or empty = MCP off (no manager is assembled).
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct McpSection {
    #[serde(default)]
    pub servers: BTreeMap<String, McpServerEntry>,
}

/// `[mcp.servers.<id>]`.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct McpServerEntry {
    #[serde(default = "default_enabled")]
    pub enabled: bool,
    /// v1 supports only `"stdio"` (explicit for forward compatibility).
    #[serde(default = "default_transport")]
    pub transport: String,
    /// Executable path (absolute recommended). Never run through a shell.
    pub command: String,
    #[serde(default)]
    pub args: Vec<String>,
    /// Environment variable *names* to forward; values are resolved from the
    /// host environment at assemble time and never stored in the file.
    #[serde(default)]
    pub env: Vec<String>,
    ///`true` = a failed load must block startup (host decides via the
    /// `LoadReport`); `false` = degrade and continue.
    #[serde(default)]
    pub required: bool,
    #[serde(default)]
    pub limits: McpLimits,
    #[serde(default)]
    pub permissions: McpPermissions,
}

/// `[mcp.servers.<id>.limits]`.
#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct McpLimits {
    #[serde(default = "default_call_timeout_secs")]
    pub call_timeout_secs: u64,
    #[serde(default = "default_max_concurrent_calls")]
    pub max_concurrent_calls: usize,
}

impl Default for McpLimits {
    fn default() -> Self {
        Self {
            call_timeout_secs: default_call_timeout_secs(),
            max_concurrent_calls: default_max_concurrent_calls(),
        }
    }
}

/// `[mcp.servers.<id>.permissions]`: deny wins over allow;
/// every other discovered tool defaults to Confirm.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct McpPermissions {
    /// v1 accepts only `"confirm"` — the frozen default; anything else is a
    /// configuration error so a typo cannot silently loosen the policy.
    #[serde(default = "default_permission_mode")]
    pub default: String,
    /// MCP-side tool names that may run without confirmation.
    #[serde(default)]
    pub allow: Vec<String>,
    /// MCP-side tool names that are always denied.
    #[serde(default)]
    pub deny: Vec<String>,
    /// explicit downgrade list: listed tools get `ToolRisk::Low`
    /// (metadata only — never loosens the permission decision itself).
    #[serde(default)]
    pub readonly: Vec<String>,
}

impl Default for McpPermissions {
    fn default() -> Self {
        Self {
            default: default_permission_mode(),
            allow: Vec::new(),
            deny: Vec::new(),
            readonly: Vec::new(),
        }
    }
}

impl McpSection {
    /// Eager validation: transport, permission mode, server
    /// count, empty commands, and executables given as paths must exist.
    pub fn validate(&self) -> Result<()> {
        let enabled: Vec<(&String, &McpServerEntry)> =
            self.servers.iter().filter(|(_, e)| e.enabled).collect();
        if enabled.len() > astra_mcp::MAX_SERVERS {
            return Err(Error::Config(format!(
                "[mcp] enabled server count is {}, exceeding the limit {}",
                enabled.len(),
                astra_mcp::MAX_SERVERS
            )));
        }
        for (id, entry) in &self.servers {
            if id.trim().is_empty() {
                return Err(Error::Config("[mcp] server id must not be empty".into()));
            }
            if !entry.enabled {
                continue;
            }
            if entry.transport != "stdio" {
                return Err(Error::Config(format!(
                    "[mcp.servers.{id}] transport only supports \"stdio\", got {:?}",
                    entry.transport
                )));
            }
            if entry.command.trim().is_empty() {
                return Err(Error::Config(format!(
                    "[mcp.servers.{id}] command must not be empty"
                )));
            }
            // A command that contains a path separator is a filesystem path:
            // a typo would only surface later as a spawn failure, so reject
            // it here (fail-fast). Bare names resolve via PATH at spawn time.
            let looks_like_path = entry.command.contains('/') || entry.command.contains('\\');
            if looks_like_path && !std::path::Path::new(&entry.command).exists() {
                return Err(Error::Config(format!(
                    "[mcp.servers.{id}] command path does not exist: {}",
                    entry.command
                )));
            }
            if entry.permissions.default != "confirm" {
                return Err(Error::Config(format!(
                    "[mcp.servers.{id}] permissions.default only supports \"confirm\", got {:?}",
                    entry.permissions.default
                )));
            }
        }
        Ok(())
    }

    /// Build the per-server manager configs. Enabled servers only; env names
    /// resolve against the host environment now (missing → skipped, warn).
    pub fn to_manager_configs(&self) -> Vec<McpServerConfig> {
        self.servers
            .iter()
            .filter(|(_, entry)| entry.enabled)
            .map(|(id, entry)| {
                let env = entry
                    .env
                    .iter()
                    .filter_map(|name| match std::env::var(name) {
                        Ok(value) => Some((name.clone(), value)),
                        Err(_) => {
                            tracing::warn!("mcp.servers.{id}: env var {name} not set; skipped");
                            None
                        }
                    })
                    .collect();
                McpServerConfig {
                    id: id.clone(),
                    spawn: McpSpawnConfig {
                        program: entry.command.clone(),
                        args: entry.args.clone(),
                        env,
                        cwd: None,
                    },
                    options: McpClientOptions {
                        call_timeout: Duration::from_secs(entry.limits.call_timeout_secs),
                        ..McpClientOptions::default()
                    },
                    required: entry.required,
                    max_concurrent_calls: entry.limits.max_concurrent_calls,
                    readonly: entry.permissions.readonly.clone(),
                    ..McpServerConfig::default()
                }
            })
            .collect()
    }
}

/// Per-server permission configuration captured at assemble time; the
/// rule provider reads it against the live manager snapshot.
#[derive(Clone)]
pub struct McpRuleProvider {
    manager: std::sync::Arc<McpManager>,
    permissions: HashMap<String, McpPermissions>,
}

impl McpRuleProvider {
    pub fn new(
        manager: std::sync::Arc<McpManager>,
        permissions: HashMap<String, McpPermissions>,
    ) -> Self {
        Self {
            manager,
            permissions,
        }
    }
}

/// Pure rule derivation over one server snapshot — unit-testable without a
/// live server. `deny` beats `allow`; everything else discovered defaults to
/// `Confirm`. Config lists use MCP-side names; rule keys are the
/// namespaced registry names (D6).
pub fn rules_for_server(
    tools: &[astra_mcp::SnapshotTool],
    perms: &McpPermissions,
) -> Vec<PermissionRule> {
    tools
        .iter()
        .map(|tool| {
            let decision = if perms.deny.contains(&tool.remote) {
                Decision::Deny
            } else if perms.allow.contains(&tool.remote) {
                Decision::Allow
            } else {
                Decision::Confirm
            };
            PermissionRule::for_tool(tool.name.clone(), decision)
        })
        .collect()
}

#[async_trait::async_trait]
impl RuleProvider for McpRuleProvider {
    /// Read the manager snapshot and derive rules for every discovered tool.
    /// Unloaded / failed servers contribute nothing (their tools cannot be
    /// called anyway). Called per Run by the permission pipeline.
    async fn rules(&self, _ctx: &astra_permission::PolicyContext) -> Vec<PermissionRule> {
        let snapshot = self.manager.snapshot().await;
        let mut rules = Vec::new();
        for server in snapshot {
            if server.status != astra_mcp::ServerStatus::Ready {
                continue;
            }
            let perms = self
                .permissions
                .get(&server.id)
                .cloned()
                .unwrap_or_default();
            rules.extend(rules_for_server(&server.tools, &perms));
        }
        rules
    }
}
