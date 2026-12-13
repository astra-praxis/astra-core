//! Tool manifest: descriptive
//! metadata for UI and ecosystem consumers.
//!
//! Boundary invariants:
//! - v1 is a Rust-declared descriptor exported via serde — no `tool.yaml`
//!   file format until external/plugin tools exist (D1).
//! - `risk` is descriptive, never authorizing: permission decisions stay in
//!   `astra-permission` as the single source of truth (D3).
//! - The policy drift contract tests (T1/T2) below lock `ToolPolicy` lists
//!   against the builtin registry; conservative omissions in the default
//!   preset are intentional semantics.

use serde::{Deserialize, Serialize};
use serde_json::Value;

/// Primary side-effect surface of a tool (single label, no multi-tagging —
/// sufficient for UI grouping; multi-tags are a v2 concern).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolCategory {
    Filesystem,
    Shell,
    Network,
    Document,
    Skill,
    Plan,
    Interaction,
    /// External capability sources. Additive: descriptive only, never authorizing.
    External,
}

/// Declared risk level. Descriptive only — it never feeds the permission
/// decision chain (D3); G-6 risk events will reuse this vocabulary.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToolRisk {
    /// Read-only, no side effects.
    Low,
    /// Side effects confined to the workspace.
    Medium,
    /// Escapes the workspace / arbitrary execution / outbound network.
    High,
}

/// Declarative tool metadata assembled by `ToolRegistry::manifests` from
/// the `AgentTool` trait methods. `parameters` passes the existing JSON
/// Schema through verbatim — never re-declared here (D5).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ToolManifest {
    pub name: String,
    pub description: String,
    pub category: ToolCategory,
    pub risk: ToolRisk,
    pub parameters: Value,
}

#[cfg(test)]
mod tests {
    use super::*;

    // T4: category/risk snake_case roundtrip; unknown strings rejected.
    #[test]
    fn manifest_vocabulary_serde_roundtrip() {
        assert_eq!(
            serde_json::to_value(ToolCategory::Filesystem).unwrap(),
            serde_json::json!("filesystem")
        );
        assert_eq!(
            serde_json::to_value(ToolRisk::High).unwrap(),
            serde_json::json!("high")
        );

        for (text, expected) in [
            ("filesystem", ToolCategory::Filesystem),
            ("shell", ToolCategory::Shell),
            ("network", ToolCategory::Network),
            ("document", ToolCategory::Document),
            ("skill", ToolCategory::Skill),
            ("plan", ToolCategory::Plan),
            ("interaction", ToolCategory::Interaction),
            ("external", ToolCategory::External),
        ] {
            assert_eq!(
                serde_json::from_value::<ToolCategory>(serde_json::json!(text)).unwrap(),
                expected
            );
        }
        for (text, expected) in [
            ("low", ToolRisk::Low),
            ("medium", ToolRisk::Medium),
            ("high", ToolRisk::High),
        ] {
            assert_eq!(
                serde_json::from_value::<ToolRisk>(serde_json::json!(text)).unwrap(),
                expected
            );
        }

        // Unknown strings must fail (fail-fast vocabulary, deny-style)
        assert!(serde_json::from_value::<ToolCategory>(serde_json::json!("database")).is_err());
        assert!(serde_json::from_value::<ToolRisk>(serde_json::json!("critical")).is_err());
    }

    #[test]
    fn tool_manifest_serde_roundtrip() {
        let m = ToolManifest {
            name: "write_file".into(),
            description: "写入文件".into(),
            category: ToolCategory::Filesystem,
            risk: ToolRisk::Medium,
            parameters: serde_json::json!({"type": "object"}),
        };
        let json = serde_json::to_string(&m).unwrap();
        assert!(json.contains("\"category\":\"filesystem\""));
        assert!(json.contains("\"risk\":\"medium\""));
        let back: ToolManifest = serde_json::from_str(&json).unwrap();
        assert_eq!(back, m);
    }

    // ===== Drift contract tests =====

    use std::sync::Arc;

    use crate::ask_tool::{AskUserTool, AutoAnswerBridge};
    use crate::plan_tools::{PlanTracker, UpdatePlanTool};
    use crate::tool::ToolRegistry;

    /// Full builtin registry (19 tools). No canonical host-side constructor
    /// exists — hosts assemble subsets, so the drift suite assembles its own
    /// complete set here. Keep in sync when a builtin tool is added: T1 will
    /// catch the omission.
    fn builtin_registry() -> ToolRegistry {
        let root = std::env::temp_dir().join(format!(
            "astra-manifest-drift-{}-{:?}",
            std::process::id(),
            std::time::SystemTime::now()
        ));
        let skills = root.join("skills");
        let reg = ToolRegistry::new();
        let reg = crate::fs_basic::register(reg, &root);
        let reg = crate::fs_tools::register(reg, &root);
        let reg = crate::shell_tool::register(reg, &root);
        let reg = crate::doc_tools::register(reg, &root);
        let reg = crate::net_tools::register(reg);
        let reg = crate::skill_tools::register(reg, &skills);
        let reg = reg.register(AskUserTool::new(Arc::new(AutoAnswerBridge("x".into()))));
        reg.register(UpdatePlanTool::new(Arc::new(PlanTracker::new())))
    }

    /// T1 (main anti-drift guard, bidirectional): every builtin tool must be
    /// known to `ToolPolicy::strict` and vice versa — a new tool without a
    /// strict entry turns the test red; a stale entry (tool removed) too.
    ///
    #[test]
    fn builtin_tools_are_all_known_to_strict_policy() {
        let reg = builtin_registry();
        let mut names = reg.names();
        names.sort();
        assert_eq!(
            names.len(),
            19,
            "builtin tool count changed; update T1/T2 tables"
        );

        let mut strict = astra_permission::ToolPolicy::strict().confirm_tools.clone();
        strict.sort();
        assert_eq!(
            names, strict,
            "strict preset drifted from the builtin registry"
        );
    }

    /// T2: per-tool default-preset dispositions locked to the table —
    /// 6 readonly Allow + write_file Confirm + everything else Deny.
    /// Any list "cleanup" that changes a disposition must update the spec
    /// table first and this test with it (reviewed change).
    #[test]
    fn default_policy_dispositions_match_frozen_table() {
        let policy = astra_permission::ToolPolicy::default();
        let decide = |name: &str| astra_permission::decide(&policy, name);

        for name in [
            "list_files",
            "read_file",
            "search_files",
            "list_skills",
            "read_skill",
            "update_plan",
        ] {
            assert!(
                matches!(decide(name), astra_permission::Decision::Allow),
                "{name} should stay Allow in the default preset"
            );
        }
        assert!(matches!(
            decide("write_file"),
            astra_permission::Decision::Confirm
        ));

        for name in [
            "find_path",
            "edit_file",
            "copy_path",
            "move_path",
            "create_directory",
            "shell_execute",
            "fetch",
            "search_web",
            "extract_document",
            "build_docx",
            "ask_user",
        ] {
            assert!(
                matches!(decide(name), astra_permission::Decision::Deny),
                "{name} conservative Deny in the default preset is intentional"
            );
        }
    }

    /// T3: manifests mirrors definitions — same order, same
    /// name/description/schema.
    #[test]
    fn manifests_mirror_definitions_order_and_content() {
        let reg = builtin_registry();
        let defs = reg.definitions();
        let manifests = reg.manifests();
        assert_eq!(defs.len(), manifests.len());
        for (d, m) in defs.iter().zip(manifests.iter()) {
            assert_eq!(d.name, m.name);
            assert_eq!(d.description, m.description);
            assert_eq!(d.parameters, m.parameters);
        }
    }

    /// T5: classification spot-checks — anchors against copy-paste mistakes
    /// in the per-tool risk/category annotations.
    #[test]
    fn classification_anchors_match_spec_table() {
        let manifests = builtin_registry().manifests();
        let find = |name: &str| {
            manifests
                .iter()
                .find(|m| m.name == name)
                .unwrap_or_else(|| panic!("{name} missing from builtin registry"))
        };

        assert_eq!(find("shell_execute").risk, ToolRisk::High);
        assert_eq!(find("shell_execute").category, ToolCategory::Shell);
        assert_eq!(find("fetch").risk, ToolRisk::High);
        assert_eq!(find("search_web").risk, ToolRisk::High);
        assert_eq!(find("write_file").risk, ToolRisk::Medium);
        assert_eq!(find("edit_file").risk, ToolRisk::Medium);
        assert_eq!(find("build_docx").risk, ToolRisk::Medium);
        assert_eq!(find("read_file").risk, ToolRisk::Low);
        assert_eq!(find("update_plan").category, ToolCategory::Plan);
        assert_eq!(find("ask_user").category, ToolCategory::Interaction);
    }
}
