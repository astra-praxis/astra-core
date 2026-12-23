//! Permission decisions: pure-function static layer + runtime approval channel.
//!
//! Aligned with the skill principles:
//! - Decision-making is a pure function (tool + arguments + context →
//!   Allow/Deny/Confirm), unit-testable
//! - Static decisions never trust model output; Confirm is collected by the
//!   frontend, and **the backend only executes the specific approved action**
//!   (approval is bound to the tool_call_id, never widened)
//! - Path validation must canonicalize (symlinks included); string prefixes
//!   are not sufficient

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::path::{Path, PathBuf};

use crate::texts::TextPack;
use astra_error::{Error, Result};
use astra_events::Decision;

/// Where a runtime permission request originated.
///
/// Separates call origin from `tool_call_id` so host bridges do not have to
/// infer whether a request is a one-shot in-tool confirmation vs. a delegated
/// child Run's loop-level confirmation from an empty call id.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PermissionOrigin {
    /// Normal loop-level tool confirmation in a top-level Run (`run_loop`
    /// already emitted `RunEvent::PermissionRequested` under `tool_call_id`).
    #[default]
    TopLevelRun,
    /// Loop-level tool confirmation inside a delegated child Run (child events
    /// are not forwarded to the parent UI stream, so the host bridge must emit
    /// a visible prompt, while still honoring inherited Session/Project grants).
    ChildRun,
    /// Mid-execution supplementary/paid confirmation via
    /// `ToolContext::request_permission` (e.g. `generate_image`). Always
    /// one-shot (`Once` only) and never satisfied by Session/Project grants.
    InTool,
}

/// Parent/child Run and tool-call correlation metadata for a permission request.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PermissionCorrelation {
    /// Run executing the tool (for a child Run, this is the child's `run_id`).
    pub run_id: Option<String>,
    /// Parent Run id when the request originated inside a delegated child Run.
    pub parent_run_id: Option<String>,
    /// Originating parent `delegate_task` call id (or the active tool call id
    /// for top-level `InTool` requests).
    pub parent_tool_call_id: Option<String>,
}

/// Permission request (data sent to the frontend confirmation card; the host
/// layer renders it and collects the decision)
#[derive(Debug, Clone)]
pub struct PermissionRequest {
    pub tool_call_id: String,
    pub tool_name: String,
    /// Human-readable argument summary for display (e.g. the target path)
    pub summary: String,
    /// Full arguments (used by host bridges implementing smart auto-allow
    /// policies, e.g. auto-allowing project-internal shell commands)
    pub arguments: serde_json::Value,
    /// Explicit call origin: top-level Run loop, delegated child Run loop, or
    /// in-tool supplementary confirmation.
    pub origin: PermissionOrigin,
    /// Run and call linkage metadata.
    pub correlation: PermissionCorrelation,
}

impl PermissionRequest {
    /// Whether this request is a mid-execution supplementary/paid confirmation
    /// (`Once` only; never satisfied by Session/Project grants).
    pub fn is_in_tool(&self) -> bool {
        self.origin == PermissionOrigin::InTool
    }

    /// Whether this request originated from a delegated child Run's tool loop.
    pub fn is_child_run(&self) -> bool {
        self.origin == PermissionOrigin::ChildRun
    }

    /// Whether the host bridge must synthesize and emit its own visible
    /// confirmation event (true for `ChildRun` and `InTool`, or legacy callers
    /// that leave `tool_call_id` empty).
    pub fn needs_bridge_event(&self) -> bool {
        matches!(
            self.origin,
            PermissionOrigin::ChildRun | PermissionOrigin::InTool
        ) || self.tool_call_id.is_empty()
    }
}

/// Runtime approval bridge: the core library depends on neither Tauri nor the
/// UI — the host layer implements this trait.
/// Implementation contract: raise a confirmation request toward the UI and
/// wait for the user's decision (a oneshot channel internally).
/// User rejection or timeout → Deny; the core library guarantees that a
/// cancelled run never consumes a stale approval.
#[async_trait::async_trait]
pub trait PermissionBridge: Send + Sync {
    async fn request(&self, req: PermissionRequest) -> Decision;
}

/// Bridge that auto-allows or auto-denies, for tests and probes
pub struct AutoBridge(pub Decision);

#[async_trait::async_trait]
impl PermissionBridge for AutoBridge {
    async fn request(&self, _req: PermissionRequest) -> Decision {
        self.0
    }
}

/// Tool policy: static decision by tool name.
/// MVP rules (confirmed design):
/// - list/read/search: Allow (read-only)
/// - write_file: Confirm (writes files)
/// - Unregistered tools: Deny (undeclared arguments must not be silently
///   accepted)
pub fn decide(policy: &ToolPolicy, tool_name: &str) -> Decision {
    match policy
        .allowed_readonly
        .iter()
        .find(|n| n.as_str() == tool_name)
    {
        Some(_) => Decision::Allow,
        None => match policy
            .confirm_tools
            .iter()
            .find(|n| n.as_str() == tool_name)
        {
            Some(_) => Decision::Confirm,
            None => Decision::Deny,
        },
    }
}

/// Tool policy configuration (read from settings later)
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolPolicy {
    pub allowed_readonly: Vec<String>,
    pub confirm_tools: Vec<String>,
}

impl Default for ToolPolicy {
    fn default() -> Self {
        Self {
            allowed_readonly: vec![
                "list_files".into(),
                "read_file".into(),
                "search_files".into(),
                "list_skills".into(),
                "read_skill".into(),
                // update_plan is pure in-memory bookkeeping (no side effects);
                // allowed by default so confirmation popups don't interrupt it
                "update_plan".into(),
            ],
            confirm_tools: vec!["write_file".into()],
        }
    }
}

impl ToolPolicy {
    /// `strict` preset: no auto-allow at all — every known
    /// builtin tool requires confirmation; unlisted tools (including future
    /// additions) are still Deny. The tool-name list is kept in sync with the
    /// astra-tools registry (the `default` preset follows the same pattern).
    pub fn strict() -> Self {
        Self {
            allowed_readonly: vec![],
            confirm_tools: vec![
                "list_files".into(),
                "read_file".into(),
                "search_files".into(),
                "find_path".into(),
                "list_skills".into(),
                "read_skill".into(),
                "update_plan".into(),
                "ask_user".into(),
                "write_file".into(),
                "edit_file".into(),
                "undo_edit".into(),
                "copy_path".into(),
                "move_path".into(),
                "delete_path".into(),
                "create_directory".into(),
                "shell_execute".into(),
                "fetch".into(),
                "search_web".into(),
            ],
        }
    }
}

/// Path boundary validation (default zh copy). Use [`ensure_within_root_with`]
/// when the host needs custom copy.
/// Contract: after canonicalize (symlinks are caught here) the target must be
/// a sub-path of root.
/// When the target does not exist yet, its nearest existing ancestor is
/// validated instead (covers `mkdir -p`-style writes).
/// Relative paths are joined onto root first (canonicalize resolves against
/// the process cwd, so it cannot be used directly).
pub fn ensure_within_root(root: &Path, target: &Path) -> Result<PathBuf> {
    ensure_within_root_with(root, target, &TextPack::zh())
}

/// Same as [`ensure_within_root`], with copy from the injected [`TextPack`].
/// `..` 只允许跨越真实存在的组件（`.` 不改变路径，已由 components 归一化）。
/// Windows 的 canonicalize 会穿透不存在的中间组件（`new\..` 探测成功），
/// unix 上则报 ENOENT 走到下方 `ParentDir` 分支 fail closed——这里把该
/// 保证显式化，两平台语义一致。越出根的 `..` 同样拒绝。
fn parent_dirs_span_existing(path: &Path) -> bool {
    let mut acc = PathBuf::new();
    for comp in path.components() {
        match comp {
            std::path::Component::Prefix(_) | std::path::Component::RootDir => {
                acc.push(comp.as_os_str())
            }
            std::path::Component::CurDir => {}
            std::path::Component::ParentDir => {
                // acc 此刻正是 `..` 跨越的那个组件的完整路径，必须真实存在
                if !acc.exists() {
                    return false;
                }
                // acc 只剩盘符/根时 pop 失败：`..` 越出根，fail closed
                if !acc.pop() {
                    return false;
                }
            }
            std::path::Component::Normal(name) => acc.push(name),
        }
    }
    true
}

pub fn ensure_within_root_with(root: &Path, target: &Path, texts: &TextPack) -> Result<PathBuf> {
    let canonical_root = root
        .canonicalize()
        .map_err(|e| Error::PathEscape(texts.invalid_project_root(&e.to_string())))?;

    // Absolute paths are validated as-is; relative paths are based on the
    // project root (with `./`-style components normali away)
    let joined: PathBuf = if target.is_absolute() {
        target.to_path_buf()
    } else {
        root.join(target).components().collect()
    };

    if !parent_dirs_span_existing(&joined) {
        return Err(Error::PathEscape(target.display().to_string()));
    }

    let mut probe = joined.clone();
    let mut followed_links = 0;
    let canonical_target = loop {
        match probe.canonicalize() {
            Ok(p) => break p,
            Err(e) => {
                // Only missing paths may fall back to ancestor validation. In particular,
                // filesystem errors such as symlink loops must fail closed.
                if e.kind() != std::io::ErrorKind::NotFound {
                    return Err(Error::PathEscape(target.display().to_string()));
                }
                // Never discard unresolved parent traversal in a missing suffix.
                if probe.components().next_back() == Some(std::path::Component::ParentDir) {
                    return Err(Error::PathEscape(target.display().to_string()));
                }
                // A dangling symlink must be resolved before walking to its parent.
                let is_link = std::fs::symlink_metadata(&probe)
                    .map(|m| m.file_type().is_symlink())
                    .unwrap_or(false);
                if is_link {
                    // Bound expansion even if links change while validation is running.
                    followed_links += 1;
                    if followed_links > 40 {
                        return Err(Error::PathEscape(target.display().to_string()));
                    }
                    let link_dir = probe
                        .parent()
                        .unwrap_or(std::path::Path::new("/"))
                        .to_path_buf();
                    let link_target = std::fs::read_link(&probe).map_err(|e| {
                        Error::PathEscape(
                            texts.read_link_failed(&target.display().to_string(), &e.to_string()),
                        )
                    })?;
                    // Resolve iteratively so cyclic links cannot exhaust the stack.
                    probe = link_dir.join(link_target);
                    continue;
                }
                // Plainly nonexistent path: walk up to the nearest existing
                // ancestor
                if !probe.pop() {
                    return Err(Error::PathEscape(target.display().to_string()));
                }
            }
        }
    };

    if !canonical_target.starts_with(&canonical_root) {
        return Err(Error::PathEscape(target.display().to_string()));
    }
    Ok(joined)
}

/// Argument whitelist validation (default zh copy): schema `required` fields
/// must be present and correctly typed (MVP only checks required + string).
/// Use [`validate_args_with`] for host-customi copy.
pub fn validate_args(schema: &Value, args: &Value) -> Result<()> {
    validate_args_with(schema, args, &TextPack::zh())
}

/// Same as [`validate_args`], with copy from the injected [`TextPack`].
pub fn validate_args_with(schema: &Value, args: &Value, texts: &TextPack) -> Result<()> {
    // Arguments must be a JSON object. A common custom-backend mistake is
    // building `arguments: "{\"key\":...}".into`, which produces a
    // Value::String carrying JSON text — surface a targeted error instead of
    // a confusing "missing required argument" report.
    if !args.is_object() {
        return Err(Error::Tool {
            tool: "validate_args".into(),
            message: texts.args_not_object(),
        });
    }
    let required = schema
        .get("required")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    for key in required.iter().filter_map(|v| v.as_str()) {
        let present = args.get(key).is_some_and(|v| !v.is_null());
        if !present {
            return Err(Error::Tool {
                tool: "validate_args".into(),
                message: texts.missing_required_arg(key),
            });
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct TestDir(PathBuf);

    impl TestDir {
        fn new() -> Self {
            static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let id = NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let nonce = std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let path = std::env::temp_dir().join(format!(
                "astra-permission-regression-{}-{nonce}-{id}",
                std::process::id()
            ));
            std::fs::create_dir(&path).unwrap();
            Self(path)
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn missing_suffix_parent_traversal_is_rejected() {
        let temp = TestDir::new();
        let root = temp.0.join("root");
        std::fs::create_dir(&root).unwrap();
        for path in [
            "new/../../outside.txt",
            "new/../inside.txt",
            "new/nested/../../../outside.txt",
        ] {
            for target in [PathBuf::from(path), root.join(path)] {
                assert!(
                    matches!(
                        ensure_within_root(&root, &target),
                        Err(Error::PathEscape(_))
                    ),
                    "unexpectedly accepted {}",
                    target.display()
                );
            }
        }
    }

    #[test]
    fn existing_parent_traversal_and_missing_normal_suffix_are_allowed() {
        let temp = TestDir::new();
        std::fs::create_dir(temp.0.join("existing")).unwrap();
        std::fs::write(temp.0.join("file.txt"), "data").unwrap();
        for path in [
            "existing/../file.txt",
            "existing/../new/nested/file.txt",
            "./new/nested/file.txt",
            ".",
            "",
        ] {
            assert!(
                ensure_within_root(&temp.0, Path::new(path)).is_ok(),
                "{path}"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn symlink_cycles_and_dangling_targets_are_checked() {
        use std::os::unix::fs::symlink;

        let temp = TestDir::new();
        let root = temp.0.join("root");
        std::fs::create_dir(&root).unwrap();
        symlink("self", root.join("self")).unwrap();
        symlink("second", root.join("first")).unwrap();
        symlink("first", root.join("second")).unwrap();
        symlink("new/nested", root.join("safe")).unwrap();
        symlink("../outside", root.join("escape")).unwrap();
        symlink("new/../../outside", root.join("traversal")).unwrap();
        symlink(".", root.join("inside")).unwrap();
        for path in [
            "self",
            "self/file",
            "first",
            "second/file",
            "escape/file",
            "traversal/file",
        ] {
            assert!(
                matches!(
                    ensure_within_root(&root, Path::new(path)),
                    Err(Error::PathEscape(_))
                ),
                "unexpectedly accepted {path}"
            );
        }
        for path in ["safe", "safe/file", "inside/new/file"] {
            assert!(ensure_within_root(&root, Path::new(path)).is_ok(), "{path}");
        }
        symlink(&root, temp.0.join("root_alias")).unwrap();
        assert!(ensure_within_root(&temp.0.join("root_alias"), Path::new("new/file")).is_ok());
    }

    #[test]
    fn readonly_tools_allow() {
        let policy = ToolPolicy::default();
        assert_eq!(decide(&policy, "read_file"), Decision::Allow);
        assert_eq!(decide(&policy, "list_files"), Decision::Allow);
    }

    #[test]
    fn write_tools_confirm() {
        let policy = ToolPolicy::default();
        assert_eq!(decide(&policy, "write_file"), Decision::Confirm);
    }

    #[test]
    fn unknown_tools_deny() {
        let policy = ToolPolicy::default();
        assert_eq!(decide(&policy, "exec"), Decision::Deny);
        assert_eq!(decide(&policy, ""), Decision::Deny);
    }

    #[test]
    fn path_escape_detected() {
        let dir = std::env::temp_dir().join("astra-permission-test-root");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("a.txt"), "x").unwrap();

        // Inside the project: OK (absolute path)
        assert!(ensure_within_root(&dir, &dir.join("a.txt")).is_ok());
        // Inside the project: OK (relative path with a ./ prefix)
        let rel = ensure_within_root(&dir, std::path::Path::new("./a.txt")).unwrap();
        assert_eq!(rel, dir.join("a.txt"));
        // Outside the project: rejected
        assert!(ensure_within_root(&dir, std::path::Path::new("/etc/passwd")).is_err());
        // Prefix spoofing: rejected
        let sibling_prefix = dir.parent().unwrap().join(format!(
            "{}-evil",
            dir.file_name().unwrap().to_string_lossy()
        ));
        std::fs::create_dir_all(&sibling_prefix).unwrap();
        assert!(ensure_within_root(&dir, &sibling_prefix.join("f.txt")).is_err());
        // Relative cross-directory escape: rejected
        assert!(ensure_within_root(&dir, std::path::Path::new("../evil/f.txt")).is_err());

        std::fs::remove_dir_all(&sibling_prefix).unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn symlink_escape_detected() {
        let dir = std::env::temp_dir().join("astra-permission-test-symlink");
        let _ = std::fs::remove_dir_all(&dir); // clean up leftovers from a previous run so symlink re-creation doesn't fail
        std::fs::create_dir_all(&dir).unwrap();
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink("/etc", dir.join("link")).unwrap();
            assert!(ensure_within_root(&dir, &dir.join("link/passwd")).is_err());
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn args_validation() {
        let schema = serde_json::json!({
            "type": "object",
            "properties": { "path": { "type": "string" } },
            "required": ["path"]
        });
        assert!(validate_args(&schema, &serde_json::json!({"path": "a.txt"})).is_ok());
        assert!(validate_args(&schema, &serde_json::json!({})).is_err());
    }

    #[test]
    fn non_object_args_get_targeted_error() {
        // Custom-backend trap: `"{\"key\":...}".into` compiles (Value: From<&str>)
        // but produces Value::String carrying JSON text. The error must name the
        // actual mistake, not a misleading "missing required argument".
        let schema = serde_json::json!({"type": "object", "required": ["key"]});
        let string_args: serde_json::Value = "{\"key\":\"v\"}".into();
        let err = validate_args_with(&schema, &string_args, &TextPack::en())
            .unwrap_err()
            .to_string();
        assert!(err.contains("JSON object"), "got: {err}");
        let arr = serde_json::json!(["key"]);
        assert!(validate_args(&schema, &arr).is_err());
    }

    #[test]
    fn custom_policy_overrides_defaults() {
        // Hosts may configure the policy: write_file can even be demoted to
        // the read-only list (not recommended, but mechanically allowed)
        let policy = ToolPolicy {
            allowed_readonly: vec!["write_file".into()],
            confirm_tools: vec![],
        };
        assert_eq!(decide(&policy, "write_file"), Decision::Allow);
        assert_eq!(decide(&policy, "read_file"), Decision::Deny);
    }

    #[test]
    fn decision_serializes_snake_case() {
        assert_eq!(serde_json::to_value(Decision::Allow).unwrap(), "allow");
        assert_eq!(serde_json::to_value(Decision::Confirm).unwrap(), "confirm");
        assert_eq!(serde_json::to_value(Decision::Deny).unwrap(), "deny");
    }

    #[test]
    fn nested_nonexistent_path_within_root_is_allowed() {
        // mkdir -p-style write: multi-level nonexistent directories are still
        // inside the boundary
        let dir = std::env::temp_dir().join("astra-permission-test-nested");
        std::fs::create_dir_all(&dir).unwrap();
        let target = dir.join("docs/2026/new/report.md");
        let resolved = ensure_within_root(&dir, &target).unwrap();
        assert_eq!(resolved, target);
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn root_itself_is_within_root() {
        let dir = std::env::temp_dir().join("astra-permission-test-rootself");
        std::fs::create_dir_all(&dir).unwrap();
        assert!(ensure_within_root(&dir, &dir).is_ok());
        // Relative paths "" and "." normalize to the root itself
        assert!(ensure_within_root(&dir, std::path::Path::new(".")).is_ok());
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn invalid_root_errors() {
        assert!(ensure_within_root(
            std::path::Path::new("/nonexistent-root-for-astra-permission-test"),
            std::path::Path::new("a.txt")
        )
        .is_err());
    }

    #[test]
    fn empty_required_list_accepts_any_object() {
        let schema = serde_json::json!({"type": "object", "required": []});
        assert!(validate_args(&schema, &serde_json::json!({"anything": 1})).is_ok());
    }

    #[test]
    fn schema_without_required_key_accepts_anything() {
        let schema = serde_json::json!({"type": "object"});
        assert!(validate_args(&schema, &serde_json::json!({})).is_ok());
    }

    #[test]
    fn null_required_value_counts_as_missing() {
        let schema = serde_json::json!({
            "type": "object",
            "required": ["path"]
        });
        assert!(validate_args(&schema, &serde_json::json!({"path": null})).is_err());
    }

    #[test]
    fn symlink_escape_detected_for_write_target() {
        // Write target is a nonexistent path outside the project reached via a
        // symlink: the nearest existing ancestor is the link itself
        let dir = std::env::temp_dir().join("astra-permission-test-symlink-write");
        let _ = std::fs::remove_dir_all(&dir); // clean up leftovers from a previous run so symlink re-creation doesn't fail
        std::fs::create_dir_all(&dir).unwrap();
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink("/tmp/outside-astra-permission", dir.join("out")).unwrap();
            assert!(ensure_within_root(&dir, &dir.join("out/file.txt")).is_err());
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
