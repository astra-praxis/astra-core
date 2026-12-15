//! # astra-local
//!
//! Centralized bilingual copy pack for the astra agent runtime.
//!
//! All runtime-produced copy that enters the model context or frontend events
//! lives here as `TextPack` template fields with `{name}` placeholders and
//! pure string substitution (no i18n framework, per PLAN risk #2).
//!
//! Locales live side by side, one module each:
//! - [`en`](en): default English copy (`TextPack::en()`, also the `Default`)
//! - [`zh`](zh): historical Chinese copy (`TextPack::zh()`), byte-identical to
//!   the original hardcoded strings so Chinese hosts inject it with zero
//!   behavioral diff
//!
//! Hosts may also build a custom pack and override individual fields.

use std::sync::Arc;

mod en;
mod zh;

/// Copy template pack. Fields are template strings; methods perform
/// placeholder substitution.
#[derive(Debug, Clone)]
pub struct TextPack {
    /// Context compaction prompt: sent wholesale to the model, asking for a
    /// structured handover summary
    pub compaction_prompt: String,
    /// The model invoked a tool that does not exist in the registry ({name})
    pub unregistered_tool: String,
    /// Static safety policy refused execution ({tool})
    pub policy_denied: String,
    /// The user rejected this authorization on the confirmation card
    pub user_denied: String,
    /// Argument validation: missing required argument ({key})
    pub missing_required_arg: String,
    /// Argument validation: arguments are not a JSON object (e.g. the host
    /// backend passed a Value::String containing JSON text instead of an
    /// object)
    pub args_not_object: String,
    /// The model lacks tool-calling capability (registry non-empty but backend
    /// declares tool_call=false)
    pub tool_call_unsupported: String,
    /// Project root canonicalize failed ({error})
    pub invalid_project_root: String,
    /// Symlink target read failed ({path} / {error})
    pub read_link_failed: String,
    /// Maximum turn budget reached ({max_turns})
    pub max_turns_exceeded: String,
    /// Maximum tool-call budget reached ({max_tool_calls})
    pub max_tool_calls_exceeded: String,
    /// Stream idle timeout ({budget_secs})
    pub budget_exceeded: String,
    /// Whole-run wall-clock deadline exceeded ({max_runtime_secs})
    pub run_deadline_exceeded: String,
    /// Compaction summary is empty (treated as failure)
    pub compaction_empty: String,
    /// Truncation marker for overly long string values in argument snapshots
    /// (appended after the truncated text)
    pub arg_value_truncated: String,
    /// Tool output too long for the model context (dual view: the model sees
    /// this capped notice, the UI keeps the full raw output; {shown}/{total})
    pub tool_output_truncated: String,
    /// Tool execution panicked (isolated; does not break the Run; {tool} / {detail})
    pub tool_panic: String,
    /// Model-visible continuation notice appended after a truncated response
    /// (output token cap): {incomplete} = dropped incomplete tool calls
    pub truncated_continue: String,
    // ===== Built-in safety rule veto copy (moved up from the shell tool in
    // phase 2; zh defaults are verbatim migrations) =====
    /// Empty command
    pub veto_empty_command: String,
    /// Recursive deletion of root/home/current directory
    pub veto_rm_irrecoverable: String,
    /// Privilege-escalation / system-level command
    pub veto_privilege_or_system: String,
    /// Filesystem formatting
    pub veto_format_filesystem: String,
    /// Piping a remote script into execution
    pub veto_pipe_remote_script: String,
    /// Fork bomb
    pub veto_fork_bomb: String,
    /// Writing to a block device
    pub veto_block_device: String,
    // ===== Memory recall section (memory wiring; the REMEMBERED CONTEXT
    // marker is a protocol constant like ACTIVE SKILL, entries are memory
    // contents supplied at runtime) =====
    /// Whole "remembered context" section appended to the system prompt ({entries})
    pub memory_section: String,
    /// One recalled memory entry line ({content})
    pub memory_entry_line: String,
    // ===== Filesystem tools section (fs_basic / fs_tools; en defaults are
    // verbatim migrations of the formerly hardcoded strings) =====
    /// Operation cancelled via the cancellation token
    pub fs_cancelled: String,
    /// Missing required tool argument ({key})
    pub fs_missing_arg: String,
    /// Integer argument out of range ({key} / {min}..={max})
    pub fs_arg_int_range: String,
    /// Argument must be a boolean ({key})
    pub fs_arg_bool: String,
    /// Invalid regular expression ({error})
    pub fs_invalid_regex: String,
    /// Invalid include glob in search_files ({error})
    pub fs_invalid_include_glob: String,
    /// Invalid glob in find_path ({error})
    pub fs_invalid_glob: String,
    /// search_files found no matches
    pub fs_no_matches: String,
    /// find_path found no matching files
    pub fs_no_matching_files: String,
    /// list_files on an empty directory
    pub fs_empty_directory: String,
    /// read_file truncation notice ({total} / {from}-{to} / {next})
    pub fs_read_truncated: String,
    /// edit_file: old_text argument is empty
    pub fs_old_text_empty: String,
    /// File changed on disk since the registered baseline ({action})
    pub fs_stale_file: String,
    /// edit_file: old_text matched nothing ({path} / {size} / {endings})
    pub fs_edit_not_found: String,
    /// edit_file: old_text matched several places ({count} / {lines})
    pub fs_edit_multiple: String,
    /// edit_file success summary ({count} / {line})
    pub fs_edit_replaced: String,
    pub fs_undo_no_snapshot: String,
    pub fs_undo_restored: String,
    /// write_file: existing file without a read baseline ({path})
    pub fs_write_needs_baseline: String,
    /// copy_path / move_path: source path does not exist ({path})
    pub fs_source_missing: String,
    /// copy_path / move_path: target already exists ({path})
    pub fs_target_exists: String,
    /// fs tools: path argument contains a control character ({key} / {char})
    pub fs_path_control_char: String,
    /// copy_path success summary ({from} / {to})
    pub fs_copied: String,
    /// move_path success summary ({from} / {to})
    pub fs_moved: String,
    /// create_directory success summary ({path})
    pub fs_created: String,
    /// write_file success summary ({path} / {bytes})
    pub fs_wrote: String,
    // ===== Context management (micro-compaction) =====
    /// Old large tool output folded into a one-line hint ({tool} / {chars})
    pub micro_compacted_output: String,
    /// Project rules (AGENTS.md / .astra/rules/*.md) exceeded the size cap ({limit})
    pub project_rules_truncated: String,
}

impl TextPack {
    /// Default English copy.
    pub fn en() -> Self {
        en::pack()
    }

    /// Default Chinese copy (byte-identical to the historical hardcoded strings).
    pub fn zh() -> Self {
        zh::pack()
    }

    fn fill(template: &str, pairs: &[(&str, String)]) -> String {
        let mut out = template.to_string();
        for (key, value) in pairs {
            out = out.replace(&format!("{{{key}}}"), value);
        }
        out
    }

    pub fn unregistered_tool(&self, name: &str) -> String {
        Self::fill(&self.unregistered_tool, &[("name", name.to_string())])
    }

    pub fn policy_denied(&self, tool: &str) -> String {
        Self::fill(&self.policy_denied, &[("tool", tool.to_string())])
    }

    pub fn user_denied(&self) -> String {
        self.user_denied.clone()
    }

    pub fn missing_required_arg(&self, key: &str) -> String {
        Self::fill(&self.missing_required_arg, &[("key", key.to_string())])
    }

    pub fn args_not_object(&self) -> String {
        self.args_not_object.clone()
    }

    pub fn tool_panic(&self, tool: &str, detail: &str) -> String {
        Self::fill(
            &self.tool_panic,
            &[("tool", tool.to_string()), ("detail", detail.to_string())],
        )
    }

    pub fn tool_call_unsupported(&self) -> String {
        self.tool_call_unsupported.clone()
    }

    pub fn invalid_project_root(&self, error: &str) -> String {
        Self::fill(&self.invalid_project_root, &[("error", error.to_string())])
    }

    pub fn read_link_failed(&self, path: &str, error: &str) -> String {
        Self::fill(
            &self.read_link_failed,
            &[("path", path.to_string()), ("error", error.to_string())],
        )
    }

    pub fn max_turns_exceeded(&self, max_turns: u32) -> String {
        Self::fill(
            &self.max_turns_exceeded,
            &[("max_turns", max_turns.to_string())],
        )
    }

    pub fn max_tool_calls_exceeded(&self, max_tool_calls: u32) -> String {
        Self::fill(
            &self.max_tool_calls_exceeded,
            &[("max_tool_calls", max_tool_calls.to_string())],
        )
    }

    pub fn budget_exceeded(&self, budget_secs: u64) -> String {
        Self::fill(
            &self.budget_exceeded,
            &[("budget_secs", budget_secs.to_string())],
        )
    }

    pub fn run_deadline_exceeded(&self, max_runtime_secs: u64) -> String {
        Self::fill(
            &self.run_deadline_exceeded,
            &[("max_runtime_secs", max_runtime_secs.to_string())],
        )
    }

    pub fn compaction_empty(&self) -> String {
        self.compaction_empty.clone()
    }

    pub fn arg_value_truncated(&self) -> &str {
        &self.arg_value_truncated
    }

    pub fn tool_output_truncated(&self, shown: usize, total: usize) -> String {
        Self::fill(
            &self.tool_output_truncated,
            &[("shown", shown.to_string()), ("total", total.to_string())],
        )
    }

    /// Continuation notice appended to the context after a truncated response
    /// (user role, model-visible only — not surfaced as a UI event).
    pub fn truncated_continue(&self, incomplete_tool_calls: usize) -> String {
        Self::fill(
            &self.truncated_continue,
            &[("incomplete", incomplete_tool_calls.to_string())],
        )
    }

    /// The full REMEMBERED CONTEXT section (entries already rendered as lines).
    pub fn memory_section(&self, entries: &str) -> String {
        Self::fill(&self.memory_section, &[("entries", entries.to_string())])
    }

    /// One recalled memory entry line.
    pub fn memory_entry_line(&self, content: &str) -> String {
        Self::fill(&self.memory_entry_line, &[("content", content.to_string())])
    }

    // ===== Filesystem tools =====

    pub fn fs_cancelled(&self) -> String {
        self.fs_cancelled.clone()
    }

    pub fn fs_missing_arg(&self, key: &str) -> String {
        Self::fill(&self.fs_missing_arg, &[("key", key.to_string())])
    }

    pub fn fs_arg_int_range(&self, key: &str, min: usize, max: usize) -> String {
        Self::fill(
            &self.fs_arg_int_range,
            &[
                ("key", key.to_string()),
                ("min", min.to_string()),
                ("max", max.to_string()),
            ],
        )
    }

    pub fn fs_arg_bool(&self, key: &str) -> String {
        Self::fill(&self.fs_arg_bool, &[("key", key.to_string())])
    }

    pub fn fs_invalid_regex(&self, error: &str) -> String {
        Self::fill(&self.fs_invalid_regex, &[("error", error.to_string())])
    }

    pub fn fs_invalid_include_glob(&self, error: &str) -> String {
        Self::fill(
            &self.fs_invalid_include_glob,
            &[("error", error.to_string())],
        )
    }

    pub fn fs_invalid_glob(&self, error: &str) -> String {
        Self::fill(&self.fs_invalid_glob, &[("error", error.to_string())])
    }

    pub fn fs_no_matches(&self) -> String {
        self.fs_no_matches.clone()
    }

    pub fn fs_no_matching_files(&self) -> String {
        self.fs_no_matching_files.clone()
    }

    pub fn fs_empty_directory(&self) -> String {
        self.fs_empty_directory.clone()
    }

    pub fn fs_read_truncated(&self, total: usize, from: usize, to: usize, next: usize) -> String {
        Self::fill(
            &self.fs_read_truncated,
            &[
                ("total", total.to_string()),
                ("from", from.to_string()),
                ("to", to.to_string()),
                ("next", next.to_string()),
            ],
        )
    }

    pub fn fs_old_text_empty(&self) -> String {
        self.fs_old_text_empty.clone()
    }

    pub fn fs_stale_file(&self, action: &str) -> String {
        Self::fill(&self.fs_stale_file, &[("action", action.to_string())])
    }

    pub fn fs_edit_not_found(&self, path: &str, size: usize, endings: &str) -> String {
        Self::fill(
            &self.fs_edit_not_found,
            &[
                ("path", path.to_string()),
                ("size", size.to_string()),
                ("endings", endings.to_string()),
            ],
        )
    }

    pub fn fs_edit_multiple(&self, count: usize, lines: &str) -> String {
        Self::fill(
            &self.fs_edit_multiple,
            &[("count", count.to_string()), ("lines", lines.to_string())],
        )
    }

    pub fn fs_edit_replaced(&self, count: usize, line: usize) -> String {
        Self::fill(
            &self.fs_edit_replaced,
            &[("count", count.to_string()), ("line", line.to_string())],
        )
    }

    pub fn fs_undo_no_snapshot(&self, path: &str) -> String {
        Self::fill(&self.fs_undo_no_snapshot, &[("path", path.to_string())])
    }

    pub fn fs_undo_restored(&self, path: &str) -> String {
        Self::fill(&self.fs_undo_restored, &[("path", path.to_string())])
    }

    pub fn fs_write_needs_baseline(&self, path: &str) -> String {
        Self::fill(&self.fs_write_needs_baseline, &[("path", path.to_string())])
    }

    pub fn fs_source_missing(&self, path: &str) -> String {
        Self::fill(&self.fs_source_missing, &[("path", path.to_string())])
    }

    pub fn fs_target_exists(&self, path: &str) -> String {
        Self::fill(&self.fs_target_exists, &[("path", path.to_string())])
    }

    pub fn fs_path_control_char(&self, key: &str, char: &str) -> String {
        Self::fill(
            &self.fs_path_control_char,
            &[("key", key.to_string()), ("char", char.to_string())],
        )
    }

    pub fn fs_copied(&self, from: &str, to: &str) -> String {
        Self::fill(
            &self.fs_copied,
            &[("from", from.to_string()), ("to", to.to_string())],
        )
    }

    pub fn fs_created(&self, path: &str) -> String {
        Self::fill(&self.fs_created, &[("path", path.to_string())])
    }

    pub fn fs_moved(&self, from: &str, to: &str) -> String {
        Self::fill(
            &self.fs_moved,
            &[("from", from.to_string()), ("to", to.to_string())],
        )
    }

    pub fn fs_wrote(&self, path: &str, bytes: usize) -> String {
        Self::fill(
            &self.fs_wrote,
            &[("path", path.to_string()), ("bytes", bytes.to_string())],
        )
    }

    /// Model-visible hint replacing an old, large tool output during
    /// micro-compaction. `{tool}` is the tool name, `{chars}` the original
    /// character count.
    pub fn micro_compacted_output(&self, tool: &str, chars: usize) -> String {
        Self::fill(
            &self.micro_compacted_output,
            &[("tool", tool.to_string()), ("chars", chars.to_string())],
        )
    }

    pub fn project_rules_truncated(&self, limit: usize) -> String {
        Self::fill(
            &self.project_rules_truncated,
            &[("limit", limit.to_string())],
        )
    }
}

impl Default for TextPack {
    fn default() -> Self {
        Self::en()
    }
}

/// Shared copy pack (held by RunConfig / ThreadConfig)
pub type SharedTextPack = Arc<TextPack>;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn en_defaults_are_english() {
        let pack = TextPack::en();
        assert_eq!(pack.unregistered_tool("mcp"), "Unregistered tool: mcp");
        assert_eq!(
            pack.policy_denied("exec"),
            "Tool 'exec' was denied by the safety policy"
        );
        assert_eq!(
            pack.user_denied(),
            "The user denied authorization for this operation"
        );
        assert_eq!(
            pack.missing_required_arg("path"),
            "Missing required argument: path"
        );
        assert!(pack
            .tool_call_unsupported()
            .contains("does not support tool calling"));
        assert_eq!(
            pack.invalid_project_root("enoent"),
            "Invalid project root: enoent"
        );
        assert!(pack
            .max_turns_exceeded(50)
            .contains("Maximum turn budget reached (50 turns)"));
        assert!(pack
            .max_tool_calls_exceeded(200)
            .contains("Maximum tool-call budget reached (200 calls)"));
        assert_eq!(pack.budget_exceeded(120), "Run timed out (budget 120s)");
        assert_eq!(
            pack.run_deadline_exceeded(1800),
            "Run deadline exceeded (max runtime 1800s)"
        );
        assert_eq!(pack.compaction_empty(), "Summary is empty");
        assert!(pack.compaction_prompt.contains("handover document"));
        assert_eq!(pack.memory_entry_line("likes Rust"), "- likes Rust");
        let section = pack.memory_section("- a\n- b");
        assert!(section.contains("REMEMBERED CONTEXT"));
        assert!(section.contains("- a\n- b"));
    }

    #[test]
    fn fs_defaults_are_verbatim_migrations() {
        // en values must stay byte-identical to the formerly hardcoded fs-tool
        // strings: default-registered behavior relies on zero drift.
        let pack = TextPack::en();
        assert_eq!(pack.fs_cancelled(), "cancelled");
        assert_eq!(pack.fs_missing_arg("pattern"), "missing pattern");
        assert_eq!(
            pack.fs_arg_int_range("limit", 1, 200),
            "limit must be an integer in 1..=200"
        );
        assert_eq!(
            pack.fs_arg_bool("case_sensitive"),
            "case_sensitive must be a boolean"
        );
        assert_eq!(pack.fs_invalid_regex("bad re"), "invalid regex: bad re");
        assert_eq!(
            pack.fs_invalid_include_glob("bad glob"),
            "invalid include glob: bad glob"
        );
        assert_eq!(pack.fs_invalid_glob("bad glob"), "invalid glob: bad glob");
        assert_eq!(pack.fs_no_matches(), "No matches found");
        assert_eq!(pack.fs_no_matching_files(), "No matching files found");
        assert_eq!(pack.fs_empty_directory(), "(empty directory)");
        assert_eq!(
            pack.fs_read_truncated(42, 1, 20, 21),
            "(42 lines in total; showing lines 1-20, truncated; use offset=21 to continue reading)"
        );
        assert_eq!(pack.fs_old_text_empty(), "old_text cannot be empty");
        assert!(pack
            .fs_stale_file("edit_file")
            .starts_with("file has changed on disk since it was last read"));
        assert!(pack
            .fs_stale_file("edit_file")
            .ends_with("then retry edit_file"));
        assert!(pack
            .fs_edit_not_found("a.txt", 12, "CRLF")
            .starts_with("old_text not found in a.txt (12 bytes, CRLF line endings)"));
        assert!(pack
            .fs_edit_multiple(2, "1, 3")
            .starts_with("old_text matched 2 occurrences (lines: 1, 3)"));
        assert_eq!(
            pack.fs_edit_replaced(2, 4),
            "Replaced 2 occurrence(s) (starting at line 4)"
        );
        assert!(pack
            .fs_write_needs_baseline("a.txt")
            .starts_with("a.txt already exists but has not been read"));
        assert_eq!(
            pack.fs_source_missing("x.md"),
            "source does not exist: x.md"
        );
        assert_eq!(
            pack.fs_target_exists("y.md"),
            "target already exists, not overwriting: y.md"
        );
        assert_eq!(pack.fs_copied("a", "b"), "Copied a → b");
        assert_eq!(pack.fs_moved("a", "b"), "Moved a → b");
        assert_eq!(pack.fs_created("sub"), "Created directory sub");
        assert_eq!(pack.fs_wrote("a.txt", 5), "Wrote a.txt (5 bytes)");
    }

    #[test]
    fn fs_zh_translations_present() {
        let pack = TextPack::zh();
        assert_eq!(pack.fs_cancelled(), "已取消");
        assert_eq!(pack.fs_missing_arg("pattern"), "缺少参数: pattern");
        assert_eq!(
            pack.fs_arg_int_range("limit", 1, 200),
            "limit 必须是 1..=200 范围内的整数"
        );
        assert_eq!(
            pack.fs_arg_bool("case_sensitive"),
            "case_sensitive 必须是布尔值"
        );
        assert_eq!(pack.fs_invalid_regex("坏正则"), "正则表达式无效: 坏正则");
        assert_eq!(
            pack.fs_invalid_include_glob("坏 glob"),
            "include glob 无效: 坏 glob"
        );
        assert_eq!(pack.fs_invalid_glob("坏 glob"), "glob 无效: 坏 glob");
        assert_eq!(pack.fs_no_matches(), "未找到匹配项");
        assert_eq!(pack.fs_no_matching_files(), "未找到匹配的文件");
        assert_eq!(pack.fs_empty_directory(), "（空目录）");
        assert_eq!(
            pack.fs_read_truncated(42, 1, 20, 21),
            "（共 42 行；当前显示第 1-20 行，已截断；使用 offset=21 继续读取）"
        );
        assert_eq!(pack.fs_old_text_empty(), "old_text 不能为空");
        assert!(pack
            .fs_stale_file("edit_file")
            .starts_with("文件在上次读取后"));
        assert!(pack
            .fs_stale_file("edit_file")
            .ends_with("然后重试 edit_file"));
        assert!(pack
            .fs_edit_not_found("a.txt", 12, "CRLF")
            .starts_with("在 a.txt 中未找到 old_text（12 字节，CRLF 行尾）"));
        assert!(pack.fs_edit_multiple(2, "1, 3").contains("2 处"));
        assert_eq!(pack.fs_edit_replaced(2, 4), "已替换 2 处（起始行 4）");
        assert!(pack.fs_write_needs_baseline("a.txt").contains("尚未读取"));
        assert_eq!(pack.fs_source_missing("x.md"), "源路径不存在: x.md");
        assert_eq!(
            pack.fs_target_exists("y.md"),
            "目标路径已存在，不会覆盖: y.md"
        );
        assert!(pack
            .fs_path_control_char("from", "'\\t' U+0009")
            .contains("控制字符"));
        assert!(pack
            .fs_path_control_char("from", "'\\t' U+0009")
            .contains("U+0009"));
        assert_eq!(pack.fs_copied("a", "b"), "已复制 a → b");
        assert_eq!(pack.fs_moved("a", "b"), "已移动 a → b");
        assert_eq!(pack.fs_created("sub"), "已创建目录 sub");
        assert_eq!(pack.fs_wrote("a.txt", 5), "已写入 a.txt（5 字节）");
    }

    #[test]
    fn zh_defaults_match_historical_strings() {
        let pack = TextPack::zh();
        assert_eq!(pack.unregistered_tool("mcp"), "未注册的工具: mcp");
        assert_eq!(pack.policy_denied("exec"), "工具 'exec' 被安全策略拒绝执行");
        assert_eq!(pack.user_denied(), "用户拒绝了本次操作授权");
        assert_eq!(pack.missing_required_arg("path"), "缺少必填参数: path");
        assert!(pack.tool_call_unsupported().contains("不支持工具调用"));
        assert_eq!(
            pack.invalid_project_root("enoent"),
            "项目根目录无效: enoent"
        );
        assert_eq!(
            pack.max_turns_exceeded(50),
            "已达最大轮数（50 轮），任务未完成；可提高轮数上限或拆小任务重试"
        );
        assert_eq!(
            pack.max_tool_calls_exceeded(200),
            "已达最大工具调用数（200 次），任务未完成；请拆小任务重试"
        );
        assert_eq!(pack.budget_exceeded(120), "运行超时（预算 120s）");
        assert_eq!(
            pack.run_deadline_exceeded(1800),
            "已达运行时限（最长 1800s）"
        );
        assert_eq!(pack.compaction_empty(), "摘要为空");
        assert!(pack.compaction_prompt.contains("交接文档"));
        assert_eq!(pack.memory_entry_line("喜欢 Rust"), "- 喜欢 Rust");
        let section = pack.memory_section("- 甲\n- 乙");
        assert!(section.contains("记忆上下文"));
        assert!(section.contains("- 甲\n- 乙"));
    }

    #[test]
    fn custom_pack_replaces_text_for_injection() {
        // Host injects its own copy: mechanism verification only
        let mut pack = TextPack::en();
        pack.unregistered_tool = "Unknown tool: {name}".into();
        pack.max_turns_exceeded = "Turn budget exhausted ({max_turns})".into();
        assert_eq!(pack.unregistered_tool("mcp"), "Unknown tool: mcp");
        assert_eq!(pack.max_turns_exceeded(7), "Turn budget exhausted (7)");
        // Uncovered templates keep the default
        assert_eq!(
            pack.user_denied(),
            "The user denied authorization for this operation"
        );
    }

    #[test]
    fn placeholders_in_values_do_not_recursively_expand() {
        // A value containing {tool} must not be substituted again
        // (injection-proof; substitution is one-way, single-level)
        let pack = TextPack::en();
        let msg = pack.policy_denied("{user_denied}");
        assert_eq!(msg, "Tool '{user_denied}' was denied by the safety policy");
    }

    #[test]
    fn default_trait_is_en() {
        assert_eq!(
            TextPack::default().user_denied(),
            TextPack::en().user_denied()
        );
    }
}
