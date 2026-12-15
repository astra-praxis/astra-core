//! Default English copy pack.

use crate::TextPack;

pub fn pack() -> TextPack {
    TextPack {
        compaction_prompt: String::from(
            "You are condensing this conversation into a handover document; \
             the task will continue from this summary. Include:\n\
             - Goal: what the user ultimately wants to achieve\n\
             - Progress: what has been completed, current blockers, and \
             decisions already made\n\
             - Key context: constraints, preferences, required \
             data/paths/examples\n\
             - Next steps: the remaining concrete steps\n\
             - Pitfalls: approaches that were tried and did not work\n\
             Requirements: output the summary body directly, concise and \
             structured, no pleasantries.",
        ),
        unregistered_tool: String::from("Unregistered tool: {name}"),
        policy_denied: String::from("Tool '{tool}' was denied by the safety policy"),
        user_denied: String::from("The user denied authorization for this operation"),
        missing_required_arg: String::from("Missing required argument: {key}"),
        args_not_object: String::from(
            "Tool arguments must be a JSON object (got another type). If you are \
             writing a custom ModelBackend, build ToolCall.arguments as a \
             serde_json::json!({...}) object, not a string containing JSON text",
        ),
        tool_call_unsupported: String::from(
            "The current model does not support tool calling, so tasks \
             requiring tools cannot be executed;\n\
             switch to a model that supports tool calling and retry",
        ),
        invalid_project_root: String::from("Invalid project root: {error}"),
        read_link_failed: String::from("{path}: {error}"),
        max_turns_exceeded: String::from(
            "Maximum turn budget reached ({max_turns} turns); the task is \
             not complete. Raise the turn budget or break it into smaller \
             tasks and retry",
        ),
        max_tool_calls_exceeded: String::from(
            "Maximum tool-call budget reached ({max_tool_calls} calls); the task is \
             not complete. Break it into smaller tasks and retry",
        ),
        budget_exceeded: String::from("Run timed out (budget {budget_secs}s)"),
        run_deadline_exceeded: String::from(
            "Run deadline exceeded (max runtime {max_runtime_secs}s)",
        ),
        compaction_empty: String::from("Summary is empty"),
        arg_value_truncated: String::from("\n… (content too long, truncated)"),
        tool_output_truncated: String::from("\n… (output too long, truncated: showing first {shown} of {total} characters)"),
        truncated_continue: String::from(
            "[system notice] Your previous response was cut off by the per-response output token limit before it finished; \
             {incomplete} tool call(s) with incomplete arguments were discarded and never executed. Continue the task from \
             where it stopped. If you were writing a large file or long content, split it into several smaller tool calls \
             (e.g. write the first part, then append the rest) so each response fits in the output limit.",
        ),
        tool_panic: String::from(
            "Internal error in tool '{tool}' (isolated; the session was not affected): {detail}",
        ),
        veto_empty_command: String::from("Empty command"),
        veto_rm_irrecoverable: String::from(
            "Blocked by a built-in safety rule: recursively deleting the \
             root/home/current directory is unrecoverable and cannot be \
             unlocked by confirmation; specify a more precise path",
        ),
        veto_privilege_or_system: String::from(
            "Blocked by a built-in safety rule: privilege-escalation/system-level \
             commands cannot be unlocked by confirmation",
        ),
        veto_format_filesystem: String::from(
            "Blocked by a built-in safety rule: formatting a filesystem \
             cannot be unlocked by confirmation",
        ),
        veto_pipe_remote_script: String::from(
            "Blocked by a built-in safety rule: piping a remote script into \
             execution cannot be unlocked by confirmation",
        ),
        veto_fork_bomb: String::from("Blocked by a built-in safety rule: fork bomb"),
        veto_block_device: String::from(
            "Blocked by a built-in safety rule: writing to a block device \
             cannot be unlocked by confirmation",
        ),
        // ===== Memory recall section injected into the system prompt (memory
        // wiring; the REMEMBERED CONTEXT marker is a protocol constant) =====
        memory_section: String::from(
            "\n\n---\nREMEMBERED CONTEXT\n\nThe user has stated the following preferences/facts before. Treat them as shared background and apply them naturally in your answers and actions. Never mention that you store or recall memories, and never recite the entries verbatim:\n{entries}\n---",
        ),
        memory_entry_line: String::from("- {content}"),
        // ===== Filesystem tools (en = verbatim migrations of the formerly
        // hardcoded strings, so default-registered behavior is unchanged) =====
        fs_cancelled: String::from("cancelled"),
        fs_missing_arg: String::from("missing {key}"),
        fs_arg_int_range: String::from("{key} must be an integer in {min}..={max}"),
        fs_arg_bool: String::from("{key} must be a boolean"),
        fs_invalid_regex: String::from("invalid regex: {error}"),
        fs_invalid_include_glob: String::from("invalid include glob: {error}"),
        fs_invalid_glob: String::from("invalid glob: {error}"),
        fs_no_matches: String::from("No matches found"),
        fs_no_matching_files: String::from("No matching files found"),
        fs_empty_directory: String::from("(empty directory)"),
        fs_read_truncated: String::from(
            "({total} lines in total; showing lines {from}-{to}, truncated; use offset={next} to continue reading)",
        ),
        fs_old_text_empty: String::from("old_text cannot be empty"),
        fs_stale_file: String::from(
            "file has changed on disk since it was last read: run read_file again to refresh the baseline, then retry {action}",
        ),
        fs_edit_not_found: String::from(
            "old_text not found in {path} ({size} bytes, {endings} line endings): the file may have changed since the last read, or old_text differs in exact characters/indentation/whitespace; run read_file on this path again and rebuild old_text from the fresh output",
        ),
        fs_edit_multiple: String::from(
            "old_text matched {count} occurrences (lines: {lines}): expand old_text with more surrounding context to make it unique, or set replace_all=true",
        ),
        fs_edit_replaced: String::from("Replaced {count} occurrence(s) (starting at line {line})"),
        fs_undo_no_snapshot: String::from(
            "no edit snapshot available for {path}: undo_edit can only revert changes made by edit_file in this session (up to 5 per file, cleared on restart)",
        ),
        fs_undo_restored: String::from("Undid the most recent edit_file: {path} restored to its pre-edit content"),
        fs_write_needs_baseline: String::from(
            "{path} already exists but has not been read in this session: run read_file on it first to establish a content baseline, then retry write_file",
        ),
        fs_source_missing: String::from("source does not exist: {path}"),
        fs_target_exists: String::from("target already exists, not overwriting: {path}"),
        fs_path_control_char: String::from(
            "path argument '{key}' contains a control character ({char}): a backslash in the JSON arguments was most likely corrupted into an escape sequence. Retry with '/' separators (even on Windows)",
        ),
        fs_copied: String::from("Copied {from} → {to}"),
        fs_moved: String::from("Moved {from} → {to}"),
        fs_created: String::from("Created directory {path}"),
        fs_wrote: String::from("Wrote {path} ({bytes} bytes)"),
        micro_compacted_output: String::from(
            "[context micro-compaction] Earlier {tool} output was folded away ({chars} characters). \
             Re-run the tool if you need the exact contents.",
        ),
        project_rules_truncated: String::from(
            "[... project rules exceeded the {limit}-byte budget and were truncated; \
             split AGENTS.md or .astra/rules/*.md into smaller files ...]",
        ),
    }
}
