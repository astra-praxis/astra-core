//! Filesystem built-in tools (modeled on the applicable subset of Zed's
//! crates/agent/src/tools/:
//! grep_tool → search_files, find_path_tool → find_path, edit_file_tool → edit_file,
//! copy_path_tool → copy_path, move_path_tool → move_path, create_directory_tool → create_directory).
//!
//! Design principles (consistent with the run loop / permission layer):
//! - Only operates on paths inside the project root (ensure_within_root as a
//!   backstop, including symlink escape detection)
//! - Search tools are read-only (default Allow); every mutating tool goes
//!   through Confirm (declared by the host in its policy)
//! - Directory traversal skips hidden dirs and common build outputs (same
//!   skip convention as the host's @ reference popup)
//! - Output is capped so huge projects cannot blow up the context

use crate::change_tracking::ChangeKind;
use crate::file_state::{atomic_write, identity_key, FileStateCache, StateCheck};
use crate::manifest::{ToolCategory, ToolRisk};
use crate::tool::{AgentTool, Artifact, ArtifactKind, ToolContext, ToolOutput};
use astra_error::{Error, Result};
use astra_permission::{ensure_within_root, SharedTextPack};
use serde_json::{json, Value};
use std::borrow::Cow;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;

fn tool_error(tool: &str, msg: impl Into<String>) -> Error {
    Error::Tool {
        tool: tool.into(),
        message: msg.into(),
    }
}

/// True when every `\n` in the text is preceded by `\r` (and there is at
/// least one newline). Mixed-ending files deliberately return false: no
/// guessing there.
fn is_uniform_crlf(text: &str) -> bool {
    let lf = text.matches('\n').count();
    lf > 0 && text.matches("\r\n").count() == lf
}

/// 1-based line number of a byte offset (offset must be on a char boundary).
fn line_number(text: &str, byte_pos: usize) -> usize {
    text[..byte_pos].matches('\n').count() + 1
}

/// Directories skipped while walking the project (the host's @ reference popup
/// uses the same convention; hidden directories are always skipped)
const SKIP_DIRS: &[&str] = &[
    "node_modules",
    ".git",
    "dist",
    "build",
    "target",
    ".next",
    ".nuxt",
    "__pycache__",
    ".venv",
    "venv",
    "vendor",
    "coverage",
    ".idea",
    ".vscode",
    ".cache",
    "out",
    ".output",
    "bin",
    "obj",
];

const MAX_DEPTH: u32 = 12;
const MAX_FILES: usize = 2000;

// These are safety ceilings, not a cached result-set size.
const MAX_ENTRIES: usize = 20_000;
const MAX_FILE_BYTES: usize = 2 * 1024 * 1024;
const MAX_READ_BYTES: usize = 32 * 1024 * 1024;
const MAX_OFFSET: usize = 1_000_000;

#[derive(Default)]
struct Scan {
    files: usize,
    entries: usize,
    bytes: usize,
    depth_budget: bool,
    file_budget: bool,
    entry_budget: bool,
    byte_budget: bool,
    large_files: usize,
    unreadable: usize,
}

impl Scan {
    fn truncated(&self) -> bool {
        self.depth_budget || self.file_budget || self.entry_budget || self.byte_budget
    }

    fn incomplete(&self) -> bool {
        self.truncated() || self.large_files > 0 || self.unreadable > 0
    }
}

fn check_cancel(token: &tokio_util::sync::CancellationToken, tool: &str, msg: &str) -> Result<()> {
    if token.is_cancelled() {
        return Err(tool_error(tool, msg.to_string()));
    }
    Ok(())
}

/// 模型可见的相对路径统一 POSIX 斜杠：Windows 的 `\` 在 JSON 里需转义、
/// 模型回传时易错，且与 collect_files 的 `/` 风格混用会产生
/// `docs\nested/spec.md` 这种混合分隔符。仅 Windows 生效——unix 文件名
/// 可能合法含 `\`，不可替换；Windows 文件名禁止含 `\`，替换无损。
/// Input-side arguments get the mirrored treatment in `path_input::path_arg`.
#[cfg(windows)]
fn posix_rel(p: &Path) -> String {
    p.to_string_lossy().replace('\\', "/")
}
#[cfg(not(windows))]
fn posix_rel(p: &Path) -> String {
    p.to_string_lossy().into_owned()
}

fn collect_files(
    base: &Path,
    token: &tokio_util::sync::CancellationToken,
    tool: &str,
    scan: &mut Scan,
    cancel_msg: &str,
) -> Result<Vec<String>> {
    #[allow(clippy::too_many_arguments)]
    fn walk(
        dir: &Path,
        rel: &str,
        depth: u32,
        token: &tokio_util::sync::CancellationToken,
        tool: &str,
        scan: &mut Scan,
        out: &mut Vec<String>,
        cancel_msg: &str,
    ) -> Result<()> {
        check_cancel(token, tool, cancel_msg)?;
        if depth >= MAX_DEPTH {
            scan.depth_budget = true;
            return Ok(());
        }
        let entries = match std::fs::read_dir(dir) {
            Ok(entries) => entries,
            Err(_) => {
                scan.unreadable += 1;
                return Ok(());
            }
        };
        let mut items = Vec::new();
        for entry in entries {
            check_cancel(token, tool, cancel_msg)?;
            if scan.entries >= MAX_ENTRIES {
                // Never retain an arbitrary read_dir prefix: its order is unspecified.
                scan.entry_budget = true;
                return Ok(());
            }
            scan.entries += 1;
            match entry {
                Ok(entry) => items.push(entry),
                Err(_) => scan.unreadable += 1,
            }
        }
        items.sort_by_key(|e| e.file_name());
        for entry in items {
            check_cancel(token, tool, cancel_msg)?;
            let file_type = match entry.file_type() {
                Ok(kind) => kind,
                Err(_) => {
                    scan.unreadable += 1;
                    continue;
                }
            };
            let name = entry.file_name().to_string_lossy().to_string();
            if name.starts_with('.') {
                continue;
            }
            let child_rel = if rel.is_empty() {
                name.clone()
            } else {
                format!("{rel}/{name}")
            };
            if file_type.is_dir() {
                if SKIP_DIRS.contains(&name.as_str()) {
                    continue;
                }
                walk(
                    &entry.path(),
                    &child_rel,
                    depth + 1,
                    token,
                    tool,
                    scan,
                    out,
                    cancel_msg,
                )?;
            } else if file_type.is_file() {
                if scan.files >= MAX_FILES {
                    scan.file_budget = true;
                    return Ok(());
                }
                scan.files += 1;
                out.push(child_rel);
            }
            if scan.file_budget || scan.entry_budget {
                break;
            }
        }
        Ok(())
    }
    let mut out = Vec::new();
    walk(base, "", 0, token, tool, scan, &mut out, cancel_msg)?;
    out.sort();
    Ok(out)
}

struct Page {
    offset: usize,
    limit: usize,
    explicit: bool,
    seen: usize,
    more: bool,
    rows: Vec<String>,
}

impl Page {
    fn new(args: &Value, tool: &str, texts: &SharedTextPack) -> Result<Self> {
        fn bounded(
            args: &Value,
            key: &str,
            default: usize,
            min: usize,
            max: usize,
            tool: &str,
            texts: &SharedTextPack,
        ) -> Result<usize> {
            match args.get(key) {
                None => Ok(default),
                Some(v) => v
                    .as_u64()
                    .filter(|v| *v >= min as u64 && *v <= max as u64)
                    .map(|v| v as usize)
                    .ok_or_else(|| tool_error(tool, texts.fs_arg_int_range(key, min, max))),
            }
        }
        Ok(Self {
            offset: bounded(args, "offset", 0, 0, MAX_OFFSET, tool, texts)?,
            limit: bounded(args, "limit", 200, 1, 200, tool, texts)?,
            explicit: args.get("offset").is_some() || args.get("limit").is_some(),
            seen: 0,
            more: false,
            rows: Vec::new(),
        })
    }

    // Only materialize the requested page; one extra match proves has_more.
    fn push(&mut self, row: impl FnOnce() -> String) -> bool {
        let index = self.seen;
        self.seen += 1;
        if index < self.offset {
            return false;
        }
        if self.rows.len() == self.limit {
            self.more = true;
            return true;
        }
        self.rows.push(row());
        false
    }

    fn finish(self, scan: &Scan, empty: &str) -> ToolOutput {
        let mut text = if self.rows.is_empty() {
            empty.to_string()
        } else {
            self.rows.join("\n")
        };
        if self.explicit || self.more || scan.incomplete() {
            let has_more = if self.more {
                "true"
            } else if scan.incomplete() {
                "unknown"
            } else {
                "false"
            };
            let next = if self.more {
                (self.offset + self.rows.len()).to_string()
            } else {
                "none".to_string()
            };
            text.push_str(&format!(
                "\n[search_meta offset={} limit={} returned={} has_more={} next_offset={} scan_budget_truncated={} depth_budget={} file_budget={} entry_budget={} byte_budget={} skipped_large_files={} unreadable={} scanned_files={} read_bytes={}]",
                self.offset, self.limit, self.rows.len(), has_more, next, scan.truncated(),
                scan.depth_budget, scan.file_budget, scan.entry_budget, scan.byte_budget,
                scan.large_files, scan.unreadable, scan.files, scan.bytes,
            ));
        }
        ToolOutput::from(text)
    }
}

fn read_search_file(
    path: &Path,
    token: &tokio_util::sync::CancellationToken,
    scan: &mut Scan,
    cancel_msg: &str,
) -> Result<Option<String>> {
    use std::io::Read;
    check_cancel(token, "search_files", cancel_msg)?;
    let mut file = match std::fs::File::open(path) {
        Ok(file) => file,
        Err(_) => {
            scan.unreadable += 1;
            return Ok(None);
        }
    };
    match file.metadata() {
        Ok(meta) if !meta.is_file() => {
            scan.unreadable += 1;
            return Ok(None);
        }
        Ok(meta) if meta.len() > MAX_FILE_BYTES as u64 => {
            scan.large_files += 1;
            return Ok(None);
        }
        Err(_) => {
            scan.unreadable += 1;
            return Ok(None);
        }
        _ => {}
    }
    let mut bytes = Vec::new();
    loop {
        check_cancel(token, "search_files", cancel_msg)?;
        let remaining = MAX_READ_BYTES - scan.bytes;
        if remaining == 0 {
            scan.byte_budget = true;
            return Ok(None);
        }
        let mut chunk = [0u8; 16 * 1024];
        let cap = chunk
            .len()
            .min(remaining)
            .min(MAX_FILE_BYTES + 1 - bytes.len());
        let n = match file.read(&mut chunk[..cap]) {
            Ok(n) => n,
            Err(_) => {
                scan.unreadable += 1;
                return Ok(None);
            }
        };
        scan.bytes += n;
        if n == 0 {
            break;
        }
        bytes.extend_from_slice(&chunk[..n]);
        if bytes.len() > MAX_FILE_BYTES {
            scan.large_files += 1;
            return Ok(None);
        }
    }
    if bytes.iter().take(1024).any(|&b| b == 0) {
        return Ok(None);
    }
    Ok(String::from_utf8(bytes).ok())
}

// ===== search_files (models Zed's GrepTool) =====

struct SearchFiles {
    root: PathBuf,
    texts: SharedTextPack,
}

/// Content search: regex-matches file contents, outputting `relpath:line: content`.
/// Optional include glob filters file names (e.g. `*.md`).
#[async_trait::async_trait]
impl AgentTool for SearchFiles {
    fn name(&self) -> &str {
        "search_files"
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Filesystem
    }

    fn risk(&self) -> ToolRisk {
        ToolRisk::Low
    }
    fn description(&self) -> &str {
        "Search file contents in the project by regex, returning \"path:line: content\". path may be a directory or a single file; \
         use include to filter files and case_sensitive to control case; offset/limit pagination (max 200 rows). \
                  search_meta distinguishes pagination from scan-budget truncation; when has_more=unknown, narrow path/include"
    }
    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "offset": { "type": "integer", "minimum": 0, "maximum": MAX_OFFSET, "default": 0 },
                "limit": { "type": "integer", "minimum": 1, "maximum": 200, "default": 200 },
                "pattern": { "type": "string", "description": "Regular expression" },
                "case_sensitive": { "type": "boolean", "default": true },
                "path": { "type": "string", "description": "Subdirectory to limit the search to, default \".\" (project root); always use '/' separators (a raw backslash corrupts the JSON argument)" },
                "include": { "type": "string", "description": "Optional: file name glob filter, e.g. \"*.md\"" }
            },
            "required": ["pattern"]
        })
    }
    async fn call(&self, args: Value, ctx: &ToolContext) -> Result<ToolOutput> {
        let pattern = args
            .get("pattern")
            .and_then(|v| v.as_str())
            .ok_or_else(|| tool_error("search_files", self.texts.fs_missing_arg("pattern")))?;
        let sub = args.get("path").and_then(|v| v.as_str()).unwrap_or(".");
        let include = args.get("include").and_then(|v| v.as_str());

        let mut page = Page::new(&args, "search_files", &self.texts)?;
        let case_sensitive = match args.get("case_sensitive") {
            None => true,
            Some(Value::Bool(value)) => *value,
            Some(_) => {
                return Err(tool_error(
                    "search_files",
                    self.texts.fs_arg_bool("case_sensitive"),
                ))
            }
        };
        let re = regex::RegexBuilder::new(pattern)
            .case_insensitive(!case_sensitive)
            .build()
            .map_err(|e| tool_error("search_files", self.texts.fs_invalid_regex(&e.to_string())))?;
        let matcher = match include {
            Some(g) => Some(glob::Pattern::new(g).map_err(|e| {
                tool_error(
                    "search_files",
                    self.texts.fs_invalid_include_glob(&e.to_string()),
                )
            })?),
            None => None,
        };
        // The target directory is the file base; list the first few entries.
        // `ensure_within_root` already returns the root-joined path.
        let sub = crate::path_input::path_arg("search_files", "path", sub, &self.texts)?;
        let base = ensure_within_root(&self.root, &sub)?;
        // path may point to a single file (a common model usage): search only
        // that file
        let single_file = base.is_file();
        // Paths output to the model must be relative to the project root (so
        // they can be fed straight into read_file); no prefix when base == root.
        // For single-file search, rel is already relative to the project root,
        // so the prefix must be empty.
        let prefix = if single_file || base == self.root {
            String::new()
        } else {
            format!(
                "{}/",
                posix_rel(base.strip_prefix(&self.root).unwrap_or(Path::new("")))
            )
        };
        // Walk and read files synchronously inside a blocking task to avoid
        // occupying async threads
        let root = self.root.clone();
        // For a single file, rel is relative to the project root (prefix already
        // carries the subdirectory); for a directory, rel is relative to base
        let file_base = if single_file {
            root.clone()
        } else {
            base.clone()
        };
        let token = ctx.cancelled.clone();
        let texts = self.texts.clone();
        tokio::task::spawn_blocking(move || -> Result<ToolOutput> {
            let cancel_msg = texts.fs_cancelled();
            check_cancel(&token, "search_files", &cancel_msg)?;
            let mut scan = Scan::default();
            let files = if single_file {
                scan.files = 1;
                vec![posix_rel(base.strip_prefix(&root).unwrap_or(&base))]
            } else {
                collect_files(&base, &token, "search_files", &mut scan, &cancel_msg)?
            };
            'files: for rel in files {
                check_cancel(&token, "search_files", &cancel_msg)?;
                // Preserve the existing explicit-file behavior: include filters directory searches only.
                if !single_file
                    && matcher
                        .as_ref()
                        .is_some_and(|m| !m.matches_path(Path::new(&rel)))
                {
                    continue;
                }
                let path = file_base.join(&rel);
                ensure_within_root(&root, &path)?;
                let Some(text) = read_search_file(&path, &token, &mut scan, &cancel_msg)? else {
                    if scan.byte_budget {
                        break;
                    }
                    continue;
                };
                for (i, line) in text.lines().enumerate() {
                    check_cancel(&token, "search_files", &cancel_msg)?;
                    if re.is_match(line)
                        && page.push(|| format!("{prefix}{rel}:{}: {}", i + 1, line.trim_end()))
                    {
                        break 'files;
                    }
                }
            }
            check_cancel(&token, "search_files", &cancel_msg)?;
            Ok(page.finish(&scan, &texts.fs_no_matches()))
        })
        .await
        .map_err(|e| tool_error("search_files", e.to_string()))?
    }
}

// ===== find_path (models Zed's FindPathTool) =====

struct FindPath {
    root: PathBuf,
    texts: SharedTextPack,
}

#[async_trait::async_trait]
impl AgentTool for FindPath {
    fn name(&self) -> &str {
        "find_path"
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Filesystem
    }

    fn risk(&self) -> ToolRisk {
        ToolRisk::Low
    }
    fn description(&self) -> &str {
        "Find file paths in the project by glob pattern (e.g. \"**/*.md\", \"src/**/*.rs\", \"README*\"). \
                 offset/limit pagination (max 200 rows); search_meta reports scan-budget truncation; unknown does not mean there are no more results"
    }
    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "offset": { "type": "integer", "minimum": 0, "maximum": MAX_OFFSET, "default": 0 },
                "limit": { "type": "integer", "minimum": 1, "maximum": 200, "default": 200 },
                "pattern": { "type": "string", "description": "Glob pattern matched against relative paths; ** crosses directories, * does not cross /" },
                "path": { "type": "string", "description": "Subdirectory to limit the search to, default \".\" (project root); always use '/' separators (a raw backslash corrupts the JSON argument)" }
            },
            "required": ["pattern"]
        })
    }
    async fn call(&self, args: Value, ctx: &ToolContext) -> Result<ToolOutput> {
        let pattern = args
            .get("pattern")
            .and_then(|v| v.as_str())
            .ok_or_else(|| tool_error("find_path", self.texts.fs_missing_arg("pattern")))?;
        let sub = args.get("path").and_then(|v| v.as_str()).unwrap_or(".");
        let glob = glob::Pattern::new(pattern)
            .map_err(|e| tool_error("find_path", self.texts.fs_invalid_glob(&e.to_string())))?;
        let sub = crate::path_input::path_arg("find_path", "path", sub, &self.texts)?;
        let base = ensure_within_root(&self.root, &sub)?;
        // Paths output to the model must be relative to the project root (so
        // they can be fed straight into read_file); no prefix when base == root.
        // Glob matching still uses base-relative paths, so the "* does not
        // cross /" semantics are not broken by the subpath prefix
        let prefix = if base == self.root {
            String::new()
        } else {
            format!(
                "{}/",
                posix_rel(base.strip_prefix(&self.root).unwrap_or(Path::new("")))
            )
        };

        let mut page = Page::new(&args, "find_path", &self.texts)?;
        let token = ctx.cancelled.clone();
        let root = self.root.clone();
        let texts = self.texts.clone();
        tokio::task::spawn_blocking(move || -> Result<ToolOutput> {
            let cancel_msg = texts.fs_cancelled();
            let mut scan = Scan::default();
            let files = collect_files(&base, &token, "find_path", &mut scan, &cancel_msg)?;
            for rel in files {
                check_cancel(&token, "find_path", &cancel_msg)?;
                if glob.matches_path(Path::new(&rel)) {
                    ensure_within_root(&root, &base.join(&rel))?;
                    if page.push(|| format!("{prefix}{rel}")) {
                        break;
                    }
                }
            }
            check_cancel(&token, "find_path", &cancel_msg)?;
            Ok(page.finish(&scan, &texts.fs_no_matching_files()))
        })
        .await
        .map_err(|e| tool_error("find_path", e.to_string()))?
    }
}

// ===== edit_file (models Zed's EditFileTool: exact replacement, avoids
// rewriting the whole file) =====
// ===== edit_file (models Zed's EditFileTool; single-shot exact matching) =====

/// Number of snapshots retained per file (bounded memory; a longer history
/// belongs in git, not in a tool-side safety net).
const EDIT_SNAPSHOTS_PER_FILE: usize = 5;

/// In-memory pre-edit snapshots keyed by filesystem identity, shared between
/// `edit_file` (producer) and `undo_edit` (consumer). This is a short-lived
/// safety net for undoing a bad edit, not a version-history feature: it lives
/// in RAM only and is cleared when the process restarts.
#[derive(Default)]
pub(crate) struct EditHistory {
    snapshots: std::sync::Mutex<HashMap<PathBuf, Vec<EditSnapshot>>>,
}

struct EditSnapshot {
    rel_path: String,
    content: String,
}

impl EditHistory {
    fn push(&self, key: PathBuf, rel_path: String, content: String) {
        // Recover from a poisoned lock instead of panicking: a panic in one
        // concurrent tool call must not take down edit_file / undo_edit for
        // every other session (same policy as FileStateCache/ChangeTracker).
        let mut map = self
            .snapshots
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let stack = map.entry(key).or_default();
        if stack.len() >= EDIT_SNAPSHOTS_PER_FILE {
            stack.remove(0);
        }
        stack.push(EditSnapshot { rel_path, content });
    }

    fn pop(&self, key: &PathBuf) -> Option<EditSnapshot> {
        self.snapshots
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .get_mut(key)
            .and_then(|s| s.pop())
    }
}

pub(crate) struct EditFile {
    root: PathBuf,
    cache: Arc<FileStateCache>,
    history: Arc<EditHistory>,
    texts: SharedTextPack,
}

#[async_trait::async_trait]
impl AgentTool for EditFile {
    fn name(&self) -> &str {
        "edit_file"
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Filesystem
    }

    fn risk(&self) -> ToolRisk {
        ToolRisk::Medium
    }
    fn description(&self) -> &str {
        "Edit a text file in the project: replace old_text with new_text exactly. \
         old_text must match the file content exactly (including indentation and newlines); a unique match is replaced directly; \
         when multiple matches exist, set replace_all=true or include more surrounding context in old_text to make it unique. \
         The file is rejected if it changed on disk since the last read_file: read it again and rebuild old_text from the fresh output. \
         CRLF files accept LF-only old_text via deterministic line-ending adaptation; no fuzzy matching is performed. \
         The result includes a unified diff of the change (with line numbers) for review"
    }
    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "Path relative to the project root; always use '/' separators (a raw backslash corrupts the JSON argument)" },
                "old_text": { "type": "string", "description": "The original text to replace (must match the file content character-for-character)" },
                "new_text": { "type": "string", "description": "The replacement text" },
                "replace_all": { "type": "boolean", "description": "Replace all matches, default false (errors when multiple matches exist and this is not set)" }
            },
            "required": ["path", "old_text", "new_text"]
        })
    }
    async fn call(&self, args: Value, ctx: &ToolContext) -> Result<ToolOutput> {
        let path = args
            .get("path")
            .and_then(|v| v.as_str())
            .ok_or_else(|| tool_error("edit_file", self.texts.fs_missing_arg("path")))?;
        let old_text = args
            .get("old_text")
            .and_then(|v| v.as_str())
            .ok_or_else(|| tool_error("edit_file", self.texts.fs_missing_arg("old_text")))?;
        let new_text = args
            .get("new_text")
            .and_then(|v| v.as_str())
            .ok_or_else(|| tool_error("edit_file", self.texts.fs_missing_arg("new_text")))?;
        let replace_all = args
            .get("replace_all")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        if old_text.is_empty() {
            return Err(tool_error("edit_file", self.texts.fs_old_text_empty()));
        }

        let target_input = crate::path_input::path_arg("edit_file", "path", path, &self.texts)?;
        let full = ensure_within_root(&self.root, &target_input)?;
        // `full` is already root-joined; do not join onto self.root again.
        let target = full;
        // Lock/baseline key is the filesystem identity so the same file reached
        // through different spellings (`..`, symlink dirs, case) shares state.
        let key = identity_key(&target)
            .await
            .map_err(|e| tool_error("edit_file", e.to_string()))?;

        // Serialize validate → match → write for this path so concurrent tool
        // calls cannot interleave their read-modify-write cycles.
        let _guard = self.cache.lock_path(&key).await;
        // Same ceiling as read_file: never buffer a huge file just to match
        // old_text (a 500 MB log would OOM a small daemon host).
        let len = tokio::fs::metadata(&target)
            .await
            .map_err(|e| tool_error("edit_file", e.to_string()))?
            .len();
        if len > crate::file_state::MAX_TEXT_FILE_BYTES {
            return Err(tool_error(
                "edit_file",
                format!(
                    "file is too large to edit in place ({} MB > {} MB limit); use shell tools or split the change",
                    len / 1024 / 1024,
                    crate::file_state::MAX_TEXT_FILE_BYTES / 1024 / 1024
                ),
            ));
        }
        let content = tokio::fs::read_to_string(&target)
            .await
            .map_err(|e| tool_error("edit_file", e.to_string()))?;
        if self.cache.check(&key, content.as_bytes()) == StateCheck::Drift {
            return Err(tool_error(
                "edit_file",
                self.texts.fs_stale_file("edit_file"),
            ));
        }

        // Deterministic matching only: exact bytes, plus two safe fallbacks —
        // CRLF adaptation (file uniformly CRLF, old_text LF-only) and BOM-aware
        // stripping when the model copied the invisible BOM from read_file
        // output. No fuzzy/similarity matching on purpose: a near-miss could
        // edit a similar-looking but semantically different place.
        let (hay, needle) = match old_text.strip_prefix('\u{feff}') {
            Some(stripped) => (
                content.strip_prefix('\u{feff}').unwrap_or(&content),
                stripped,
            ),
            None => (&content[..], old_text),
        };
        let bom_kept = hay.len() != content.len();
        let uniform_crlf = is_uniform_crlf(hay);
        let mut matched: Cow<str> = Cow::Borrowed(needle);
        let mut count = hay.matches(needle).count();
        if count == 0 && uniform_crlf && needle.contains('\n') && !needle.contains('\r') {
            let adapted = needle.replace('\n', "\r\n");
            let adapted_count = hay.matches(adapted.as_str()).count();
            if adapted_count > 0 {
                count = adapted_count;
                matched = Cow::Owned(adapted);
            }
        }

        if count == 0 {
            let endings = if uniform_crlf {
                "CRLF"
            } else if hay.contains("\r\n") {
                "mixed CRLF/LF"
            } else {
                "LF"
            };
            return Err(tool_error(
                "edit_file",
                self.texts.fs_edit_not_found(path, hay.len(), endings),
            ));
        }
        if count > 1 && !replace_all {
            let mut lines: Vec<usize> = Vec::new();
            for (pos, _) in hay.match_indices(matched.as_ref()) {
                lines.push(line_number(hay, pos));
                if lines.len() >= 8 {
                    break;
                }
            }
            let lines = lines
                .iter()
                .map(|l| l.to_string())
                .collect::<Vec<_>>()
                .join(", ");
            return Err(tool_error(
                "edit_file",
                self.texts.fs_edit_multiple(count, &lines),
            ));
        }

        // Keep the file's CRLF style intact: normalize then re-convert so an
        // LF-only new_text cannot introduce mixed line endings.
        let replacement = if uniform_crlf {
            new_text.replace("\r\n", "\n").replace('\n', "\r\n")
        } else {
            new_text.to_string()
        };

        let first_pos = hay.find(matched.as_ref()).unwrap_or(0);
        let first_line = hay[..first_pos].matches('\n').count() + 1;
        let updated_hay = if replace_all {
            hay.replacen(matched.as_ref(), &replacement, usize::MAX)
        } else {
            hay.replacen(matched.as_ref(), &replacement, 1)
        };
        let updated = if bom_kept {
            // old_text carried the BOM: the BOM stays outside the replacement
            // region and is re-prepended instead of being dropped.
            format!("\u{feff}{updated_hay}")
        } else {
            updated_hay
        };

        // Snapshot the pre-edit content (bounded stack per file) so undo_edit
        // can restore it. Only after this point may the file be modified.
        self.history
            .push(key.clone(), path.to_string(), content.clone());

        atomic_write(&target, updated.as_bytes())
            .await
            .map_err(|e| tool_error("edit_file", e.to_string()))?;
        // Advance the baseline only after the write actually succeeded.
        self.cache.record(&key, updated.as_bytes());
        // ChangeSet record: only after success; before-state is the disk
        // content read at the top of this call.
        self.cache.track_change(
            ctx.run_id.as_deref(),
            path,
            ChangeKind::Modified,
            "edit_file",
            Some(&content),
            Some(&updated),
            None,
        );

        // Artifact carries the whole-file unified diff (accurate for
        // replace_all too) plus the untruncated line stats from the change
        // regions (the rendered diff itself is capped at DIFF_MAX_LINES).
        let (diff, insertions, deletions) =
            match crate::diff::unified_diff_with_stats(&content, &updated, 3) {
                Some(d) => (d.text, d.insertions, d.deletions),
                None => (String::new(), 0, 0),
            };
        let mut metadata = json!({
            "mode": "edit",
            "insertions": insertions,
            "deletions": deletions,
        });
        if replacement != new_text {
            metadata["line_endings"] = json!("crlf");
        }
        let mut artifact =
            Artifact::new(ArtifactKind::FileChange, path.to_string()).with_metadata(metadata);
        if !diff.is_empty() {
            artifact = artifact.with_preview(diff.clone());
        }

        // The diff rides in the output text as well: the model (and the user
        // reviewing the transcript) can verify what changed without re-reading
        // the file. It is size-capped by unified_diff itself.
        let mut text = self.texts.fs_edit_replaced(count, first_line);
        if !diff.is_empty() {
            text.push_str("\n\n");
            text.push_str(&diff);
        }

        Ok(ToolOutput::with_artifacts(text, vec![artifact]))
    }
}

// ===== undo_edit (restores the last pre-edit snapshot) =====

struct UndoEdit {
    root: PathBuf,
    cache: Arc<FileStateCache>,
    history: Arc<EditHistory>,
    texts: SharedTextPack,
}

#[async_trait::async_trait]
impl AgentTool for UndoEdit {
    fn name(&self) -> &str {
        "undo_edit"
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Filesystem
    }

    fn risk(&self) -> ToolRisk {
        ToolRisk::Medium
    }
    fn description(&self) -> &str {
        "Undo the most recent edit_file on a file: restore the content as it was \
         immediately before that edit. Only in-memory snapshots made by edit_file \
         in this session are available (up to 5 per file, oldest dropped first); \
         snapshots do not survive a restart and external (non-edit_file) changes \
         cannot be undone. Refuses when the file changed on disk after the edit, \
         so an undo never clobbers external modifications"
    }
    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "Path relative to the project root (must have been edited via edit_file in this session); always use '/' separators (a raw backslash corrupts the JSON argument)" }
            },
            "required": ["path"]
        })
    }
    async fn call(&self, args: Value, ctx: &ToolContext) -> Result<ToolOutput> {
        let path = arg_path(&args, "undo_edit", "path", &self.texts)?;
        let full = ensure_within_root(&self.root, &path)?;
        // `full` is already root-joined; do not join onto self.root again.
        let target = full;
        let key = identity_key(&target)
            .await
            .map_err(|e| tool_error("undo_edit", e.to_string()))?;
        // Check the ceiling before consuming the undo snapshot: an oversized
        // file must fail without losing the snapshot.
        let len = tokio::fs::metadata(&target)
            .await
            .map_err(|e| tool_error("undo_edit", e.to_string()))?
            .len();
        if len > crate::file_state::MAX_TEXT_FILE_BYTES {
            return Err(tool_error(
                "undo_edit",
                format!(
                    "file is too large to undo in place ({} MB > {} MB limit)",
                    len / 1024 / 1024,
                    crate::file_state::MAX_TEXT_FILE_BYTES / 1024 / 1024
                ),
            ));
        }

        let snapshot = self.history.pop(&key).ok_or_else(|| {
            tool_error(
                "undo_edit",
                self.texts.fs_undo_no_snapshot(&path.display().to_string()),
            )
        })?;

        let _guard = self.cache.lock_path(&key).await;
        let current = match tokio::fs::read_to_string(&target).await {
            Ok(c) => c,
            Err(e) => return Err(tool_error("undo_edit", e.to_string())),
        };
        if self.cache.check(&key, current.as_bytes()) == StateCheck::Drift {
            // Put the snapshot back: drift means the file was touched outside
            // edit_file; resolving that must not consume the undo state.
            self.history
                .push(key, snapshot.rel_path.clone(), snapshot.content.clone());
            return Err(tool_error(
                "undo_edit",
                self.texts.fs_stale_file("undo_edit"),
            ));
        }

        let (diff, insertions, deletions) =
            match crate::diff::unified_diff_with_stats(&current, &snapshot.content, 3) {
                Some(d) => (d.text, d.insertions, d.deletions),
                None => (String::new(), 0, 0),
            };

        atomic_write(&target, snapshot.content.as_bytes())
            .await
            .map_err(|e| tool_error("undo_edit", e.to_string()))?;
        self.cache.record(&key, snapshot.content.as_bytes());
        // ChangeSet record: an undo is itself a modification (its own
        // before-state is the post-edit content read above).
        self.cache.track_change(
            ctx.run_id.as_deref(),
            &snapshot.rel_path,
            ChangeKind::Modified,
            "undo_edit",
            Some(&current),
            Some(&snapshot.content),
            None,
        );

        let mut artifact = Artifact::new(ArtifactKind::FileChange, snapshot.rel_path.clone())
            .with_metadata(json!({
                "mode": "undo",
                "insertions": insertions,
                "deletions": deletions,
            }));
        if !diff.is_empty() {
            artifact = artifact.with_preview(diff.clone());
        }
        let mut text = self.texts.fs_undo_restored(&snapshot.rel_path);
        if !diff.is_empty() {
            text.push_str("\n\n");
            text.push_str(&diff);
        }
        Ok(ToolOutput::with_artifacts(text, vec![artifact]))
    }
}

// ===== copy_path (models Zed's CopyPathTool) =====

struct CopyPath {
    root: PathBuf,
    cache: Arc<FileStateCache>,
    texts: SharedTextPack,
}

#[async_trait::async_trait]
impl AgentTool for CopyPath {
    fn name(&self) -> &str {
        "copy_path"
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Filesystem
    }

    fn risk(&self) -> ToolRisk {
        ToolRisk::Medium
    }
    fn description(&self) -> &str {
        "Copy a file or directory within the project (directories are copied recursively). Errors when the target path already exists; never overwrites"
    }
    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "from": { "type": "string", "description": "Source path (relative to the project root; always use '/' separators — a raw backslash corrupts the JSON argument)" },
                "to": { "type": "string", "description": "Target path (relative to the project root; must not already exist; always use '/' separators)" }
            },
            "required": ["from", "to"]
        })
    }
    async fn call(&self, args: Value, ctx: &ToolContext) -> Result<ToolOutput> {
        let from = arg_path(&args, "copy_path", "from", &self.texts)?;
        let to = arg_path(&args, "copy_path", "to", &self.texts)?;
        // ensure_within_root returns the root-joined path — use it directly.
        let src = ensure_within_root(&self.root, &from)?;
        let dst_rel = ensure_within_root(&self.root, &to)?;
        let dst = dst_rel.clone();

        if !src.exists() {
            return Err(tool_error(
                "copy_path",
                self.texts.fs_source_missing(&from.display().to_string()),
            ));
        }
        if dst.exists() {
            return Err(tool_error(
                "copy_path",
                self.texts.fs_target_exists(&to.display().to_string()),
            ));
        }

        copy_recursive(&src, &dst).await?;
        // A single-file copy is a known content version: register it so a
        // follow-up edit/write on the copy is protected like any other file.
        if src.is_file() {
            match read_trackable_bytes(&dst).await {
                Some(bytes) => {
                    if let Ok(key) = identity_key(&dst).await {
                        self.cache.record(&key, &bytes);
                    }
                    self.cache.track_change(
                        ctx.run_id.as_deref(),
                        &dst_rel.to_string_lossy(),
                        ChangeKind::Created,
                        "copy_path",
                        None,
                        Some(&String::from_utf8_lossy(&bytes)),
                        Some(&from.to_string_lossy()),
                    );
                }
                // Huge file: the streaming copy succeeded; record provenance only.
                None => self.cache.track_change(
                    ctx.run_id.as_deref(),
                    &dst_rel.to_string_lossy(),
                    ChangeKind::Created,
                    "copy_path",
                    None,
                    None,
                    Some(&from.to_string_lossy()),
                ),
            }
        } else {
            // Directory copy: provenance only, not restorable in v1.
            self.cache.track_change(
                ctx.run_id.as_deref(),
                &dst_rel.to_string_lossy(),
                ChangeKind::Created,
                "copy_path",
                None,
                None,
                Some(&from.to_string_lossy()),
            );
        }
        Ok(ToolOutput::with_artifacts(
            self.texts
                .fs_copied(&from.display().to_string(), &to.display().to_string()),
            vec![Artifact::new(
                ArtifactKind::FileChange,
                dst_rel.to_string_lossy().into_owned(),
            )
            .with_metadata(json!({
                "mode": "copy",
                "from": from.to_string_lossy(),
            }))],
        ))
    }
}

fn arg_path(args: &Value, tool: &str, key: &str, texts: &SharedTextPack) -> Result<PathBuf> {
    let raw = args
        .get(key)
        .and_then(|v| v.as_str())
        .ok_or_else(|| tool_error(tool, texts.fs_missing_arg(key)))?;
    // Control-character rejection + Windows separator unification (see
    // `path_input`): the first line of defense against backslash paths
    // corrupted by JSON escaping.
    crate::path_input::path_arg(tool, key, raw, texts)
}

/// Read a file for baseline/change tracking only when it fits the text
/// ceiling; larger files are still copied/moved by streaming OS calls but
/// are never buffered whole in memory.
async fn read_trackable_bytes(path: &Path) -> Option<Vec<u8>> {
    let meta = tokio::fs::metadata(path).await.ok()?;
    if meta.len() > crate::file_state::MAX_TEXT_FILE_BYTES {
        return None;
    }
    tokio::fs::read(path).await.ok()
}

async fn copy_recursive(src: &Path, dst: &Path) -> Result<()> {
    if src.is_dir() {
        tokio::fs::create_dir_all(dst)
            .await
            .map_err(|e| tool_error("copy_path", e.to_string()))?;
        let mut rd = tokio::fs::read_dir(src)
            .await
            .map_err(|e| tool_error("copy_path", e.to_string()))?;
        while let Some(e) = rd
            .next_entry()
            .await
            .map_err(|e| tool_error("copy_path", e.to_string()))?
        {
            let name = e.file_name();
            // Skip symlinks to avoid pulling in content outside the project
            if e.file_type().await.map(|t| t.is_symlink()).unwrap_or(true) {
                continue;
            }
            Box::pin(copy_recursive(&e.path(), &dst.join(name))).await?;
        }
        Ok(())
    } else {
        if let Some(parent) = dst.parent() {
            tokio::fs::create_dir_all(parent)
                .await
                .map_err(|e| tool_error("copy_path", e.to_string()))?;
        }
        tokio::fs::copy(src, dst)
            .await
            .map_err(|e| tool_error("copy_path", e.to_string()))?;
        Ok(())
    }
}

// ===== move_path (models Zed's MovePathTool) =====

struct MovePath {
    root: PathBuf,
    cache: Arc<FileStateCache>,
    texts: SharedTextPack,
}

#[async_trait::async_trait]
impl AgentTool for MovePath {
    fn name(&self) -> &str {
        "move_path"
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Filesystem
    }

    fn risk(&self) -> ToolRisk {
        ToolRisk::Medium
    }
    fn description(&self) -> &str {
        "Move or rename a file/directory within the project. Errors when the target path already exists; never overwrites"
    }
    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "from": { "type": "string", "description": "Source path (relative to the project root; always use '/' separators — a raw backslash corrupts the JSON argument)" },
                "to": { "type": "string", "description": "Target path (relative to the project root; must not already exist; always use '/' separators)" }
            },
            "required": ["from", "to"]
        })
    }
    async fn call(&self, args: Value, ctx: &ToolContext) -> Result<ToolOutput> {
        let from = arg_path(&args, "move_path", "from", &self.texts)?;
        let to = arg_path(&args, "move_path", "to", &self.texts)?;
        // ensure_within_root returns the root-joined path — use it directly.
        let src = ensure_within_root(&self.root, &from)?;
        let dst_rel = ensure_within_root(&self.root, &to)?;
        let dst = dst_rel.clone();

        if !src.exists() {
            return Err(tool_error(
                "move_path",
                self.texts.fs_source_missing(&from.display().to_string()),
            ));
        }
        if dst.exists() {
            return Err(tool_error(
                "move_path",
                self.texts.fs_target_exists(&to.display().to_string()),
            ));
        }
        if let Some(parent) = dst.parent() {
            tokio::fs::create_dir_all(parent)
                .await
                .map_err(|e| tool_error("move_path", e.to_string()))?;
        }
        // Resolve the source identity before the rename so removal matches
        // the key the baseline was registered under (canonical, not spelled).
        let src_key = identity_key(&src).await.ok();
        // Capture the source content before the rename so the ChangeSet can
        // restore (single files only; directories are provenance-only).
        let src_content = if src.is_file() {
            read_trackable_bytes(&src).await
        } else {
            None
        };
        let src_before = src_content
            .as_deref()
            .map(|b| String::from_utf8_lossy(b).into_owned());
        tokio::fs::rename(&src, &dst)
            .await
            .map_err(|e| tool_error("move_path", e.to_string()))?;
        // The baseline follows the file: the old path is gone, the new path
        // (single file) carries the content version it now has on disk.
        if let Some(key) = src_key {
            self.cache.remove(&key);
        }
        if src.is_file() {
            if let Some(bytes) = read_trackable_bytes(&dst).await {
                if let Ok(key) = identity_key(&dst).await {
                    self.cache.record(&key, &bytes);
                }
                self.cache.track_change(
                    ctx.run_id.as_deref(),
                    &from.to_string_lossy(),
                    ChangeKind::Deleted,
                    "move_path",
                    src_before.as_deref(),
                    None,
                    None,
                );
                self.cache.track_change(
                    ctx.run_id.as_deref(),
                    &dst_rel.to_string_lossy(),
                    ChangeKind::Created,
                    "move_path",
                    None,
                    Some(&String::from_utf8_lossy(&bytes)),
                    Some(&from.to_string_lossy()),
                );
            } else {
                // Huge file: moved by streaming rename; record provenance only.
                self.cache.track_change(
                    ctx.run_id.as_deref(),
                    &from.to_string_lossy(),
                    ChangeKind::Deleted,
                    "move_path",
                    None,
                    None,
                    None,
                );
                self.cache.track_change(
                    ctx.run_id.as_deref(),
                    &dst_rel.to_string_lossy(),
                    ChangeKind::Created,
                    "move_path",
                    None,
                    None,
                    Some(&from.to_string_lossy()),
                );
            }
        } else {
            // Directory move: provenance only, not restorable in v1.
            self.cache.track_change(
                ctx.run_id.as_deref(),
                &from.to_string_lossy(),
                ChangeKind::Deleted,
                "move_path",
                None,
                None,
                None,
            );
            self.cache.track_change(
                ctx.run_id.as_deref(),
                &dst_rel.to_string_lossy(),
                ChangeKind::Created,
                "move_path",
                None,
                None,
                Some(&from.to_string_lossy()),
            );
        }
        Ok(ToolOutput::with_artifacts(
            self.texts
                .fs_moved(&from.display().to_string(), &to.display().to_string()),
            vec![Artifact::new(
                ArtifactKind::FileChange,
                dst_rel.to_string_lossy().into_owned(),
            )
            .with_metadata(json!({
                "mode": "move",
                "from": from.to_string_lossy(),
            }))],
        ))
    }
}

// ===== create_directory (models Zed's CreateDirectoryTool) =====

struct CreateDirectory {
    root: PathBuf,
    texts: SharedTextPack,
}

#[async_trait::async_trait]
impl AgentTool for CreateDirectory {
    fn name(&self) -> &str {
        "create_directory"
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Filesystem
    }

    fn risk(&self) -> ToolRisk {
        ToolRisk::Medium
    }
    fn description(&self) -> &str {
        "Create a directory in the project (including parents, mkdir -p semantics)"
    }
    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "Directory path relative to the project root; always use '/' separators (a raw backslash corrupts the JSON argument)" }
            },
            "required": ["path"]
        })
    }
    async fn call(&self, args: Value, _ctx: &ToolContext) -> Result<ToolOutput> {
        let path = arg_path(&args, "create_directory", "path", &self.texts)?;
        let full = ensure_within_root(&self.root, &path)?;
        tokio::fs::create_dir_all(&full)
            .await
            .map_err(|e| tool_error("create_directory", e.to_string()))?;
        Ok(ToolOutput::from(
            self.texts.fs_created(&path.display().to_string()),
        ))
    }
}

/// Register all filesystem tools into the registry (call when a project root
/// exists).
/// Permissions: search_files / find_path are read-only Allow by default
/// (ToolPolicy::default already includes search_files); edit_file / copy_path /
/// move_path / create_directory are put into confirm_tools by the host.
/// Register the filesystem tools (requires a project root). Each call creates
/// its own file-state cache; use [`register_with_cache`] to share one cache
/// with `fs_basic::register` so read/edit/write see the same baselines.
pub fn register(reg: crate::tool::ToolRegistry, root: &Path) -> crate::tool::ToolRegistry {
    register_with_cache(
        reg,
        root,
        Arc::new(FileStateCache::default()),
        Arc::new(astra_permission::TextPack::default()),
    )
}

pub fn register_with_cache(
    reg: crate::tool::ToolRegistry,
    root: &Path,
    cache: Arc<FileStateCache>,
    texts: SharedTextPack,
) -> crate::tool::ToolRegistry {
    let root = root.to_path_buf();
    let history = Arc::new(EditHistory::default());
    reg.register(SearchFiles {
        root: root.clone(),
        texts: texts.clone(),
    })
    .register(FindPath {
        root: root.clone(),
        texts: texts.clone(),
    })
    .register(EditFile {
        root: root.clone(),
        cache: cache.clone(),
        history: history.clone(),
        texts: texts.clone(),
    })
    .register(UndoEdit {
        root: root.clone(),
        cache: cache.clone(),
        history,
        texts: texts.clone(),
    })
    .register(CopyPath {
        root: root.clone(),
        cache: cache.clone(),
        texts: texts.clone(),
    })
    .register(MovePath {
        root: root.clone(),
        cache: cache.clone(),
        texts: texts.clone(),
    })
    .register(CreateDirectory { root, texts })
}

#[cfg(test)]
pub(crate) fn test_texts() -> SharedTextPack {
    Arc::new(astra_permission::TextPack::default())
}

#[cfg(test)]
fn test_history() -> Arc<EditHistory> {
    Arc::new(EditHistory::default())
}

#[cfg(test)]
#[path = "fs_search_tests.rs"]
mod search_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tool::ToolRegistry as R;
    use astra_permission::{AutoBridge, Decision};
    use std::sync::Arc;
    use tokio_util::sync::CancellationToken;

    fn tmp_root(tag: &str) -> PathBuf {
        let root =
            std::env::temp_dir().join(format!("astra-fs-tools-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        std::fs::create_dir_all(&root).unwrap();
        root
    }

    fn ctx() -> ToolContext {
        ToolContext {
            project_root: None,
            bridge: Arc::new(AutoBridge(Decision::Deny)),
            cancelled: CancellationToken::new(),

            deadline: None,
            run_id: None,
            tool_call_id: None,
        }
    }

    fn test_cache() -> Arc<FileStateCache> {
        Arc::new(FileStateCache::default())
    }

    fn text_of(out: ToolOutput) -> String {
        out.content
    }

    // ----- collect_files / skip rules -----

    #[test]
    fn collect_files_skips_hidden_and_build_dirs() {
        let root = tmp_root("collect");
        std::fs::create_dir_all(root.join("src/components")).unwrap();
        std::fs::create_dir_all(root.join("node_modules/pkg")).unwrap();
        std::fs::create_dir_all(root.join(".git")).unwrap();
        std::fs::write(root.join("README.md"), "x").unwrap();
        std::fs::write(root.join("src/main.rs"), "x").unwrap();
        std::fs::write(root.join("src/components/Button.tsx"), "x").unwrap();
        std::fs::write(root.join("node_modules/pkg/index.js"), "x").unwrap();
        std::fs::write(root.join(".git/config"), "x").unwrap();

        let out = collect_files(
            &root,
            &CancellationToken::new(),
            "test",
            &mut Scan::default(),
            "cancelled",
        )
        .unwrap();
        assert_eq!(
            out,
            vec![
                "README.md".to_string(),
                "src/components/Button.tsx".to_string(),
                "src/main.rs".to_string(),
            ]
        );
    }

    // ----- search_files -----

    #[tokio::test]
    async fn search_files_finds_matches_with_line_numbers() {
        let root = tmp_root("search");
        std::fs::write(root.join("a.md"), "第一行\n招标要求：质量优先\n第三行").unwrap();
        std::fs::write(root.join("b.md"), "无关键词内容").unwrap();

        let tool = SearchFiles {
            root: root.clone(),
            texts: test_texts(),
        };
        let text = text_of(tool.call(json!({"pattern": "招标"}), &ctx()).await.unwrap());
        assert_eq!(text, "a.md:2: 招标要求：质量优先");
    }

    #[tokio::test]
    async fn search_files_respects_include_and_skips_binary() {
        let root = tmp_root("search2");
        std::fs::write(root.join("doc.md"), "关键词在这里").unwrap();
        std::fs::write(root.join("doc.txt"), "关键词在txt里").unwrap();
        std::fs::write(root.join("bin.md"), b"\x00\x01binary").unwrap();

        let tool = SearchFiles {
            root: root.clone(),
            texts: test_texts(),
        };
        let text = text_of(
            tool.call(json!({"pattern": "关键词", "include": "*.md"}), &ctx())
                .await
                .unwrap(),
        );
        assert_eq!(text, "doc.md:1: 关键词在这里");
    }

    #[tokio::test]
    async fn search_files_reports_no_match() {
        let root = tmp_root("search3");
        std::fs::write(root.join("a.md"), "普通内容").unwrap();
        let tool = SearchFiles {
            root,
            texts: test_texts(),
        };
        let text = text_of(
            tool.call(json!({"pattern": "不存在"}), &ctx())
                .await
                .unwrap(),
        );
        assert_eq!(text, "No matches found");
    }

    /// When path points to a single file, only that file is searched
    /// (previously, passing a file path silently returned "no matches",
    /// forcing the model to fall back to chunked read_file — ballooning both
    /// round-trips and context)
    #[tokio::test]
    async fn search_files_accepts_single_file_path() {
        let root = tmp_root("search_file");
        std::fs::write(root.join("doc.md"), "# 第一章\n正文\n# 第二章").unwrap();
        std::fs::write(root.join("other.md"), "# 第一章").unwrap();
        let tool = SearchFiles {
            root: root.clone(),
            texts: test_texts(),
        };
        let text = text_of(
            tool.call(json!({"pattern": "^# 第", "path": "doc.md"}), &ctx())
                .await
                .unwrap(),
        );
        // Only the two matching lines of doc.md hit; other.md is not included
        assert_eq!(text, "doc.md:1: # 第一章\ndoc.md:3: # 第二章");
    }

    /// Even inside subdirectories, path must return a project-root-relative
    /// path that read_file can use directly
    #[tokio::test]
    async fn search_files_single_file_in_subdir() {
        let root = tmp_root("search_file_sub");
        std::fs::create_dir_all(root.join("out")).unwrap();
        std::fs::write(root.join("out/converted.md"), "招标要求：质量优先").unwrap();
        let tool = SearchFiles {
            root: root.clone(),
            texts: test_texts(),
        };
        let text = text_of(
            tool.call(
                json!({"pattern": "招标", "path": "out/converted.md"}),
                &ctx(),
            )
            .await
            .unwrap(),
        );
        assert_eq!(text, "out/converted.md:1: 招标要求：质量优先");
    }

    #[tokio::test]
    async fn search_files_rejects_invalid_regex() {
        let root = tmp_root("search4");
        let tool = SearchFiles {
            root,
            texts: test_texts(),
        };
        let err = tool
            .call(json!({"pattern": "(["}), &ctx())
            .await
            .unwrap_err();
        match err {
            Error::Tool { tool, .. } => assert_eq!(tool, "search_files"),
            other => panic!("expected a tool error, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn search_files_escapes_subdirectory_scope() {
        let root = tmp_root("search5");
        std::fs::create_dir_all(root.join("sub")).unwrap();
        std::fs::write(root.join("sub/a.md"), "目标词").unwrap();
        std::fs::write(root.join("b.md"), "目标词在外面").unwrap();

        let tool = SearchFiles {
            root,
            texts: test_texts(),
        };
        let text = text_of(
            tool.call(json!({"pattern": "目标词", "path": "sub"}), &ctx())
                .await
                .unwrap(),
        );
        assert_eq!(text, "sub/a.md:1: 目标词");
    }

    // ----- find_path -----

    #[tokio::test]
    async fn find_path_matches_glob_patterns() {
        let root = tmp_root("find");
        std::fs::create_dir_all(root.join("docs/nested")).unwrap();
        std::fs::write(root.join("docs/guide.md"), "x").unwrap();
        std::fs::write(root.join("docs/nested/spec.md"), "x").unwrap();
        std::fs::write(root.join("main.rs"), "x").unwrap();

        let tool = FindPath {
            root: root.clone(),
            texts: test_texts(),
        };
        let text = text_of(
            tool.call(json!({"pattern": "**/*.md"}), &ctx())
                .await
                .unwrap(),
        );
        assert_eq!(text, "docs/guide.md\ndocs/nested/spec.md");

        // Precise subdirectory scoping: the glob matches against the
        // subdirectory-relative path, output stays project-root-relative
        let text = text_of(
            tool.call(json!({"pattern": "*.md", "path": "docs/nested"}), &ctx())
                .await
                .unwrap(),
        );
        assert_eq!(text, "docs/nested/spec.md");
    }

    #[tokio::test]
    async fn find_path_no_match() {
        let root = tmp_root("find2");
        std::fs::write(root.join("a.rs"), "x").unwrap();
        let tool = FindPath {
            root,
            texts: test_texts(),
        };
        let text = text_of(
            tool.call(json!({"pattern": "**/*.xyz"}), &ctx())
                .await
                .unwrap(),
        );
        assert_eq!(text, "No matching files found");
    }

    // ----- edit_file -----

    #[tokio::test]
    async fn edit_file_replaces_unique_match() {
        let root = tmp_root("edit");
        std::fs::write(root.join("a.md"), "第一章\n旧内容\n结尾").unwrap();

        let tool = EditFile {
            root: root.clone(),
            cache: test_cache(),
            history: test_history(),
            texts: test_texts(),
        };
        let out = tool
            .call(
                json!({"path": "a.md", "old_text": "旧内容", "new_text": "新内容"}),
                &ctx(),
            )
            .await
            .unwrap();
        assert_eq!(
            std::fs::read_to_string(root.join("a.md")).unwrap(),
            "第一章\n新内容\n结尾"
        );
        assert_eq!(out.artifacts[0].kind, ArtifactKind::FileChange);
        assert_eq!(out.artifacts[0].metadata["mode"], "edit");
        assert_eq!(out.artifacts[0].metadata["insertions"], 1);
        assert_eq!(out.artifacts[0].metadata["deletions"], 1);
        let preview = out.artifacts[0].preview.clone().unwrap_or_default();
        assert!(
            preview.contains("- 旧内容"),
            "preview should contain the deletion line: {preview}"
        );
        assert!(
            preview.contains("+ 新内容"),
            "preview should contain the insertion line: {preview}"
        );
        assert!(
            text_of(out).contains("line 2"),
            "should contain the line number"
        );
    }

    #[tokio::test]
    async fn edit_file_output_includes_unified_diff() {
        let root = tmp_root("edit-diff");
        std::fs::write(root.join("a.md"), "l1\nl2\nl3\nl4\nl5\nl6\nl7\nl8\nl9").unwrap();
        let tool = EditFile {
            root: root.clone(),
            cache: test_cache(),
            history: test_history(),
            texts: test_texts(),
        };
        let out = tool
            .call(
                json!({"path": "a.md", "old_text": "l5", "new_text": "l5-edited"}),
                &ctx(),
            )
            .await
            .unwrap();
        let text = text_of(out);
        assert!(
            text.contains("@@ -"),
            "output should carry the hunk header: {text}"
        );
        assert!(text.contains("- l5\n") || text.contains("- l5"), "{text}");
        assert!(text.contains("+ l5-edited"), "{text}");
        // Context lines let the model verify placement without re-reading.
        assert!(text.contains("  l4"), "{text}");
    }

    // ----- undo_edit -----

    #[tokio::test]
    async fn undo_edit_restores_pre_edit_content() {
        let root = tmp_root("undo1");
        std::fs::write(root.join("a.md"), "第一版\n结尾").unwrap();
        let cache = test_cache();
        let history = test_history();
        let edit = EditFile {
            root: root.clone(),
            cache: cache.clone(),
            history: history.clone(),
            texts: test_texts(),
        };
        let undo = UndoEdit {
            root: root.clone(),
            cache: cache.clone(),
            history,
            texts: test_texts(),
        };

        edit.call(
            json!({"path": "a.md", "old_text": "第一版", "new_text": "改坏了"}),
            &ctx(),
        )
        .await
        .unwrap();
        assert_eq!(
            std::fs::read_to_string(root.join("a.md")).unwrap(),
            "改坏了\n结尾"
        );

        let out = undo.call(json!({"path": "a.md"}), &ctx()).await.unwrap();
        assert_eq!(
            std::fs::read_to_string(root.join("a.md")).unwrap(),
            "第一版\n结尾"
        );
        let text = text_of(out);
        assert!(text.contains("a.md"), "{text}");
        assert!(
            text.contains("@@ -"),
            "undo output carries the diff: {text}"
        );
        assert!(text.contains("+ 第一版"), "{text}");

        // The snapshot was consumed; a second undo has nothing to restore.
        let err = undo
            .call(json!({"path": "a.md"}), &ctx())
            .await
            .unwrap_err();
        match err {
            Error::Tool { message, .. } => assert!(message.contains("snapshot"), "{message}"),
            other => panic!("expected a tool error, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn undo_edit_refuses_when_file_drifted_after_edit() {
        let root = tmp_root("undo2");
        std::fs::write(root.join("a.md"), "原始\n").unwrap();
        let cache = test_cache();
        let history = test_history();
        let edit = EditFile {
            root: root.clone(),
            cache: cache.clone(),
            history: history.clone(),
            texts: test_texts(),
        };
        let undo = UndoEdit {
            root: root.clone(),
            cache: cache.clone(),
            history,
            texts: test_texts(),
        };
        edit.call(
            json!({"path": "a.md", "old_text": "原始", "new_text": "编辑后"}),
            &ctx(),
        )
        .await
        .unwrap();

        // External modification behind edit_file's back → drift → refuse.
        std::fs::write(root.join("a.md"), "外部改动\n").unwrap();
        let err = undo
            .call(json!({"path": "a.md"}), &ctx())
            .await
            .unwrap_err();
        match err {
            Error::Tool { message, .. } => {
                assert!(message.contains("changed on disk"), "{message}");
            }
            other => panic!("expected a tool error, got {other:?}"),
        }
        // The external change is untouched and the snapshot survives for a
        // retry after the drift is resolved.
        assert_eq!(
            std::fs::read_to_string(root.join("a.md")).unwrap(),
            "外部改动\n"
        );
    }

    #[tokio::test]
    async fn undo_edit_snapshots_stack_per_file() {
        let root = tmp_root("undo3");
        std::fs::write(root.join("a.md"), "v0\n").unwrap();
        let cache = test_cache();
        let history = test_history();
        let edit = EditFile {
            root: root.clone(),
            cache: cache.clone(),
            history: history.clone(),
            texts: test_texts(),
        };
        let undo = UndoEdit {
            root: root.clone(),
            cache: cache.clone(),
            history,
            texts: test_texts(),
        };
        for (old, new) in [("v0", "v1"), ("v1", "v2")] {
            edit.call(
                json!({"path": "a.md", "old_text": old, "new_text": new}),
                &ctx(),
            )
            .await
            .unwrap();
        }
        assert_eq!(std::fs::read_to_string(root.join("a.md")).unwrap(), "v2\n");
        undo.call(json!({"path": "a.md"}), &ctx()).await.unwrap();
        assert_eq!(
            std::fs::read_to_string(root.join("a.md")).unwrap(),
            "v1\n",
            "undo restores the immediately-previous version, not the first"
        );
        undo.call(json!({"path": "a.md"}), &ctx()).await.unwrap();
        assert_eq!(std::fs::read_to_string(root.join("a.md")).unwrap(), "v0\n");
    }

    /// Regression: a poisoned EditHistory mutex must not cascade-crash every
    /// subsequent edit_file / undo_edit in the process.
    #[test]
    fn edit_history_survives_poisoned_mutex() {
        let history = test_history();
        // Poison the mutex: panic while the guard is held.
        let h = Arc::clone(&history);
        let _ = std::thread::spawn(move || {
            let _guard = h
                .snapshots
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            panic!("simulated panic while holding the edit history lock");
        })
        .join();
        assert!(history.snapshots.is_poisoned(), "lock must be poisoned");

        let key = PathBuf::from("/tmp/astra-poison-test");
        history.push(key.clone(), "a.md".into(), "v1".into());
        let snap = history.pop(&key).expect("pop must work after poisoning");
        assert_eq!(snap.content, "v1");
    }

    #[tokio::test]
    async fn edit_file_multiple_matches_error_without_replace_all() {
        let root = tmp_root("edit2");
        std::fs::write(root.join("a.md"), "重复\n重复").unwrap();
        let tool = EditFile {
            root,
            cache: test_cache(),
            history: test_history(),
            texts: test_texts(),
        };
        let err = tool
            .call(
                json!({"path": "a.md", "old_text": "重复", "new_text": "x"}),
                &ctx(),
            )
            .await
            .unwrap_err();
        match err {
            Error::Tool { message, .. } => assert!(message.contains("2 occurrences")),
            other => panic!("expected a tool error, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn edit_file_replace_all_updates_every_match() {
        let root = tmp_root("edit3");
        std::fs::write(root.join("a.md"), "重复\n重复").unwrap();
        let tool = EditFile {
            root: root.clone(),
            cache: test_cache(),
            history: test_history(),
            texts: test_texts(),
        };
        tool.call(
            json!({"path": "a.md", "old_text": "重复", "new_text": "x", "replace_all": true}),
            &ctx(),
        )
        .await
        .unwrap();
        assert_eq!(std::fs::read_to_string(root.join("a.md")).unwrap(), "x\nx");
    }

    #[tokio::test]
    async fn edit_file_missing_text_is_error() {
        let root = tmp_root("edit4");
        std::fs::write(root.join("a.md"), "hello").unwrap();
        let tool = EditFile {
            root,
            cache: test_cache(),
            history: test_history(),
            texts: test_texts(),
        };
        let err = tool
            .call(
                json!({"path": "a.md", "old_text": "不存在", "new_text": "x"}),
                &ctx(),
            )
            .await
            .unwrap_err();
        match err {
            Error::Tool { message, .. } => assert!(message.contains("not found")),
            other => panic!("expected a tool error, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn edit_file_empty_old_text_is_error() {
        let root = tmp_root("edit5");
        std::fs::write(root.join("a.md"), "hello").unwrap();
        let tool = EditFile {
            root,
            cache: test_cache(),
            history: test_history(),
            texts: test_texts(),
        };
        let err = tool
            .call(
                json!({"path": "a.md", "old_text": "", "new_text": "x"}),
                &ctx(),
            )
            .await
            .unwrap_err();
        match err {
            Error::Tool { message, .. } => assert!(message.contains("cannot be empty")),
            other => panic!("expected a tool error, got {other:?}"),
        }
    }

    // ----- copy_path / move_path / create_directory -----

    #[tokio::test]
    async fn copy_path_copies_file_and_refuses_existing_target() {
        let root = tmp_root("copy");
        std::fs::write(root.join("src.txt"), "内容").unwrap();

        let tool = CopyPath {
            root: root.clone(),
            cache: test_cache(),
            texts: test_texts(),
        };
        tool.call(json!({"from": "src.txt", "to": "out/dst.txt"}), &ctx())
            .await
            .unwrap();
        assert_eq!(
            std::fs::read_to_string(root.join("out/dst.txt")).unwrap(),
            "内容"
        );

        let err = tool
            .call(json!({"from": "src.txt", "to": "out/dst.txt"}), &ctx())
            .await
            .unwrap_err();
        match err {
            Error::Tool { message, .. } => assert!(message.contains("already exists")),
            other => panic!("expected a tool error, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn copy_path_recursively_copies_directory() {
        let root = tmp_root("copy2");
        std::fs::create_dir_all(root.join("dir/sub")).unwrap();
        std::fs::write(root.join("dir/a.txt"), "A").unwrap();
        std::fs::write(root.join("dir/sub/b.txt"), "B").unwrap();

        let tool = CopyPath {
            root: root.clone(),
            cache: test_cache(),
            texts: test_texts(),
        };
        tool.call(json!({"from": "dir", "to": "backup"}), &ctx())
            .await
            .unwrap();
        assert_eq!(
            std::fs::read_to_string(root.join("backup/sub/b.txt")).unwrap(),
            "B"
        );
    }

    #[tokio::test]
    async fn copy_path_missing_source_is_error() {
        let root = tmp_root("copy3");
        let tool = CopyPath {
            root,
            cache: test_cache(),
            texts: test_texts(),
        };
        let err = tool
            .call(json!({"from": "nope.txt", "to": "x.txt"}), &ctx())
            .await
            .unwrap_err();
        match err {
            Error::Tool { message, .. } => assert!(message.contains("does not exist")),
            other => panic!("expected a tool error, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn move_path_renames_and_refuses_existing_target() {
        let root = tmp_root("move");
        std::fs::write(root.join("old.md"), "内容").unwrap();

        let tool = MovePath {
            root: root.clone(),
            cache: test_cache(),
            texts: test_texts(),
        };
        tool.call(json!({"from": "old.md", "to": "new.md"}), &ctx())
            .await
            .unwrap();
        assert!(!root.join("old.md").exists());
        assert_eq!(
            std::fs::read_to_string(root.join("new.md")).unwrap(),
            "内容"
        );

        std::fs::write(root.join("other.md"), "x").unwrap();
        let err = tool
            .call(json!({"from": "new.md", "to": "other.md"}), &ctx())
            .await
            .unwrap_err();
        match err {
            Error::Tool { message, .. } => assert!(message.contains("already exists")),
            other => panic!("expected a tool error, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn move_path_rejects_control_character_path() {
        let root = tmp_root("move-ctrl");
        let tool = MovePath {
            root: root.clone(),
            cache: test_cache(),
            texts: test_texts(),
        };
        // What the model's JSON parser leaves after an unescaped `src\test.ts`.
        let err = tool
            .call(json!({"from": "src\u{0009}est.ts", "to": "dst.ts"}), &ctx())
            .await
            .unwrap_err();
        match err {
            Error::Tool { message, .. } => {
                assert!(message.contains("control character"), "got: {message}");
                assert!(!message.contains("does not exist"), "got: {message}");
            }
            other => panic!("expected a tool error, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn move_path_handles_unicode_and_space_names() {
        let root = tmp_root("move-uni");
        std::fs::create_dir_all(root.join("docs")).unwrap();
        std::fs::write(root.join("docs/报告 final.md"), "内容").unwrap();

        let tool = MovePath {
            root: root.clone(),
            cache: test_cache(),
            texts: test_texts(),
        };
        tool.call(
            json!({"from": "docs/报告 final.md", "to": "docs/归档 final.md"}),
            &ctx(),
        )
        .await
        .unwrap();
        assert!(!root.join("docs/报告 final.md").exists());
        assert_eq!(
            std::fs::read_to_string(root.join("docs/归档 final.md")).unwrap(),
            "内容"
        );
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn move_path_accepts_backslash_relative_paths() {
        // Correctly escaped backslash paths are legal Windows spellings and
        // must keep working (path_arg unifies the separators, losslessly).
        let root = tmp_root("move-win");
        std::fs::create_dir_all(root.join("docs")).unwrap();
        std::fs::write(root.join("docs/old.md"), "x").unwrap();

        let tool = MovePath {
            root: root.clone(),
            cache: test_cache(),
            texts: test_texts(),
        };
        tool.call(
            json!({"from": "docs\\old.md", "to": "docs\\new.md"}),
            &ctx(),
        )
        .await
        .unwrap();
        assert!(!root.join("docs/old.md").exists());
        assert!(root.join("docs/new.md").exists());
    }

    #[cfg(windows)]
    #[tokio::test]
    async fn move_path_rejects_normalized_absolute_path_outside_root() {
        // Separator normalization preserves absoluteness, so an absolute
        // backslash path outside the project root must still hit the
        // `ensure_within_root` containment check (PathEscape), not slip
        // through as a "normalized" relative path.
        let root = tmp_root("move-win-esc");
        let outside = tmp_root("move-win-esc-outside");
        std::fs::write(outside.join("secret.txt"), "x").unwrap();
        let outside_abs = outside.join("secret.txt").display().to_string();

        let tool = MovePath {
            root: root.clone(),
            cache: test_cache(),
            texts: test_texts(),
        };
        let err = tool
            .call(json!({"from": outside_abs, "to": "stolen.txt"}), &ctx())
            .await
            .unwrap_err();
        assert!(matches!(err, Error::PathEscape(_)), "got: {err:?}");
        assert!(!root.join("stolen.txt").exists());
    }

    #[tokio::test]
    async fn copy_path_rejects_control_character_path() {
        let root = tmp_root("copy-ctrl");
        std::fs::write(root.join("a.txt"), "x").unwrap();
        let tool = CopyPath {
            root: root.clone(),
            cache: test_cache(),
            texts: test_texts(),
        };
        // What the model's JSON parser leaves after an unescaped `b\notes.txt`.
        let err = tool
            .call(json!({"from": "a.txt", "to": "b\u{000A}otes.txt"}), &ctx())
            .await
            .unwrap_err();
        match err {
            Error::Tool { message, .. } => {
                assert!(message.contains("control character"), "got: {message}");
            }
            other => panic!("expected a tool error, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn create_directory_rejects_control_character_path() {
        let root = tmp_root("mkdir-ctrl");
        let tool = CreateDirectory {
            root,
            texts: test_texts(),
        };
        let err = tool
            .call(json!({"path": "docs\u{0009}ab"}), &ctx())
            .await
            .unwrap_err();
        match err {
            Error::Tool { message, .. } => {
                assert!(message.contains("control character"), "got: {message}");
            }
            other => panic!("expected a tool error, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn edit_file_rejects_control_character_path() {
        let root = tmp_root("edit-ctrl");
        let tool = EditFile {
            root,
            cache: test_cache(),
            history: test_history(),
            texts: test_texts(),
        };
        let err = tool
            .call(
                json!({"path": "a\u{0009}b.md", "old_text": "a", "new_text": "b"}),
                &ctx(),
            )
            .await
            .unwrap_err();
        match err {
            Error::Tool { message, .. } => {
                assert!(message.contains("control character"), "got: {message}");
            }
            other => panic!("expected a tool error, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn create_directory_makes_nested_dirs() {
        let root = tmp_root("mkdir");
        let tool = CreateDirectory {
            root: root.clone(),
            texts: test_texts(),
        };
        tool.call(json!({"path": "docs/api/v2"}), &ctx())
            .await
            .unwrap();
        assert!(root.join("docs/api/v2").is_dir());
    }

    // ----- path safety -----

    #[tokio::test]
    async fn tools_reject_paths_outside_root() {
        let root = tmp_root("escape");
        let edit = EditFile {
            root: root.clone(),
            cache: test_cache(),
            history: test_history(),
            texts: test_texts(),
        };
        let err = edit
            .call(
                json!({"path": "../outside.md", "old_text": "a", "new_text": "b"}),
                &ctx(),
            )
            .await
            .unwrap_err();
        assert!(matches!(err, Error::PathEscape(_)));

        let mkdir = CreateDirectory {
            root,
            texts: test_texts(),
        };
        let err = mkdir
            .call(json!({"path": "../evil"}), &ctx())
            .await
            .unwrap_err();
        assert!(matches!(err, Error::PathEscape(_)));
    }

    // ----- registry -----

    #[test]
    fn register_adds_all_six_tools() {
        let root = tmp_root("reg");
        let reg = register(R::new(), &root);
        let names = reg.names();
        for expected in [
            "search_files",
            "find_path",
            "edit_file",
            "copy_path",
            "move_path",
            "create_directory",
        ] {
            assert!(
                names.contains(&expected.to_string()),
                "missing tool {expected}"
            );
        }
    }

    // ----- file-state baseline + deterministic line-ending adaptation -----"

    #[tokio::test]
    async fn edit_file_rejects_external_modification_after_read() {
        let root = tmp_root("edit-drift");
        let path = root.join("a.txt");
        std::fs::write(&path, "v1\n").unwrap();
        let cache = test_cache();
        // Simulate read_file registering the baseline. read_file keys the
        // baseline by the file's canonical identity, so record that form.
        cache.record(&path.canonicalize().unwrap(), b"v1\n");
        std::fs::write(&path, "v2 external\n").unwrap();

        let tool = EditFile {
            root,
            cache,
            history: test_history(),
            texts: test_texts(),
        };
        let err = tool
            .call(
                json!({"path": "a.txt", "old_text": "v2 external", "new_text": "x"}),
                &ctx(),
            )
            .await
            .unwrap_err();
        match err {
            Error::Tool { message, .. } => {
                assert!(message.contains("changed on disk"), "got: {message}");
            }
            other => panic!("expected a tool error, got {other:?}"),
        }
        // The external change must survive untouched.
        assert_eq!(std::fs::read_to_string(&path).unwrap(), "v2 external\n");
    }

    #[tokio::test]
    async fn edit_file_alias_path_cannot_bypass_drift_detection() {
        // The same file reached through an absolute path containing `..` must
        // share the baseline registered by read_file. Before identity-keyed
        // baselines this alias produced an Unregistered check, and an edit
        // whose old_text still matched the drifted content clobbered it.
        let root = tmp_root("edit-alias");
        std::fs::create_dir_all(root.join("sub")).unwrap();
        let path = root.join("a.txt");
        std::fs::write(&path, "v1\n").unwrap();
        let cache = test_cache();

        let read = crate::fs_basic::ReadFile {
            root: root.clone(),
            cache: cache.clone(),
            texts: test_texts(),
        };
        read.call(json!({"path": "a.txt"}), &ctx()).await.unwrap();

        // External modification keeps old_text present, like a concurrent
        // append would: only the baseline can catch this.
        std::fs::write(&path, "v1\nAPPENDED EXTERNALLY\n").unwrap();

        let alias = root.join("sub").join("..").join("a.txt");
        let tool = EditFile {
            root,
            cache,
            history: test_history(),
            texts: test_texts(),
        };
        let err = tool
            .call(
                json!({"path": alias, "old_text": "v1", "new_text": "v2"}),
                &ctx(),
            )
            .await
            .unwrap_err();
        match err {
            Error::Tool { message, .. } => {
                assert!(message.contains("changed on disk"), "got: {message}");
            }
            other => panic!("expected a tool error, got {other:?}"),
        }
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            "v1\nAPPENDED EXTERNALLY\n"
        );
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn edit_file_symlinked_dir_alias_cannot_bypass_drift_detection() {
        use std::os::unix::fs::symlink;
        let root = tmp_root("edit-symlink-alias");
        std::fs::create_dir_all(root.join("real")).unwrap();
        let path = root.join("real/a.txt");
        std::fs::write(&path, "v1\n").unwrap();
        symlink(root.join("real"), root.join("alias")).unwrap();
        let cache = test_cache();

        let read = crate::fs_basic::ReadFile {
            root: root.clone(),
            cache: cache.clone(),
            texts: test_texts(),
        };
        read.call(json!({"path": "real/a.txt"}), &ctx())
            .await
            .unwrap();

        // Modify through the alias directory, then edit through it too.
        std::fs::write(root.join("alias/a.txt"), "v1\nAPPENDED EXTERNALLY\n").unwrap();

        let alias_path = root.join("alias/a.txt");
        let tool = EditFile {
            root,
            cache,
            history: test_history(),
            texts: test_texts(),
        };
        let err = tool
            .call(
                json!({"path": alias_path, "old_text": "v1", "new_text": "v2"}),
                &ctx(),
            )
            .await
            .unwrap_err();
        match err {
            Error::Tool { message, .. } => {
                assert!(message.contains("changed on disk"), "got: {message}");
            }
            other => panic!("expected a tool error, got {other:?}"),
        }
        assert_eq!(
            std::fs::read_to_string(&path).unwrap(),
            "v1\nAPPENDED EXTERNALLY\n"
        );
    }

    #[tokio::test]
    async fn edit_file_works_without_registered_baseline() {
        // Back-compat: an edit on a file never read in this session must
        // still succeed (the baseline protects, it does not gate).
        let root = tmp_root("edit-nobaseline");
        std::fs::write(root.join("a.txt"), "hello\n").unwrap();
        let tool = EditFile {
            root: root.clone(),
            cache: test_cache(),
            history: test_history(),
            texts: test_texts(),
        };
        tool.call(
            json!({"path": "a.txt", "old_text": "hello", "new_text": "hi"}),
            &ctx(),
        )
        .await
        .unwrap();
        assert_eq!(std::fs::read_to_string(root.join("a.txt")).unwrap(), "hi\n");
    }

    #[tokio::test]
    async fn read_then_edit_via_shared_cache_rejects_drift() {
        let root = tmp_root("shared");
        std::fs::write(root.join("a.txt"), "v1\n").unwrap();
        let cache = test_cache();

        let read = crate::fs_basic::ReadFile {
            root: root.clone(),
            cache: cache.clone(),
            texts: test_texts(),
        };
        read.call(json!({"path": "a.txt"}), &ctx()).await.unwrap();

        std::fs::write(root.join("a.txt"), "v2\n").unwrap();
        let edit = EditFile {
            root,
            cache,
            history: test_history(),
            texts: test_texts(),
        };
        let err = edit
            .call(
                json!({"path": "a.txt", "old_text": "v2", "new_text": "x"}),
                &ctx(),
            )
            .await
            .unwrap_err();
        match err {
            Error::Tool { message, .. } => {
                assert!(message.contains("changed on disk"), "got: {message}");
            }
            other => panic!("expected a tool error, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn edit_file_adapts_lf_old_text_to_crlf_file() {
        let root = tmp_root("edit-crlf");
        std::fs::write(root.join("a.txt"), "alpha\r\nbeta\r\ngamma\r\n").unwrap();
        let tool = EditFile {
            root: root.clone(),
            cache: test_cache(),
            history: test_history(),
            texts: test_texts(),
        };
        let out = tool
            .call(
                json!({"path": "a.txt", "old_text": "beta\ngamma", "new_text": "beta2\ngamma2"}),
                &ctx(),
            )
            .await
            .unwrap();
        let content = std::fs::read_to_string(root.join("a.txt")).unwrap();
        assert_eq!(content, "alpha\r\nbeta2\r\ngamma2\r\n");
        // New text must be converted to the file's CRLF style, not mixed in.
        assert_eq!(
            content.matches('\n').count(),
            content.matches("\r\n").count()
        );
        assert_eq!(out.artifacts[0].metadata["line_endings"], "crlf");
    }

    #[tokio::test]
    async fn edit_file_crlf_adaptation_applies_to_replace_all() {
        let root = tmp_root("edit-crlf-all");
        std::fs::write(root.join("a.txt"), "x \r\ny\r\nx \r\ny\r\n").unwrap();
        let tool = EditFile {
            root: root.clone(),
            cache: test_cache(),
            history: test_history(),
            texts: test_texts(),
        };
        tool.call(
            json!({"path": "a.txt", "old_text": "x \ny", "new_text": "z\nw", "replace_all": true}),
            &ctx(),
        )
        .await
        .unwrap();
        let content = std::fs::read_to_string(root.join("a.txt")).unwrap();
        assert_eq!(content, "z\r\nw\r\nz\r\nw\r\n");
    }

    #[tokio::test]
    async fn edit_file_mixed_line_endings_are_not_adapted() {
        let root = tmp_root("edit-mixed");
        std::fs::write(root.join("a.txt"), "alpha\r\nbeta\n").unwrap();
        let tool = EditFile {
            root: root.clone(),
            cache: test_cache(),
            history: test_history(),
            texts: test_texts(),
        };
        let err = tool
            .call(
                json!({"path": "a.txt", "old_text": "alpha\nbeta", "new_text": "x"}),
                &ctx(),
            )
            .await
            .unwrap_err();
        match err {
            Error::Tool { message, .. } => {
                assert!(message.contains("not found"), "got: {message}");
                assert!(message.contains("mixed"), "got: {message}");
            }
            other => panic!("expected a tool error, got {other:?}"),
        }
        // The file must be untouched.
        assert_eq!(
            std::fs::read_to_string(root.join("a.txt")).unwrap(),
            "alpha\r\nbeta\n"
        );
    }

    #[tokio::test]
    async fn edit_file_preserves_bom_when_old_text_carries_it() {
        // read_file output line 1 contains the invisible BOM between the tab
        // and the content; a model copying it verbatim includes \u{feff} in
        // old_text. The BOM must survive the edit instead of being dropped.
        let root = tmp_root("edit-bom");
        std::fs::write(root.join("a.txt"), "\u{feff}title\nbody\n").unwrap();
        let tool = EditFile {
            root: root.clone(),
            cache: test_cache(),
            history: test_history(),
            texts: test_texts(),
        };
        tool.call(
            json!({"path": "a.txt", "old_text": "\u{feff}title", "new_text": "title2"}),
            &ctx(),
        )
        .await
        .unwrap();
        let content = std::fs::read_to_string(root.join("a.txt")).unwrap();
        assert!(
            content.starts_with('\u{feff}'),
            "BOM must be preserved: {content:?}"
        );
        assert_eq!(content, "\u{feff}title2\nbody\n");
    }

    #[tokio::test]
    async fn edit_file_reports_line_numbers_on_multiple_matches() {
        let root = tmp_root("edit-lines");
        std::fs::write(root.join("a.txt"), "x\nfiller\nx\nx\n").unwrap();
        let tool = EditFile {
            root,
            cache: test_cache(),
            history: test_history(),
            texts: test_texts(),
        };
        let err = tool
            .call(
                json!({"path": "a.txt", "old_text": "x", "new_text": "y"}),
                &ctx(),
            )
            .await
            .unwrap_err();
        match err {
            Error::Tool { message, .. } => {
                assert!(message.contains("3 occurrences"), "got: {message}");
                assert!(message.contains("lines: 1, 3, 4"), "got: {message}");
            }
            other => panic!("expected a tool error, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn edit_file_atomic_write_leaves_no_temp_files() {
        let root = tmp_root("edit-atomic");
        std::fs::write(root.join("a.md"), "content\n").unwrap();
        let tool = EditFile {
            root: root.clone(),
            cache: test_cache(),
            history: test_history(),
            texts: test_texts(),
        };
        tool.call(
            json!({"path": "a.md", "old_text": "content", "new_text": "updated"}),
            &ctx(),
        )
        .await
        .unwrap();
        assert_eq!(
            std::fs::read_to_string(root.join("a.md")).unwrap(),
            "updated\n"
        );
        let leftovers: Vec<_> = std::fs::read_dir(&root)
            .unwrap()
            .filter_map(|e| e.ok())
            .filter(|e| e.file_name().to_string_lossy().contains(".tmp-"))
            .collect();
        assert!(leftovers.is_empty(), "temp files must be cleaned up");
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn edit_file_preserves_permissions() {
        use std::os::unix::fs::PermissionsExt;
        let root = tmp_root("edit-perm");
        let path = root.join("a.txt");
        std::fs::write(&path, "old\n").unwrap();
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600)).unwrap();

        let tool = EditFile {
            root,
            cache: test_cache(),
            history: test_history(),
            texts: test_texts(),
        };
        tool.call(
            json!({"path": "a.txt", "old_text": "old", "new_text": "new"}),
            &ctx(),
        )
        .await
        .unwrap();
        let mode = std::fs::metadata(&path).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600);
    }

    #[tokio::test]
    async fn concurrent_edits_serialize_on_same_path() {
        let root = tmp_root("edit-concurrent");
        std::fs::write(root.join("a.txt"), "a\nb\n").unwrap();
        let cache = test_cache();
        let tool = std::sync::Arc::new(EditFile {
            root: root.clone(),
            cache,
            history: test_history(),
            texts: test_texts(),
        });

        let t1 = {
            let tool = tool.clone();
            tokio::spawn(async move {
                tool.call(
                    json!({"path": "a.txt", "old_text": "a", "new_text": "A"}),
                    &ctx(),
                )
                .await
            })
        };
        let t2 = {
            let tool = tool.clone();
            tokio::spawn(async move {
                tool.call(
                    json!({"path": "a.txt", "old_text": "b", "new_text": "B"}),
                    &ctx(),
                )
                .await
            })
        };
        t1.await.unwrap().unwrap();
        t2.await.unwrap().unwrap();

        // Both edits must land: without the per-path lock, one read-modify-
        // write cycle would silently overwrite the other.
        let content = std::fs::read_to_string(root.join("a.txt")).unwrap();
        assert!(content.contains("A"), "got: {content:?}");
        assert!(content.contains("B"), "got: {content:?}");
    }

    #[tokio::test]
    async fn copied_file_is_registered_for_followup_write_protection() {
        let root = tmp_root("copy-baseline");
        std::fs::write(root.join("src.txt"), "内容").unwrap();
        let cache = test_cache();
        let copy = CopyPath {
            root: root.clone(),
            cache: cache.clone(),
            texts: test_texts(),
        };
        copy.call(json!({"from": "src.txt", "to": "dst.txt"}), &ctx())
            .await
            .unwrap();

        // The copy is a known version: writing the same content again is fine.
        let write = crate::fs_basic::WriteFile {
            root: root.clone(),
            cache: cache.clone(),
            texts: test_texts(),
        };
        write
            .call(json!({"path": "dst.txt", "content": "内容"}), &ctx())
            .await
            .unwrap();
        // But after an external change, the write must be rejected.
        std::fs::write(root.join("dst.txt"), "tampered\n").unwrap();
        let err = write
            .call(json!({"path": "dst.txt", "content": "x"}), &ctx())
            .await
            .unwrap_err();
        match err {
            Error::Tool { message, .. } => {
                assert!(message.contains("changed on disk"), "got: {message}");
            }
            other => panic!("expected a tool error, got {other:?}"),
        }
    }
}
