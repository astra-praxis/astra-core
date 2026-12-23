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

/// Directories skipped while walking the project (VCS metadata, dependency
/// trees, IDE caches, and common build outputs). Useful dot-directories like
/// `.github/` and `.astra/` remain searchable.
const SKIP_DIRS: &[&str] = &[
    "node_modules",
    ".git",
    ".hg",
    ".svn",
    "dist",
    "build",
    "target",
    ".next",
    ".nuxt",
    ".svelte-kit",
    ".turbo",
    ".parcel-cache",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".tox",
    ".venv",
    "venv",
    "vendor",
    "coverage",
    ".idea",
    ".vscode",
    ".cache",
    ".gradle",
    "out",
    ".output",
    "bin",
    "obj",
];

/// OS metadata files skipped during directory walks.
const SKIP_FILES: &[&str] = &[".DS_Store", "Thumbs.db"];

const MAX_DEPTH: u32 = 12;
const MAX_FILES: usize = 2000;
const MAX_CONTEXT_LINES: usize = 5;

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
    ignored_by_gitignore: usize,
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

struct GitignoreRule {
    /// Directory prefix relative to project root (`""` for root `.gitignore`,
    /// `"sub/"` for `sub/.gitignore`).
    base_prefix: String,
    negated: bool,
    dir_only: bool,
    path_match: bool,
    pattern: glob::Pattern,
    /// Optional fallback when pattern starts with `**/` so it also matches at
    /// the `.gitignore` directory root itself.
    root_fallback: Option<glob::Pattern>,
}

const GITIGNORE_MATCH_OPTS: glob::MatchOptions = glob::MatchOptions {
    case_sensitive: true,
    require_literal_separator: true,
    require_literal_leading_dot: false,
};

fn parse_gitignore(content: &str, base_rel: &str) -> Vec<GitignoreRule> {
    let base_prefix = if base_rel.is_empty() {
        String::new()
    } else {
        format!("{base_rel}/")
    };
    let mut rules = Vec::new();
    for raw in content.lines() {
        let line = raw.trim_end_matches('\r').trim_end_matches(' ');
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (negated, rest) = match line.strip_prefix('!') {
            Some(r) => (true, r),
            None => (false, line),
        };
        let rest = if let Some(r) = rest.strip_prefix("\\#") {
            format!("#{r}")
        } else if let Some(r) = rest.strip_prefix("\\!") {
            format!("!{r}")
        } else {
            rest.to_string()
        };
        if rest.is_empty() {
            continue;
        }
        let (dir_only, rest) = match rest.strip_suffix('/') {
            Some(r) => (true, r),
            None => (false, rest.as_str()),
        };
        let (anchored, rest) = match rest.strip_prefix('/') {
            Some(r) => (true, r),
            None => (false, rest),
        };
        if rest.is_empty() {
            continue;
        }
        let path_match = anchored || rest.contains('/');
        let Ok(pattern) = glob::Pattern::new(rest) else {
            continue;
        };
        let root_fallback = rest
            .strip_prefix("**/")
            .and_then(|tail| glob::Pattern::new(tail).ok());
        rules.push(GitignoreRule {
            base_prefix: base_prefix.clone(),
            negated,
            dir_only,
            path_match,
            pattern,
            root_fallback,
        });
    }
    rules
}

fn load_gitignore_file(dir: &Path, base_rel: &str) -> Vec<GitignoreRule> {
    let path = dir.join(".gitignore");
    match std::fs::read_to_string(&path) {
        Ok(content) => parse_gitignore(&content, base_rel),
        Err(_) => Vec::new(),
    }
}

fn is_gitignored(rules: &[GitignoreRule], rel_from_root: &str, name: &str, is_dir: bool) -> bool {
    let mut ignored = false;
    for rule in rules {
        if rule.dir_only && !is_dir {
            continue;
        }
        let Some(scoped) = rel_from_root.strip_prefix(&rule.base_prefix) else {
            continue;
        };
        let matched = if rule.path_match {
            rule.pattern.matches_with(scoped, GITIGNORE_MATCH_OPTS)
                || rule
                    .root_fallback
                    .as_ref()
                    .is_some_and(|fb| fb.matches_with(scoped, GITIGNORE_MATCH_OPTS))
        } else {
            rule.pattern.matches_with(name, GITIGNORE_MATCH_OPTS)
        };
        if matched {
            ignored = !rule.negated;
        }
    }
    ignored
}

#[cfg(test)]
fn collect_files(
    base: &Path,
    token: &tokio_util::sync::CancellationToken,
    tool: &str,
    scan: &mut Scan,
    cancel_msg: &str,
) -> Result<Vec<String>> {
    collect_files_with_ignore(base, base, true, token, tool, scan, cancel_msg)
}

fn collect_files_with_ignore(
    root: &Path,
    base: &Path,
    respect_gitignore: bool,
    token: &tokio_util::sync::CancellationToken,
    tool: &str,
    scan: &mut Scan,
    cancel_msg: &str,
) -> Result<Vec<String>> {
    #[allow(clippy::too_many_arguments)]
    fn walk(
        dir: &Path,
        rel_from_base: &str,
        rel_from_root: &str,
        depth: u32,
        respect_gitignore: bool,
        rules: &mut Vec<GitignoreRule>,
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
        let prev_rule_len = rules.len();
        if respect_gitignore {
            rules.extend(load_gitignore_file(dir, rel_from_root));
        }
        let entries = match std::fs::read_dir(dir) {
            Ok(entries) => entries,
            Err(_) => {
                rules.truncate(prev_rule_len);
                scan.unreadable += 1;
                return Ok(());
            }
        };
        let mut items = Vec::new();
        for entry in entries {
            check_cancel(token, tool, cancel_msg)?;
            if scan.entries >= MAX_ENTRIES {
                // Never retain an arbitrary read_dir prefix: its order is unspecified.
                rules.truncate(prev_rule_len);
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
            let child_rel = if rel_from_base.is_empty() {
                name.clone()
            } else {
                format!("{rel_from_base}/{name}")
            };
            let child_root_rel = if rel_from_root.is_empty() {
                name.clone()
            } else {
                format!("{rel_from_root}/{name}")
            };
            if file_type.is_dir() {
                if SKIP_DIRS.contains(&name.as_str()) {
                    continue;
                }
                if respect_gitignore && is_gitignored(rules, &child_root_rel, &name, true) {
                    scan.ignored_by_gitignore += 1;
                    continue;
                }
                walk(
                    &entry.path(),
                    &child_rel,
                    &child_root_rel,
                    depth + 1,
                    respect_gitignore,
                    rules,
                    token,
                    tool,
                    scan,
                    out,
                    cancel_msg,
                )?;
            } else if file_type.is_file() {
                if SKIP_FILES.contains(&name.as_str()) {
                    continue;
                }
                if respect_gitignore && is_gitignored(rules, &child_root_rel, &name, false) {
                    scan.ignored_by_gitignore += 1;
                    continue;
                }
                if scan.files >= MAX_FILES {
                    scan.file_budget = true;
                    rules.truncate(prev_rule_len);
                    return Ok(());
                }
                scan.files += 1;
                out.push(child_rel);
            }
            if scan.file_budget || scan.entry_budget {
                break;
            }
        }
        rules.truncate(prev_rule_len);
        Ok(())
    }

    let mut rules = Vec::new();
    let base_rel = base.strip_prefix(root).map(posix_rel).unwrap_or_default();
    if respect_gitignore && !base_rel.is_empty() {
        // Pre-load ancestor .gitignore files from project root down to base's parent.
        let mut cur = root.to_path_buf();
        let mut cur_rel = String::new();
        rules.extend(load_gitignore_file(&cur, &cur_rel));
        let parts: Vec<&str> = base_rel.split('/').collect();
        for part in &parts[..parts.len().saturating_sub(1)] {
            cur.push(part);
            if cur_rel.is_empty() {
                cur_rel.push_str(part);
            } else {
                cur_rel.push('/');
                cur_rel.push_str(part);
            }
            rules.extend(load_gitignore_file(&cur, &cur_rel));
        }
    }

    let mut out = Vec::new();
    walk(
        base,
        "",
        &base_rel,
        0,
        respect_gitignore,
        &mut rules,
        token,
        tool,
        scan,
        &mut out,
        cancel_msg,
    )?;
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
            if scan.ignored_by_gitignore > 0 {
                format!(
                    "{empty} ({} path(s) skipped by .gitignore; set respect_gitignore=false to include them)",
                    scan.ignored_by_gitignore
                )
            } else {
                empty.to_string()
            }
        } else {
            self.rows.join("\n")
        };
        if self.explicit || self.more || scan.incomplete() || scan.ignored_by_gitignore > 0 {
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
            let gitignore_part = if scan.ignored_by_gitignore > 0 {
                format!(" ignored_by_gitignore={}", scan.ignored_by_gitignore)
            } else {
                String::new()
            };
            text.push_str(&format!(
                "\n[search_meta offset={} limit={} returned={} has_more={} next_offset={} scan_budget_truncated={} depth_budget={} file_budget={} entry_budget={} byte_budget={} skipped_large_files={} unreadable={} scanned_files={} read_bytes={}{}]",
                self.offset, self.limit, self.rows.len(), has_more, next, scan.truncated(),
                scan.depth_budget, scan.file_budget, scan.entry_budget, scan.byte_budget,
                scan.large_files, scan.unreadable, scan.files, scan.bytes, gitignore_part,
            ));
        }
        ToolOutput::from(text)
    }
}

const BINARY_SNIFF_BYTES: usize = 1024;
const SEARCH_READ_CHUNK_BYTES: usize = 16 * 1024;

#[cfg(test)]
fn read_search_file(
    path: &Path,
    token: &tokio_util::sync::CancellationToken,
    scan: &mut Scan,
    cancel_msg: &str,
) -> Result<Option<String>> {
    let mut chunk = [0u8; SEARCH_READ_CHUNK_BYTES];
    read_search_file_with_buf(path, token, scan, cancel_msg, &mut chunk)
}

fn read_search_file_with_buf(
    path: &Path,
    token: &tokio_util::sync::CancellationToken,
    scan: &mut Scan,
    cancel_msg: &str,
    chunk: &mut [u8],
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
    let file_len = match file.metadata() {
        Ok(meta) if !meta.is_file() => {
            scan.unreadable += 1;
            return Ok(None);
        }
        Ok(meta) if meta.len() > MAX_FILE_BYTES as u64 => {
            scan.large_files += 1;
            return Ok(None);
        }
        Ok(meta) => meta.len() as usize,
        Err(_) => {
            scan.unreadable += 1;
            return Ok(None);
        }
    };
    let mut bytes = Vec::new();
    let mut sniffed = 0usize;
    loop {
        check_cancel(token, "search_files", cancel_msg)?;
        let remaining = MAX_READ_BYTES - scan.bytes;
        if remaining == 0 {
            scan.byte_budget = true;
            return Ok(None);
        }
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
        // Bail out on binary files as soon as a NUL byte appears within the
        // first BINARY_SNIFF_BYTES bytes, avoiding unnecessary reads, heap
        // allocation, and scan.bytes budget consumption.
        if sniffed < BINARY_SNIFF_BYTES {
            let check_len = n.min(BINARY_SNIFF_BYTES - sniffed);
            if chunk[..check_len].contains(&0) {
                return Ok(None);
            }
            sniffed += check_len;
        }
        if bytes.is_empty() {
            let reserve_len = file_len.min(MAX_FILE_BYTES).min(remaining).max(n);
            bytes.reserve(reserve_len);
        }
        bytes.extend_from_slice(&chunk[..n]);
        if bytes.len() > MAX_FILE_BYTES {
            scan.large_files += 1;
            return Ok(None);
        }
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
        "Search file contents in the project by regex, returning \"path:line: content\" (or matching file paths when files_only=true). \
         path may be a directory or a single file; use include to filter files, case_sensitive to control case, context_lines (0-5) to include \
         surrounding lines, and respect_gitignore (default true) to control .gitignore filtering; offset/limit pagination (max 200 rows). \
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
                "files_only": { "type": "boolean", "default": false, "description": "Return only matching file paths with match counts instead of individual lines" },
                "context_lines": { "type": "integer", "minimum": 0, "maximum": MAX_CONTEXT_LINES, "default": 0, "description": "Number of surrounding context lines (0-5) before and after each match; cannot be combined with files_only=true" },
                "respect_gitignore": { "type": "boolean", "default": true, "description": "Skip files and directories matched by .gitignore (default true)" },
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
        let files_only = match args.get("files_only") {
            None => false,
            Some(Value::Bool(value)) => *value,
            Some(_) => {
                return Err(tool_error(
                    "search_files",
                    self.texts.fs_arg_bool("files_only"),
                ))
            }
        };
        let context_lines = match args.get("context_lines") {
            None => 0usize,
            Some(v) => v
                .as_u64()
                .filter(|v| *v <= MAX_CONTEXT_LINES as u64)
                .map(|v| v as usize)
                .ok_or_else(|| {
                    tool_error(
                        "search_files",
                        self.texts
                            .fs_arg_int_range("context_lines", 0, MAX_CONTEXT_LINES),
                    )
                })?,
        };
        if files_only && context_lines > 0 {
            return Err(tool_error(
                "search_files",
                "files_only=true cannot be combined with context_lines > 0",
            ));
        }
        let respect_gitignore = match args.get("respect_gitignore") {
            None => true,
            Some(Value::Bool(value)) => *value,
            Some(_) => {
                return Err(tool_error(
                    "search_files",
                    self.texts.fs_arg_bool("respect_gitignore"),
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
        let single_file = tokio::fs::metadata(&base)
            .await
            .map(|m| m.is_file())
            .unwrap_or(false);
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
                collect_files_with_ignore(
                    &root,
                    &base,
                    respect_gitignore,
                    &token,
                    "search_files",
                    &mut scan,
                    &cancel_msg,
                )?
            };
            let mut scratch = [0u8; SEARCH_READ_CHUNK_BYTES];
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
                let Some(text) =
                    read_search_file_with_buf(&path, &token, &mut scan, &cancel_msg, &mut scratch)?
                else {
                    if scan.byte_budget {
                        break;
                    }
                    continue;
                };
                if files_only {
                    let mut hits = 0usize;
                    for line in text.lines() {
                        check_cancel(&token, "search_files", &cancel_msg)?;
                        if re.is_match(line) {
                            hits += 1;
                        }
                    }
                    if hits > 0 {
                        let unit = if hits == 1 { "match" } else { "matches" };
                        if page.push(|| format!("{prefix}{rel} ({hits} {unit})")) {
                            break 'files;
                        }
                    }
                } else if context_lines > 0 {
                    let lines: Vec<&str> = text.lines().collect();
                    let mut matched = vec![false; lines.len()];
                    let mut ranges: Vec<(usize, usize)> = Vec::new();
                    for (i, line) in lines.iter().enumerate() {
                        check_cancel(&token, "search_files", &cancel_msg)?;
                        if re.is_match(line) {
                            matched[i] = true;
                            let start = i.saturating_sub(context_lines);
                            let end = (i + context_lines).min(lines.len() - 1);
                            if let Some(last) = ranges.last_mut() {
                                if start <= last.1 + 1 {
                                    last.1 = last.1.max(end);
                                    continue;
                                }
                            }
                            ranges.push((start, end));
                        }
                    }
                    for (hunk_idx, (start, end)) in ranges.into_iter().enumerate() {
                        if hunk_idx > 0 && page.push(|| "--".to_string()) {
                            break 'files;
                        }
                        for idx in start..=end {
                            check_cancel(&token, "search_files", &cancel_msg)?;
                            let line_no = idx + 1;
                            let body = lines[idx].trim_end();
                            let hit = matched[idx];
                            let stop = page.push(|| {
                                if hit {
                                    format!("{prefix}{rel}:{line_no}: {body}")
                                } else {
                                    format!("{prefix}{rel}-{line_no}- {body}")
                                }
                            });
                            if stop {
                                break 'files;
                            }
                        }
                    }
                } else {
                    for (i, line) in text.lines().enumerate() {
                        check_cancel(&token, "search_files", &cancel_msg)?;
                        if re.is_match(line)
                            && page.push(|| format!("{prefix}{rel}:{}: {}", i + 1, line.trim_end()))
                        {
                            break 'files;
                        }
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
         respect_gitignore (default true) skips .gitignore-matched paths; offset/limit pagination (max 200 rows); \
         search_meta reports scan-budget truncation; unknown does not mean there are no more results"
    }
    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "offset": { "type": "integer", "minimum": 0, "maximum": MAX_OFFSET, "default": 0 },
                "limit": { "type": "integer", "minimum": 1, "maximum": 200, "default": 200 },
                "pattern": { "type": "string", "description": "Glob pattern matched against relative paths; ** crosses directories, * does not cross /" },
                "respect_gitignore": { "type": "boolean", "default": true, "description": "Skip files and directories matched by .gitignore (default true)" },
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
        let respect_gitignore = match args.get("respect_gitignore") {
            None => true,
            Some(Value::Bool(value)) => *value,
            Some(_) => {
                return Err(tool_error(
                    "find_path",
                    self.texts.fs_arg_bool("respect_gitignore"),
                ))
            }
        };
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
            let files = collect_files_with_ignore(
                &root,
                &base,
                respect_gitignore,
                &token,
                "find_path",
                &mut scan,
                &cancel_msg,
            )?;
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

/// Upper bound on batch items in a single `edit_file` call so a malformed
/// request cannot spin CPU on thousands of sequential full-file scans.
const MAX_BATCH_EDITS: usize = 64;

struct EditOp<'a> {
    old_text: &'a str,
    new_text: &'a str,
    replace_all: bool,
}

struct StepResult {
    count: usize,
    first_line: usize,
    crlf_adapted: bool,
}

fn parse_edit_ops<'a>(args: &'a Value, texts: &SharedTextPack) -> Result<(Vec<EditOp<'a>>, bool)> {
    if let Some(edits_val) = args.get("edits").filter(|v| !v.is_null()) {
        let has_single_field = ["old_text", "new_text", "replace_all"]
            .iter()
            .any(|k| args.get(*k).is_some_and(|v| !v.is_null()));
        if has_single_field {
            return Err(tool_error(
                "edit_file",
                "cannot combine 'edits' with top-level 'old_text', 'new_text', or 'replace_all'; use either single-edit or batch 'edits'",
            ));
        }
        let arr = edits_val.as_array().ok_or_else(|| {
            tool_error(
                "edit_file",
                "'edits' must be a non-empty array of edit objects",
            )
        })?;
        if arr.is_empty() {
            return Err(tool_error("edit_file", "'edits' cannot be empty"));
        }
        if arr.len() > MAX_BATCH_EDITS {
            return Err(tool_error(
                "edit_file",
                format!(
                    "'edits' contains {} items, exceeding the maximum of {MAX_BATCH_EDITS} per call",
                    arr.len()
                ),
            ));
        }
        let mut ops = Vec::with_capacity(arr.len());
        for (idx, item) in arr.iter().enumerate() {
            let obj = item.as_object().ok_or_else(|| {
                tool_error(
                    "edit_file",
                    format!("edits[{idx}] must be an object with 'old_text' and 'new_text'"),
                )
            })?;
            let old_text = obj
                .get("old_text")
                .and_then(|v| v.as_str())
                .ok_or_else(|| {
                    tool_error(
                        "edit_file",
                        format!("edits[{idx}]: {}", texts.fs_missing_arg("old_text")),
                    )
                })?;
            let new_text = obj
                .get("new_text")
                .and_then(|v| v.as_str())
                .ok_or_else(|| {
                    tool_error(
                        "edit_file",
                        format!("edits[{idx}]: {}", texts.fs_missing_arg("new_text")),
                    )
                })?;
            let replace_all = match obj.get("replace_all") {
                None | Some(Value::Null) => false,
                Some(Value::Bool(b)) => *b,
                Some(_) => {
                    return Err(tool_error(
                        "edit_file",
                        format!("edits[{idx}]: {}", texts.fs_arg_bool("replace_all")),
                    ));
                }
            };
            if old_text.is_empty() {
                return Err(tool_error(
                    "edit_file",
                    format!("edits[{idx}]: {}", texts.fs_old_text_empty()),
                ));
            }
            ops.push(EditOp {
                old_text,
                new_text,
                replace_all,
            });
        }
        return Ok((ops, true));
    }

    let old_text = args
        .get("old_text")
        .and_then(|v| v.as_str())
        .ok_or_else(|| tool_error("edit_file", texts.fs_missing_arg("old_text")))?;
    let new_text = args
        .get("new_text")
        .and_then(|v| v.as_str())
        .ok_or_else(|| tool_error("edit_file", texts.fs_missing_arg("new_text")))?;
    let replace_all = match args.get("replace_all") {
        None | Some(Value::Null) => false,
        Some(Value::Bool(b)) => *b,
        Some(_) => return Err(tool_error("edit_file", texts.fs_arg_bool("replace_all"))),
    };
    if old_text.is_empty() {
        return Err(tool_error("edit_file", texts.fs_old_text_empty()));
    }
    Ok((
        vec![EditOp {
            old_text,
            new_text,
            replace_all,
        }],
        false,
    ))
}

fn apply_single_edit(
    current: &str,
    op: &EditOp<'_>,
    path: &str,
    step_idx: Option<usize>,
    file_uniform_crlf: bool,
    texts: &SharedTextPack,
) -> Result<(String, StepResult)> {
    let wrap_err = |msg: String| -> Error {
        match step_idx {
            Some(idx) => tool_error(
                "edit_file",
                format!("edits[{idx}]: {msg} (batch aborted; no changes were written to disk)"),
            ),
            None => tool_error("edit_file", msg),
        }
    };

    // Deterministic matching only: exact bytes, plus two safe fallbacks —
    // CRLF adaptation (file uniformly CRLF, old_text LF-only) and BOM-aware
    // stripping when the model copied the invisible BOM from read_file
    // output. No fuzzy/similarity matching on purpose: a near-miss could
    // edit a similar-looking but semantically different place.
    let (hay, needle) = match op.old_text.strip_prefix('\u{feff}') {
        Some(stripped) => (
            current.strip_prefix('\u{feff}').unwrap_or(current),
            stripped,
        ),
        None => (current, op.old_text),
    };
    if needle.is_empty() {
        return Err(wrap_err(texts.fs_old_text_empty()));
    }
    let bom_kept = hay.len() != current.len();
    let uniform_crlf = is_uniform_crlf(hay) || (file_uniform_crlf && !hay.contains('\n'));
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
        return Err(wrap_err(texts.fs_edit_not_found(path, hay.len(), endings)));
    }
    if count > 1 && !op.replace_all {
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
        return Err(wrap_err(texts.fs_edit_multiple(count, &lines)));
    }

    // Keep the file's CRLF style intact: normalize then re-convert so an
    // LF-only new_text cannot introduce mixed line endings.
    let replacement = if uniform_crlf {
        op.new_text.replace("\r\n", "\n").replace('\n', "\r\n")
    } else {
        op.new_text.to_string()
    };
    let crlf_adapted = replacement != op.new_text;

    let first_pos = hay.find(matched.as_ref()).unwrap_or(0);
    let first_line = hay[..first_pos].matches('\n').count() + 1;
    let updated_hay = if op.replace_all {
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

    Ok((
        updated,
        StepResult {
            count,
            first_line,
            crlf_adapted,
        },
    ))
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
        "Edit a text file in the project using exact replacement. Supports either a single edit (old_text + new_text + optional replace_all) \
         or an atomic batch via edits=[{old_text, new_text, replace_all?}]. In batch mode, edits are applied sequentially in memory (later edits \
         see earlier edits' output); if any edit fails to match uniquely, the entire batch aborts without writing to disk, and on success a single \
         undo_edit reverts the whole batch. The file is rejected if it changed on disk since the last read_file. CRLF files accept LF-only old_text \
         via deterministic line-ending adaptation; no fuzzy matching is performed. Returns a unified diff of the final change"
    }
    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "Path relative to the project root; always use '/' separators (a raw backslash corrupts the JSON argument)" },
                "old_text": { "type": "string", "description": "Single-edit mode: the original text to replace (must match character-for-character; mutually exclusive with edits)" },
                "new_text": { "type": "string", "description": "Single-edit mode: the replacement text (mutually exclusive with edits)" },
                "replace_all": { "type": "boolean", "description": "Single-edit mode: replace all matches, default false (errors when multiple matches exist and this is not set)" },
                "edits": {
                    "type": "array",
                    "minItems": 1,
                    "maxItems": MAX_BATCH_EDITS,
                    "description": "Batch-edit mode (mutually exclusive with old_text/new_text): ordered list of edits applied sequentially in memory and written atomically",
                    "items": {
                        "type": "object",
                        "properties": {
                            "old_text": { "type": "string", "description": "Exact text to replace at this step" },
                            "new_text": { "type": "string", "description": "Replacement text at this step" },
                            "replace_all": { "type": "boolean", "default": false, "description": "Replace all occurrences at this step (default false)" }
                        },
                        "required": ["old_text", "new_text"]
                    }
                }
            },
            "required": ["path"]
        })
    }
    async fn call(&self, args: Value, ctx: &ToolContext) -> Result<ToolOutput> {
        let path = args
            .get("path")
            .and_then(|v| v.as_str())
            .ok_or_else(|| tool_error("edit_file", self.texts.fs_missing_arg("path")))?;
        let (ops, is_batch) = parse_edit_ops(&args, &self.texts)?;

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

        // Apply all edits sequentially onto an in-memory buffer. If any step
        // fails, return immediately without touching disk, EditHistory,
        // FileStateCache, or ChangeTracker.
        let file_uniform_crlf =
            is_uniform_crlf(content.strip_prefix('\u{feff}').unwrap_or(&content));
        let mut working = content.clone();
        let mut total_replacements = 0usize;
        let mut first_line = 1usize;
        let mut any_crlf_adapted = false;
        for (idx, op) in ops.iter().enumerate() {
            let step_idx = is_batch.then_some(idx);
            let (next, step) =
                apply_single_edit(&working, op, path, step_idx, file_uniform_crlf, &self.texts)?;
            if idx == 0 {
                first_line = step.first_line;
            }
            total_replacements += step.count;
            any_crlf_adapted |= step.crlf_adapted;
            working = next;
        }

        // Snapshot the original pre-edit content once so a single undo_edit
        // reverts the entire edit (single or batch). Only after all edits
        // succeed in memory may the file be modified.
        self.history
            .push(key.clone(), path.to_string(), content.clone());

        atomic_write(&target, working.as_bytes())
            .await
            .map_err(|e| tool_error("edit_file", e.to_string()))?;
        // Advance the baseline only after the write actually succeeded.
        self.cache.record(&key, working.as_bytes());
        // ChangeSet record: one atomic entry for the whole batch; before-state
        // is the disk content read at the top of this call.
        self.cache.track_change(
            ctx.run_id.as_deref(),
            path,
            ChangeKind::Modified,
            "edit_file",
            Some(&content),
            Some(&working),
            None,
        );

        // Artifact carries the whole-file unified diff (accurate for
        // replace_all and multi-edit batches) plus the untruncated line stats
        // from the change regions (the rendered diff itself is capped at
        // DIFF_MAX_LINES).
        let (diff, insertions, deletions) =
            match crate::diff::unified_diff_with_stats(&content, &working, 3) {
                Some(d) => (d.text, d.insertions, d.deletions),
                None => (String::new(), 0, 0),
            };
        let mut metadata = json!({
            "mode": "edit",
            "insertions": insertions,
            "deletions": deletions,
        });
        if any_crlf_adapted {
            metadata["line_endings"] = json!("crlf");
        }
        if is_batch {
            metadata["edits_applied"] = json!(ops.len());
            metadata["total_replacements"] = json!(total_replacements);
        }
        let mut artifact =
            Artifact::new(ArtifactKind::FileChange, path.to_string()).with_metadata(metadata);
        if !diff.is_empty() {
            artifact = artifact.with_preview(diff.clone());
        }

        // The diff rides in the output text as well: the model (and the user
        // reviewing the transcript) can verify what changed without re-reading
        // the file. It is size-capped by unified_diff itself.
        let mut text = if is_batch {
            format!(
                "Applied {} edits ({} replacement(s)) to {}",
                ops.len(),
                total_replacements,
                path
            )
        } else {
            self.texts.fs_edit_replaced(total_replacements, first_line)
        };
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

        let src_meta = match tokio::fs::metadata(&src).await {
            Ok(meta) => meta,
            Err(_) => {
                return Err(tool_error(
                    "copy_path",
                    self.texts.fs_source_missing(&from.display().to_string()),
                ));
            }
        };
        if tokio::fs::try_exists(&dst).await.unwrap_or(false) {
            return Err(tool_error(
                "copy_path",
                self.texts.fs_target_exists(&to.display().to_string()),
            ));
        }
        let src_is_file = src_meta.is_file();
        let src_is_dir = src_meta.is_dir();

        copy_recursive(&src, &dst, src_is_dir).await?;
        // A single-file copy is a known content version: register it so a
        // follow-up edit/write on the copy is protected like any other file.
        if src_is_file {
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

async fn copy_recursive(src: &Path, dst: &Path, is_dir: bool) -> Result<()> {
    if is_dir {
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
            let Ok(ft) = e.file_type().await else {
                continue;
            };
            if ft.is_symlink() {
                continue;
            }
            Box::pin(copy_recursive(&e.path(), &dst.join(name), ft.is_dir())).await?;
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

        let src_meta = match tokio::fs::metadata(&src).await {
            Ok(meta) => meta,
            Err(_) => {
                return Err(tool_error(
                    "move_path",
                    self.texts.fs_source_missing(&from.display().to_string()),
                ));
            }
        };
        if tokio::fs::try_exists(&dst).await.unwrap_or(false) {
            return Err(tool_error(
                "move_path",
                self.texts.fs_target_exists(&to.display().to_string()),
            ));
        }
        let src_is_file = src_meta.is_file();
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
        let src_content = if src_is_file {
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
        if src_is_file {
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

// ===== delete_path =====

/// Safety cap for a single recursive `delete_path` call. Matches
/// `ChangeTracker::MAX_ENTRIES_PER_RUN` so every deleted file in a single
/// recursive deletion can be snapshotted without silently overflowing the
/// per-run change-tracking ceiling.
const MAX_DELETE_ENTRIES: usize = crate::change_tracking::MAX_ENTRIES_PER_RUN;

fn remove_symlink_sync(path: &Path) -> std::io::Result<()> {
    #[cfg(windows)]
    {
        std::fs::remove_file(path).or_else(|_| std::fs::remove_dir(path))
    }
    #[cfg(not(windows))]
    {
        std::fs::remove_file(path)
    }
}

fn verify_expected_state(rel_path: &str, bytes: &[u8], expected: &str) -> Result<()> {
    let actual_hash = crate::change_tracking::hash_hex(bytes);
    if let Some(expected_hash) = expected.strip_prefix("hash:") {
        let normalized = expected_hash.trim().to_ascii_lowercase();
        if normalized != actual_hash {
            return Err(tool_error(
                "delete_path",
                format!(
                    "expected_state mismatch for '{rel_path}': expected hash:{normalized}, actual hash:{actual_hash}; re-read the file before deleting"
                ),
            ));
        }
        return Ok(());
    }
    let Ok(actual_text) = std::str::from_utf8(bytes) else {
        return Err(tool_error(
            "delete_path",
            format!(
                "expected_state text comparison failed for non-UTF-8 file '{rel_path}' (actual hash:{actual_hash}); pass \"hash:{actual_hash}\" instead"
            ),
        ));
    };
    let matches = actual_text == expected
        || (is_uniform_crlf(actual_text)
            && !expected.contains('\r')
            && expected.replace('\n', "\r\n") == actual_text);
    if !matches {
        return Err(tool_error(
            "delete_path",
            format!(
                "expected_state mismatch for '{rel_path}' (actual hash:{actual_hash}); file content differs from expected_state — re-read the file before deleting"
            ),
        ));
    }
    Ok(())
}

struct DeletePlan {
    files: Vec<(PathBuf, String, PathBuf, Option<String>)>,
    symlinks: Vec<(PathBuf, String)>,
    dirs_postorder: Vec<PathBuf>,
}

fn collect_delete_plan(
    root: &Path,
    target: &Path,
    cache: &FileStateCache,
    token: &tokio_util::sync::CancellationToken,
    cancel_msg: &str,
) -> Result<DeletePlan> {
    fn walk(
        root: &Path,
        dir: &Path,
        cache: &FileStateCache,
        token: &tokio_util::sync::CancellationToken,
        cancel_msg: &str,
        seen: &mut usize,
        plan: &mut DeletePlan,
    ) -> Result<()> {
        check_cancel(token, "delete_path", cancel_msg)?;
        let mut entries: Vec<std::fs::DirEntry> = std::fs::read_dir(dir)
            .map_err(|e| tool_error("delete_path", e.to_string()))?
            .collect::<std::io::Result<Vec<_>>>()
            .map_err(|e| tool_error("delete_path", e.to_string()))?;
        entries.sort_by_key(|e| e.file_name());
        for entry in entries {
            check_cancel(token, "delete_path", cancel_msg)?;
            *seen += 1;
            if *seen > MAX_DELETE_ENTRIES {
                return Err(tool_error(
                    "delete_path",
                    format!(
                        "directory contains more than {MAX_DELETE_ENTRIES} entries; delete subdirectories in smaller batches so all deleted files remain trackable and restorable"
                    ),
                ));
            }
            let entry_path = entry.path();
            let rel = entry_path
                .strip_prefix(root)
                .map(posix_rel)
                .unwrap_or_else(|_| posix_rel(&entry_path));
            if entry.file_name() == ".git" {
                return Err(tool_error(
                    "delete_path",
                    format!("refusing to delete VCS metadata directory '{rel}'"),
                ));
            }
            // Use file_type() (lstat semantics) so symlinks are never followed.
            let ft = entry
                .file_type()
                .map_err(|e| tool_error("delete_path", e.to_string()))?;
            if ft.is_symlink() {
                plan.symlinks.push((entry_path, rel));
            } else if ft.is_dir() {
                walk(root, &entry_path, cache, token, cancel_msg, seen, plan)?;
            } else if ft.is_file() {
                let key = entry_path
                    .canonicalize()
                    .unwrap_or_else(|_| entry_path.clone());
                let meta = std::fs::symlink_metadata(&entry_path)
                    .map_err(|e| tool_error("delete_path", e.to_string()))?;
                let before_text = if meta.len() <= crate::file_state::MAX_TEXT_FILE_BYTES {
                    let bytes = std::fs::read(&entry_path)
                        .map_err(|e| tool_error("delete_path", e.to_string()))?;
                    if cache.check(&key, &bytes) == StateCheck::Drift {
                        return Err(tool_error(
                            "delete_path",
                            format!(
                                "file '{rel}' changed on disk since last read; re-read it before deleting the directory"
                            ),
                        ));
                    }
                    std::str::from_utf8(&bytes).ok().map(str::to_owned)
                } else {
                    None
                };
                plan.files.push((entry_path, rel, key, before_text));
            } else {
                // Special file (FIFO/socket/etc.): treat as unlinked entry without reading.
                plan.symlinks.push((entry_path, rel));
            }
        }
        plan.dirs_postorder.push(dir.to_path_buf());
        Ok(())
    }

    let mut plan = DeletePlan {
        files: Vec::new(),
        symlinks: Vec::new(),
        dirs_postorder: Vec::new(),
    };
    let mut seen = 0usize;
    walk(root, target, cache, token, cancel_msg, &mut seen, &mut plan)?;
    Ok(plan)
}

struct DeletePath {
    root: PathBuf,
    cache: Arc<FileStateCache>,
    texts: SharedTextPack,
}

#[async_trait::async_trait]
impl AgentTool for DeletePath {
    fn name(&self) -> &str {
        "delete_path"
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Filesystem
    }

    fn risk(&self) -> ToolRisk {
        ToolRisk::Medium
    }

    fn description(&self) -> &str {
        "Delete a file, symlink, or directory within the project. By default only deletes a single file, symlink, or empty directory; \
         non-empty directories require recursive=true. Symlinks are unlinked directly without following or deleting their targets. \
         For single files, optional expected_state (exact text content or \"hash:<16-hex-fnv1a>\") guards against deleting a modified file. \
         Every deleted file's content is snapshotted in ChangeTracker so it can be restored"
    }

    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": {
                    "type": "string",
                    "description": "Target path relative to the project root; always use '/' separators (a raw backslash corrupts the JSON argument)"
                },
                "recursive": {
                    "type": "boolean",
                    "default": false,
                    "description": "Allow recursive deletion of a non-empty directory (default false)"
                },
                "expected_state": {
                    "type": "string",
                    "description": "Optional single-file guard: exact expected text content or \"hash:<16-hex>\" (FNV-1a hash of file bytes); refused if the file does not match"
                }
            },
            "required": ["path"]
        })
    }

    async fn call(&self, args: Value, ctx: &ToolContext) -> Result<ToolOutput> {
        let path = arg_path(&args, "delete_path", "path", &self.texts)?;
        let recursive = match args.get("recursive") {
            None => false,
            Some(Value::Bool(v)) => *v,
            Some(_) => {
                return Err(tool_error(
                    "delete_path",
                    self.texts.fs_arg_bool("recursive"),
                ))
            }
        };
        let expected_state = match args.get("expected_state") {
            None | Some(Value::Null) => None,
            Some(Value::String(s)) => Some(s.as_str()),
            Some(_) => return Err(tool_error("delete_path", "expected_state must be a string")),
        };

        let target = ensure_within_root(&self.root, &path)?;
        let rel_from_root = target
            .strip_prefix(&self.root)
            .map(posix_rel)
            .unwrap_or_else(|_| posix_rel(&path));
        if rel_from_root.is_empty()
            || rel_from_root == "."
            || rel_from_root == ".git"
            || rel_from_root.starts_with(".git/")
        {
            return Err(tool_error(
                "delete_path",
                format!("refusing to delete protected path '{rel_from_root}'"),
            ));
        }

        let meta = match tokio::fs::symlink_metadata(&target).await {
            Ok(m) => m,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                return Err(tool_error(
                    "delete_path",
                    self.texts.fs_source_missing(&path.display().to_string()),
                ));
            }
            Err(e) => return Err(tool_error("delete_path", e.to_string())),
        };

        // 1) Symlink: unlink the symlink itself, never follow or recurse into target.
        if meta.file_type().is_symlink() {
            if expected_state.is_some() {
                return Err(tool_error(
                    "delete_path",
                    "expected_state is only supported for regular files, not symlinks",
                ));
            }
            let target_clone = target.clone();
            tokio::task::spawn_blocking(move || remove_symlink_sync(&target_clone))
                .await
                .map_err(|e| tool_error("delete_path", e.to_string()))?
                .map_err(|e| tool_error("delete_path", e.to_string()))?;
            self.cache.track_change(
                ctx.run_id.as_deref(),
                &rel_from_root,
                ChangeKind::Deleted,
                "delete_path",
                None,
                None,
                None,
            );
            let artifact = Artifact::new(ArtifactKind::FileChange, rel_from_root.clone())
                .with_metadata(json!({
                    "mode": "delete",
                    "kind": "symlink",
                    "restorable": false,
                }));
            return Ok(ToolOutput::with_artifacts(
                format!("Deleted symlink '{rel_from_root}' (target untouched)"),
                vec![artifact],
            ));
        }

        // Defense-in-depth: never delete the project root itself even via an alias.
        if let (Ok(canon_root), Ok(canon_target)) = (
            tokio::fs::canonicalize(&self.root).await,
            tokio::fs::canonicalize(&target).await,
        ) {
            if canon_target == canon_root {
                return Err(tool_error(
                    "delete_path",
                    "refusing to delete the project root directory",
                ));
            }
        }

        // 2) Regular file.
        if meta.is_file() {
            let key = identity_key(&target)
                .await
                .map_err(|e| tool_error("delete_path", e.to_string()))?;
            let _guard = self.cache.lock_path(&key).await;
            let current_meta = tokio::fs::symlink_metadata(&target)
                .await
                .map_err(|e| tool_error("delete_path", e.to_string()))?;
            let before_text = if current_meta.len() <= crate::file_state::MAX_TEXT_FILE_BYTES {
                let bytes = tokio::fs::read(&target)
                    .await
                    .map_err(|e| tool_error("delete_path", e.to_string()))?;
                if self.cache.check(&key, &bytes) == StateCheck::Drift {
                    return Err(tool_error(
                        "delete_path",
                        self.texts.fs_stale_file("delete_path"),
                    ));
                }
                if let Some(expected) = expected_state {
                    verify_expected_state(&rel_from_root, &bytes, expected)?;
                }
                std::str::from_utf8(&bytes).ok().map(str::to_owned)
            } else {
                if expected_state.is_some() {
                    return Err(tool_error(
                        "delete_path",
                        format!(
                            "file '{rel_from_root}' is too large to verify expected_state ({} MB > {} MB limit)",
                            current_meta.len() / 1024 / 1024,
                            crate::file_state::MAX_TEXT_FILE_BYTES / 1024 / 1024
                        ),
                    ));
                }
                None
            };

            tokio::fs::remove_file(&target)
                .await
                .map_err(|e| tool_error("delete_path", e.to_string()))?;
            self.cache.remove(&key);
            self.cache.track_change(
                ctx.run_id.as_deref(),
                &rel_from_root,
                ChangeKind::Deleted,
                "delete_path",
                before_text.as_deref(),
                None,
                None,
            );
            let restorable = before_text.is_some();
            let artifact = Artifact::new(ArtifactKind::FileChange, rel_from_root.clone())
                .with_metadata(json!({
                    "mode": "delete",
                    "kind": "file",
                    "restorable": restorable,
                }));
            return Ok(ToolOutput::with_artifacts(
                format!("Deleted file '{rel_from_root}'"),
                vec![artifact],
            ));
        }

        // 3) Directory.
        if meta.is_dir() {
            if expected_state.is_some() {
                return Err(tool_error(
                    "delete_path",
                    "expected_state is only supported for regular files, not directories",
                ));
            }
            let mut rd = tokio::fs::read_dir(&target)
                .await
                .map_err(|e| tool_error("delete_path", e.to_string()))?;
            let is_empty = rd
                .next_entry()
                .await
                .map_err(|e| tool_error("delete_path", e.to_string()))?
                .is_none();

            if is_empty {
                tokio::fs::remove_dir(&target)
                    .await
                    .map_err(|e| tool_error("delete_path", e.to_string()))?;
                self.cache.track_change(
                    ctx.run_id.as_deref(),
                    &rel_from_root,
                    ChangeKind::Deleted,
                    "delete_path",
                    None,
                    None,
                    None,
                );
                let artifact = Artifact::new(ArtifactKind::FileChange, rel_from_root.clone())
                    .with_metadata(json!({
                        "mode": "delete",
                        "kind": "directory",
                        "recursive": false,
                        "files_deleted": 0,
                        "dirs_deleted": 1,
                    }));
                return Ok(ToolOutput::with_artifacts(
                    format!("Deleted empty directory '{rel_from_root}'"),
                    vec![artifact],
                ));
            }

            if !recursive {
                return Err(tool_error(
                    "delete_path",
                    format!(
                        "directory '{rel_from_root}' is not empty; pass recursive=true to delete it and its contents"
                    ),
                ));
            }

            let root = self.root.clone();
            let target_clone = target.clone();
            let cache = self.cache.clone();
            let token = ctx.cancelled.clone();
            let cancel_msg = self.texts.fs_cancelled();
            let run_id = ctx.run_id.clone();
            let (files_deleted, symlinks_deleted, dirs_deleted, snapshotted_files) =
                tokio::task::spawn_blocking(move || -> Result<(usize, usize, usize, usize)> {
                    let plan =
                        collect_delete_plan(&root, &target_clone, &cache, &token, &cancel_msg)?;
                    let mut files_deleted = 0usize;
                    let mut snapshotted_files = 0usize;
                    for (file_path, file_rel, key, before_text) in plan.files {
                        check_cancel(&token, "delete_path", &cancel_msg)?;
                        std::fs::remove_file(&file_path)
                            .map_err(|e| tool_error("delete_path", e.to_string()))?;
                        cache.remove(&key);
                        if before_text.is_some() {
                            snapshotted_files += 1;
                        }
                        cache.track_change(
                            run_id.as_deref(),
                            &file_rel,
                            ChangeKind::Deleted,
                            "delete_path",
                            before_text.as_deref(),
                            None,
                            None,
                        );
                        files_deleted += 1;
                    }
                    let mut symlinks_deleted = 0usize;
                    for (link_path, link_rel) in plan.symlinks {
                        check_cancel(&token, "delete_path", &cancel_msg)?;
                        remove_symlink_sync(&link_path)
                            .map_err(|e| tool_error("delete_path", e.to_string()))?;
                        cache.track_change(
                            run_id.as_deref(),
                            &link_rel,
                            ChangeKind::Deleted,
                            "delete_path",
                            None,
                            None,
                            None,
                        );
                        symlinks_deleted += 1;
                    }
                    let mut dirs_deleted = 0usize;
                    for dir_path in plan.dirs_postorder {
                        check_cancel(&token, "delete_path", &cancel_msg)?;
                        std::fs::remove_dir(&dir_path)
                            .map_err(|e| tool_error("delete_path", e.to_string()))?;
                        dirs_deleted += 1;
                    }
                    Ok((
                        files_deleted,
                        symlinks_deleted,
                        dirs_deleted,
                        snapshotted_files,
                    ))
                })
                .await
                .map_err(|e| tool_error("delete_path", e.to_string()))??;

            let artifact = Artifact::new(ArtifactKind::FileChange, rel_from_root.clone())
                .with_metadata(json!({
                    "mode": "delete",
                    "kind": "directory",
                    "recursive": true,
                    "files_deleted": files_deleted,
                    "symlinks_deleted": symlinks_deleted,
                    "dirs_deleted": dirs_deleted,
                    "snapshotted_files": snapshotted_files,
                }));
            return Ok(ToolOutput::with_artifacts(
                format!(
                    "Deleted directory '{rel_from_root}' recursively ({files_deleted} file(s), {symlinks_deleted} symlink(s), {dirs_deleted} dir(s); {snapshotted_files} file(s) snapshotted for restore)"
                ),
                vec![artifact],
            ));
        }

        Err(tool_error(
            "delete_path",
            format!("unsupported file type at '{rel_from_root}'"),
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
/// move_path / delete_path / create_directory are put into confirm_tools by the host.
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
    .register(DeletePath {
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
    fn collect_files_skips_vcs_and_build_dirs_but_keeps_dotfiles() {
        let root = tmp_root("collect");
        std::fs::create_dir_all(root.join("src/components")).unwrap();
        std::fs::create_dir_all(root.join("node_modules/pkg")).unwrap();
        std::fs::create_dir_all(root.join(".git")).unwrap();
        std::fs::create_dir_all(root.join(".github/workflows")).unwrap();
        std::fs::write(root.join("README.md"), "x").unwrap();
        std::fs::write(root.join(".env.example"), "KEY=1").unwrap();
        std::fs::write(root.join(".DS_Store"), "x").unwrap();
        std::fs::write(root.join(".github/workflows/ci.yml"), "name: ci").unwrap();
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
                ".env.example".to_string(),
                ".github/workflows/ci.yml".to_string(),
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

    #[tokio::test]
    async fn search_files_files_only_counts_matches_per_file() {
        let root = tmp_root("search-files-only");
        std::fs::write(root.join("a.txt"), "needle one\nother\nneedle two\n").unwrap();
        std::fs::write(root.join("b.txt"), "needle only\n").unwrap();
        std::fs::write(root.join("c.txt"), "nothing here\n").unwrap();

        let tool = SearchFiles {
            root,
            texts: test_texts(),
        };
        let text = text_of(
            tool.call(json!({"pattern": "needle", "files_only": true}), &ctx())
                .await
                .unwrap(),
        );
        assert_eq!(text, "a.txt (2 matches)\nb.txt (1 match)");
    }

    #[tokio::test]
    async fn search_files_context_lines_merges_overlapping_hunks_and_separates_disjoint() {
        let root = tmp_root("search-context");
        std::fs::write(
            root.join("a.txt"),
            "L1\nMATCH_A\nL3\nMATCH_B\nL5\nL6\nL7\nMATCH_C\nL9\n",
        )
        .unwrap();

        let tool = SearchFiles {
            root,
            texts: test_texts(),
        };
        let text = text_of(
            tool.call(json!({"pattern": "MATCH_", "context_lines": 1}), &ctx())
                .await
                .unwrap(),
        );
        assert_eq!(
            text,
            concat!(
                "a.txt-1- L1\n",
                "a.txt:2: MATCH_A\n",
                "a.txt-3- L3\n",
                "a.txt:4: MATCH_B\n",
                "a.txt-5- L5\n",
                "--\n",
                "a.txt-7- L7\n",
                "a.txt:8: MATCH_C\n",
                "a.txt-9- L9",
            )
        );
    }

    #[tokio::test]
    async fn search_files_rejects_files_only_with_context_lines() {
        let root = tmp_root("search-conflict");
        let tool = SearchFiles {
            root,
            texts: test_texts(),
        };
        let err = tool
            .call(
                json!({"pattern": "x", "files_only": true, "context_lines": 2}),
                &ctx(),
            )
            .await
            .unwrap_err();
        match err {
            Error::Tool { message, .. } => assert!(message.contains("files_only"), "{message}"),
            other => panic!("expected tool error, got {other:?}"),
        }
    }

    #[tokio::test]
    async fn search_and_find_respect_gitignore_and_report_skipped_count() {
        let root = tmp_root("search-gitignore");
        std::fs::create_dir_all(root.join("ignored_dir")).unwrap();
        std::fs::create_dir_all(root.join("sub")).unwrap();
        std::fs::write(root.join(".gitignore"), "*.log\n!keep.log\nignored_dir/\n").unwrap();
        std::fs::write(root.join("app.log"), "NEEDLE_LOG\n").unwrap();
        std::fs::write(root.join("keep.log"), "NEEDLE_KEEP\n").unwrap();
        std::fs::write(root.join("ignored_dir/secret.txt"), "NEEDLE_DIR\n").unwrap();
        std::fs::write(root.join("sub/normal.txt"), "NEEDLE_OK\n").unwrap();

        let search = SearchFiles {
            root: root.clone(),
            texts: test_texts(),
        };
        // Default: respect_gitignore = true skips app.log and ignored_dir/, keeps keep.log
        let out = text_of(
            search
                .call(json!({"pattern": "NEEDLE_"}), &ctx())
                .await
                .unwrap(),
        );
        assert!(out.contains("keep.log:1: NEEDLE_KEEP"), "{out}");
        assert!(out.contains("sub/normal.txt:1: NEEDLE_OK"), "{out}");
        assert!(!out.contains("app.log"), "{out}");
        assert!(!out.contains("ignored_dir"), "{out}");
        assert!(out.contains("ignored_by_gitignore=2"), "{out}");

        // When 0 matches exist because of .gitignore, tell the caller why and how to override
        let only_ignored = text_of(
            search
                .call(json!({"pattern": "NEEDLE_LOG"}), &ctx())
                .await
                .unwrap(),
        );
        assert!(
            only_ignored.contains("respect_gitignore=false"),
            "{only_ignored}"
        );
        assert!(
            only_ignored.contains("ignored_by_gitignore=2"),
            "{only_ignored}"
        );

        // Opt-out: respect_gitignore = false includes ignored files
        let all = text_of(
            search
                .call(
                    json!({"pattern": "NEEDLE_", "respect_gitignore": false}),
                    &ctx(),
                )
                .await
                .unwrap(),
        );
        assert!(all.contains("app.log:1: NEEDLE_LOG"), "{all}");
        assert!(
            all.contains("ignored_dir/secret.txt:1: NEEDLE_DIR"),
            "{all}"
        );
        assert!(!all.contains("ignored_by_gitignore="), "{all}");

        // find_path also respects .gitignore by default and allows override
        let find = FindPath {
            root,
            texts: test_texts(),
        };
        let found_default = text_of(
            find.call(json!({"pattern": "**/*.log"}), &ctx())
                .await
                .unwrap(),
        );
        assert!(found_default.contains("keep.log"), "{found_default}");
        assert!(!found_default.contains("app.log"), "{found_default}");
        assert!(
            found_default.contains("ignored_by_gitignore=2"),
            "{found_default}"
        );

        let found_all = text_of(
            find.call(
                json!({"pattern": "**/*.log", "respect_gitignore": false}),
                &ctx(),
            )
            .await
            .unwrap(),
        );
        assert_eq!(found_all, "app.log\nkeep.log");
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

    #[tokio::test]
    async fn edit_file_batch_applies_sequentially_and_reverts_with_single_undo() {
        let root = tmp_root("edit-batch-ok");
        let snaps = tmp_root("edit-batch-ok-snaps");
        let original = "fn old_name() {\n    let x = old_value;\n    let y = old_value;\n}\n";
        std::fs::write(root.join("main.rs"), original).unwrap();

        let tracker = Arc::new(crate::change_tracking::ChangeTracker::open(snaps));
        let cache = test_cache();
        cache.set_change_tracker(tracker.clone());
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

        // Edit 0 renames function; Edit 1 depends on Edit 0's output; Edit 2 uses replace_all.
        let out = edit
            .call(
                json!({
                    "path": "main.rs",
                    "edits": [
                        {"old_text": "fn old_name()", "new_text": "fn intermediate_name()"},
                        {"old_text": "fn intermediate_name()", "new_text": "fn new_name()"},
                        {"old_text": "old_value", "new_text": "new_value", "replace_all": true}
                    ]
                }),
                &ctx_with_run("run-batch-1"),
            )
            .await
            .unwrap();

        let expected = "fn new_name() {\n    let x = new_value;\n    let y = new_value;\n}\n";
        assert_eq!(
            std::fs::read_to_string(root.join("main.rs")).unwrap(),
            expected
        );
        assert_eq!(out.artifacts[0].metadata["edits_applied"], 3);
        assert_eq!(out.artifacts[0].metadata["total_replacements"], 4);
        let text = text_of(out);
        assert!(
            text.contains("Applied 3 edits (4 replacement(s)) to main.rs"),
            "{text}"
        );
        assert!(text.contains("- fn old_name()"), "{text}");
        assert!(text.contains("+ fn new_name()"), "{text}");

        // ChangeTracker recorded a single Modified entry for the whole batch.
        let sets = tracker.change_sets();
        assert_eq!(sets.len(), 1);
        assert_eq!(sets[0].files.len(), 1);
        assert_eq!(sets[0].files[0].kind, ChangeKind::Modified);
        assert!(sets[0].files[0].restorable);

        // A single undo_edit restores the entire pre-batch content.
        undo.call(json!({"path": "main.rs"}), &ctx()).await.unwrap();
        assert_eq!(
            std::fs::read_to_string(root.join("main.rs")).unwrap(),
            original
        );
        assert!(undo.call(json!({"path": "main.rs"}), &ctx()).await.is_err());
    }

    #[tokio::test]
    async fn edit_file_batch_aborts_atomically_on_missing_or_ambiguous_step() {
        let root = tmp_root("edit-batch-atomic");
        let original = "header\ndup\ndup\nfooter\n";
        std::fs::write(root.join("a.txt"), original).unwrap();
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
            cache,
            history,
            texts: test_texts(),
        };

        // Step 0 matches, step 1 fails (not found) → nothing written, no snapshot.
        let err = edit
            .call(
                json!({
                    "path": "a.txt",
                    "edits": [
                        {"old_text": "header", "new_text": "HEADER"},
                        {"old_text": "missing", "new_text": "x"}
                    ]
                }),
                &ctx(),
            )
            .await
            .unwrap_err();
        match err {
            Error::Tool { message, .. } => {
                assert!(message.contains("edits[1]"), "{message}");
                assert!(message.contains("not found"), "{message}");
                assert!(message.contains("no changes were written"), "{message}");
            }
            other => panic!("expected tool error, got {other:?}"),
        }
        assert_eq!(
            std::fs::read_to_string(root.join("a.txt")).unwrap(),
            original
        );
        assert!(undo.call(json!({"path": "a.txt"}), &ctx()).await.is_err());

        // Step 0 matches, step 1 is ambiguous (2 matches, replace_all=false) → aborted.
        let err = edit
            .call(
                json!({
                    "path": "a.txt",
                    "edits": [
                        {"old_text": "header", "new_text": "HEADER"},
                        {"old_text": "dup", "new_text": "DUP"}
                    ]
                }),
                &ctx(),
            )
            .await
            .unwrap_err();
        match err {
            Error::Tool { message, .. } => {
                assert!(message.contains("edits[1]"), "{message}");
                assert!(message.contains("2 occurrences"), "{message}");
                assert!(message.contains("lines: 2, 3"), "{message}");
            }
            other => panic!("expected tool error, got {other:?}"),
        }
        assert_eq!(
            std::fs::read_to_string(root.join("a.txt")).unwrap(),
            original
        );
        assert!(undo.call(json!({"path": "a.txt"}), &ctx()).await.is_err());
    }

    #[tokio::test]
    async fn edit_file_batch_preserves_crlf_bom_and_validates_args_and_drift() {
        let root = tmp_root("edit-batch-crlf-bom");
        let path = root.join("doc.txt");
        std::fs::write(&path, "\u{feff}line1\r\nline2\r\nline3\r\n").unwrap();
        let cache = test_cache();
        let edit = EditFile {
            root: root.clone(),
            cache: cache.clone(),
            history: test_history(),
            texts: test_texts(),
        };

        // Validation: empty edits array and mixing single+batch fields are rejected.
        assert!(edit
            .call(json!({"path": "doc.txt", "edits": []}), &ctx())
            .await
            .is_err());
        assert!(edit
            .call(
                json!({
                    "path": "doc.txt",
                    "old_text": "line1",
                    "edits": [{"old_text": "line1", "new_text": "L1"}]
                }),
                &ctx(),
            )
            .await
            .is_err());

        // Batch edit with BOM on edit 0 and LF-only multi-line text on edit 1.
        let out = edit
            .call(
                json!({
                    "path": "doc.txt",
                    "edits": [
                        {"old_text": "\u{feff}line1", "new_text": "L1"},
                        {"old_text": "line2\nline3", "new_text": "L2\nL3"}
                    ]
                }),
                &ctx(),
            )
            .await
            .unwrap();
        let content = std::fs::read_to_string(&path).unwrap();
        assert_eq!(content, "\u{feff}L1\r\nL2\r\nL3\r\n");
        assert_eq!(out.artifacts[0].metadata["line_endings"], "crlf");

        // External drift after batch edit blocks a subsequent batch edit.
        std::fs::write(&path, "\u{feff}L1\r\nEXTERNAL\r\nL3\r\n").unwrap();
        let err = edit
            .call(
                json!({
                    "path": "doc.txt",
                    "edits": [{"old_text": "L1", "new_text": "L1_NEW"}]
                }),
                &ctx(),
            )
            .await
            .unwrap_err();
        match err {
            Error::Tool { message, .. } => {
                assert!(message.contains("changed on disk"), "{message}")
            }
            other => panic!("expected tool error, got {other:?}"),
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

    // ----- delete_path -----

    fn ctx_with_run(run_id: &str) -> ToolContext {
        ToolContext {
            project_root: None,
            bridge: Arc::new(AutoBridge(Decision::Deny)),
            cancelled: CancellationToken::new(),
            deadline: None,
            run_id: Some(run_id.to_string()),
            tool_call_id: None,
        }
    }

    #[tokio::test]
    async fn delete_path_single_file_is_tracked_and_restorable() {
        let root = tmp_root("delete-file");
        let snaps = tmp_root("delete-file-snaps");
        std::fs::write(root.join("old.txt"), "original content\n").unwrap();

        let tracker = Arc::new(crate::change_tracking::ChangeTracker::open(snaps.clone()));
        let cache = test_cache();
        cache.set_change_tracker(tracker.clone());

        let del = DeletePath {
            root: root.clone(),
            cache,
            texts: test_texts(),
        };
        let out = del
            .call(json!({"path": "old.txt"}), &ctx_with_run("run-del-1"))
            .await
            .unwrap();
        assert!(!root.join("old.txt").exists());
        assert_eq!(out.artifacts[0].metadata["mode"], "delete");
        assert_eq!(out.artifacts[0].metadata["restorable"], true);

        let restored = tracker
            .restore(&root, "run-del-1", &["old.txt".to_string()], false)
            .unwrap();
        assert!(restored.conflicts.is_empty(), "{:?}", restored.conflicts);
        assert_eq!(restored.restored[0].action, "recreated");
        assert_eq!(
            std::fs::read_to_string(root.join("old.txt")).unwrap(),
            "original content\n"
        );
    }

    #[tokio::test]
    async fn delete_path_expected_state_guards_raw_text_and_hash() {
        let root = tmp_root("delete-expected");
        std::fs::write(root.join("a.txt"), "alpha\r\nbeta\r\n").unwrap();
        let del = DeletePath {
            root: root.clone(),
            cache: test_cache(),
            texts: test_texts(),
        };

        // Wrong text → refused, file untouched
        let err = del
            .call(json!({"path": "a.txt", "expected_state": "wrong"}), &ctx())
            .await
            .unwrap_err();
        assert!(matches!(err, Error::Tool { .. }));
        assert!(root.join("a.txt").exists());

        // Wrong hash → refused
        let err = del
            .call(
                json!({"path": "a.txt", "expected_state": "hash:0000000000000000"}),
                &ctx(),
            )
            .await
            .unwrap_err();
        assert!(matches!(err, Error::Tool { .. }));
        assert!(root.join("a.txt").exists());

        // LF expected_state adapts to uniform CRLF file → succeeds
        del.call(
            json!({"path": "a.txt", "expected_state": "alpha\nbeta\n"}),
            &ctx(),
        )
        .await
        .unwrap();
        assert!(!root.join("a.txt").exists());

        // Exact hash match → succeeds
        std::fs::write(root.join("b.txt"), "hello").unwrap();
        let h = crate::change_tracking::hash_hex(b"hello");
        del.call(
            json!({"path": "b.txt", "expected_state": format!("hash:{h}")}),
            &ctx(),
        )
        .await
        .unwrap();
        assert!(!root.join("b.txt").exists());
    }

    #[tokio::test]
    async fn delete_path_refuses_drifted_file() {
        let root = tmp_root("delete-drift");
        std::fs::write(root.join("a.txt"), "v1\n").unwrap();
        let cache = test_cache();
        let read = crate::fs_basic::ReadFile {
            root: root.clone(),
            cache: cache.clone(),
            texts: test_texts(),
        };
        read.call(json!({"path": "a.txt"}), &ctx()).await.unwrap();
        std::fs::write(root.join("a.txt"), "v2 external\n").unwrap();

        let del = DeletePath {
            root: root.clone(),
            cache,
            texts: test_texts(),
        };
        let err = del
            .call(json!({"path": "a.txt"}), &ctx())
            .await
            .unwrap_err();
        match err {
            Error::Tool { message, .. } => {
                assert!(message.contains("changed on disk"), "{message}")
            }
            other => panic!("expected tool error, got {other:?}"),
        }
        assert!(root.join("a.txt").exists());
    }

    #[tokio::test]
    async fn delete_path_empty_dir_and_recursive_dir_with_restore() {
        let root = tmp_root("delete-dir");
        let snaps = tmp_root("delete-dir-snaps");
        std::fs::create_dir_all(root.join("empty")).unwrap();
        std::fs::create_dir_all(root.join("tree/nested")).unwrap();
        std::fs::write(root.join("tree/a.txt"), "A").unwrap();
        std::fs::write(root.join("tree/nested/b.txt"), "B").unwrap();

        let tracker = Arc::new(crate::change_tracking::ChangeTracker::open(snaps.clone()));
        let cache = test_cache();
        cache.set_change_tracker(tracker.clone());
        let del = DeletePath {
            root: root.clone(),
            cache,
            texts: test_texts(),
        };

        // Empty directory succeeds without recursive
        del.call(json!({"path": "empty"}), &ctx_with_run("run-dir"))
            .await
            .unwrap();
        assert!(!root.join("empty").exists());

        // Non-empty directory refused without recursive=true
        let err = del
            .call(json!({"path": "tree"}), &ctx_with_run("run-dir"))
            .await
            .unwrap_err();
        match err {
            Error::Tool { message, .. } => assert!(message.contains("recursive=true"), "{message}"),
            other => panic!("expected tool error, got {other:?}"),
        }
        assert!(root.join("tree/nested/b.txt").exists());

        // Non-empty directory succeeds with recursive=true and snapshots every file
        let out = del
            .call(
                json!({"path": "tree", "recursive": true}),
                &ctx_with_run("run-dir"),
            )
            .await
            .unwrap();
        assert!(!root.join("tree").exists());
        assert_eq!(out.artifacts[0].metadata["files_deleted"], 2);
        assert_eq!(out.artifacts[0].metadata["snapshotted_files"], 2);

        // Full directory tree is restorable via ChangeTracker::restore
        let restored = tracker
            .restore(
                &root,
                "run-dir",
                &["tree/a.txt".to_string(), "tree/nested/b.txt".to_string()],
                false,
            )
            .unwrap();
        assert!(restored.conflicts.is_empty(), "{:?}", restored.conflicts);
        assert_eq!(
            std::fs::read_to_string(root.join("tree/a.txt")).unwrap(),
            "A"
        );
        assert_eq!(
            std::fs::read_to_string(root.join("tree/nested/b.txt")).unwrap(),
            "B"
        );
    }

    #[tokio::test]
    async fn delete_path_blocks_root_git_and_escape() {
        let root = tmp_root("delete-guard");
        std::fs::create_dir_all(root.join(".git")).unwrap();
        std::fs::write(root.join(".git/HEAD"), "ref: refs/heads/main\n").unwrap();

        let del = DeletePath {
            root: root.clone(),
            cache: test_cache(),
            texts: test_texts(),
        };
        assert!(del
            .call(json!({"path": ".", "recursive": true}), &ctx())
            .await
            .is_err());
        assert!(del
            .call(json!({"path": ".git", "recursive": true}), &ctx())
            .await
            .is_err());
        let err = del
            .call(json!({"path": "../outside.txt"}), &ctx())
            .await
            .unwrap_err();
        assert!(matches!(err, Error::PathEscape(_)));
        assert!(root.join(".git/HEAD").exists());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn delete_path_never_follows_symlinks_into_targets() {
        use std::os::unix::fs::symlink;
        let root = tmp_root("delete-symlink");
        let outside = tmp_root("delete-symlink-outside");
        std::fs::write(outside.join("secret.txt"), "DO_NOT_DELETE").unwrap();
        std::fs::create_dir_all(root.join("real_dir")).unwrap();
        std::fs::write(root.join("real_dir/keep.txt"), "KEEP").unwrap();

        // 1) Symlink to outside target is blocked by ensure_within_root
        symlink(&outside, root.join("ext_dir")).unwrap();
        // 2) Symlink to inside dir: deleting it unlinks ONLY the symlink, leaving real_dir intact
        symlink(root.join("real_dir"), root.join("link_to_real")).unwrap();
        // 3) Symlink inside a recursively deleted directory pointing outside: unlinks link only
        std::fs::create_dir_all(root.join("bundle")).unwrap();
        std::fs::write(root.join("bundle/local.txt"), "local").unwrap();
        symlink(&outside, root.join("bundle/ext_link")).unwrap();

        let del = DeletePath {
            root: root.clone(),
            cache: test_cache(),
            texts: test_texts(),
        };

        let err = del
            .call(json!({"path": "ext_dir", "recursive": true}), &ctx())
            .await
            .unwrap_err();
        assert!(matches!(err, Error::PathEscape(_)), "got: {err:?}");
        assert!(outside.join("secret.txt").exists());

        del.call(json!({"path": "link_to_real", "recursive": true}), &ctx())
            .await
            .unwrap();
        assert!(std::fs::symlink_metadata(root.join("link_to_real")).is_err());
        assert_eq!(
            std::fs::read_to_string(root.join("real_dir/keep.txt")).unwrap(),
            "KEEP"
        );

        del.call(json!({"path": "bundle", "recursive": true}), &ctx())
            .await
            .unwrap();
        assert!(!root.join("bundle").exists());
        assert_eq!(
            std::fs::read_to_string(outside.join("secret.txt")).unwrap(),
            "DO_NOT_DELETE"
        );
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
            "delete_path",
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

    #[tokio::test]
    async fn moved_file_registers_baseline_for_followup_write_protection() {
        let root = tmp_root("move-baseline");
        std::fs::write(root.join("old.txt"), "原始内容").unwrap();
        let cache = test_cache();
        let mv = MovePath {
            root: root.clone(),
            cache: cache.clone(),
            texts: test_texts(),
        };
        mv.call(json!({"from": "old.txt", "to": "new.txt"}), &ctx())
            .await
            .unwrap();

        let write = crate::fs_basic::WriteFile {
            root: root.clone(),
            cache: cache.clone(),
            texts: test_texts(),
        };
        // The moved destination has a registered baseline matching disk.
        write
            .call(json!({"path": "new.txt", "content": "原始内容"}), &ctx())
            .await
            .unwrap();
        // External tamper must be caught by drift protection.
        std::fs::write(root.join("new.txt"), "tampered\n").unwrap();
        let err = write
            .call(json!({"path": "new.txt", "content": "x"}), &ctx())
            .await
            .unwrap_err();
        match err {
            Error::Tool { message, .. } => {
                assert!(message.contains("changed on disk"), "got: {message}");
            }
            other => panic!("expected a tool error, got {other:?}"),
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn symlink_escape_is_blocked_in_search_find_and_copy() {
        use std::os::unix::fs::symlink;
        let root = tmp_root("symlink-escape");
        let outside = tmp_root("symlink-escape-outside");
        std::fs::write(outside.join("secret.txt"), "TOP_SECRET_NEEDLE\n").unwrap();

        std::fs::create_dir_all(root.join("sub")).unwrap();
        std::fs::write(root.join("sub/inside.txt"), "INSIDE_OK\n").unwrap();
        symlink(&outside, root.join("ext_dir")).unwrap();
        symlink(outside.join("secret.txt"), root.join("ext_file.txt")).unwrap();
        symlink(outside.join("secret.txt"), root.join("sub/nested_link.txt")).unwrap();

        let search = SearchFiles {
            root: root.clone(),
            texts: test_texts(),
        };
        // Directory search skips symlinks and never leaks outside content.
        let secret_out = text_of(
            search
                .call(json!({"pattern": "TOP_SECRET_NEEDLE"}), &ctx())
                .await
                .unwrap(),
        );
        assert_eq!(secret_out, "No matches found");
        let ok_out = text_of(
            search
                .call(json!({"pattern": "INSIDE_OK"}), &ctx())
                .await
                .unwrap(),
        );
        assert_eq!(ok_out, "sub/inside.txt:1: INSIDE_OK");
        // Direct symlink path targeting outside root is rejected with PathEscape.
        let err = search
            .call(
                json!({"pattern": "TOP_SECRET", "path": "ext_file.txt"}),
                &ctx(),
            )
            .await
            .unwrap_err();
        assert!(matches!(err, Error::PathEscape(_)), "got: {err:?}");
        let err = search
            .call(json!({"pattern": "TOP_SECRET", "path": "ext_dir"}), &ctx())
            .await
            .unwrap_err();
        assert!(matches!(err, Error::PathEscape(_)), "got: {err:?}");

        let find = FindPath {
            root: root.clone(),
            texts: test_texts(),
        };
        let found = text_of(find.call(json!({"pattern": "**/*"}), &ctx()).await.unwrap());
        assert_eq!(found, "sub/inside.txt");

        let copy = CopyPath {
            root: root.clone(),
            cache: test_cache(),
            texts: test_texts(),
        };
        // Recursive directory copy skips symlinks inside the copied subtree.
        copy.call(json!({"from": "sub", "to": "sub_copy"}), &ctx())
            .await
            .unwrap();
        assert!(root.join("sub_copy/inside.txt").is_file());
        assert!(!root.join("sub_copy/nested_link.txt").exists());
        // Direct copy of an escaping symlink is rejected.
        let err = copy
            .call(json!({"from": "ext_file.txt", "to": "stolen.txt"}), &ctx())
            .await
            .unwrap_err();
        assert!(matches!(err, Error::PathEscape(_)), "got: {err:?}");
        assert!(!root.join("stolen.txt").exists());
    }

    #[tokio::test]
    async fn search_files_exits_early_on_large_binary_without_burning_byte_budget() {
        let root = tmp_root("search-binary-early-exit");
        let mut bin = vec![b'A'; 512 * 1024];
        bin[0] = 0;
        bin[1] = 1;
        bin[64 * 1024..64 * 1024 + 13].copy_from_slice(b"TARGET_NEEDLE");
        let bin_path = root.join("a_binary.bin");
        std::fs::write(&bin_path, &bin).unwrap();
        std::fs::write(root.join("z_text.txt"), "TARGET_NEEDLE\n").unwrap();

        let mut scan = Scan::default();
        let res =
            read_search_file(&bin_path, &CancellationToken::new(), &mut scan, "cancelled").unwrap();
        assert!(res.is_none());
        assert!(
            scan.bytes <= SEARCH_READ_CHUNK_BYTES,
            "binary file should bail out on first chunk, read {} bytes",
            scan.bytes
        );

        let search = SearchFiles {
            root,
            texts: test_texts(),
        };
        let out = text_of(
            search
                .call(json!({"pattern": "TARGET_NEEDLE"}), &ctx())
                .await
                .unwrap(),
        );
        assert_eq!(out, "z_text.txt:1: TARGET_NEEDLE");
    }

    #[ignore = "manual perf benchmark; run with cargo test -p astra-tools bench_search_files_mixed_tree -- --ignored --nocapture"]
    #[tokio::test]
    async fn bench_search_files_mixed_tree() {
        let root = tmp_root("bench-search-mixed");
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::create_dir_all(root.join("assets")).unwrap();

        let text_body = "fn sample_line() { let x = 42; }\n".repeat(250);
        for i in 0..200 {
            let body = if i == 199 {
                format!("{text_body}BENCH_NEEDLE_MARKER\n")
            } else {
                text_body.clone()
            };
            std::fs::write(root.join(format!("src/mod_{i:03}.rs")), body).unwrap();
        }
        let mut bin_body = vec![0x7fu8; 512 * 1024];
        bin_body[0] = 0;
        for i in 0..50 {
            std::fs::write(root.join(format!("assets/blob_{i:02}.bin")), &bin_body).unwrap();
        }

        let search = SearchFiles {
            root: root.clone(),
            texts: test_texts(),
        };
        let start = std::time::Instant::now();
        for _ in 0..5 {
            let out = text_of(
                search
                    .call(json!({"pattern": "BENCH_NEEDLE_MARKER"}), &ctx())
                    .await
                    .unwrap(),
            );
            assert!(out.contains("src/mod_199.rs"), "got: {out}");
        }
        let elapsed = start.elapsed();
        eprintln!(
            "[bench_search_files_mixed_tree] 5 runs over 200 text + 50x512KB binary files: {:?} ({:?}/run)",
            elapsed,
            elapsed / 5
        );
        let _ = std::fs::remove_dir_all(&root);
    }
}
