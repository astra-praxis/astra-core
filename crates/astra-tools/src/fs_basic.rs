//! Basic file tools: list_files / read_file / write_file.
//!
//! Migrated from src-tauri/src/agent.rs (tools belong to the runtime layer,
//! consistent with Zed keeping its tools inside the agent crate). Path
//! validation goes through `ensure_within_root` (canonicalize + symlink
//! escape interception).

use crate::change_tracking::ChangeKind;
use crate::file_state::{
    atomic_write, identity_key, FileStateCache, StateCheck, MAX_TEXT_FILE_BYTES,
};
use crate::manifest::{ToolCategory, ToolRisk};
use crate::tool::{AgentTool, Artifact, ArtifactKind, ToolContext, ToolOutput};
use astra_error::{Error, Result};
use astra_permission::{ensure_within_root, SharedTextPack};
use async_trait::async_trait;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::Arc;

// ===== list_files =====

/// Cap on entries returned by one listing: large project roots (hundreds of
/// hidden config files / generated dirs) would otherwise flood the context.
const LIST_FILES_MAX_ENTRIES: usize = 200;
/// Upper bound on raw directory entries scanned before sorting so an enormous
/// directory cannot exhaust memory.
const LIST_FILES_SCAN_CAP: usize = 10_000;

fn format_byte_size(bytes: u64) -> String {
    if bytes < 1024 {
        format!("{bytes} B")
    } else if bytes < 1024 * 1024 {
        format!("{:.1} KB", bytes as f64 / 1024.0)
    } else if bytes < 1024 * 1024 * 1024 {
        format!("{:.1} MB", bytes as f64 / (1024.0 * 1024.0))
    } else {
        format!("{:.1} GB", bytes as f64 / (1024.0 * 1024.0 * 1024.0))
    }
}

pub(crate) struct ListFiles {
    root: PathBuf,
    texts: SharedTextPack,
}

#[async_trait]
impl AgentTool for ListFiles {
    fn name(&self) -> &str {
        "list_files"
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Filesystem
    }

    fn risk(&self) -> ToolRisk {
        ToolRisk::Low
    }
    fn description(&self) -> &str {
        "List files and subdirectories of a directory inside the project (sorted by name, with file sizes)"
    }
    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "Directory path relative to the project root; \".\" means the root directory; always use '/' separators (a raw backslash corrupts the JSON argument)" }
            },
            "required": ["path"]
        })
    }
    async fn call(&self, args: Value, _ctx: &ToolContext) -> Result<ToolOutput> {
        let path = args.get("path").and_then(|v| v.as_str()).unwrap_or(".");
        // `ensure_within_root` already returns the root-joined path; joining
        // it onto `self.root` again double-prefixes relative roots and is
        // wrong for drive/UNC paths.
        let dir = crate::path_input::path_arg("list_files", "path", path, &self.texts)?;
        let full = ensure_within_root(&self.root, &dir)?;
        let mut raw_entries: Vec<(String, String)> = Vec::new();
        let mut scan_capped = false;
        let mut rd = tokio::fs::read_dir(&full)
            .await
            .map_err(|e| Error::tool("list_files", e.to_string()))?;
        while let Some(e) = rd
            .next_entry()
            .await
            .map_err(|e| Error::tool("list_files", e.to_string()))?
        {
            if raw_entries.len() >= LIST_FILES_SCAN_CAP {
                scan_capped = true;
                break;
            }
            // `file_type()` does not follow symlinks, so a broken or escaping
            // link is reported as `symlink` instead of looking like a `file`
            // (the model would then waste a turn on a read_file that fails).
            let ft = e
                .file_type()
                .await
                .map_err(|e| Error::tool("list_files", e.to_string()))?;
            let name = e.file_name().to_string_lossy().into_owned();
            let rendered = if ft.is_dir() {
                format!("{name} dir")
            } else if ft.is_symlink() {
                format!("{name} symlink")
            } else {
                match e.metadata().await {
                    Ok(meta) => format!("{name} file ({})", format_byte_size(meta.len())),
                    Err(_) => format!("{name} file"),
                }
            };
            raw_entries.push((name, rendered));
        }
        // Sort deterministically BEFORE truncating so large directories always
        // return the same lexicographical prefix instead of OS read_dir order.
        raw_entries.sort_by(|a, b| a.0.cmp(&b.0));
        let total = raw_entries.len();
        let truncated = total > LIST_FILES_MAX_ENTRIES || scan_capped;
        let entries: Vec<String> = raw_entries
            .into_iter()
            .take(LIST_FILES_MAX_ENTRIES)
            .map(|(_, rendered)| rendered)
            .collect();
        Ok(ToolOutput::from(if entries.is_empty() {
            self.texts.fs_empty_directory()
        } else {
            let mut out = entries.join("\n");
            if truncated {
                let total_label = if scan_capped {
                    format!("{total}+")
                } else {
                    total.to_string()
                };
                out.push_str(&format!(
                    "\n… more entries omitted (showing the first {LIST_FILES_MAX_ENTRIES} of {total_label}, sorted by name); list a subdirectory or use find_path/search_files to narrow the view"
                ));
            }
            out
        }))
    }
}

// ===== read_file =====

pub(crate) struct ReadFile {
    pub(crate) root: PathBuf,
    pub(crate) cache: Arc<FileStateCache>,
    pub(crate) texts: SharedTextPack,
}

/// Default maximum number of lines returned by read_file per call; large
/// files (e.g. markdown converted by pandoc) must be read in chunks.
const READ_FILE_DEFAULT_LIMIT: usize = 2000;

/// Hard size ceiling for full-file reads: anything larger must be read by
/// line range (streamed), so a multi-hundred-MB log/build artifact can never
/// OOM a small daemon host via `read_to_string`.
pub(crate) use crate::file_state::MAX_TEXT_FILE_BYTES as READ_FILE_MAX_BYTES;

/// Per-line storage cap on the streamed (large-file) read path: a single
/// multi-MB minified line is clipped instead of being buffered whole.
const READ_STREAM_LINE_CAP: usize = 16 * 1024;

/// cat -n style line numbers: right-aligned 6 characters + tab (matches the
/// output format of Zed's read_file; the model is familiar with this format
/// and can refer to a specific line by number later).
fn format_with_line_numbers(lines: &[&str], start_line: usize) -> String {
    use std::fmt::Write as _;
    let mut out = String::new();
    for (i, line) in lines.iter().enumerate() {
        let _ = write!(out, "{:>6}\t{}", start_line + i, line);
    }
    out
}

/// Stream lines `offset..offset+limit` (1-based) from a large file without
/// loading it whole. Each stored line is clipped to [`READ_STREAM_LINE_CAP`]
/// bytes (marker appended), so even a single multi-GB line cannot exhaust
/// memory. Line strings keep their trailing newline (same shape as
/// `split_inclusive` on the normal path).
async fn read_large_range(
    target: &Path,
    offset: usize,
    limit: usize,
) -> std::io::Result<Vec<String>> {
    use tokio::io::BufReader;
    let file = tokio::fs::File::open(target).await?;
    let mut reader = BufReader::new(file);
    let mut buf: Vec<u8> = Vec::new();
    // Skip lines before offset without retaining them.
    for _ in 1..offset {
        buf.clear();
        if read_line_capped(&mut reader, &mut buf, 0).await? == 0 {
            return Ok(Vec::new());
        }
    }
    let mut lines: Vec<String> = Vec::with_capacity(limit.min(4096));
    for _ in 0..limit {
        buf.clear();
        let consumed = read_line_capped(&mut reader, &mut buf, READ_STREAM_LINE_CAP).await?;
        if consumed == 0 {
            break;
        }
        let mut line = String::from_utf8_lossy(&buf).into_owned();
        if consumed > READ_STREAM_LINE_CAP {
            line.push_str("…\n");
        }
        lines.push(line);
    }
    Ok(lines)
}

/// Consume one line (through `\n` or EOF) from `reader`, storing at most `cap`
/// bytes of it in `buf` (`cap == 0` discards the line). Returns bytes consumed
/// (0 at EOF).
async fn read_line_capped<R: tokio::io::AsyncBufRead + Unpin>(
    reader: &mut R,
    buf: &mut Vec<u8>,
    cap: usize,
) -> std::io::Result<usize> {
    use tokio::io::AsyncBufReadExt as _;
    let mut total = 0usize;
    loop {
        let available = reader.fill_buf().await?;
        if available.is_empty() {
            return Ok(total);
        }
        let (chunk_len, done) = match available.iter().position(|&b| b == b'\n') {
            Some(pos) => (pos + 1, true),
            None => (available.len(), false),
        };
        if buf.len() < cap {
            let take = chunk_len.min(cap - buf.len());
            buf.extend_from_slice(&available[..take]);
        }
        reader.consume(chunk_len);
        total += chunk_len;
        if done {
            return Ok(total);
        }
    }
}

#[async_trait]
impl AgentTool for ReadFile {
    fn name(&self) -> &str {
        "read_file"
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Filesystem
    }

    fn risk(&self) -> ToolRisk {
        ToolRisk::Low
    }
    fn description(&self) -> &str {
        "Read PNG/JPEG/WebP images inside the project (requires a vision model; offset/limit not accepted), or text files with line numbers. For large text, read in chunks with offset/limit: \
         read fully first; if the result reports truncation, continue with the returned offset to read the next chunk. \
         Use mode=\"outline\" to get a symbol index (imports/classes/functions with line ranges, Tree-sitter based) \
         and locate the target before reading a specific range"
    }
    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "Path relative to the project root; always use '/' separators (a raw backslash corrupts the JSON argument)" },
                "offset": { "type": "integer", "description": "Starting line number (1-based), default 1" },
                "limit": { "type": "integer", "description": "Maximum number of lines to read this call, default 2000" },
                "mode": { "type": "string", "enum": ["text", "outline"], "description": "\"outline\" returns a low-token symbol index (signatures + line ranges) instead of content; offset/limit not accepted in outline mode. Supported: js/jsx/mjs/cjs/ts/tsx/mts/cts/rs/py/pyi/go/java/c/h/cpp/cc/cxx/hpp/hh/hxx/cs/md/markdown" }
            },
            "required": ["path"]
        })
    }
    async fn call(&self, args: Value, _ctx: &ToolContext) -> Result<ToolOutput> {
        let path = args
            .get("path")
            .and_then(|v| v.as_str())
            .ok_or_else(|| Error::tool("read_file", self.texts.fs_missing_arg("path")))?;
        let full = ensure_within_root(
            &self.root,
            &crate::path_input::path_arg("read_file", "path", path, &self.texts)?,
        )?;
        // `full` is already root-joined (see list_files).
        let target = full.clone();
        if let Some(image) = crate::image_read::read_image(
            &target,
            args.get("offset").is_some() || args.get("limit").is_some(),
        )
        .await?
        {
            let summary = format!("image/png: {}x{}", image.width(), image.height());
            let artifact = Artifact::new(ArtifactKind::Image, full.to_string_lossy())
                .with_metadata(json!({
                    "mode": "read", "normalized_mime": "image/png",
                    "width": image.width(), "height": image.height(),
                    "encoded_bytes": image.encoded_len()
                }));
            let mut output = ToolOutput::with_image(summary, image);
            output.artifacts.push(artifact);
            return Ok(output);
        }
        // Parse the range/mode up front: the oversized-file path needs them
        // before reading anything.
        let mode = args.get("mode").and_then(|v| v.as_str()).unwrap_or("text");
        let offset = args
            .get("offset")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(1)
            .max(1);
        let limit = args
            .get("limit")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
            .unwrap_or(READ_FILE_DEFAULT_LIMIT)
            .max(1);
        let has_range = args.get("offset").is_some() || args.get("limit").is_some();

        // Size gate: oversized files are never read whole (a 500MB log or
        // build artifact would take down a small daemon host with OOM).
        // They are readable only by explicit line range, streamed.
        let meta = tokio::fs::metadata(&target)
            .await
            .map_err(|e| Error::tool("read_file", e.to_string()))?;
        if meta.len() > READ_FILE_MAX_BYTES {
            if mode == "outline" {
                return Err(Error::tool(
                    "read_file",
                    format!(
                        "file is too large for outline mode ({} MB > {} MB limit); use search_files to locate code",
                        meta.len() / 1024 / 1024,
                        READ_FILE_MAX_BYTES / 1024 / 1024
                    ),
                ));
            }
            if mode != "text" {
                return Err(Error::tool(
                    "read_file",
                    "mode must be \"text\" or \"outline\"",
                ));
            }
            if !has_range {
                return Err(Error::tool(
                    "read_file",
                    format!(
                        "file is too large to read in full ({} bytes > {READ_FILE_MAX_BYTES} limit); \
                         pass offset and/or limit to read a line range, or use search_files/find_path to locate content",
                        meta.len()
                    ),
                ));
            }
            let sampled = read_large_range(&target, offset, limit)
                .await
                .map_err(|e| Error::tool("read_file", e.to_string()))?;
            let refs: Vec<&str> = sampled.iter().map(String::as_str).collect();
            let mut out = format_with_line_numbers(&refs, offset);
            out.push_str(&format!(
                "\n… (large file: {} MB > {} MB limit; showing lines {}-{} only; read another range with offset/limit; no edit/write baseline registered)",
                meta.len() / 1024 / 1024,
                READ_FILE_MAX_BYTES / 1024 / 1024,
                offset,
                offset + sampled.len().saturating_sub(1)
            ));
            return Ok(ToolOutput::from(out));
        }

        let content = tokio::fs::read_to_string(&target)
            .await
            .map_err(|e| Error::tool("read_file", e.to_string()))?;
        // Register the content baseline so edit_file / write_file can detect
        // external modifications that happen after this read. The key is the
        // filesystem identity, not the spelled path, so alias paths share one
        // baseline.
        let key = identity_key(&target)
            .await
            .map_err(|e| Error::tool("read_file", e.to_string()))?;
        self.cache.record(&key, content.as_bytes());

        // Outline mode shares the same path validation, read and baseline
        // chain above; it only replaces the formatting step (low-token
        // symbol index instead of content).
        if mode == "outline" {
            if has_range {
                return Err(Error::tool(
                    "read_file",
                    "outline mode does not accept offset/limit",
                ));
            }
            return crate::fs_outline::render(&full.to_string_lossy(), &content)
                .map(ToolOutput::from)
                .map_err(|e| Error::tool("read_file", e));
        }
        if mode != "text" {
            return Err(Error::tool(
                "read_file",
                "mode must be \"text\" or \"outline\"",
            ));
        }

        // split_inclusive keeps each line's trailing newline (including the
        // last line) so joining doesn't lose formatting
        let lines: Vec<&str> = content.split_inclusive('\n').collect();
        let total = lines.len();
        let start_idx = (offset - 1).min(total);
        let end_idx = (start_idx + limit).min(total);

        let mut out = format_with_line_numbers(&lines[start_idx..end_idx], start_idx + 1);
        if end_idx < total {
            out.push_str(&format!(
                "\n{}",
                self.texts
                    .fs_read_truncated(total, start_idx + 1, end_idx, end_idx + 1)
            ));
        }
        Ok(ToolOutput::from(out))
    }
}

// ===== write_file =====

pub(crate) struct WriteFile {
    pub(crate) root: PathBuf,
    pub(crate) cache: Arc<FileStateCache>,
    pub(crate) texts: SharedTextPack,
}

#[async_trait]
impl AgentTool for WriteFile {
    fn name(&self) -> &str {
        "write_file"
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Filesystem
    }

    fn risk(&self) -> ToolRisk {
        ToolRisk::Medium
    }
    fn description(&self) -> &str {
        "Write a text file (path relative to the project root; missing parent directories are created automatically). \
         Overwriting an existing file requires a prior read_file of that path (content baseline); \
         files written earlier in this session can be written again without re-reading"
    }
    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "Path relative to the project root; always use '/' separators (a raw backslash corrupts the JSON argument)" },
                "content": { "type": "string", "description": "Full file content (overwrites the whole file)" }
            },
            "required": ["path", "content"]
        })
    }
    async fn call(&self, args: Value, ctx: &ToolContext) -> Result<ToolOutput> {
        let path = args
            .get("path")
            .and_then(|v| v.as_str())
            .ok_or_else(|| Error::tool("write_file", self.texts.fs_missing_arg("path")))?;
        let content = args
            .get("content")
            .and_then(|v| v.as_str())
            .ok_or_else(|| Error::tool("write_file", self.texts.fs_missing_arg("content")))?;
        // `ensure_within_root` already returns the root-joined path.
        let target = ensure_within_root(
            &self.root,
            &crate::path_input::path_arg("write_file", "path", path, &self.texts)?,
        )?;
        // Lock/baseline key is the filesystem identity so the same file reached
        // through different spellings (`..`, symlink dirs, case) shares state.
        let key = identity_key(&target)
            .await
            .map_err(|e| Error::tool("write_file", e.to_string()))?;

        // Serialize validate → write for this path so concurrent tool calls
        // cannot interleave their read-modify-write cycles.
        let _guard = self.cache.lock_path(&key).await;
        let mode = if target.exists() {
            "overwrite"
        } else {
            "create"
        };
        let mut previous: Option<Vec<u8>> = None;
        if mode == "overwrite" {
            // Overwriting an existing file requires a baseline from a prior
            // read (or a prior write by this session); never clobber blind.
            if !self.cache.is_registered(&key) {
                return Err(Error::tool(
                    "write_file",
                    self.texts.fs_write_needs_baseline(path),
                ));
            }
            // Never buffer an oversized target just to verify its baseline
            // (the file may have grown externally after a small baseline).
            let len = tokio::fs::metadata(&target)
                .await
                .map_err(|e| Error::tool("write_file", e.to_string()))?
                .len();
            if len > MAX_TEXT_FILE_BYTES {
                return Err(Error::tool(
                    "write_file",
                    format!(
                        "file is too large to overwrite safely ({} MB > {} MB limit)",
                        len / 1024 / 1024,
                        MAX_TEXT_FILE_BYTES / 1024 / 1024
                    ),
                ));
            }
            let disk = tokio::fs::read(&target)
                .await
                .map_err(|e| Error::tool("write_file", e.to_string()))?;
            if self.cache.check(&key, &disk) == StateCheck::Drift {
                return Err(Error::tool(
                    "write_file",
                    self.texts.fs_stale_file("write_file"),
                ));
            }
            previous = Some(disk);
        }
        if let Some(parent) = target.parent() {
            tokio::fs::create_dir_all(parent)
                .await
                .map_err(|e| Error::tool("write_file", e.to_string()))?;
        }
        atomic_write(&target, content.as_bytes())
            .await
            .map_err(|e| Error::tool("write_file", e.to_string()))?;
        // Advance the baseline only after the write actually succeeded.
        self.cache.record(&key, content.as_bytes());
        // ChangeSet record: also only after success. Overwrite captured the
        // previous disk content above; creation has no before-state.
        let before_text = previous
            .as_deref()
            .map(|b| String::from_utf8_lossy(b).into_owned());
        self.cache.track_change(
            ctx.run_id.as_deref(),
            path,
            if mode == "overwrite" {
                ChangeKind::Modified
            } else {
                ChangeKind::Created
            },
            "write_file",
            before_text.as_deref(),
            Some(content),
            None,
        );
        Ok(ToolOutput::with_artifacts(
            self.texts.fs_wrote(path, content.len()),
            vec![Artifact::new(ArtifactKind::FileChange, path.to_string())
                .with_metadata(json!({ "mode": mode, "bytes": content.len() }))],
        ))
    }
}

/// Register the basic file tools (requires a project root). Each call creates
/// its own file-state cache; use [`register_with_cache`] to share one cache
/// with `fs_tools::register` so read/edit/write see the same baselines.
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
    reg.register(ListFiles {
        root: root.to_path_buf(),
        texts: texts.clone(),
    })
    .register(ReadFile {
        root: root.to_path_buf(),
        cache: cache.clone(),
        texts: texts.clone(),
    })
    .register(WriteFile {
        root: root.to_path_buf(),
        cache,
        texts,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp_root(tag: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("astra-tools-fsbasic-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn ctx() -> ToolContext {
        ToolContext {
            project_root: None,
            bridge: std::sync::Arc::new(astra_permission::AutoBridge(
                astra_permission::Decision::Allow,
            )),
            cancelled: tokio_util::sync::CancellationToken::new(),

            deadline: None,
            run_id: None,
            tool_call_id: None,
        }
    }

    fn test_cache() -> Arc<FileStateCache> {
        Arc::new(FileStateCache::default())
    }

    fn test_texts() -> SharedTextPack {
        Arc::new(astra_permission::TextPack::default())
    }

    #[test]
    fn line_numbers_are_aligned() {
        let out = format_with_line_numbers(&["a\n", "b\n"], 9);
        assert_eq!(out, "     9\ta\n    10\tb\n");
    }

    #[tokio::test]
    async fn read_file_rejects_control_character_path() {
        let root = tmp_root("read-ctrl");
        let tool = ReadFile {
            root,
            cache: test_cache(),
            texts: test_texts(),
        };
        // What the model's JSON parser leaves after an unescaped `big\tname.txt`.
        let err = tool
            .call(json!({"path": "big\u{0009}ame.txt"}), &ctx())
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
    async fn write_file_rejects_control_character_path() {
        let root = tmp_root("write-ctrl");
        let tool = WriteFile {
            root,
            cache: test_cache(),
            texts: test_texts(),
        };
        let err = tool
            .call(json!({"path": "out\u{000A}ut.md", "content": "x"}), &ctx())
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
    async fn read_file_offset_limit_and_truncation_hint() {
        let root = tmp_root("read");
        let content: String = (1..=30).map(|i| format!("line{i}\n")).collect();
        std::fs::write(root.join("big.txt"), &content).unwrap();

        let tool = ReadFile {
            root: root.clone(),
            cache: test_cache(),
            texts: test_texts(),
        };
        let out = tool
            .call(json!({"path": "big.txt", "offset": 25, "limit": 3}), &ctx())
            .await
            .unwrap();
        assert!(out.content.contains("line25"));
        assert!(out.content.contains("line27"));
        assert!(!out.content.contains("line28"));
        assert!(out.content.contains("truncated"));
        assert!(out.content.contains("offset=28"));

        // Default limit: only truncates beyond 2000 lines
        let small: String = (1..=10).map(|i| format!("l{i}\n")).collect();
        std::fs::write(root.join("small.txt"), &small).unwrap();
        let out = tool
            .call(json!({"path": "small.txt"}), &ctx())
            .await
            .unwrap();
        assert!(!out.content.contains("truncated"));
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[tokio::test]
    async fn read_file_rejects_unranged_overflow_and_streams_ranged_reads() {
        let root = tmp_root("read-large");
        // Just over the 16 MB ceiling: a model asking to read it whole must be
        // refused (previously read_to_string buffered the entire file).
        let line = "0123456789abcdef0123456789abcdef\n"; // 33 bytes
        let count = (READ_FILE_MAX_BYTES as usize) / line.len() + 100;
        let mut content = String::with_capacity(count * line.len());
        for i in 0..count {
            content.push_str(&format!("{i:04}"));
            content.push_str(&line[4..]);
        }
        std::fs::write(root.join("huge.log"), &content).unwrap();
        let cache = test_cache();
        let tool = ReadFile {
            root: root.clone(),
            cache: cache.clone(),
            texts: test_texts(),
        };

        let err = tool
            .call(json!({"path": "huge.log"}), &ctx())
            .await
            .unwrap_err();
        assert!(err.to_string().contains("too large"), "{err}");

        // With a line range, the streamed path returns just those lines and
        // does not register an edit/write baseline for the huge file.
        let out = tool
            .call(
                json!({"path": "huge.log", "offset": 500, "limit": 3}),
                &ctx(),
            )
            .await
            .unwrap();
        assert!(out.content.contains("0499"), "{}", out.content);
        assert!(out.content.contains("0501"), "{}", out.content);
        assert!(!out.content.contains("0502"), "limit respected");
        assert!(out.content.contains("large file"), "{}", out.content);
        let key = identity_key(&root.join("huge.log")).await.unwrap();
        assert!(!cache.is_registered(&key), "no baseline for huge file");
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn list_files_reports_symlinks_as_symlink() {
        let root = tmp_root("list-link");
        std::fs::write(root.join("real.txt"), "x").unwrap();
        std::os::unix::fs::symlink("missing-target", root.join("broken")).unwrap();
        std::os::unix::fs::symlink("real.txt", root.join("alias")).unwrap();
        let tool = ListFiles {
            root: root.clone(),
            texts: test_texts(),
        };
        let out = tool.call(json!({"path": "."}), &ctx()).await.unwrap();
        assert!(out.content.contains("real.txt file"), "{}", out.content);
        assert!(out.content.contains("broken symlink"), "{}", out.content);
        assert!(out.content.contains("alias symlink"), "{}", out.content);
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[tokio::test]
    async fn read_file_outline_mode_lists_symbols_and_rejects_line_args() {
        let root = tmp_root("outline");
        let js = "import { x } from './x';\n\nclass Scene {\n  init() {\n    return 1;\n  }\n}\n\nexport default Scene;\n";
        std::fs::write(root.join("scene.js"), js).unwrap();
        std::fs::write(root.join("notes.xyz"), "hello").unwrap();

        let tool = ReadFile {
            root: root.clone(),
            cache: test_cache(),
            texts: test_texts(),
        };
        let out = tool
            .call(json!({"path": "scene.js", "mode": "outline"}), &ctx())
            .await
            .unwrap();
        assert!(out.content.contains("outline: scene.js"), "{}", out.content);
        assert!(out.content.contains("class Scene"), "{}", out.content);
        assert!(out.content.contains("init()"), "{}", out.content);
        assert!(
            out.content.contains("export default Scene"),
            "{}",
            out.content
        );
        // Content is not leaked into the outline.
        assert!(!out.content.contains("return 1"), "{}", out.content);

        // offset/limit are meaningless with outline and rejected.
        let err = tool
            .call(
                json!({"path": "scene.js", "mode": "outline", "offset": 2}),
                &ctx(),
            )
            .await
            .unwrap_err();
        assert!(
            err.to_string()
                .contains("outline mode does not accept offset/limit"),
            "{err}"
        );

        // Unsupported extension errors instead of faking an outline.
        let err = tool
            .call(json!({"path": "notes.xyz", "mode": "outline"}), &ctx())
            .await
            .unwrap_err();
        assert!(err.to_string().contains("does not support .xyz"), "{err}");

        // Unknown mode value rejected.
        let err = tool
            .call(json!({"path": "scene.js", "mode": "tree"}), &ctx())
            .await
            .unwrap_err();
        assert!(err.to_string().contains("mode must be"), "{err}");

        std::fs::remove_dir_all(&root).unwrap();
    }

    #[tokio::test]
    async fn read_file_rejects_escape() {
        let root = tmp_root("escape");
        let tool = ReadFile {
            root: root.clone(),
            cache: test_cache(),
            texts: test_texts(),
        };
        let err = tool
            .call(json!({"path": "/etc/passwd"}), &ctx())
            .await
            .unwrap_err();
        assert!(matches!(err, Error::PathEscape(_)));
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[tokio::test]
    async fn write_file_creates_parents_and_artifact() {
        let root = tmp_root("write");
        let tool = WriteFile {
            root: root.clone(),
            cache: test_cache(),
            texts: test_texts(),
        };
        let out = tool
            .call(
                json!({"path": "docs/2026/report.md", "content": "hi"}),
                &ctx(),
            )
            .await
            .unwrap();
        assert_eq!(out.artifacts[0].location, "docs/2026/report.md");
        assert_eq!(out.artifacts[0].kind, ArtifactKind::FileChange);
        assert_eq!(out.artifacts[0].metadata["mode"], "create");
        assert_eq!(out.artifacts[0].metadata["bytes"], 2);
        assert_eq!(
            std::fs::read_to_string(root.join("docs/2026/report.md")).unwrap(),
            "hi"
        );
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[tokio::test]
    async fn list_files_marks_kinds_and_empty() {
        let root = tmp_root("list");
        std::fs::create_dir_all(root.join("src")).unwrap();
        std::fs::write(root.join("a.txt"), "x").unwrap();

        let tool = ListFiles {
            root: root.clone(),
            texts: test_texts(),
        };
        let out = tool.call(json!({"path": "."}), &ctx()).await.unwrap();
        assert!(out.content.contains("src dir"));
        assert!(out.content.contains("a.txt file"));

        let empty = ListFiles {
            root: root.clone(),
            texts: test_texts(),
        };
        let out = empty.call(json!({"path": "src"}), &ctx()).await.unwrap();
        assert_eq!(out.content, "(empty directory)");
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[tokio::test]
    async fn list_files_sorts_before_truncating_and_reports_sizes() {
        let root = tmp_root("list-trunc");
        // Write in reverse order so unsorted read_dir would likely miss f000.txt.
        for i in (0..(LIST_FILES_MAX_ENTRIES + 5)).rev() {
            std::fs::write(root.join(format!("f{i:03}.txt")), "hello").unwrap();
        }
        let tool = ListFiles {
            root: root.clone(),
            texts: test_texts(),
        };
        let out = tool.call(json!({"path": "."}), &ctx()).await.unwrap();
        let lines: Vec<&str> = out.content.lines().collect();
        assert_eq!(lines.len(), LIST_FILES_MAX_ENTRIES + 1);
        assert_eq!(lines[0], "f000.txt file (5 B)");
        assert_eq!(lines[LIST_FILES_MAX_ENTRIES - 1], "f199.txt file (5 B)");
        assert!(
            lines[LIST_FILES_MAX_ENTRIES].contains("more entries omitted")
                && lines[LIST_FILES_MAX_ENTRIES].contains("of 205, sorted by name"),
            "truncation hint missing: {}",
            lines[LIST_FILES_MAX_ENTRIES]
        );
        std::fs::remove_dir_all(&root).unwrap();
    }

    // ----- write_file version-baseline protection (P0 reliability) -----

    #[tokio::test]
    async fn write_file_refuses_unregistered_existing_file() {
        let root = tmp_root("write-baseline");
        std::fs::write(root.join("a.txt"), "external content").unwrap();
        let tool = WriteFile {
            root: root.clone(),
            cache: test_cache(),
            texts: test_texts(),
        };
        let err = tool
            .call(json!({"path": "a.txt", "content": "x"}), &ctx())
            .await
            .unwrap_err();
        match err {
            Error::Tool { message, .. } => {
                assert!(message.contains("read_file"), "got: {message}");
            }
            other => panic!("expected a tool error, got {other:?}"),
        }
        // The external content must be untouched.
        assert_eq!(
            std::fs::read_to_string(root.join("a.txt")).unwrap(),
            "external content"
        );
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[tokio::test]
    async fn write_file_allows_overwrite_after_read_and_rejects_drift() {
        let root = tmp_root("write-drift");
        std::fs::write(root.join("a.txt"), "v1\n").unwrap();
        let cache = test_cache();
        let read = ReadFile {
            root: root.clone(),
            cache: cache.clone(),
            texts: test_texts(),
        };
        read.call(json!({"path": "a.txt"}), &ctx()).await.unwrap();

        // Case 1: file unchanged since the read → overwrite succeeds.
        let tool = WriteFile {
            root: root.clone(),
            cache: cache.clone(),
            texts: test_texts(),
        };
        tool.call(json!({"path": "a.txt", "content": "v2\n"}), &ctx())
            .await
            .unwrap();
        assert_eq!(std::fs::read_to_string(root.join("a.txt")).unwrap(), "v2\n");

        // Case 2: file modified externally after the last known version →
        // the write is rejected and the external change survives.
        std::fs::write(root.join("a.txt"), "externally edited\n").unwrap();
        let err = tool
            .call(json!({"path": "a.txt", "content": "v3\n"}), &ctx())
            .await
            .unwrap_err();
        match err {
            Error::Tool { message, .. } => {
                assert!(message.contains("changed on disk"), "got: {message}");
            }
            other => panic!("expected a tool error, got {other:?}"),
        }
        assert_eq!(
            std::fs::read_to_string(root.join("a.txt")).unwrap(),
            "externally edited\n"
        );
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[tokio::test]
    async fn write_file_sequential_updates_need_no_re_read() {
        // A write registers its own baseline: the model can iterate on a file
        // it just wrote without read_file in between.
        let root = tmp_root("write-seq");
        let tool = WriteFile {
            root: root.clone(),
            cache: test_cache(),
            texts: test_texts(),
        };
        tool.call(json!({"path": "a.txt", "content": "v1"}), &ctx())
            .await
            .unwrap();
        tool.call(json!({"path": "a.txt", "content": "v2"}), &ctx())
            .await
            .unwrap();
        assert_eq!(std::fs::read_to_string(root.join("a.txt")).unwrap(), "v2");
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[tokio::test]
    async fn write_file_alias_path_shares_baseline_with_read() {
        // The same file reached through an absolute path containing `..` must
        // share the baseline registered by read_file: overwrite is allowed
        // (not falsely rejected as unregistered) and drift is still caught.
        let root = tmp_root("write-alias");
        std::fs::create_dir_all(root.join("sub")).unwrap();
        std::fs::write(root.join("a.txt"), "v1\n").unwrap();
        let cache = test_cache();
        let read = ReadFile {
            root: root.clone(),
            cache: cache.clone(),
            texts: test_texts(),
        };
        read.call(json!({"path": "a.txt"}), &ctx()).await.unwrap();

        let alias = root.join("sub").join("..").join("a.txt");
        let tool = WriteFile {
            root: root.clone(),
            cache: cache.clone(),
            texts: test_texts(),
        };
        // Case 1: overwrite through the alias path → allowed, baseline shared.
        tool.call(json!({"path": alias, "content": "v2\n"}), &ctx())
            .await
            .unwrap();
        assert_eq!(std::fs::read_to_string(root.join("a.txt")).unwrap(), "v2\n");

        // Case 2: external drift after the write → still detected through the
        // alias path, the external change survives.
        std::fs::write(root.join("a.txt"), "externally edited\n").unwrap();
        let err = tool
            .call(json!({"path": alias, "content": "v3\n"}), &ctx())
            .await
            .unwrap_err();
        match err {
            Error::Tool { message, .. } => {
                assert!(message.contains("changed on disk"), "got: {message}");
            }
            other => panic!("expected a tool error, got {other:?}"),
        }
        assert_eq!(
            std::fs::read_to_string(root.join("a.txt")).unwrap(),
            "externally edited\n"
        );
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[tokio::test]
    async fn write_file_creates_new_file_through_alias_with_parent_dir() {
        // A missing target resolves its identity from the canonical nearest
        // existing ancestor, so creation still works through `..` spellings.
        let root = tmp_root("write-new-alias");
        std::fs::create_dir_all(root.join("sub")).unwrap();
        let tool = WriteFile {
            root: root.clone(),
            cache: test_cache(),
            texts: test_texts(),
        };
        let alias = root.join("sub").join("..").join("new.txt");
        tool.call(json!({"path": alias, "content": "hello\n"}), &ctx())
            .await
            .unwrap();
        assert_eq!(
            std::fs::read_to_string(root.join("new.txt")).unwrap(),
            "hello\n"
        );
        std::fs::remove_dir_all(&root).unwrap();
    }

    #[tokio::test]
    async fn write_file_failed_write_does_not_advance_baseline() {
        // If the write errors (path escape here), no baseline may be recorded:
        // the file must still count as unregistered afterwards.
        let root = tmp_root("write-fail");
        let cache = test_cache();
        let tool = WriteFile {
            root: root.clone(),
            cache: cache.clone(),
            texts: test_texts(),
        };
        let _ = tool
            .call(json!({"path": "../outside.txt", "content": "x"}), &ctx())
            .await;
        let target = root.join("outside.txt");
        assert!(!cache.is_registered(&target));
        std::fs::remove_dir_all(&root).unwrap();
    }
}
