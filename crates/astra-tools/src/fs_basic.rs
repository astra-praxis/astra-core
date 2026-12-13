//! Basic file tools: list_files / read_file / write_file.
//!
//! Migrated from src-tauri/src/agent.rs (tools belong to the runtime layer,
//! consistent with Zed keeping its tools inside the agent crate). Path
//! validation goes through `ensure_within_root` (canonicalize + symlink
//! escape interception).

use crate::change_tracking::ChangeKind;
use crate::file_state::{atomic_write, identity_key, FileStateCache, StateCheck};
use crate::manifest::{ToolCategory, ToolRisk};
use crate::tool::{AgentTool, Artifact, ArtifactKind, ToolContext, ToolOutput};
use astra_error::{Error, Result};
use astra_permission::{ensure_within_root, SharedTextPack};
use async_trait::async_trait;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::Arc;

// ===== list_files =====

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
        "List files and subdirectories of a directory inside the project"
    }
    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "Directory path relative to the project root; \".\" means the root directory" }
            },
            "required": ["path"]
        })
    }
    async fn call(&self, args: Value, _ctx: &ToolContext) -> Result<ToolOutput> {
        let path = args.get("path").and_then(|v| v.as_str()).unwrap_or(".");
        let full = ensure_within_root(&self.root, &PathBuf::from(path))?;
        let mut entries: Vec<String> = Vec::new();
        let mut rd = tokio::fs::read_dir(self.root.join(&full))
            .await
            .map_err(|e| Error::tool("list_files", e.to_string()))?;
        while let Some(e) = rd
            .next_entry()
            .await
            .map_err(|e| Error::tool("list_files", e.to_string()))?
        {
            let kind = if e.path().is_dir() { "dir" } else { "file" };
            entries.push(format!("{} {kind}", e.file_name().to_string_lossy()));
        }
        entries.sort();
        Ok(ToolOutput::from(if entries.is_empty() {
            self.texts.fs_empty_directory()
        } else {
            entries.join("\n")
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
                "path": { "type": "string", "description": "Path relative to the project root" },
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
        let full = ensure_within_root(&self.root, &PathBuf::from(path))?;
        let target = self.root.join(&full);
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
        let mode = args.get("mode").and_then(|v| v.as_str()).unwrap_or("text");
        if mode == "outline" {
            if args.get("offset").is_some() || args.get("limit").is_some() {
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

        // 1-indexed inclusive-range semantics aligned with Zed: offset clamped
        // to >= 1, limit at least 1 line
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
                "path": { "type": "string", "description": "Path relative to the project root" },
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
        let full = ensure_within_root(&self.root, &PathBuf::from(path))?;
        let target = self.root.join(&full);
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
