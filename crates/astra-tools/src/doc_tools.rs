//! pandoc document tools: extract_document / build_docx.
//!
//! No generic exec is exposed: external programs are only surfaced through
//! dedicated tools with fixed arguments (security principle from the
//! build-agent-runtime skill). Timeout 60s; error messages include install
//! hints.

use crate::manifest::{ToolCategory, ToolRisk};
use crate::tool::{AgentTool, Artifact, ArtifactKind, ToolContext, ToolOutput};
use astra_error::{Error, Result};
use astra_permission::ensure_within_root;
use async_trait::async_trait;
use serde_json::{json, Value};
use std::path::{Path, PathBuf};

/// pandoc timeout; large-document conversions take seconds in practice, so
/// 60s is generous
const PANDOC_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(60);

async fn run_pandoc(root: &Path, args: &[&str], tool: &str) -> Result<String> {
    let output = tokio::time::timeout(
        PANDOC_TIMEOUT,
        astra_process::command("pandoc")
            .args(args)
            .current_dir(root)
            .output(),
    )
    .await
    .map_err(|_| Error::tool(tool, "pandoc timed out (60s)"))?
    .map_err(|e| match e {
        astra_process::ProcessError::NotFound { searched, .. } => Error::tool(
            tool,
            format!(
                "pandoc not found; searched {searched}. \
                 Install it with `brew install pandoc` or make it visible on PATH, \
                 then restart the app"
            ),
        ),
        astra_process::ProcessError::Spawn { source, .. } => Error::tool(tool, source.to_string()),
        astra_process::ProcessError::ShellUnavailable { message } => Error::tool(tool, message),
    })?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(Error::tool(tool, format!("pandoc failed: {stderr}")));
    }
    Ok(String::from_utf8_lossy(&output.stdout).to_string())
}

/// extract_document fixed output path: out/converted/<stem>.md (pure fn, for
/// unit tests)
fn converted_md_path(full: &Path) -> String {
    let stem = full
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "document".into());
    format!("out/converted/{stem}.md")
}

/// build_docx default output path: a same-named .docx next to the source
/// file (pure fn, for unit tests)
fn default_docx_output(full: &Path) -> PathBuf {
    let stem = full
        .file_stem()
        .map(|s| s.to_string_lossy().to_string())
        .unwrap_or_else(|| "document".into());
    match full.parent() {
        Some(dir) if !dir.as_os_str().is_empty() => dir.join(format!("{stem}.docx")),
        _ => PathBuf::from(format!("{stem}.docx")),
    }
}

struct ExtractDocument {
    root: PathBuf,
}

#[async_trait]
impl AgentTool for ExtractDocument {
    fn name(&self) -> &str {
        "extract_document"
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Document
    }

    fn risk(&self) -> ToolRisk {
        ToolRisk::Low
    }
    fn description(&self) -> &str {
        "Use pandoc to convert .docx and other documents to Markdown (output is written to the out/converted/ directory). \
         The converted file may be large; read it in chunks with read_file's offset/limit"
    }
    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "Document path relative to the project root, e.g. spec.docx" }
            },
            "required": ["path"]
        })
    }
    async fn call(&self, args: Value, _ctx: &ToolContext) -> Result<ToolOutput> {
        let path = args
            .get("path")
            .and_then(|v| v.as_str())
            .ok_or_else(|| Error::tool("extract_document", "missing path"))?;
        let full = ensure_within_root(&self.root, &PathBuf::from(path))?;
        if full.is_dir() {
            return Err(Error::tool(
                "extract_document",
                "path is a directory, not a file",
            ));
        }

        let out_md = converted_md_path(&full);
        let validated_out_md = ensure_within_root(&self.root, Path::new(&out_md))?;
        let stem = Path::new(&full)
            .file_stem()
            .map(|s| s.to_string_lossy().to_string())
            .unwrap_or_else(|| "document".into());
        let media_dir = ensure_within_root(
            &self.root,
            Path::new(&format!("out/converted/media_{stem}")),
        )?;
        let full_s = full.to_string_lossy().into_owned();
        let out_md_s = validated_out_md.to_string_lossy().into_owned();

        run_pandoc(
            &self.root,
            &[
                &full_s,
                "--wrap=none",
                &format!("--extract-media={}", media_dir.display()),
                "-o",
                &out_md_s,
            ],
            "extract_document",
        )
        .await?;

        let md_meta = tokio::fs::metadata(&validated_out_md)
            .await
            .map_err(|e| Error::tool("extract_document", e.to_string()))?;
        Ok(ToolOutput::with_artifacts(
            format!(
                "Converted to {out_md} ({} KB); read it in chunks with read_file",
                md_meta.len() / 1024
            ),
            vec![Artifact::new(ArtifactKind::Document, out_md)
                .with_metadata(json!({ "format": "markdown", "bytes": md_meta.len() }))],
        ))
    }
}

struct BuildDocx {
    root: PathBuf,
}

#[async_trait]
impl AgentTool for BuildDocx {
    fn name(&self) -> &str {
        "build_docx"
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Document
    }

    fn risk(&self) -> ToolRisk {
        ToolRisk::Medium
    }
    fn description(&self) -> &str {
        "Use pandoc to convert Markdown to a docx file (a write operation, requires user confirmation). \
         By default the output is written as a same-named .docx next to the source file"
    }
    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "path": { "type": "string", "description": "Markdown path relative to the project root" },
                "output": { "type": "string", "description": "Relative path of the output docx, optional; defaults to a same-named .docx" }
            },
            "required": ["path"]
        })
    }
    async fn call(&self, args: Value, _ctx: &ToolContext) -> Result<ToolOutput> {
        let path = args
            .get("path")
            .and_then(|v| v.as_str())
            .ok_or_else(|| Error::tool("build_docx", "missing path"))?;
        let full = ensure_within_root(&self.root, &PathBuf::from(path))?;
        let output = match args.get("output").and_then(|v| v.as_str()) {
            Some(o) => PathBuf::from(o),
            None => default_docx_output(&full),
        };
        let output = ensure_within_root(&self.root, &output)?;

        let full_s = full.to_string_lossy().into_owned();
        let output_s = output.to_string_lossy().into_owned();
        run_pandoc(&self.root, &[&full_s, "-o", &output_s], "build_docx").await?;

        Ok(ToolOutput::with_artifacts(
            format!("Generated {}", output.display()),
            vec![Artifact::new(
                ArtifactKind::Document,
                output.to_string_lossy().into_owned(),
            )
            .with_metadata(json!({ "format": "docx" }))],
        ))
    }
}

/// Register the pandoc document tools (requires a project root)
pub fn register(reg: crate::tool::ToolRegistry, root: &Path) -> crate::tool::ToolRegistry {
    reg.register(ExtractDocument {
        root: root.to_path_buf(),
    })
    .register(BuildDocx {
        root: root.to_path_buf(),
    })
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
                "astra-doc-regression-{}-{nonce}-{id}",
                std::process::id()
            ));
            std::fs::create_dir(&path).unwrap();
            Self(path)
        }

        fn context(&self) -> ToolContext {
            ToolContext {
                project_root: Some(self.0.clone()),
                bridge: std::sync::Arc::new(astra_permission::AutoBridge(
                    astra_events::Decision::Deny,
                )),
                cancelled: tokio_util::sync::CancellationToken::new(),

                deadline: None,
                run_id: None,
                tool_call_id: None,
            }
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[tokio::test]
    async fn build_rejects_unresolved_output_traversal_before_pandoc() {
        let temp = TestDir::new();
        std::fs::write(temp.0.join("source.md"), "# Test").unwrap();
        let tool = BuildDocx {
            root: temp.0.clone(),
        };
        let result = tool
            .call(
                json!({"path": "source.md", "output": "new/../../outside.docx"}),
                &temp.context(),
            )
            .await;
        assert!(matches!(result, Err(Error::PathEscape(_))));
        assert!(!temp.0.join("new").exists());
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn build_checks_default_and_explicit_output_symlinks_before_pandoc() {
        use std::os::unix::fs::symlink;

        for explicit in [false, true] {
            for existing in [false, true] {
                let temp = TestDir::new();
                let root = temp.0.join("root");
                std::fs::create_dir(&root).unwrap();
                std::fs::write(root.join("source.md"), "# Test").unwrap();
                let outside = temp.0.join("outside.docx");
                if existing {
                    std::fs::write(&outside, "unchanged").unwrap();
                }
                symlink(&outside, root.join("source.docx")).unwrap();
                let tool = BuildDocx { root };
                let mut args = json!({"path": "source.md"});
                if explicit {
                    args["output"] = json!("source.docx");
                }
                let result = tool.call(args, &temp.context()).await;
                assert!(matches!(result, Err(Error::PathEscape(_))));
                if existing {
                    assert_eq!(std::fs::read_to_string(&outside).unwrap(), "unchanged");
                } else {
                    assert!(!outside.exists());
                }
            }
        }
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn extract_checks_output_and_media_symlinks_before_pandoc() {
        use std::os::unix::fs::symlink;

        for relative in [
            "out",
            "out/converted",
            "out/converted/source.md",
            "out/converted/media_source",
        ] {
            for existing in [false, true] {
                let temp = TestDir::new();
                let root = temp.0.join("root");
                std::fs::create_dir(&root).unwrap();
                std::fs::write(root.join("source.docx"), "test input").unwrap();
                let outside = temp.0.join("outside");
                if existing {
                    std::fs::create_dir(&outside).unwrap();
                }
                let link = root.join(relative);
                std::fs::create_dir_all(link.parent().unwrap()).unwrap();
                symlink(&outside, &link).unwrap();
                let tool = ExtractDocument { root };
                let result = tool
                    .call(json!({"path": "source.docx"}), &temp.context())
                    .await;
                assert!(
                    matches!(result, Err(Error::PathEscape(_))),
                    "output was not rejected: {relative}, existing={existing}"
                );
                if existing {
                    assert_eq!(std::fs::read_dir(&outside).unwrap().count(), 0);
                } else {
                    assert!(!outside.exists());
                }
            }
        }
    }

    #[test]
    fn converted_md_path_uses_stem() {
        assert_eq!(
            converted_md_path(Path::new("docs/招标文件.docx")),
            "out/converted/招标文件.md"
        );
        assert_eq!(
            converted_md_path(Path::new("a.b.pdf")),
            "out/converted/a.b.md"
        );
    }

    #[test]
    fn default_docx_output_sits_beside_source() {
        assert_eq!(
            default_docx_output(Path::new("方案.md")),
            PathBuf::from("方案.docx")
        );
        assert_eq!(
            default_docx_output(Path::new("out/初稿.md")),
            PathBuf::from("out/初稿.docx")
        );
        // Root-level absolute path: parent is "/" (non-empty), producing /xxx.docx
        assert_eq!(
            default_docx_output(Path::new("/tmp/x.md")),
            PathBuf::from("/tmp/x.docx")
        );
    }
}
