//! Artifact data shape — part of the event contract.
//!
//! `ToolCallCompleted` embeds artifacts, so the type lives in the protocol
//! crate (per the refactoring guide: agent-events/types/artifact.rs). Semantics and
//! rendering live with the tools that produce them; this crate only defines
//! the data shape (id / kind / location / metadata / preview).

use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Artifact {
    /// Process-unique id (`art_{millis}_{seq}`); lets hosts reference a
    /// specific artifact in later interactions (review, approve, reuse).
    pub id: String,
    pub kind: ArtifactKind,
    /// Where the artifact lives: a path relative to the project root for
    /// file-based kinds (future kinds may use URIs).
    pub location: String,
    /// Kind-specific metadata. Conventions:
    /// FileChange {mode, insertions, deletions, bytes},
    /// Document {format, bytes}, Pdf {pages, size},
    /// CommandOutput {command, exit_code}. Best-effort where applicable.
    #[serde(default, skip_serializing_if = "Value::is_null")]
    pub metadata: Value,
    /// Optional inline preview for hosts to render without re-reading the
    /// location (e.g. line diff for edit_file).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub preview: Option<String>,
    // NOTE: version/status lifecycle fields are deliberately deferred;
    // when added they must be Option<T> + serde default.
}

impl Artifact {
    /// Create an artifact with a generated process-unique id.
    pub fn new(kind: ArtifactKind, location: impl Into<String>) -> Self {
        let millis = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis())
            .unwrap_or(0);
        let seq = ARTIFACT_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        Self {
            id: format!("art_{millis}_{seq}"),
            kind,
            location: location.into(),
            metadata: Value::Null,
            preview: None,
        }
    }

    /// Attach kind-specific metadata (builder style).
    pub fn with_metadata(mut self, metadata: Value) -> Self {
        self.metadata = metadata;
        self
    }

    /// Attach an inline preview (builder style).
    pub fn with_preview(mut self, preview: impl Into<String>) -> Self {
        self.preview = Some(preview.into());
        self
    }
}

/// Sequence counter backing `Artifact::new` id generation.
static ARTIFACT_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// What an artifact represents. Diff is not a kind — a file diff is a
/// FileChange artifact whose preview holds the diff text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ArtifactKind {
    /// A file was created/modified/copied/moved (see metadata.mode)
    FileChange,
    /// A document (docx/md/...); metadata.format names it
    Document,
    /// A PDF file
    Pdf,
    /// An image file
    Image,
    /// A video file (generation outputs; additive, serde snake_case keeps
    /// older payloads deserializing unchanged)
    Video,
    /// Captured output of a command execution
    CommandOutput,
    /// Structured data (json/csv/...) not naturally a file
    Data,
    /// Anything not covered above
    Generic,
}
