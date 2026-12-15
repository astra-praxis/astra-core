//! Media output descriptions produced by generation operations.
//!
//! Outputs are references (`MediaRef`) to assets, never inline binaries: the
//! protocol deliberately keeps bytes out of task JSON, events and logs. A
//! [`MediaRef`] describes *what* was produced; whether the caller may *access*
//! the bytes is decided by the storage layer, not by the presence of a
//! reference.

use serde::{Deserialize, Serialize};

/// The media type of a generation output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MediaKind {
    Image,
    Video,
}

/// Ordered output slot kind: generation results are an ordered collection of
/// text and media pieces, and hosts decide layout (bubbles, grids, players).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutputKind {
    Text,
    Media,
}

/// Where the referenced asset currently lives.
///
/// `TemporaryUrl` is *not* a durable result: provider URLs typically expire
/// and may redirect anywhere. Hosts download and persist the asset first;
/// only persisted assets are `Stored`, and only then is a generation task
/// considered fully complete in local terms.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum MediaLocation {
    /// A provider-issued URL that is expected to expire. Never persisted as a
    /// final artifact location.
    TemporaryUrl {
        /// The temporary URL. Treated as sensitive: it may embed signatures.
        url: String,
    },
    /// The asset has been downloaded and persisted by the host's storage
    /// implementation. `asset_id` is the storage-side identity.
    Stored {
        /// Persistent storage identity of the downloaded asset.
        asset_id: String,
    },
}

/// A reference to one generated media asset.
///
/// Purely descriptive: holding a `MediaRef` grants no access rights; the
/// storage service checks ownership and authorization on resolve.
///
/// `Debug` is manually implemented to redact temporary URLs, which may embed
/// auth signatures: debug output must never leak credentials.
#[derive(Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MediaRef {
    /// Storage-namespace identifier for the asset (set when persisted; a
    /// temporary-url output may carry a provisional id chosen by the host).
    pub asset_id: String,
    /// Media type of the referenced asset.
    pub kind: MediaKind,
    /// MIME type, e.g. `image/png`, `video/mp4`.
    pub mime_type: String,
    /// Byte size as reported by the provider (0 when unknown); always
    /// re-verified at download time.
    pub byte_size: u64,
    /// Pixel width, when known.
    pub width: Option<u32>,
    /// Pixel height, when known.
    pub height: Option<u32>,
    /// Duration in milliseconds (video only, when known).
    pub duration_ms: Option<u64>,
    /// Current location of the asset.
    pub location: MediaLocation,
}

impl std::fmt::Debug for MediaRef {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MediaRef")
            .field("asset_id", &self.asset_id)
            .field("kind", &self.kind)
            .field("mime_type", &self.mime_type)
            .field("byte_size", &self.byte_size)
            .field("width", &self.width)
            .field("height", &self.height)
            .field("duration_ms", &self.duration_ms)
            .field("location", &self.debug_safe_location())
            .finish()
    }
}

impl MediaRef {
    /// Creates a reference to an image at a temporary provider URL.
    pub fn temporary_image(
        asset_id: impl Into<String>,
        url: impl Into<String>,
        mime_type: impl Into<String>,
        byte_size: u64,
        width: Option<u32>,
        height: Option<u32>,
    ) -> Self {
        Self {
            asset_id: asset_id.into(),
            kind: MediaKind::Image,
            mime_type: mime_type.into(),
            byte_size,
            width,
            height,
            duration_ms: None,
            location: MediaLocation::TemporaryUrl { url: url.into() },
        }
    }

    /// Creates a reference to a video at a temporary provider URL.
    #[allow(clippy::too_many_arguments)]
    pub fn temporary_video(
        asset_id: impl Into<String>,
        url: impl Into<String>,
        mime_type: impl Into<String>,
        byte_size: u64,
        width: Option<u32>,
        height: Option<u32>,
        duration_ms: Option<u64>,
    ) -> Self {
        Self {
            asset_id: asset_id.into(),
            kind: MediaKind::Video,
            mime_type: mime_type.into(),
            byte_size,
            width,
            height,
            duration_ms,
            location: MediaLocation::TemporaryUrl { url: url.into() },
        }
    }

    /// Creates a reference to an already-persisted asset.
    pub fn stored(
        asset_id: impl Into<String>,
        kind: MediaKind,
        mime_type: impl Into<String>,
        byte_size: u64,
    ) -> Self {
        let asset_id = asset_id.into();
        Self {
            kind,
            mime_type: mime_type.into(),
            byte_size,
            width: None,
            height: None,
            duration_ms: None,
            location: MediaLocation::Stored {
                asset_id: asset_id.clone(),
            },
            asset_id,
        }
    }

    /// True when the asset still lives at a temporary provider URL and must
    /// be downloaded before it disappears.
    pub fn needs_download(&self) -> bool {
        matches!(self.location, MediaLocation::TemporaryUrl { .. })
    }

    /// Debug-safe location view: temporary URLs are redacted because they
    /// may embed auth signatures.
    fn debug_safe_location(&self) -> String {
        match &self.location {
            MediaLocation::TemporaryUrl { .. } => "temporary_url(<redacted>)".to_string(),
            MediaLocation::Stored { asset_id } => format!("stored({asset_id})"),
        }
    }

    /// Debug view that never prints the URL (it may embed auth signatures).
    pub fn debug_safe(&self) -> String {
        format!(
            "MediaRef {{ asset_id: {}, kind: {:?}, mime: {}, bytes: {}, location: {} }}",
            self.asset_id,
            self.kind,
            self.mime_type,
            self.byte_size,
            self.debug_safe_location()
        )
    }
}

/// One ordered piece of a generation result: either a text fragment or a
/// media reference. Adapters must preserve the order returned by the
/// provider; hosts decide presentation.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum GenerationOutput {
    /// A text fragment accompanying the media (caption, model commentary).
    Text {
        /// The text content.
        text: String,
    },
    /// A media asset reference.
    Media {
        /// The referenced asset.
        media: MediaRef,
    },
}

impl GenerationOutput {
    /// Which slot kind this output occupies.
    pub fn kind(&self) -> OutputKind {
        match self {
            GenerationOutput::Text { .. } => OutputKind::Text,
            GenerationOutput::Media { .. } => OutputKind::Media,
        }
    }
}

/// Read-side access to persisted generation assets, used by tools that turn
/// stored media outputs into inline chat content (see
/// `astra-core/docs/MULTIMODAL.md` §4).
///
/// The trait is deliberately minimal: implementations answer one question —
/// "give me the bytes behind this storage id". Ownership and path-safety
/// checks stay with the host storage layer; an `Err` result means the asset
/// is unknown, unreadable or exceeds the storage budget, and callers must
/// report the failure explicitly instead of dropping the reference silently.
#[async_trait::async_trait]
pub trait AssetSource: Send + Sync {
    /// Loads the full bytes of a persisted asset by storage id.
    /// Err = unknown id, unreadable asset, or over the storage budget.
    async fn load(&self, asset_id: &str) -> Result<Vec<u8>, String>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn media_ref_debug_never_leaks_temporary_url() {
        let media = MediaRef::temporary_image(
            "asset-1",
            "https://cdn.example.com/signed?token=secret",
            "image/png",
            1024,
            Some(64),
            Some(64),
        );
        let debug = media.debug_safe();
        assert!(!debug.contains("secret"));
        assert!(!debug.contains("cdn.example.com"));
        assert!(media.needs_download());
    }

    #[test]
    fn outputs_round_trip_and_preserve_kind() {
        let media = MediaRef::stored("asset-2", MediaKind::Video, "video/mp4", 4096);
        let outputs = vec![
            GenerationOutput::Text {
                text: "done".into(),
            },
            GenerationOutput::Media { media },
        ];
        let json = serde_json::to_string(&outputs).expect("serialize");
        let back: Vec<GenerationOutput> = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back, outputs);
        assert_eq!(back[0].kind(), OutputKind::Text);
        assert_eq!(back[1].kind(), OutputKind::Media);
    }
}
