//! Bounded, inline PNG attachments. Debug deliberately excludes encoded data.
use astra_error::{Error, Result};
use base64::{engine::general_purpose::STANDARD, Engine as _};
use serde::{Deserialize, Serialize};

/// Hard safety ceilings shared by tools, runtime and provider adapters.
pub const MAX_IMAGE_BYTES: usize = 2 * 1024 * 1024;
pub const MAX_IMAGES_PER_REQUEST: usize = 4;
pub const MAX_IMAGE_EDGE: u32 = 1568;

/// Normalized PNG, persisted inline with the conversation (not an external URL).
/// Construct via `from_png`; deserialized data is revalidated before sending.
#[derive(Clone, Serialize, Deserialize)]
pub struct ImageContent {
    data: String,
    width: u32,
    height: u32,
}

impl std::fmt::Debug for ImageContent {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ImageContent")
            .field("width", &self.width)
            .field("height", &self.height)
            .field("encoded_bytes", &self.data.len())
            .finish_non_exhaustive()
    }
}

impl ImageContent {
    pub fn from_png(bytes: &[u8], width: u32, height: u32) -> Result<Self> {
        if bytes.len() > MAX_IMAGE_BYTES {
            return Err(Error::Model("image output byte budget exceeded".into()));
        }
        let image = Self {
            data: STANDARD.encode(bytes),
            width,
            height,
        };
        image.validate()?;
        Ok(image)
    }

    /// Check bounded encoding and PNG header without decoding pixels on the executor.
    pub fn validate(&self) -> Result<()> {
        let invalid = || Error::Model("invalid or oversized inline PNG image".into());
        if self.data.len() > MAX_IMAGE_BYTES.div_ceil(3) * 4
            || self.width == 0
            || self.height == 0
            || self.width > MAX_IMAGE_EDGE
            || self.height > MAX_IMAGE_EDGE
        {
            return Err(invalid());
        }
        let bytes = STANDARD.decode(&self.data).map_err(|_| invalid())?;
        if bytes.len() > MAX_IMAGE_BYTES
            || bytes.len() < 33
            || &bytes[..8] != b"\x89PNG\r\n\x1a\n"
            || &bytes[12..16] != b"IHDR"
            || bytes[16..20] != self.width.to_be_bytes()
            || bytes[20..24] != self.height.to_be_bytes()
        {
            return Err(invalid());
        }
        Ok(())
    }

    pub fn width(&self) -> u32 {
        self.width
    }
    pub fn height(&self) -> u32 {
        self.height
    }
    pub fn encoded_len(&self) -> usize {
        self.data.len()
    }
    /// Sensitive transport data: never log this value.
    pub fn data_url(&self) -> String {
        format!("data:image/png;base64,{}", self.data)
    }
    /// Raw base64 payload (no `data:` prefix). Consumers that need a media
    /// type can assume `image/png` — construction and validation both
    /// enforce the PNG format.
    pub fn base64_data(&self) -> &str {
        &self.data
    }
    /// Conservative heuristic, not billing usage; never count base64 as text.
    pub fn estimated_tokens(&self) -> u64 {
        85 + 170 * u64::from(self.width.div_ceil(512)) * u64::from(self.height.div_ceil(512))
    }
}

/// Explicit opt-in: not every OpenAI-compatible gateway accepts image parts.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ImageEncoding {
    #[default]
    Disabled,
    /// User text/image parts in order; tool images follow all tool replies with labels.
    UserImageUrl,
}

/// Validate image-bearing history before it reaches any backend or compaction call.
pub fn validate_images(messages: &[crate::ChatMessage], vision: bool) -> Result<()> {
    let mut count = 0;
    for message in messages {
        for part in &message.content {
            if let crate::MessageContent::Image { image }
            | crate::MessageContent::ToolImage { image, .. } = part
            {
                if !vision {
                    return Err(Error::Model("vision is disabled; inline images require an explicitly enabled image-capable backend".into()));
                }
                if message.role != crate::Role::User {
                    return Err(Error::Model("inline images require user role".into()));
                }
                count += 1;
                if count > MAX_IMAGES_PER_REQUEST {
                    return Err(Error::Model("image count budget exceeded".into()));
                }
                image.validate()?;
            }
        }
    }
    Ok(())
}
