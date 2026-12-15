//! Independently implemented bounded image normalization (no GPL source).
use astra_error::{Error, Result};
use astra_model::{
    image::{MAX_IMAGE_BYTES, MAX_IMAGE_EDGE},
    ImageContent,
};
use image::{ImageFormat, ImageReader};
use std::io::{Cursor, Read, Write};
use std::path::Path;
use tokio::io::AsyncReadExt;

const MAX_SOURCE_BYTES: u64 = 20 * 1024 * 1024;
const MAX_SOURCE_PIXELS: u64 = 24_000_000;
const MAX_SOURCE_EDGE: u32 = 16_384;
// The permit stays inside the worker even if its async waiter is cancelled.
static DECODE_SLOTS: tokio::sync::Semaphore = tokio::sync::Semaphore::const_new(1);

fn error(detail: impl std::fmt::Display) -> Error {
    Error::tool("read_file", detail.to_string())
}

/// Probe magic bytes before the text path. A known image suffix with broken magic
/// is an error, not a successful text read. Path containment is checked by caller.
pub(crate) async fn read_image(path: &Path, has_line_range: bool) -> Result<Option<ImageContent>> {
    let mut file = tokio::fs::File::open(path).await.map_err(error)?;
    let mut prefix = vec![0; 32];
    let mut used = 0;
    while used < prefix.len() {
        let n = file.read(&mut prefix[used..]).await.map_err(error)?;
        if n == 0 {
            break;
        }
        used += n;
    }
    prefix.truncate(used);
    let format = image::guess_format(&prefix).ok();
    let suffix = path
        .extension()
        .and_then(|s| s.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let image_suffix = matches!(
        suffix.as_str(),
        "png" | "jpg" | "jpeg" | "webp" | "gif" | "bmp" | "tif" | "tiff" | "avif" | "svg"
    );
    if format.is_none() && !image_suffix {
        return Ok(None);
    }
    if has_line_range {
        return Err(error("image reads do not accept offset/limit"));
    }
    let format = format.ok_or_else(|| error("invalid or unsupported image format"))?;
    if !matches!(
        format,
        ImageFormat::Png | ImageFormat::Jpeg | ImageFormat::WebP
    ) {
        return Err(error(
            "unsupported image format; supported: PNG, JPEG, WebP",
        ));
    }
    let metadata = file.metadata().await.map_err(error)?;
    if !metadata.is_file() || metadata.len() > MAX_SOURCE_BYTES {
        return Err(error(
            "image source byte budget exceeded or not a regular file",
        ));
    }
    // Reuse the already-open handle; bounded read also protects against file growth.
    let permit = DECODE_SLOTS.acquire().await.map_err(error)?;
    let file = file.into_std().await;
    tokio::task::spawn_blocking(move || {
        let _permit = permit;
        let mut bytes = prefix;
        file.take(MAX_SOURCE_BYTES + 1)
            .read_to_end(&mut bytes)
            .map_err(error)?;
        if bytes.len() as u64 > MAX_SOURCE_BYTES {
            return Err(error("image source byte budget exceeded"));
        }
        normalize(&bytes, format).map(Some)
    })
    .await
    .map_err(|_| error("image worker failed"))?
}

/// Normalize arbitrary image bytes into a bounded inline PNG (`ImageContent`).
/// Shared by `read_file` and the `task_result` generation-inline path; both
/// must report normalization failures explicitly instead of dropping bytes.
pub(crate) fn normalize(bytes: &[u8], format: ImageFormat) -> Result<ImageContent> {
    let (width, height) = ImageReader::with_format(Cursor::new(bytes), format)
        .into_dimensions()
        .map_err(error)?;
    if width == 0
        || height == 0
        || width > MAX_SOURCE_EDGE
        || height > MAX_SOURCE_EDGE
        || u64::from(width) * u64::from(height) > MAX_SOURCE_PIXELS
    {
        return Err(error("image pixel budget exceeded"));
    }
    let mut reader = ImageReader::with_format(Cursor::new(bytes), format);
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(MAX_SOURCE_EDGE);
    limits.max_image_height = Some(MAX_SOURCE_EDGE);
    limits.max_alloc = Some(128 * 1024 * 1024);
    reader.limits(limits);
    let decoded = reader.decode().map_err(error)?;
    // thumbnail also upscales: small inputs must retain their original dimensions.
    let resized = if width > MAX_IMAGE_EDGE || height > MAX_IMAGE_EDGE {
        decoded.thumbnail(MAX_IMAGE_EDGE, MAX_IMAGE_EDGE)
    } else {
        decoded
    }
    .to_rgba8();
    let mut output = BoundedWriter(Vec::new());
    image::codecs::png::PngEncoder::new(&mut output)
        .write_image(
            resized.as_raw(),
            resized.width(),
            resized.height(),
            image::ExtendedColorType::Rgba8,
        )
        .map_err(error)?;
    ImageContent::from_png(&output.0, resized.width(), resized.height()).map_err(error)
}
use image::ImageEncoder as _;

struct BoundedWriter(Vec<u8>);
impl Write for BoundedWriter {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        if bytes.len() > MAX_IMAGE_BYTES.saturating_sub(self.0.len()) {
            return Err(std::io::Error::other("image output byte budget exceeded"));
        }
        self.0.extend_from_slice(bytes);
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn jpeg_and_webp_are_normalized_to_png() {
        for format in [ImageFormat::Jpeg, ImageFormat::WebP] {
            let source = image::DynamicImage::new_rgb8(3, 2);
            let mut bytes = Cursor::new(Vec::new());
            source.write_to(&mut bytes, format).unwrap();
            let normalized = normalize(bytes.get_ref(), format).unwrap();
            assert_eq!((normalized.width(), normalized.height()), (3, 2));
            assert!(normalized.data_url().starts_with("data:image/png;base64,"));
            normalized.validate().unwrap();
        }
    }

    #[test]
    fn corrupt_input_is_rejected() {
        assert!(normalize(b"not a png", ImageFormat::Png).is_err());
    }
    #[test]
    fn normalization_resizes_and_debug_redacts() {
        let image = image::DynamicImage::new_rgb8(2000, 10);
        let mut bytes = Cursor::new(Vec::new());
        image.write_to(&mut bytes, ImageFormat::Png).unwrap();
        let normalized = normalize(bytes.get_ref(), ImageFormat::Png).unwrap();
        assert_eq!(normalized.width(), MAX_IMAGE_EDGE);
        assert!(!format!("{normalized:?}").contains("iVBOR"));
        normalized.validate().unwrap();
    }
    #[test]
    fn output_writer_enforces_budget() {
        let mut writer = BoundedWriter(vec![0; MAX_IMAGE_BYTES]);
        assert!(writer.write_all(&[1]).is_err());
    }
    #[test]
    fn oversized_dimensions_are_rejected_before_decode() {
        let image = image::DynamicImage::new_rgb8(MAX_SOURCE_EDGE + 1, 1);
        let mut bytes = Cursor::new(Vec::new());
        image.write_to(&mut bytes, ImageFormat::Png).unwrap();
        assert!(normalize(bytes.get_ref(), ImageFormat::Png)
            .unwrap_err()
            .to_string()
            .contains("pixel budget"));
    }
}
