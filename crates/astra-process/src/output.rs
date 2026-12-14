//! Incremental, encoding-aware stdout/stderr decoding (P0-2).
//!
//! Every stream an agent shell reads goes through [`OutputDecoder`]:
//!
//! - **UTF-8 first, incrementally.** A multi-byte character split across two
//!   read chunks is held back and completed by the next chunk instead of
//!   becoming U+FFFD.
//! - **Windows ANSI fallback.** When a stream contains a byte sequence that is
//!   definitely not UTF-8, the stream switches (sticky, per stream) to the
//!   decoder for the system ANSI code page (`GetACP`): GBK on Chinese
//!   installs, Big5 on Traditional Chinese, Shift_JIS on Japanese, … Legacy
//!   tools that `fwrite` ANSI text through a pipe stay readable instead of
//!   turning into U+FFFD soup. Valid UTF-8 streams are never decoded as
//!   anything else, and the encoding choice is never hard-wired to GBK.
//! - **Nothing is dropped.** Undecodable bytes render as U+FFFD and the rest
//!   of the line survives — the old `BufReader::lines()` behavior of skipping
//!   the whole line is gone.
//!
//! Unix is UTF-8 only: invalid bytes become U+FFFD immediately (no fallback
//! decoding is configured).
//!
//! The Windows PowerShell paths also set `[Console]::OutputEncoding` to UTF-8
//! (see [`crate::shell`]), so the fallback mainly serves native tools that
//! ignore the console code page.

use encoding_rs::{CoderResult, Decoder, Encoding};

/// Decode a complete byte buffer with the platform default policy. For
/// one-shot conversions (log slices re-read from a byte buffer); streaming
/// readers should keep an [`OutputDecoder`] per stream instead so split
/// characters survive chunk boundaries.
pub fn decode_bytes(bytes: &[u8]) -> String {
    if bytes.is_empty() {
        return String::new();
    }
    let mut decoder = OutputDecoder::new();
    let mut out = decoder.push(bytes);
    out.push_str(&decoder.finish());
    out
}

/// Streaming decoder for one stdout or stderr pipe. Keep one instance per
/// stream: the incomplete-tail state (UTF-8 continuation bytes or an
/// unfinished legacy-encoding pair) must survive across reads.
pub struct OutputDecoder {
    /// Bytes of an incomplete UTF-8 sequence (at most 3).
    pending: Vec<u8>,
    /// Encoding used once the stream is detected as non-UTF-8 (`None` =
    /// UTF-8 only, e.g. on macOS/Linux).
    fallback: Option<&'static Encoding>,
    /// Created lazily on the first definite UTF-8 violation; keeps the
    /// decoder's own incomplete-pair state for the fallback encoding.
    fallback_decoder: Option<Decoder>,
}

impl Default for OutputDecoder {
    fn default() -> Self {
        Self::new()
    }
}

impl OutputDecoder {
    /// Platform default: UTF-8, plus the system ANSI code page as fallback on
    /// Windows. Unix has no fallback encoding.
    pub fn new() -> Self {
        Self::with_fallback(system_fallback_encoding())
    }

    /// Explicit policy. `None` = UTF-8 only; invalid bytes become U+FFFD.
    /// The explicit form exists so the decoder is testable on any platform
    /// and so hosts can force a policy when they know one.
    pub fn with_fallback(fallback: Option<&'static Encoding>) -> Self {
        Self {
            pending: Vec::new(),
            fallback,
            fallback_decoder: None,
        }
    }

    /// Whether this stream has switched to the fallback encoding.
    pub fn using_fallback(&self) -> bool {
        self.fallback_decoder.is_some()
    }

    /// Feed one chunk; returns the text that became complete. Incomplete
    /// multi-byte tails are retained internally until the next call.
    pub fn push(&mut self, bytes: &[u8]) -> String {
        if bytes.is_empty() {
            return String::new();
        }
        if let Some(decoder) = self.fallback_decoder.as_mut() {
            return decode_with(decoder, bytes, false);
        }
        self.pending.extend_from_slice(bytes);
        match std::str::from_utf8(&self.pending) {
            Ok(s) => {
                let out = s.to_owned();
                self.pending.clear();
                out
            }
            // Input ends inside a valid multi-byte sequence: emit the valid
            // prefix and keep the tail for the next chunk.
            Err(e) if e.error_len().is_none() => {
                let valid = e.valid_up_to();
                let out = std::str::from_utf8(&self.pending[..valid])
                    .unwrap_or_default()
                    .to_owned();
                self.pending.drain(..valid);
                out
            }
            // Definitely not UTF-8: switch this stream to the fallback
            // encoding (Windows ANSI code page) and decode everything seen
            // so far, or degrade to U+FFFD when no fallback is configured.
            Err(_) => match self.fallback {
                Some(encoding) => {
                    let mut decoder = encoding.new_decoder();
                    let out = decode_with(&mut decoder, &self.pending, false);
                    self.pending.clear();
                    self.fallback_decoder = Some(decoder);
                    out
                }
                None => {
                    let out = String::from_utf8_lossy(&self.pending).into_owned();
                    self.pending.clear();
                    out
                }
            },
        }
    }

    /// Flush at EOF: an unfinished UTF-8 sequence (or legacy pair) renders as
    /// U+FFFD instead of being silently dropped.
    pub fn finish(&mut self) -> String {
        if let Some(decoder) = self.fallback_decoder.as_mut() {
            let out = decode_with(decoder, &[], true);
            self.fallback_decoder = None;
            return out;
        }
        if self.pending.is_empty() {
            return String::new();
        }
        let out = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        out
    }
}

/// Run an `encoding_rs` decoder to drain `bytes` into a `String`, growing the
/// destination as needed. With `last = true` the decoder's retained
/// incomplete pair is flushed (as U+FFFD).
fn decode_with(decoder: &mut Decoder, bytes: &[u8], last: bool) -> String {
    let mut out = String::with_capacity(bytes.len() + 8);
    let mut src = bytes;
    loop {
        let (result, read, _had_errors) = decoder.decode_to_string(src, &mut out, last);
        src = &src[read..];
        match result {
            CoderResult::InputEmpty => break,
            CoderResult::OutputFull => out.reserve(1024),
        }
    }
    out
}

/// Fallback encoding for streams that are not valid UTF-8.
///
/// Windows: the system ANSI code page (what non-console-aware native tools
/// actually write when their stdout is a pipe). Unix: `None`.
pub fn system_fallback_encoding() -> Option<&'static Encoding> {
    #[cfg(windows)]
    {
        acp_encoding(unsafe { windows_sys::Win32::Globalization::GetACP() })
    }
    #[cfg(not(windows))]
    {
        None
    }
}

/// Map a Windows ANSI code page number to an `encoding_rs` encoding.
/// `None` means "no fallback needed / not supported" (UTF-8 or UTF-16, which
/// never appear on a byte-oriented pipe as text).
///
/// Kept platform-independent so the mapping is unit-testable everywhere.
pub fn acp_encoding(acp: u32) -> Option<&'static Encoding> {
    Some(match acp {
        65001 => return None,       // UTF-8
        1200 | 1201 => return None, // UTF-16 — not valid pipe text
        936 => encoding_rs::GBK,
        54936 => encoding_rs::GB18030,
        950 => encoding_rs::BIG5,
        932 => encoding_rs::SHIFT_JIS,
        949 => encoding_rs::EUC_KR,
        874 => encoding_rs::WINDOWS_874,
        1250 => encoding_rs::WINDOWS_1250,
        1251 => encoding_rs::WINDOWS_1251,
        1252 => encoding_rs::WINDOWS_1252,
        1253 => encoding_rs::WINDOWS_1253,
        1254 => encoding_rs::WINDOWS_1254,
        1255 => encoding_rs::WINDOWS_1255,
        1256 => encoding_rs::WINDOWS_1256,
        1257 => encoding_rs::WINDOWS_1257,
        1258 => encoding_rs::WINDOWS_1258,
        // Unknown code page: the Western ANSI default loses the least for
        // ASCII-dominant output and never mangles valid UTF-8 (that path is
        // taken before the fallback).
        _ => encoding_rs::WINDOWS_1252,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utf8_passes_through_incrementally() {
        let mut d = OutputDecoder::with_fallback(Some(encoding_rs::GBK));
        assert_eq!(d.push("hello ".as_bytes()), "hello ");
        assert_eq!(d.push("中文\n".as_bytes()), "中文\n");
        assert!(!d.using_fallback());
    }

    #[test]
    fn split_multibyte_character_across_chunks_is_not_corrupted() {
        let mut d = OutputDecoder::with_fallback(Some(encoding_rs::GBK));
        let text = "招标文件.docx";
        let bytes = text.as_bytes();
        // Split inside the first CJK character (3-byte sequence).
        let (a, b) = bytes.split_at(4);
        let mut out = d.push(a);
        out.push_str(&d.push(b));
        assert_eq!(out, text);
        assert!(!out.contains('\u{FFFD}'), "no replacement chars: {out}");
    }

    #[test]
    fn gbk_stream_falls_back_and_keeps_text() {
        // "中文" in GBK = D6 D0 CE C4 — invalid as UTF-8.
        let mut d = OutputDecoder::with_fallback(Some(encoding_rs::GBK));
        let out = d.push(&[0xD6, 0xD0, 0xCE, 0xC4, b'\n']);
        assert_eq!(out, "中文\n");
        assert!(d.using_fallback());
        // ASCII afterwards decodes identically.
        assert_eq!(d.push(b"done\n"), "done\n");
    }

    #[test]
    fn gbk_pair_split_across_chunks_is_completed() {
        let mut d = OutputDecoder::with_fallback(Some(encoding_rs::GBK));
        let first = d.push(&[0xD6]); // lead byte only
        assert_eq!(first, "");
        let second = d.push(&[0xD0]);
        assert_eq!(second, "中");
    }

    #[test]
    fn no_fallback_replaces_invalid_bytes_but_keeps_the_line() {
        let mut d = OutputDecoder::with_fallback(None);
        let out = d.push(&[b'o', b'k', b' ', 0xFF, b' ', b'x', b'\n']);
        assert!(out.starts_with("ok "));
        assert!(out.ends_with(" x\n"), "rest of line survives: {out:?}");
    }

    #[test]
    fn finish_flushes_incomplete_tail_as_replacement() {
        let mut d = OutputDecoder::with_fallback(Some(encoding_rs::GBK));
        assert_eq!(d.push(b"abc"), "abc");
        assert_eq!(d.push(&[0xE4]), ""); // 3-byte UTF-8 lead, never completed
        assert_eq!(d.finish(), "\u{FFFD}");
    }

    #[test]
    fn decode_bytes_is_one_shot_equivalent() {
        assert_eq!(decode_bytes(b"plain ascii\n"), "plain ascii\n");
        #[cfg(not(windows))]
        assert_eq!(decode_bytes(&[0xD6, 0xD0]), "\u{FFFD}\u{FFFD}"); // unix: no fallback
    }

    #[test]
    fn acp_mapping_covers_common_windows_code_pages() {
        assert_eq!(acp_encoding(936), Some(encoding_rs::GBK));
        assert_eq!(acp_encoding(950), Some(encoding_rs::BIG5));
        assert_eq!(acp_encoding(932), Some(encoding_rs::SHIFT_JIS));
        assert_eq!(acp_encoding(65001), None);
        assert_eq!(acp_encoding(1252), Some(encoding_rs::WINDOWS_1252));
    }
}
