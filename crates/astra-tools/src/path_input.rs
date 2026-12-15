//! Input-side path normalization shared by the filesystem tools (the
//! counterpart of the output-side `posix_rel` in `fs_tools`).
//!
//! Tool arguments arrive as JSON text produced by the model. On Windows the
//! model often emits backslash-separated paths, and a single unescaped `\`
//! silently corrupts the argument at JSON parse time (`src\test.ts` →
//! `src<TAB>est.ts`, `docs\notes` → `docs<LF>otes`). The tool then fails its
//! existence check and reports a misleading "source does not exist" for a
//! path the user knows exists — the false "resource not found" observed on
//! Windows.
//!
//! `path_arg` applies two guards, in order:
//! 1. Reject control characters with a targeted TextPack error instead of the
//!    generic "missing" copy. This is cross-platform: a control character in
//!    a path argument is corruption or misuse, never a legitimate filename.
//! 2. Windows only: rewrite `\` to `/`. Windows filenames cannot contain
//!    `\`, so the rewrite is lossless and matches the `posix_rel` output
//!    style the model already sees. Unix filenames may legally contain `\`,
//!    so unix strings pass through untouched.
//!
//! Scope boundary: this guard only sees arguments that parsed as JSON.
//! Invalid escapes (`\d`, `\U`, …) are rejected by serde_json at the model
//! adapter, which drops the whole tool call before any tool runs — so they
//! never surface as tool errors. Only *valid* escapes (`\t`, `\n`, `\b`,
//! `\f`, `\r`) corrupt silently and reach this guard; preventing the model
//! from emitting raw backslashes at all is the schema descriptions' job
//! (every path parameter asks for '/' separators).
//!
//! Normalized output is always re-validated by `ensure_within_root` at the
//! call sites: separator rewriting preserves absoluteness, so absolute paths
//! outside the project root are still rejected — normalization never
//! weakens the containment boundary.
//!
//! `ensure_within_root` remains the sole security boundary; this module only
//! normalizes spelling and rejects obviously corrupted arguments before it.

use astra_error::{Error, Result};
use astra_permission::SharedTextPack;
use std::path::PathBuf;

/// Human-readable description of a control character for error copy, e.g.
/// `'\t' U+0009`.
fn describe_control_char(ch: char) -> String {
    format!("{ch:?} U+{:04X}", ch as u32)
}

/// Build a `PathBuf` from a raw string tool argument: reject control-character
/// corruption with a targeted error, unify separators on Windows. `tool` and
/// `key` name the call site for the error message.
pub(crate) fn path_arg(
    tool: &str,
    key: &str,
    raw: &str,
    texts: &SharedTextPack,
) -> Result<PathBuf> {
    if let Some(ch) = raw.chars().find(|c| c.is_control()) {
        return Err(Error::tool(
            tool,
            texts.fs_path_control_char(key, &describe_control_char(ch)),
        ));
    }
    #[cfg(windows)]
    let raw = raw.replace('\\', "/");
    Ok(PathBuf::from(raw))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    fn texts() -> SharedTextPack {
        Arc::new(astra_permission::TextPack::default())
    }

    #[test]
    fn posix_style_paths_pass_through() {
        let p = path_arg("move_path", "from", "docs/sub/a.ts", &texts()).unwrap();
        assert_eq!(p, PathBuf::from("docs/sub/a.ts"));
    }

    #[test]
    fn unicode_and_space_names_pass_through() {
        let p = path_arg("move_path", "from", "docs/报告 final.md", &texts()).unwrap();
        assert_eq!(p, PathBuf::from("docs/报告 final.md"));
    }

    #[test]
    fn root_dot_passes_through() {
        let p = path_arg("list_files", "path", ".", &texts()).unwrap();
        assert_eq!(p, PathBuf::from("."));
    }

    #[test]
    fn tab_corrupted_argument_is_rejected() {
        // What JSON parsing leaves after an unescaped `src\test.ts`.
        let err = path_arg("move_path", "from", "src\test.ts", &texts()).unwrap_err();
        match err {
            Error::Tool { message, .. } => {
                assert!(message.contains("control character"), "got: {message}");
                assert!(message.contains("U+0009"), "got: {message}");
                assert!(!message.contains("does not exist"), "got: {message}");
            }
            other => panic!("expected a tool error, got {other:?}"),
        }
    }

    #[test]
    fn newline_corrupted_argument_is_rejected() {
        // What JSON parsing leaves after an unescaped `docs\notes/a.md`.
        let err = path_arg("read_file", "path", "docs\notes/a.md", &texts()).unwrap_err();
        match err {
            Error::Tool { message, .. } => {
                assert!(message.contains("control character"), "got: {message}");
                assert!(message.contains("U+000A"), "got: {message}");
            }
            other => panic!("expected a tool error, got {other:?}"),
        }
    }

    #[cfg(windows)]
    #[test]
    fn backslash_separators_are_unified_to_slashes() {
        let p = path_arg("move_path", "from", "docs\\sub\\a.ts", &texts()).unwrap();
        assert_eq!(p, PathBuf::from("docs/sub/a.ts"));

        let abs = path_arg("read_file", "path", "C:\\Users\\me\\a.ts", &texts()).unwrap();
        assert!(abs.is_absolute());
        assert_eq!(abs, PathBuf::from("C:/Users/me/a.ts"));
    }
}
