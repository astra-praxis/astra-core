//! Shared boundary checks for skill file reads.

use crate::validate_rel_path;
use astra_error::Error;
use std::{fs, path::Path};

/// Read an untruncated UTF-8 file within the canonical skill root.
/// Symlinks are allowed only when their resolved target remains inside that root.
pub fn read_skill_file(skill_root: &Path, relative_path: &str) -> Result<String, String> {
    validate_rel_path(relative_path)?;
    let root = fs::canonicalize(skill_root).map_err(|e| e.to_string())?;
    let target = fs::canonicalize(root.join(relative_path)).map_err(|e| e.to_string())?;
    if !target.starts_with(&root) {
        return Err(Error::PathEscape(relative_path.to_string()).to_string());
    }
    fs::read_to_string(target).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_paths_are_rejected_before_filesystem_access() {
        for path in [
            "",
            "/absolute",
            "../outside",
            "docs/../../outside",
            "docs\\file",
        ] {
            let error = read_skill_file(Path::new("missing-skill-root"), path).unwrap_err();
            assert_eq!(error, validate_rel_path(path).unwrap_err());
        }
    }
}
