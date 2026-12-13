//! Manifest-side helpers: name/path validation, SKILL.md frontmatter parsing
//! and the optional `skill.yaml` schema.
//!
//! These functions are the single source of truth for skill validation.
//! `astra-tools::skill_tools` re-exports them so host import paths stay
//! unchanged.

use astra_error::{Error, Result};
use serde::Deserialize;
use std::path::Path;

/// Maximum chars of a single skill file read (guards the model context)
pub const SKILL_READ_MAX_CHARS: usize = 30_000;
/// Maximum chars of a skill description inside summaries / system prompt
pub const SKILL_DESC_MAX_CHARS: usize = 120;

/// Skill (directory) name validation: non-empty, no leading `.`, no path
/// separators, not `.` / `..`. Error strings are user-facing (host UI).
pub fn validate_skill_name(name: &str) -> std::result::Result<(), String> {
    let name = name.trim();
    if name.is_empty() {
        return Err("Skill name must not be empty".into());
    }
    if name.starts_with('.') {
        return Err("Skill name must not start with a dot".into());
    }
    if name == "." || name == ".." {
        return Err("Invalid skill name".into());
    }
    if name.contains('/') || name.contains('\\') {
        return Err("Skill name must not contain path separators".into());
    }
    Ok(())
}

/// Relative path inside a skill validation: rejects absolute paths, `..`
/// components and `\` separators.
pub fn validate_rel_path(rel: &str) -> std::result::Result<(), String> {
    if rel.trim().is_empty() {
        return Err("File path must not be empty".into());
    }
    if Path::new(rel).components().any(|component| {
        matches!(
            component,
            std::path::Component::RootDir | std::path::Component::Prefix(_)
        )
    }) {
        return Err("File path must be relative".into());
    }
    if rel.contains('\\') {
        return Err("File path must use / as the separator".into());
    }
    if Path::new(rel)
        .components()
        .any(|c| matches!(c, std::path::Component::ParentDir))
    {
        return Err("File path must not contain ..".into());
    }
    Ok(())
}

/// Extract a single-line field from a SKILL.md YAML frontmatter
/// (`name` / `description` etc.). Optional surrounding quotes are stripped.
///
/// YAML block scalars (folded `>` / literal `|`, with optional chomping `+-`
/// and indent indicators) are supported and flattened into one line: folded
/// and literal continuation lines are joined with single spaces. This matches
/// the summary/system-prompt use of this parser, which requires single-line
/// values; it is deliberately not a full YAML implementation.
pub fn parse_frontmatter_field(content: &str, field: &str) -> String {
    let content = content.trim();
    if !content.starts_with("---") {
        return String::new();
    }
    let Some(rest) = content.strip_prefix("---") else {
        return String::new();
    };
    let Some(end) = rest.find("---") else {
        return String::new();
    };
    let prefix = format!("{field}:");
    let mut lines = rest[..end].lines().peekable();
    while let Some(line) = lines.next() {
        let Some(v) = line.trim().strip_prefix(&prefix) else {
            continue;
        };
        let v = v.trim();
        if v.starts_with('>') || v.starts_with('|') {
            return flatten_block_scalar(line, v, &mut lines);
        }
        return v.trim_matches('"').trim_matches('\'').to_string();
    }
    String::new()
}

/// Flatten a block scalar body into a single space-joined line. Continuation
/// lines are those more indented than the field line (blank lines in between
/// are skipped, matching the folded-scalar paragraph reading a summary needs).
fn flatten_block_scalar<'a, I: Iterator<Item = &'a str>>(
    field_line: &str,
    value: &str,
    lines: &mut I,
) -> String {
    // Skip the leading `>`/`|` plus any chomping (`+`/`-`) and indent
    // (digit) indicators; anything left is inline text on the same line.
    let token_len = 1 + value[1..]
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '+' || *c == '-')
        .count();
    let base_indent = field_line.chars().take_while(|c| *c == ' ').count();
    let mut parts: Vec<&str> = Vec::new();
    let inline = value[token_len..].trim();
    if !inline.is_empty() {
        parts.push(inline);
    }
    for cont in lines {
        let trimmed = cont.trim();
        if trimmed.is_empty() {
            continue;
        }
        let indent = cont.chars().take_while(|c| *c == ' ').count();
        if indent <= base_indent {
            break;
        }
        parts.push(trimmed);
    }
    parts.join(" ")
}

// ===== skill.yaml v1 schema =====
//
// Frozen per. Unknown fields are rejected so that typos
// surface at load time instead of silently degrading.

/// Optional `skill.yaml` enhancement manifest. Every field is optional at the
/// serde level; the loader decides which combinations are required.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SkillManifest {
    pub id: Option<String>,
    pub version: Option<String>,
    pub name: Option<String>,
    pub description: Option<String>,
    pub triggers: Option<Triggers>,
    pub requirements: Option<Requirements>,
    pub resources: Option<std::collections::BTreeMap<String, Vec<String>>>,
}

/// Keyword triggers for the v1 keyword resolver.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Triggers {
    #[serde(default)]
    pub keywords: Vec<String>,
}

/// Declared tool dependencies (checked against the ToolRegistry at activation,
/// never against the permission engine).
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Requirements {
    #[serde(default)]
    pub tools: Vec<String>,
}

impl SkillManifest {
    pub fn parse(yaml: &str) -> Result<Self> {
        serde_yaml::from_str(yaml).map_err(|e| Error::Other(format!("skill.yaml parse error: {e}")))
    }
}

/// `id` charset rule: `[a-z0-9-]` (directory-name compatible).
pub fn valid_skill_id(id: &str) -> bool {
    !id.is_empty()
        && id
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '-')
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_and_quoted_single_line_fields() {
        let md = "---\nname: x\ndescription: \"quoted desc\"\nlicense: MIT\n---\n\nbody";
        assert_eq!(parse_frontmatter_field(md, "name"), "x");
        assert_eq!(parse_frontmatter_field(md, "description"), "quoted desc");
        assert_eq!(parse_frontmatter_field(md, "license"), "MIT");
        assert_eq!(parse_frontmatter_field(md, "missing"), "");
        assert_eq!(parse_frontmatter_field("no frontmatter", "name"), "");
        assert_eq!(parse_frontmatter_field("---\nbroken", "name"), "");
    }

    #[test]
    fn folded_scalar_description_is_flattened() {
        let md = "---\nname: alter-cli\ndescription: >-\n  Operate the alter CLI tool — a Rust-based\n  workflow automation tool for scaffolding.\n---\n\n# Alter CLI\n";
        assert_eq!(
            parse_frontmatter_field(md, "description"),
            "Operate the alter CLI tool — a Rust-based workflow automation tool for scaffolding."
        );
        assert_eq!(parse_frontmatter_field(md, "name"), "alter-cli");
    }

    #[test]
    fn plain_folded_and_literal_indicators_all_flatten() {
        let folded = "---\ndescription: >\n  line one\n  line two\nversion: 1.0\n---\n";
        assert_eq!(
            parse_frontmatter_field(folded, "description"),
            "line one line two"
        );
        // the next key must still be readable after a block scalar
        assert_eq!(parse_frontmatter_field(folded, "version"), "1.0");

        let literal = "---\ndescription: |\n  keep\n  lines\n---\n";
        assert_eq!(
            parse_frontmatter_field(literal, "description"),
            "keep lines"
        );

        let chomped_keep = "---\ndescription: |+\n  text\n---\n";
        assert_eq!(parse_frontmatter_field(chomped_keep, "description"), "text");
    }

    #[test]
    fn block_scalar_with_colon_in_body_is_not_truncated() {
        // A continuation line containing `:` must not terminate the scalar.
        let md =
            "---\ndescription: >\n  Use this skill when:\n  (1) writing code\nlicense: MIT\n---\n";
        assert_eq!(
            parse_frontmatter_field(md, "description"),
            "Use this skill when: (1) writing code"
        );
        assert_eq!(parse_frontmatter_field(md, "license"), "MIT");
    }

    #[test]
    fn block_scalar_ends_at_same_indent_key() {
        let md = "---\ndescription: >\n  first\nname: after\n---\n";
        assert_eq!(parse_frontmatter_field(md, "description"), "first");
        assert_eq!(parse_frontmatter_field(md, "name"), "after");
    }
}
