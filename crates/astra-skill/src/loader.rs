//! Skill data model and directory loading.
//!
//! Loading rules:
//! - directory name = skill id; a `SKILL.md` is required
//! - `skill.yaml` is optional; when present it must carry `version` and its
//!   `id` (if set) must match the directory name — violations skip the skill
//!   with a warning instead of failing the whole library
//! - `instructions` is the SKILL.md body with the frontmatter stripped

use crate::manifest::{
    parse_frontmatter_field, validate_skill_name, SkillManifest, SKILL_DESC_MAX_CHARS,
    SKILL_READ_MAX_CHARS,
};
use crate::read_skill_file;
use std::fs;
use std::path::Path;

/// A loaded skill. `instructions` is user content (never localized by us).
#[derive(Debug, Clone)]
pub struct Skill {
    /// Directory name; `[a-z0-9-]` when a `skill.yaml` is present
    pub id: String,
    /// From `skill.yaml` (`"0"` = unversioned, SKILL.md-only skill)
    pub version: String,
    /// Display name (skill.yaml > frontmatter > directory name)
    pub name: String,
    /// Single-line description, capped at `SKILL_DESC_MAX_CHARS`
    pub description: String,
    /// SKILL.md body (frontmatter stripped), capped at `SKILL_READ_MAX_CHARS`
    pub instructions: String,
    /// Keyword triggers from `skill.yaml` (empty = manual activation only)
    pub triggers: Vec<String>,
    /// Declared tool dependencies (activation guard, not permission)
    pub required_tools: Vec<String>,
    /// Declared resource paths (informational; not validated by the loader)
    pub resources: Vec<(String, Vec<String>)>,
}

/// SKILL.md content without its frontmatter block. Input without a
/// frontmatter is returned trimmed as-is.
pub fn strip_frontmatter(content: &str) -> &str {
    let trimmed = content.trim_start();
    if !trimmed.starts_with("---") {
        return trimmed;
    }
    let Some(idx) = trimmed[3..].find("---") else {
        return trimmed;
    };
    trimmed[3 + idx + 3..].trim_start_matches(['\n', '\r'])
}

/// Description truncation for summaries / system prompt (ellipsis-terminated).
pub fn truncate_desc(desc: &str) -> String {
    let desc = desc.trim();
    if desc.chars().count() <= SKILL_DESC_MAX_CHARS {
        return desc.to_string();
    }
    let truncated: String = desc.chars().take(SKILL_DESC_MAX_CHARS).collect();
    format!("{truncated}…")
}

/// Hard char-cap for skill body content injected into the model context.
pub fn truncate_chars(s: &str, max: usize) -> String {
    if s.chars().count() <= max {
        s.to_string()
    } else {
        s.chars().take(max).collect()
    }
}

/// Load every skill under `dir` (non-recursive, hidden dirs skipped).
/// Invalid skills are skipped and reported via warnings; the rest still load.
pub fn load_dir(dir: &Path) -> (Vec<Skill>, Vec<String>) {
    let mut skills = Vec::new();
    let mut warnings = Vec::new();
    let Ok(entries) = fs::read_dir(dir) else {
        warnings.push(format!("skill directory not readable: {}", dir.display()));
        return (skills, warnings);
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if !path.is_dir() {
            continue;
        }
        let dirname = entry.file_name().to_string_lossy().to_string();
        if dirname.starts_with('.') {
            continue;
        }
        match load_one(&path, &dirname) {
            Ok(skill) => skills.push(skill),
            Err(warning) => warnings.push(warning),
        }
    }
    skills.sort_by(|a, b| a.id.cmp(&b.id));
    (skills, warnings)
}

fn load_one(skill_dir: &Path, dirname: &str) -> std::result::Result<Skill, String> {
    if let Err(e) = validate_skill_name(dirname) {
        return Err(format!("skip skill '{dirname}': {e}"));
    }
    let md = read_skill_file(skill_dir, "SKILL.md")
        .map_err(|e| format!("skip skill '{dirname}': SKILL.md missing or unreadable: {e}"))?;

    let fm_name = parse_frontmatter_field(&md, "name");
    let fm_desc = parse_frontmatter_field(&md, "description");
    let instructions = truncate_chars(strip_frontmatter(&md).trim_start(), SKILL_READ_MAX_CHARS);

    let yaml_path = skill_dir.join("skill.yaml");
    // A dangling symlink is an invalid manifest, not an absent optional file.
    let has_yaml = match fs::symlink_metadata(&yaml_path) {
        Ok(_) => true,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => false,
        Err(e) => {
            return Err(format!(
                "skip skill '{dirname}': skill.yaml unreadable: {e}"
            ))
        }
    };
    let (name, description, version, triggers, required_tools, resources) = if has_yaml {
        let yaml = read_skill_file(skill_dir, "skill.yaml")
            .map_err(|e| format!("skip skill '{dirname}': skill.yaml unreadable: {e}"))?;
        let m = SkillManifest::parse(&yaml).map_err(|e| format!("skip skill '{dirname}': {e}"))?;
        if let Some(id) = &m.id {
            if !crate::manifest::valid_skill_id(id) {
                return Err(format!(
                    "skip skill '{dirname}': skill.yaml id '{id}' must match [a-z0-9-]"
                ));
            }
            if id != dirname {
                return Err(format!(
                    "skip skill '{dirname}': skill.yaml id '{id}' differs from directory name"
                ));
            }
        }
        let version = m
            .version
            .clone()
            .ok_or_else(|| format!("skip skill '{dirname}': skill.yaml missing version"))?;
        let name = m
            .name
            .clone()
            .filter(|n| !n.trim().is_empty())
            .unwrap_or(fm_name);
        let description = m
            .description
            .clone()
            .filter(|d| !d.trim().is_empty())
            .unwrap_or(fm_desc);
        let triggers = m
            .triggers
            .map(|t| t.keywords)
            .unwrap_or_default()
            .into_iter()
            .filter(|k| !k.trim().is_empty())
            .collect::<Vec<_>>();
        let required_tools = m
            .requirements
            .map(|r| {
                r.tools
                    .into_iter()
                    .filter(|t| !t.trim().is_empty())
                    .collect()
            })
            .unwrap_or_default();
        let resources = m
            .resources
            .map(|r| r.into_iter().collect())
            .unwrap_or_default();
        (
            name,
            description,
            version,
            triggers,
            required_tools,
            resources,
        )
    } else {
        (
            fm_name,
            fm_desc,
            "0".to_string(),
            Vec::new(),
            Vec::new(),
            Vec::new(),
        )
    };

    let name = if name.trim().is_empty() {
        dirname.to_string()
    } else {
        name
    };
    Ok(Skill {
        id: dirname.to_string(),
        version,
        name,
        description: truncate_desc(&description),
        instructions,
        triggers,
        required_tools,
        resources,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp_dir(tag: &str) -> std::path::PathBuf {
        let dir =
            std::env::temp_dir().join(format!("astra-skill-loader-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn write_skill(root: &Path, name: &str, md: &str, yaml: Option<&str>) {
        let dir = root.join(name);
        fs::create_dir_all(&dir).unwrap();
        fs::write(dir.join("SKILL.md"), md).unwrap();
        if let Some(y) = yaml {
            fs::write(dir.join("skill.yaml"), y).unwrap();
        }
    }

    // old_skill_without_yaml_works: the SKILL.md-only path must keep working
    #[test]
    fn skill_load_markdown_only() {
        let dir = tmp_dir("md");
        write_skill(
            &dir,
            "demo",
            "---\nname: demo\ndescription: 演示技能\n---\n\n# demo\n\n步骤内容",
            None,
        );
        let (skills, warnings) = load_dir(&dir);
        assert!(warnings.is_empty());
        assert_eq!(skills.len(), 1);
        let s = &skills[0];
        assert_eq!(s.id, "demo");
        assert_eq!(s.version, "0");
        assert_eq!(s.name, "demo");
        assert_eq!(s.description, "演示技能");
        assert!(s.instructions.contains("步骤内容"));
        assert!(!s.instructions.contains("---"));
        assert!(s.triggers.is_empty() && s.required_tools.is_empty());
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn markdown_without_frontmatter_keeps_full_body() {
        let dir = tmp_dir("nofm");
        write_skill(&dir, "plain", "只有正文", None);
        let (skills, _) = load_dir(&dir);
        assert_eq!(skills[0].instructions, "只有正文");
        assert_eq!(
            skills[0].name, "plain",
            "fall back to directory name when frontmatter has no name"
        );
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn skill_yaml_optional_enhancement() {
        let dir = tmp_dir("yaml");
        write_skill(
            &dir,
            "bid-writer",
            "---\nname: fm名\ndescription: fm描述\n---\n\n正文",
            Some(
                "id: bid-writer\nversion: \"1\"\nname: 投标文件助手\ndescription: 自动生成投标文件\n\
                 triggers:\n  keywords:\n    - 招标\n    - 投标\n\
                 requirements:\n  tools:\n    - pdf_reader\n\
                 resources:\n  templates:\n    - templates/\n",
            ),
        );
        let (skills, warnings) = load_dir(&dir);
        assert!(warnings.is_empty(), "{warnings:?}");
        let s = &skills[0];
        assert_eq!(s.version, "1");
        assert_eq!(s.name, "投标文件助手", "yaml overrides frontmatter");
        assert_eq!(s.description, "自动生成投标文件");
        assert_eq!(s.triggers, vec!["招标", "投标"]);
        assert_eq!(s.required_tools, vec!["pdf_reader"]);
        assert_eq!(
            s.resources,
            vec![("templates".into(), vec!["templates/".into()])]
        );
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn yaml_id_mismatch_or_missing_version_skips_skill_with_warning() {
        let dir = tmp_dir("strict");
        write_skill(
            &dir,
            "a",
            "---\nname: a\ndescription: x\n---\nbody",
            Some("id: b\nversion: \"1\""),
        );
        write_skill(
            &dir,
            "b",
            "---\nname: b\ndescription: x\n---\nbody",
            Some("id: b"),
        );
        write_skill(&dir, "c", "---\nname: c\ndescription: x\n---\nbody", None);
        let (skills, warnings) = load_dir(&dir);
        assert_eq!(skills.len(), 1, "only c survived");
        assert_eq!(skills[0].id, "c");
        assert_eq!(warnings.len(), 2, "{warnings:?}");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn skill_yaml_unknown_field_is_rejected() {
        // Frozen protocol: unknown fields fail parsing instead of degrading
        // silently
        let dir = tmp_dir("unknown");
        write_skill(
            &dir,
            "typo",
            "---\nname: typo\ndescription: x\n---\nbody",
            Some("id: typo\nversion: \"1\"\ncapabilityies:\n  - pdf"),
        );
        let (skills, warnings) = load_dir(&dir);
        assert!(
            skills.is_empty(),
            "unknown field must reject the whole skill"
        );
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].contains("unknown field"), "{warnings:?}");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn missing_skill_md_is_skipped_and_hidden_dirs_ignored() {
        let dir = tmp_dir("skip");
        fs::create_dir_all(dir.join("empty")).unwrap();
        fs::create_dir_all(dir.join(".hidden")).unwrap();
        write_skill(&dir, "ok", "正文", None);
        let (skills, warnings) = load_dir(&dir);
        assert_eq!(skills.len(), 1);
        assert_eq!(skills[0].id, "ok");
        assert_eq!(warnings.len(), 1);
        assert!(warnings[0].contains("empty"));
        fs::remove_dir_all(&dir).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn escaped_manifests_and_invalid_yaml_do_not_block_healthy_skills() {
        use std::os::unix::fs::symlink;

        let dir = tmp_dir("boundary");
        write_skill(&dir, "healthy", "healthy body", None);
        write_skill(&dir, "escaped-md", "unused", None);
        write_skill(&dir, "escaped-yaml", "unused", None);
        write_skill(&dir, "dangling-yaml", "unused", None);
        write_skill(&dir, "malformed", "unused", Some("version: ["));
        write_skill(&dir, "internal", "unused", None);
        // A sibling with a shared prefix must not count as inside the skill.
        fs::create_dir_all(dir.join("escaped-md-sibling")).unwrap();
        fs::write(dir.join("escaped-md-sibling/SKILL.md"), "sibling body").unwrap();
        fs::write(dir.join("external.yaml"), "version: '1'").unwrap();
        fs::remove_file(dir.join("escaped-md/SKILL.md")).unwrap();
        symlink(
            "../escaped-md-sibling/SKILL.md",
            dir.join("escaped-md/SKILL.md"),
        )
        .unwrap();
        symlink("../external.yaml", dir.join("escaped-yaml/skill.yaml")).unwrap();
        symlink("../missing.yaml", dir.join("dangling-yaml/skill.yaml")).unwrap();
        fs::create_dir_all(dir.join("internal/docs")).unwrap();
        fs::write(dir.join("internal/docs/body.md"), "internal body").unwrap();
        fs::write(dir.join("internal/docs/manifest.yaml"), "version: '2'").unwrap();
        fs::remove_file(dir.join("internal/SKILL.md")).unwrap();
        symlink("docs/body.md", dir.join("internal/SKILL.md")).unwrap();
        symlink("docs/manifest.yaml", dir.join("internal/skill.yaml")).unwrap();

        let (skills, warnings) = load_dir(&dir);
        assert_eq!(
            skills.iter().map(|s| s.id.as_str()).collect::<Vec<_>>(),
            ["escaped-md-sibling", "healthy", "internal"]
        );
        assert_eq!(skills[2].instructions, "internal body");
        assert_eq!(skills[2].version, "2");
        assert_eq!(warnings.len(), 4, "{warnings:?}");
        for name in ["escaped-md", "escaped-yaml", "dangling-yaml", "malformed"] {
            assert!(
                warnings
                    .iter()
                    .any(|w| w.contains(&format!("skip skill '{name}':"))),
                "{warnings:?}"
            );
        }
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn long_description_and_instructions_are_capped() {
        let dir = tmp_dir("cap");
        write_skill(
            &dir,
            "big",
            &format!(
                "---\nname: big\ndescription: {}\n---\n{}",
                "长".repeat(200),
                "字".repeat(SKILL_READ_MAX_CHARS + 500)
            ),
            None,
        );
        let (skills, _) = load_dir(&dir);
        assert_eq!(skills[0].instructions.chars().count(), SKILL_READ_MAX_CHARS);
        assert!(skills[0].description.chars().count() <= SKILL_DESC_MAX_CHARS + 1);
        fs::remove_dir_all(&dir).unwrap();
    }
}
