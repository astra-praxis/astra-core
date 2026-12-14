//! Skill tools: list_skills / read_skill (read-only: discover and read the
//! user's skill library).
//!
//! Writing (create/import/sync/delete) happens only in the host's "My Skills"
//! page. The single implementation of validation / frontmatter parsing /
//! truncation lives in the astra-skill crate (Skill v1 protocol); it is
//! re-exported here to keep the host's import paths unchanged. See astra-skill
//! for manifests/loading/parsing.

use crate::manifest::{ToolCategory, ToolRisk};
use crate::tool::{AgentTool, ToolContext, ToolOutput};
use astra_error::{Error, Result};
use astra_skill::read_skill_file;
use async_trait::async_trait;
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};

pub use astra_skill::{
    parse_frontmatter_field, truncate_desc, validate_rel_path, validate_skill_name,
    SKILL_DESC_MAX_CHARS, SKILL_READ_MAX_CHARS,
};

/// Lightweight summary for the agent side (injected into the system prompt / frontend)
#[derive(Debug, Clone)]
pub struct SkillSummary {
    pub name: String,
    pub description: String,
}

fn skill_description(skill_dir: &Path) -> String {
    read_skill_file(skill_dir, "SKILL.md")
        .map(|c| parse_frontmatter_field(&c, "description"))
        .unwrap_or_default()
}

/// Summary list for the agent (name = directory name, description = SKILL.md frontmatter)
pub fn summary_in(dir: &Path) -> Vec<SkillSummary> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut skills: Vec<SkillSummary> = entries
        .flatten()
        .filter_map(|e| {
            let path = e.path();
            if !path.is_dir() {
                return None;
            }
            let name = e.file_name().to_string_lossy().to_string();
            if name.starts_with('.') {
                return None;
            }
            Some(SkillSummary {
                description: skill_description(&path),
                name,
            })
        })
        .collect();
    skills.sort_by(|a, b| a.name.cmp(&b.name));
    skills
}

/// Summary list merged across multiple skill libraries in priority order
/// (earlier directories win on duplicate names): project skills → global
/// library → built-ins. Sorted by name for stable output.
pub fn summary_in_dirs(dirs: &[PathBuf]) -> Vec<SkillSummary> {
    let mut seen = std::collections::HashSet::new();
    let mut skills: Vec<SkillSummary> = Vec::new();
    for dir in dirs {
        for s in summary_in(dir) {
            if seen.insert(s.name.clone()) {
                skills.push(s);
            }
        }
    }
    skills.sort_by(|a, b| a.name.cmp(&b.name));
    skills
}

/// Read skill content: SKILL.md by default; a skill-relative path may be given. Overlong content is truncated.
pub fn read_skill_content(
    dir: &Path,
    name: &str,
    file: Option<&str>,
) -> std::result::Result<String, String> {
    validate_skill_name(name)?;
    let skill_dir = dir.join(name.trim());
    if !skill_dir.is_dir() {
        return Err(format!("skill '{name}' does not exist"));
    }
    let rel = file.unwrap_or("SKILL.md");
    let content =
        read_skill_file(&skill_dir, rel).map_err(|e| format!("failed to read skill file: {e}"))?;
    if content.chars().count() > SKILL_READ_MAX_CHARS {
        let truncated: String = content.chars().take(SKILL_READ_MAX_CHARS).collect();
        return Ok(format!(
            "{truncated}\n\n(Content exceeds {SKILL_READ_MAX_CHARS} characters and has been truncated; to read more, use the file parameter to read per file)"
        ));
    }
    Ok(content)
}

/// Multi-library read: the first directory (highest priority) containing the
/// skill wins, so a project-level skill shadows a global one of the same name.
pub fn read_skill_content_in_dirs(
    dirs: &[PathBuf],
    name: &str,
    file: Option<&str>,
) -> std::result::Result<String, String> {
    validate_skill_name(name)?;
    for dir in dirs {
        if dir.join(name.trim()).is_dir() {
            return read_skill_content(dir, name, file);
        }
    }
    Err(format!("skill '{name}' does not exist"))
}

struct ListSkills {
    dirs: Vec<PathBuf>,
}

#[async_trait]
impl AgentTool for ListSkills {
    fn name(&self) -> &str {
        "list_skills"
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Skill
    }

    fn risk(&self) -> ToolRisk {
        ToolRisk::Low
    }
    fn description(&self) -> &str {
        "List the user's skill library (name + description). When a task relates to a \
         skill, use read_skill to read its full instructions and follow them"
    }
    fn parameters_schema(&self) -> Value {
        json!({ "type": "object", "properties": {} })
    }
    async fn call(&self, _args: Value, _ctx: &ToolContext) -> Result<ToolOutput> {
        let skills = tokio::task::spawn_blocking({
            let dirs = self.dirs.clone();
            move || summary_in_dirs(&dirs)
        })
        .await
        .map_err(|e| Error::tool("list_skills", e.to_string()))?;

        if skills.is_empty() {
            return Ok(ToolOutput::from("the skill library is empty".to_string()));
        }
        let mut out = String::from("Available skills:\n");
        for s in skills {
            out.push_str(&format!(
                "- {}: {}\n",
                s.name,
                truncate_desc(&s.description)
            ));
        }
        Ok(ToolOutput::from(out))
    }
}

struct ReadSkill {
    dirs: Vec<PathBuf>,
}

#[async_trait]
impl AgentTool for ReadSkill {
    fn name(&self) -> &str {
        "read_skill"
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Skill
    }

    fn risk(&self) -> ToolRisk {
        ToolRisk::Low
    }
    fn description(&self) -> &str {
        "Read a skill's instruction document (SKILL.md by default). Use list_skills or \
         the skill list in the system prompt to determine the skill name first"
    }
    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "name": { "type": "string", "description": "Skill name (the name used at / invocation)" },
                "file": { "type": "string", "description": "Optional: skill-relative path, SKILL.md by default" }
            },
            "required": ["name"]
        })
    }
    async fn call(&self, args: Value, _ctx: &ToolContext) -> Result<ToolOutput> {
        let name = args
            .get("name")
            .and_then(|v| v.as_str())
            .ok_or_else(|| Error::tool("read_skill", "missing name"))?;
        let file = args.get("file").and_then(|v| v.as_str());
        let dirs = self.dirs.clone();
        let name = name.to_string();
        let file = file.map(|s| s.to_string());
        let content = tokio::task::spawn_blocking(move || {
            read_skill_content_in_dirs(&dirs, &name, file.as_deref())
        })
        .await
        .map_err(|e| Error::tool("read_skill", e.to_string()))?
        .map_err(|e| Error::tool("read_skill", e))?;
        Ok(ToolOutput::from(content))
    }
}

/// Register the skill tools (no project root needed; usable in plain chat).
pub fn register(reg: crate::tool::ToolRegistry, dir: &Path) -> crate::tool::ToolRegistry {
    register_dirs(reg, &[dir.to_path_buf()])
}

/// Register with multiple skill libraries searched in priority order (project
/// skills first, then the global library). Duplicate names resolve to the
/// first directory that defines them.
pub fn register_dirs(
    reg: crate::tool::ToolRegistry,
    dirs: &[PathBuf],
) -> crate::tool::ToolRegistry {
    let dirs = dirs.to_vec();
    reg.register(ListSkills { dirs: dirs.clone() })
        .register(ReadSkill { dirs })
}

/// Layered skill directories for a host: project `.astra/skills` if a project
/// root exists, then the user library `<astra_home>/skills`. Earlier entries
/// win on duplicate skill names.
pub fn layered_dirs(project_root: Option<&Path>, astra_home: &Path) -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(root) = project_root {
        dirs.push(root.join(".astra").join("skills"));
    }
    dirs.push(astra_home.join("skills"));
    dirs
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tmp_dir(tag: &str) -> PathBuf {
        let dir =
            std::env::temp_dir().join(format!("astra-tools-skills-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn ctx() -> ToolContext {
        ToolContext {
            project_root: None,
            bridge: std::sync::Arc::new(astra_permission::AutoBridge(
                astra_permission::Decision::Allow,
            )),
            cancelled: tokio_util::sync::CancellationToken::new(),

            deadline: None,
            run_id: None,
            tool_call_id: None,
        }
    }

    #[test]
    fn frontmatter_parsing_extracts_quoted_fields() {
        let md = "---\nname: \"demo\"\ndescription: 测试技能\n---\n\n正文";
        assert_eq!(parse_frontmatter_field(md, "name"), "demo");
        assert_eq!(parse_frontmatter_field(md, "description"), "测试技能");
        assert_eq!(parse_frontmatter_field("无 frontmatter", "name"), "");
        assert_eq!(parse_frontmatter_field("---\n未闭合", "name"), "");
    }

    #[test]
    fn validators_reject_bad_names_and_paths() {
        assert!(validate_skill_name("").is_err());
        assert!(validate_skill_name(".hidden").is_err());
        assert!(validate_skill_name("..").is_err());
        assert!(validate_skill_name("a/b").is_err());
        assert!(validate_skill_name("a\\b").is_err());
        assert!(validate_skill_name(" demo ").is_ok());

        assert!(validate_rel_path("/abs").is_err());
        assert!(validate_rel_path("../up").is_err());
        assert!(validate_rel_path("a\\b").is_err());
        assert!(validate_rel_path("").is_err());
        assert!(validate_rel_path("docs/ref.md").is_ok());
    }

    #[test]
    fn truncate_desc_limits_length() {
        let long = "长".repeat(200);
        let out = truncate_desc(&long);
        assert_eq!(out.chars().count(), SKILL_DESC_MAX_CHARS + 1); // includes the ellipsis
        assert!(out.ends_with('…'));
        assert_eq!(truncate_desc("短描述"), "短描述");
    }

    #[tokio::test]
    async fn summary_and_read_roundtrip() {
        let dir = tmp_dir("roundtrip");
        fs::create_dir_all(dir.join("demo")).unwrap();
        fs::write(
            dir.join("demo/SKILL.md"),
            "---\nname: demo\ndescription: 演示技能\n---\n\n# demo\n\n步骤内容",
        )
        .unwrap();
        fs::create_dir_all(dir.join("demo/docs")).unwrap();
        fs::write(dir.join("demo/docs/ref.md"), "参考内容").unwrap();
        // Hidden directories should be skipped
        fs::create_dir_all(dir.join(".hidden")).unwrap();

        let skills = summary_in(&dir);
        assert_eq!(skills.len(), 1);
        assert_eq!(skills[0].name, "demo");
        assert_eq!(skills[0].description, "演示技能");

        let content = read_skill_content(&dir, "demo", None).unwrap();
        assert!(content.contains("步骤内容"));
        let ref_doc = read_skill_content(&dir, "demo", Some("docs/ref.md")).unwrap();
        assert_eq!(ref_doc, "参考内容");

        // Tool layer
        let tool_out = ReadSkill {
            dirs: vec![dir.clone()],
        }
        .call(json!({"name": "demo"}), &ctx())
        .await
        .unwrap();
        assert!(tool_out.content.contains("步骤内容"));

        let list_out = ListSkills {
            dirs: vec![dir.clone()],
        }
        .call(json!({}), &ctx())
        .await
        .unwrap();
        assert!(list_out.content.contains("- demo: 演示技能"));

        fs::remove_dir_all(&dir).unwrap();
    }

    #[tokio::test]
    async fn read_rejects_traversal_and_missing_skill() {
        let dir = tmp_dir("reject");
        fs::create_dir_all(dir.join("demo")).unwrap();
        fs::write(dir.join("demo/SKILL.md"), "x").unwrap();

        assert!(read_skill_content(&dir, "demo", Some("../../etc/passwd")).is_err());
        assert!(read_skill_content(&dir, "missing", None).is_err());
        // Symlink escape
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink("/etc", dir.join("demo/link")).unwrap();
            assert!(read_skill_content(&dir, "demo", Some("link/passwd")).is_err());
        }
        fs::remove_dir_all(&dir).unwrap();
    }

    #[cfg(unix)]
    #[tokio::test]
    async fn read_tool_enforces_manifest_and_resource_symlink_boundaries() {
        use std::os::unix::fs::symlink;

        let dir = tmp_dir("symlink-boundary");
        for name in ["escaped", "escaped-sibling", "internal", "healthy"] {
            fs::create_dir_all(dir.join(name)).unwrap();
        }
        let secret = "---\ndescription: outside secret\n---\nprivate body";
        fs::write(dir.join("escaped-sibling/SKILL.md"), secret).unwrap();
        fs::write(dir.join("escaped-sibling/skill.yaml"), "version: '1'").unwrap();
        symlink("../escaped-sibling/SKILL.md", dir.join("escaped/SKILL.md")).unwrap();
        symlink(
            "../escaped-sibling/skill.yaml",
            dir.join("escaped/skill.yaml"),
        )
        .unwrap();
        symlink("../escaped-sibling", dir.join("escaped/docs")).unwrap();
        fs::create_dir_all(dir.join("internal/docs")).unwrap();
        fs::write(dir.join("internal/docs/body.md"), "internal body").unwrap();
        fs::write(dir.join("internal/docs/manifest.yaml"), "version: '2'").unwrap();
        symlink("docs/body.md", dir.join("internal/SKILL.md")).unwrap();
        symlink("docs/manifest.yaml", dir.join("internal/skill.yaml")).unwrap();
        fs::write(dir.join("healthy/SKILL.md"), "healthy body").unwrap();

        let tool = ReadSkill {
            dirs: vec![dir.clone()],
        };
        for file in ["SKILL.md", "skill.yaml", "docs/SKILL.md"] {
            assert!(tool
                .call(json!({"name": "escaped", "file": file}), &ctx())
                .await
                .is_err());
        }
        assert!(tool.call(json!({"name": "escaped"}), &ctx()).await.is_err());
        for (file, expected) in [
            ("SKILL.md", "internal body"),
            ("skill.yaml", "version: '2'"),
            ("docs/body.md", "internal body"),
        ] {
            let output = tool
                .call(json!({"name": "internal", "file": file}), &ctx())
                .await
                .unwrap();
            assert_eq!(output.content, expected);
        }
        assert_eq!(
            tool.call(json!({"name": "healthy"}), &ctx())
                .await
                .unwrap()
                .content,
            "healthy body"
        );
        let summaries = summary_in(&dir);
        assert!(summaries
            .iter()
            .find(|s| s.name == "escaped")
            .unwrap()
            .description
            .is_empty());
        assert!(summaries.iter().any(|s| s.name == "healthy"));

        // A linked skill root is itself the boundary, not its parent library.
        symlink("internal", dir.join("linked-root")).unwrap();
        assert_eq!(
            read_skill_content(&dir, "linked-root", None).unwrap(),
            "internal body"
        );
        fs::remove_dir_all(&dir).unwrap();
    }

    #[tokio::test]
    async fn long_content_is_truncated() {
        let dir = tmp_dir("trunc");
        fs::create_dir_all(dir.join("big")).unwrap();
        fs::write(
            dir.join("big/SKILL.md"),
            "字".repeat(SKILL_READ_MAX_CHARS + 500),
        )
        .unwrap();
        let out = ReadSkill {
            dirs: vec![dir.clone()],
        }
        .call(json!({"name": "big"}), &ctx())
        .await
        .unwrap();
        assert!(out.content.contains("truncated"));
        fs::remove_dir_all(&dir).unwrap();
    }

    #[tokio::test]
    async fn empty_library_reports_empty() {
        let dir = tmp_dir("empty");
        let out = ListSkills {
            dirs: vec![dir.clone()],
        }
        .call(json!({}), &ctx())
        .await
        .unwrap();
        assert_eq!(out.content, "the skill library is empty");
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn layered_dirs_puts_project_first() {
        let home = Path::new("/home/u/.astra");
        let root = Path::new("/work/proj");
        let dirs = layered_dirs(Some(root), home);
        assert_eq!(
            dirs,
            vec![root.join(".astra").join("skills"), home.join("skills"),]
        );
        assert_eq!(layered_dirs(None, home), vec![home.join("skills")]);
    }

    #[tokio::test]
    async fn multiple_libraries_merge_with_project_priority() {
        let project = tmp_dir("multi-project");
        let global = tmp_dir("multi-global");
        fs::create_dir_all(project.join("shared")).unwrap();
        fs::write(
            project.join("shared/SKILL.md"),
            "---\ndescription: project version\n---\nproject body",
        )
        .unwrap();
        fs::create_dir_all(project.join("only-project")).unwrap();
        fs::write(project.join("only-project/SKILL.md"), "project only").unwrap();
        fs::create_dir_all(global.join("shared")).unwrap();
        fs::write(
            global.join("shared/SKILL.md"),
            "---\ndescription: global version\n---\nglobal body",
        )
        .unwrap();
        fs::create_dir_all(global.join("only-global")).unwrap();
        fs::write(global.join("only-global/SKILL.md"), "global only").unwrap();

        let dirs = vec![project.clone(), global.clone()];
        let list = ListSkills { dirs: dirs.clone() }
            .call(json!({}), &ctx())
            .await
            .unwrap();
        // Both libraries merge; the duplicate name appears once with the
        // project description.
        assert!(list.content.contains("only-project"), "{}", list.content);
        assert!(list.content.contains("only-global"), "{}", list.content);
        assert!(
            list.content.contains("shared: project version"),
            "{}",
            list.content
        );
        assert_eq!(list.content.matches("shared:").count(), 1);

        // Read resolves the shadowed name to the project copy, and a
        // global-only skill is still reachable.
        let shared = ReadSkill { dirs: dirs.clone() }
            .call(json!({"name": "shared"}), &ctx())
            .await
            .unwrap();
        assert!(
            shared.content.contains("project body") && !shared.content.contains("global body"),
            "project skill must shadow the global one: {}",
            shared.content
        );
        let global_only = ReadSkill { dirs }
            .call(json!({"name": "only-global"}), &ctx())
            .await
            .unwrap();
        assert!(
            global_only.content.contains("global only"),
            "{}",
            global_only.content
        );

        fs::remove_dir_all(&project).unwrap();
        fs::remove_dir_all(&global).unwrap();
    }
}
