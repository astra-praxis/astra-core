//! Skill library: id-indexed registry plus the v1 keyword resolver.
//!
//! The resolver is intentionally dumb: substring match of manifest keywords
//! against user input (ASCII case-insensitive). Multiple hits resolve to the
//! lowest id.

use crate::loader::{load_dir, Skill};
use std::collections::BTreeMap;
use std::path::Path;

/// Load outcome: the registry plus per-skill skip warnings.
pub struct LoadedSkills {
    pub registry: SkillRegistry,
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone, Default)]
pub struct SkillRegistry {
    skills: BTreeMap<String, Skill>,
}

impl SkillRegistry {
    /// Load the skill library under `dir` (missing dir = empty registry).
    pub fn load(dir: &Path) -> LoadedSkills {
        let (skills, warnings) = load_dir(dir);
        let skills: BTreeMap<String, Skill> =
            skills.into_iter().map(|s| (s.id.clone(), s)).collect();
        LoadedSkills {
            registry: Self { skills },
            warnings,
        }
    }

    pub fn find(&self, id: &str) -> Option<&Skill> {
        self.skills.get(id)
    }

    pub fn names(&self) -> Vec<&str> {
        self.skills.keys().map(String::as_str).collect()
    }

    pub fn len(&self) -> usize {
        self.skills.len()
    }

    pub fn is_empty(&self) -> bool {
        self.skills.is_empty()
    }

    /// v1 keyword resolver: any trigger keyword contained in the input wins.
    /// Ties resolve to the lowest skill id. Returns `None` on empty input or
    /// no hit; skills without triggers are never auto-matched.
    pub fn resolve(&self, input: &str) -> Option<&Skill> {
        let input = input.trim().to_lowercase();
        if input.is_empty() {
            return None;
        }
        self.skills.values().find(|s| {
            s.triggers
                .iter()
                .any(|k| input.contains(&k.trim().to_lowercase()))
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::loader::Skill;

    fn skill(id: &str, triggers: &[&str]) -> Skill {
        Skill {
            id: id.to_string(),
            version: "1".into(),
            name: id.to_string(),
            description: "d".into(),
            instructions: "i".into(),
            triggers: triggers.iter().map(|s| s.to_string()).collect(),
            required_tools: vec![],
            resources: vec![],
        }
    }

    fn reg(skills: Vec<Skill>) -> SkillRegistry {
        SkillRegistry {
            skills: skills.into_iter().map(|s| (s.id.clone(), s)).collect(),
        }
    }

    #[test]
    fn keyword_match_resolves_skill() {
        let r = reg(vec![skill("bid-writer", &["招标", "投标"])]);
        let hit = r.resolve("帮我制作一个投标文件").unwrap();
        assert_eq!(hit.id, "bid-writer");
    }

    #[test]
    fn keyword_match_is_ascii_case_insensitive() {
        let r = reg(vec![skill("pdf", &["PDF"])]);
        assert_eq!(r.resolve("extract the pdf here").unwrap().id, "pdf");
    }

    #[test]
    fn multiple_hits_resolve_to_lowest_id_deterministically() {
        let r = reg(vec![skill("zeta", &["文档"]), skill("alpha", &["文档"])]);
        assert_eq!(r.resolve("生成文档").unwrap().id, "alpha");
    }

    #[test]
    fn no_trigger_no_match_and_empty_input_is_none() {
        let r = reg(vec![skill("manual", &[])]);
        assert!(
            r.resolve("任何输入").is_none(),
            "skills without triggers never auto-match"
        );
        assert!(reg(vec![skill("a", &["x"])]).resolve("   ").is_none());
        assert!(reg(vec![]).resolve("anything").is_none());
    }

    #[test]
    fn find_and_names_are_id_indexed() {
        let r = reg(vec![skill("b", &[]), skill("a", &[])]);
        assert_eq!(r.names(), vec!["a", "b"]);
        assert_eq!(r.find("a").unwrap().id, "a");
        assert!(r.find("missing").is_none());
        assert_eq!(r.len(), 2);
        assert!(!r.is_empty());
    }

    #[test]
    fn load_missing_directory_yields_empty_registry_with_warning() {
        let out = SkillRegistry::load(Path::new("/nonexistent/astra-skill-test"));
        assert!(out.registry.is_empty());
        assert_eq!(out.warnings.len(), 1);
    }
}
