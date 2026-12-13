//! # astra-skill
//!
//! Skill capability package protocol.
//!
//! A skill is a directory with a required `SKILL.md` (frontmatter carries the
//! minimal manifest) plus an optional `skill.yaml` enhancement (triggers,
//! tool requirements, resources). Skills are instruction packages, never
//! executable code, never permission granters.
//!
//! Layering: depends only on `astra-error`; consumed by `astra-tools`
//! (shared validators, kept here as the single source of truth) and
//! `astra-core` (activation + system prompt injection).

pub mod loader;
pub mod manifest;
mod reader;
pub mod registry;

pub use reader::read_skill_file;

pub use loader::{strip_frontmatter, truncate_chars, truncate_desc, Skill};
pub use manifest::{
    parse_frontmatter_field, validate_rel_path, validate_skill_name, SkillManifest,
    SKILL_DESC_MAX_CHARS, SKILL_READ_MAX_CHARS,
};
pub use registry::{LoadedSkills, SkillRegistry};
