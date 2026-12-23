//! Project-level agent rules loaded from `AGENTS.md` and `.astra/rules/*.md`.

use std::path::{Path, PathBuf};

use astra_permission::texts::TextPack;

/// Cap for AGENTS.md + .astra/rules/*.md injected into the system prompt.
pub const PROJECT_RULES_MAX_BYTES: usize = 32 * 1024;

/// Load project-level agent rules from `AGENTS.md` and `.astra/rules/*.md`
/// (sorted by filename) and render the PROJECT RULES section. Returns `None`
/// when no rule file exists or the project root is unbound, so hosts without
/// project rules see a byte-identical prompt. Read failures degrade with a
/// warning — rules never block a Run. The total injected size is capped at
/// [`PROJECT_RULES_MAX_BYTES`] to protect the context budget.
pub(crate) async fn load_project_rules(
    project_root: Option<&Path>,
    texts: &TextPack,
) -> Option<String> {
    let root = project_root?;
    let mut files: Vec<PathBuf> = Vec::new();
    let agents = root.join("AGENTS.md");
    if agents.is_file() {
        files.push(agents);
    }
    let rules_dir = root.join(".astra").join("rules");
    if let Ok(mut entries) = tokio::fs::read_dir(&rules_dir).await {
        let mut rule_files = Vec::new();
        while let Ok(Some(entry)) = entries.next_entry().await {
            let path = entry.path();
            let is_md = path
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e.eq_ignore_ascii_case("md"));
            if is_md
                && entry
                    .file_type()
                    .await
                    .map(|t| t.is_file())
                    .unwrap_or(false)
            {
                rule_files.push(path);
            }
        }
        rule_files.sort();
        files.extend(rule_files);
    }
    if files.is_empty() {
        return None;
    }

    let mut section = String::from(
        "\n\n---\nPROJECT RULES (from AGENTS.md and .astra/rules/*.md; follow these unless the user overrides them)\n",
    );
    let mut budget = PROJECT_RULES_MAX_BYTES;
    let mut truncated = false;
    for path in files {
        if budget == 0 {
            truncated = true;
            break;
        }
        match tokio::fs::read_to_string(&path).await {
            Ok(content) => {
                let content = content.trim();
                if content.is_empty() {
                    continue;
                }
                let name = path
                    .strip_prefix(root)
                    .unwrap_or(&path)
                    .display()
                    .to_string();
                let header = format!("\n## {name}\n");
                let header_len = header.len();
                if header_len >= budget {
                    truncated = true;
                    break;
                }
                section.push_str(&header);
                budget -= header_len;
                let bytes = content.len();
                if bytes < budget {
                    section.push_str(content);
                    section.push('\n');
                    budget -= bytes + 1;
                } else {
                    let mut end = budget;
                    while end > 0 && !content.is_char_boundary(end) {
                        end -= 1;
                    }
                    section.push_str(&content[..end]);
                    section.push('\n');
                    truncated = true;
                    break;
                }
            }
            Err(e) => {
                tracing::warn!(path = %path.display(), error = %e, "failed to read project rule file; skipping");
            }
        }
    }
    if truncated {
        section.push_str(&texts.project_rules_truncated(PROJECT_RULES_MAX_BYTES));
        section.push('\n');
    }
    section.push_str("---");
    Some(section)
}
