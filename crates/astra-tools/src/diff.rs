//! Minimal line-level diff used for edit_file artifact previews/metadata.
//!
//! A full LCS over lines is used; inputs are small (a single replacement
//! region), so O(n*m) memory is acceptable. This is intentionally the only
//! diff computation in core: richer formats (PDF/docx) stay out — core only
//! defines Artifact shapes.

/// Result of `line_diff`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LineDiff {
    /// Lines added by the change
    pub insertions: usize,
    /// Lines removed by the change
    pub deletions: usize,
    /// Rendered diff (`- old` / `+ new` lines, in order); `None` when the
    /// texts are identical.
    pub preview: Option<String>,
}

/// Max rendered characters per diff line; longer lines (minified bundles,
/// long prose) are clipped so one hunk cannot flood the context.
pub(crate) const DIFF_LINE_CLIP: usize = 240;
/// Max rendered diff lines; beyond this the output is truncated with a marker.
pub(crate) const DIFF_MAX_LINES: usize = 400;
/// Middle-region size (after common prefix/suffix trimming) above which the
/// LCS is skipped and the whole middle is reported as one replace block —
/// keeps memory bounded for pathological rewrites.
const DIFF_LCS_LIMIT: usize = 1000;

/// Compare two texts line by line and produce changed-line stats plus a
/// condensed preview containing only the changed lines.
pub fn line_diff(old: &str, new: &str) -> LineDiff {
    let old_lines: Vec<&str> = old.lines().collect();
    let new_lines: Vec<&str> = new.lines().collect();
    let (m, n) = (old_lines.len(), new_lines.len());

    // table[i][j] = LCS length of old_lines[i..] and new_lines[j..]
    let mut table = vec![vec![0usize; n + 1]; m + 1];
    for i in (0..m).rev() {
        for j in (0..n).rev() {
            table[i][j] = if old_lines[i] == new_lines[j] {
                table[i + 1][j + 1] + 1
            } else {
                table[i + 1][j].max(table[i][j + 1])
            };
        }
    }

    let mut ops: Vec<String> = Vec::new();
    let (mut i, mut j) = (0, 0);
    let (mut insertions, mut deletions) = (0usize, 0usize);
    while i < m && j < n {
        if old_lines[i] == new_lines[j] {
            i += 1;
            j += 1;
        } else if table[i + 1][j] >= table[i][j + 1] {
            ops.push(format!("- {}", old_lines[i]));
            deletions += 1;
            i += 1;
        } else {
            ops.push(format!("+ {}", new_lines[j]));
            insertions += 1;
            j += 1;
        }
    }
    while i < m {
        ops.push(format!("- {}", old_lines[i]));
        deletions += 1;
        i += 1;
    }
    while j < n {
        ops.push(format!("+ {}", new_lines[j]));
        insertions += 1;
        j += 1;
    }

    LineDiff {
        insertions,
        deletions,
        preview: if ops.is_empty() {
            None
        } else {
            Some(ops.join("\n"))
        },
    }
}

/// One contiguous change region in absolute line coordinates (0-based,
/// half-open).
#[derive(Debug, Clone, Copy)]
struct ChangeRegion {
    old_start: usize,
    old_end: usize,
    new_start: usize,
    new_end: usize,
}

/// Rendered unified diff plus whole-change line stats.
///
/// The stats are counted from the change regions *before* line clipping / the
/// [`DIFF_MAX_LINES`] truncation marker, so they stay accurate for very large
/// edits (previously they were recounted from the truncated text and capped at
/// ~400 lines).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UnifiedDiff {
    /// Rendered unified diff text (clipped/truncated for display).
    pub text: String,
    /// Total added lines in the change (untruncated).
    pub insertions: usize,
    /// Total removed lines in the change (untruncated).
    pub deletions: usize,
}

/// Render a unified diff (hunks with `@@ -a,b +c,d @@` headers and `context`
/// lines of surrounding context) between two whole-file texts, returning the
/// rendered text and the untruncated line stats. Returns `None` when the texts
/// are identical. Long lines are clipped to [`DIFF_LINE_CLIP`]; the output is
/// capped at [`DIFF_MAX_LINES`] rendered lines with a truncation marker, so
/// even a pathological rewrite cannot flood the tool output.
pub fn unified_diff_with_stats(old: &str, new: &str, context: usize) -> Option<UnifiedDiff> {
    let old_lines: Vec<&str> = old.lines().collect();
    let new_lines: Vec<&str> = new.lines().collect();
    if old_lines == new_lines {
        return None;
    }
    let (m, n) = (old_lines.len(), new_lines.len());

    // Trim the common prefix/suffix first: a typical edit_file replacement
    // touches a small region inside a large file, and this collapses the diff
    // to that region so the LCS below stays small and cheap.
    let prefix = old_lines
        .iter()
        .zip(new_lines.iter())
        .take_while(|(a, b)| a == b)
        .count();
    let suffix = old_lines[prefix..]
        .iter()
        .rev()
        .zip(new_lines[prefix..].iter().rev())
        .take_while(|(a, b)| a == b)
        .count();
    let mid_old = &old_lines[prefix..m - suffix];
    let mid_new = &new_lines[prefix..n - suffix];

    // Walk the middle into contiguous change regions.
    let mut regions: Vec<ChangeRegion> = Vec::new();
    if mid_old.len() <= DIFF_LCS_LIMIT && mid_new.len() <= DIFF_LCS_LIMIT {
        let (mo, mn) = (mid_old.len(), mid_new.len());
        let mut table = vec![vec![0usize; mn + 1]; mo + 1];
        for i in (0..mo).rev() {
            for j in (0..mn).rev() {
                table[i][j] = if mid_old[i] == mid_new[j] {
                    table[i + 1][j + 1] + 1
                } else {
                    table[i + 1][j].max(table[i][j + 1])
                };
            }
        }
        let (mut i, mut j) = (0, 0);
        while i < mo || j < mn {
            if i < mo && j < mn && mid_old[i] == mid_new[j] {
                i += 1;
                j += 1;
            } else {
                let (ds, ns) = (i, j);
                while i < mo && (j >= mn || table[i + 1][j] >= table[i][j + 1]) {
                    i += 1;
                }
                while j < mn && (i >= mo || table[i + 1][j] < table[i][j + 1]) {
                    j += 1;
                }
                regions.push(ChangeRegion {
                    old_start: prefix + ds,
                    old_end: prefix + i,
                    new_start: prefix + ns,
                    new_end: prefix + j,
                });
            }
        }
    } else {
        // Too big for an LCS: report the whole middle as one replace block.
        regions.push(ChangeRegion {
            old_start: prefix,
            old_end: m - suffix,
            new_start: prefix,
            new_end: n - suffix,
        });
    }

    // Untruncated stats from the change regions (before clipping/truncation).
    let deletions: usize = regions.iter().map(|r| r.old_end - r.old_start).sum();
    let insertions: usize = regions.iter().map(|r| r.new_end - r.new_start).sum();

    // Merge regions whose gap is within 2×context into single hunks.
    let mut hunks: Vec<Vec<ChangeRegion>> = Vec::new();
    for r in regions {
        match hunks.last_mut() {
            Some(last) if r.old_start - last.last().unwrap().old_end <= 2 * context => {
                last.push(r);
            }
            _ => hunks.push(vec![r]),
        }
    }

    let clip = |s: &str| -> String {
        let t: String = s.chars().take(DIFF_LINE_CLIP).collect();
        if s.chars().count() > DIFF_LINE_CLIP {
            format!("{t}…")
        } else {
            t
        }
    };

    let mut out = String::new();
    for hunk in &hunks {
        let first = hunk[0];
        let last = *hunk.last().unwrap();
        let old_begin = first.old_start.saturating_sub(context);
        let old_end = (last.old_end + context).min(m);
        let new_begin = first.new_start.saturating_sub(context);
        let new_end = (last.new_end + context).min(n);

        // Unified headers: for a non-empty range the start is 1-based; for an
        // empty range it is the line *before* the insertion point (0 allowed).
        let (o_len, n_len) = (old_end - old_begin, new_end - new_begin);
        let o_start = if o_len > 0 { old_begin + 1 } else { old_begin };
        let n_start = if n_len > 0 { new_begin + 1 } else { new_begin };
        out.push_str(&format!("@@ -{o_start},{o_len} +{n_start},{n_len} @@\n"));

        let mut i = old_begin;
        for r in hunk {
            while i < r.old_start {
                out.push_str(&format!("  {}\n", clip(old_lines[i])));
                i += 1;
            }
            for line in &old_lines[r.old_start..r.old_end] {
                out.push_str(&format!("- {}\n", clip(line)));
            }
            for line in &new_lines[r.new_start..r.new_end] {
                out.push_str(&format!("+ {}\n", clip(line)));
            }
            i = r.old_end;
        }
        while i < old_end {
            out.push_str(&format!("  {}\n", clip(old_lines[i])));
            i += 1;
        }
    }

    // Cap total size: count lines and truncate if needed. Cheap recount over
    // the final string keeps the accounting exact after clipping markers.
    let mut lines: Vec<String> = out.lines().map(str::to_string).collect();
    if lines.len() > DIFF_MAX_LINES {
        lines.truncate(DIFF_MAX_LINES);
        lines.push(format!(
            "… (diff truncated at {DIFF_MAX_LINES} lines; read the file for the full picture)"
        ));
    }
    Some(UnifiedDiff {
        text: lines.join("\n"),
        insertions,
        deletions,
    })
}

/// Render-only wrapper around [`unified_diff_with_stats`].
pub fn unified_diff(old: &str, new: &str, context: usize) -> Option<String> {
    unified_diff_with_stats(old, new, context).map(|d| d.text)
}

/// Count `-`/`+` payload lines (excluding `@@` headers) in a unified diff.
/// Prefer [`unified_diff_with_stats`] for whole-change counts: this helper
/// only sees the rendered (possibly truncated) text.
pub fn diff_stats(diff: &str) -> (usize, usize) {
    let mut ins = 0;
    let mut del = 0;
    for l in diff.lines() {
        if l.starts_with("+ ") {
            ins += 1;
        } else if l.starts_with("- ") {
            del += 1;
        }
    }
    (ins, del)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn identical_texts_produce_empty_diff() {
        let d = line_diff("a\nb\n", "a\nb\n");
        assert_eq!(d.insertions, 0);
        assert_eq!(d.deletions, 0);
        assert!(d.preview.is_none());
    }

    #[test]
    fn single_line_change_is_one_deletion_one_insertion() {
        let d = line_diff("项目周期12个月", "项目周期18个月");
        assert_eq!((d.insertions, d.deletions), (1, 1));
        let preview = d.preview.unwrap();
        assert!(preview.starts_with("- "));
        assert!(preview.contains("+ 项目周期18个月"));
    }

    #[test]
    fn multi_line_replacement_keeps_shared_lines() {
        let d = line_diff("header\nold-1\nold-2\nfooter", "header\nnew-1\nfooter");
        assert_eq!(d.insertions, 1);
        assert_eq!(d.deletions, 2);
        let preview = d.preview.unwrap();
        assert!(preview.contains("- old-1"));
        assert!(preview.contains("- old-2"));
        assert!(preview.contains("+ new-1"));
        // unchanged context lines must not appear in the condensed preview
        assert!(!preview.contains("header"));
        assert!(!preview.contains("footer"));
    }

    #[test]
    fn pure_addition_and_pure_deletion() {
        let add = line_diff("a", "a\nb\nc");
        assert_eq!(add.insertions, 2);
        assert_eq!(add.deletions, 0);

        let del = line_diff("a\nb\nc", "a");
        assert_eq!(del.insertions, 0);
        assert_eq!(del.deletions, 2);
    }

    #[test]
    fn unified_diff_shows_hunk_header_and_context() {
        let old = "l1\nl2\nl3\nl4\nl5\nl6\nl7\nl8\nl9";
        let new = "l1\nl2\nl3\nl4\nchanged\nl6\nl7\nl8\nl9";
        let d = unified_diff(old, new, 2).unwrap();
        // Hunk header points at the changed region: context covers old lines
        // 3..7 (1-based), changed line is 5 on both sides.
        assert!(d.starts_with("@@ -3,5 +3,5 @@"), "{d}");
        // Context lines (2 before, 2 after) are present, prefixed with spaces.
        assert!(d.contains("  l3\n"), "{d}");
        assert!(d.contains("\n  l7") || d.ends_with("  l7"), "{d}");
        assert!(d.contains("\n- l5\n"), "{d}");
        assert!(d.contains("\n+ changed\n"), "{d}");
        // Far-away lines stay outside the context window.
        assert!(!d.contains("l1\n"), "{d}");
        let (ins, del_count) = diff_stats(&d);
        assert_eq!((ins, del_count), (1, 1));
    }

    #[test]
    fn unified_diff_identical_texts_return_none() {
        assert!(unified_diff("same\n", "same\n", 3).is_none());
    }

    #[test]
    fn unified_diff_reports_far_apart_changes_as_separate_hunks() {
        let old = "a\nb\nc\nd\ne\nf\ng\nh\ni\nj\nk\nl\nm\nn\no\np";
        let new = "A\nb\nc\nd\ne\nf\ng\nh\ni\nj\nk\nl\nm\nn\no\nP";
        let d = unified_diff(old, new, 2).unwrap();
        // Each header contains "@@ -" once; two far-apart changes → two hunks.
        assert!(d.starts_with("@@ -"), "{d}");
        assert_eq!(d.matches("@@ -").count(), 2, "{d}");
        assert!(d.contains("- a"), "{d}");
        assert!(d.contains("+ A"), "{d}");
        assert!(d.contains("- p"), "{d}");
        assert!(d.contains("+ P"), "{d}");
    }

    #[test]
    fn unified_diff_clips_long_lines() {
        let long = "x".repeat(600);
        let d = unified_diff(&long, "short", 1).unwrap();
        assert!(d.contains('…'), "{d}");
        assert!(
            d.lines().all(|l| l.chars().count() <= DIFF_LINE_CLIP + 3),
            "{d}"
        );
    }

    #[test]
    fn unified_diff_caps_total_lines() {
        let old: String = (0..2000).map(|i| format!("old {i}\n")).collect();
        let new: String = (0..2000).map(|i| format!("new {i}\n")).collect();
        // 4000 changed lines exceed the LCS limit → coarse block, and the
        // rendered output must still be capped.
        let d = unified_diff(&old, &new, 3).unwrap();
        assert!(
            d.lines().count() <= DIFF_MAX_LINES + 1,
            "{}",
            d.lines().count()
        );
        assert!(d.contains("diff truncated"), "{d}");
    }

    #[test]
    fn unified_diff_with_stats_keeps_untruncated_counts() {
        let old: String = (0..2000).map(|i| format!("old {i}\n")).collect();
        let new: String = (0..2000).map(|i| format!("new {i}\n")).collect();
        let d = unified_diff_with_stats(&old, &new, 3).unwrap();
        // Rendered text is capped, but the stats describe the whole change.
        assert!(d.text.lines().count() <= DIFF_MAX_LINES + 1);
        assert_eq!(d.insertions, 2000, "insertions must not be truncated");
        assert_eq!(d.deletions, 2000, "deletions must not be truncated");
        // The truncated text's own recount is wrong — documents the bug fixed.
        let (visible_ins, visible_del) = diff_stats(&d.text);
        assert!(visible_ins < 2000 && visible_del < 2000);
    }

    #[test]
    fn unified_diff_pure_insertion_header_uses_line_before() {
        let old = "a\nb";
        let new = "a\nX\nY\nb";
        let d = unified_diff(old, new, 1).unwrap();
        // With context, the old range is non-empty: old lines 1..2, new 1..4.
        assert!(d.starts_with("@@ -1,2 +1,4 @@"), "{d}");
        assert!(d.contains("+ X"), "{d}");
    }
}
