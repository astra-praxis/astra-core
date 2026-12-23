//! Model-facing request view assembly, per-request image budget selection, and
//! zero-cost micro-compaction of stale read/search tool outputs.

use std::collections::HashMap;

use astra_model::{ChatMessage, MessageContent, Role};
use astra_permission::texts::TextPack;

use crate::context_compaction::estimate_tokens;

/// Micro-compaction keeps the last N tool results verbatim; older large
/// read/search tool outputs are folded into one-line hints (zero model cost).
/// Counting tool results (rather than user messages) also covers a single
/// user request that runs many tool rounds.
const MICRO_COMPACT_KEEP_TOOL_RESULTS: usize = 6;
/// Only fold tool outputs at least this large (characters); small results are
/// already cheap and may carry high-signal details.
const MICRO_COMPACT_MIN_BYTES: usize = 2_000;
/// Micro-compaction starts once estimated context reaches this fraction of the
/// compaction threshold; below it the conversation is small enough that
/// preserving old tool output is worth more than the token savings.
const MICRO_COMPACT_TRIGGER_RATIO: f64 = 0.5;
/// Tool outputs eligible for micro-compaction (read/search results that the
/// model can cheaply re-fetch with a fresh call).
const MICRO_COMPACT_TOOLS: &[&str] = &["read_file", "search_files", "find_path", "list_files"];
/// Byte budget of verbatim user messages retained before the compaction point
/// (~20k tokens; mirrors Zed's 80KB heuristic)
pub const RETAINED_USER_BYTE_BUDGET: usize = 80_000;

/// Index of the last compaction summary message
fn last_compaction_ix(messages: &[ChatMessage]) -> Option<usize> {
    messages.iter().rposition(|m| m.role == Role::Compaction)
}

/// Trimmed view sent to the model: no compaction point → full history;
/// otherwise → verbatim recent user messages retained within the budget +
/// the compaction summary + everything after the compaction point (aligned
/// with Zed's extend_request_history_until)
pub(crate) fn request_view(messages: &[ChatMessage]) -> Vec<ChatMessage> {
    let Some(ix) = last_compaction_ix(messages) else {
        return messages.to_vec();
    };
    let mut view = retained_user_messages_before(messages, ix);
    view.extend_from_slice(&messages[ix..]);
    view
}

pub(crate) fn view_has_images(view: &[ChatMessage]) -> bool {
    view.iter().any(|m| {
        m.content.iter().any(|p| {
            matches!(
                p,
                MessageContent::Image { .. } | MessageContent::ToolImage { .. }
            )
        })
    })
}

fn compute_tool_image_keep(view: &[ChatMessage]) -> Vec<usize> {
    let user_images: usize = view
        .iter()
        .map(|m| {
            m.content
                .iter()
                .filter(|p| matches!(p, MessageContent::Image { .. }))
                .count()
        })
        .sum();
    let mut remaining = astra_model::image::MAX_IMAGES_PER_REQUEST.saturating_sub(user_images);

    // Pass 1 (newest-first): decide how many ToolImage blocks each message keeps.
    let mut keep = vec![0usize; view.len()];
    for (ix, message) in view.iter().enumerate().rev() {
        if remaining == 0 {
            break;
        }
        let tool_images = message
            .content
            .iter()
            .filter(|p| matches!(p, MessageContent::ToolImage { .. }))
            .count();
        if tool_images == 0 {
            continue;
        }
        let kept = tool_images.min(remaining);
        keep[ix] = kept;
        remaining -= kept;
    }
    keep
}

/// Per-request image budget selection (MULTIMODAL.md §2 "budget retention").
///
/// Three layers, three rules: the persistent history is never modified, the
/// model request view is selected within [`astra_model::image::
/// MAX_IMAGES_PER_REQUEST`], and artifacts (held outside this function) stay
/// complete. Selection priority: user uploads (`MessageContent::Image`) are
/// always kept; the remaining budget is filled with `ToolImage` content
/// newest-first (a fresh on-demand read outranks older generated images),
/// keeping the front blocks of a partially-kept message so inline order
/// matches what the producing tool reported.
///
/// The function is idempotent and view-only: an already-selected view passes
/// through unchanged. Genuine overflows selection cannot fix (more user
/// uploads than the whole budget) are left in place for `validate_images` to
/// reject loudly — never silently stripped.
pub(crate) fn select_image_view(view: &[ChatMessage]) -> Vec<ChatMessage> {
    if !view_has_images(view) {
        return view.to_vec();
    }
    let keep = compute_tool_image_keep(view);

    // Pass 2: rebuild only the messages whose ToolImage blocks were trimmed.
    let mut out = Vec::with_capacity(view.len());
    for (ix, message) in view.iter().enumerate() {
        let tool_images = message
            .content
            .iter()
            .filter(|p| matches!(p, MessageContent::ToolImage { .. }))
            .count();
        if tool_images == 0 || keep[ix] == tool_images {
            out.push(message.clone());
            continue;
        }
        let mut kept = keep[ix];
        let content: Vec<MessageContent> = message
            .content
            .iter()
            .filter(|p| match p {
                MessageContent::ToolImage { .. } => {
                    if kept > 0 {
                        kept -= 1;
                        true
                    } else {
                        false
                    }
                }
                _ => true,
            })
            .cloned()
            .collect();
        // A message that lost every image and has nothing else left is
        // omitted entirely; tool results always survive (D8).
        if !content.is_empty() {
            out.push(ChatMessage {
                role: message.role,
                content,
            });
        }
    }
    out
}

/// Owned counterpart to [`select_image_view`]: trims excess `ToolImage` blocks
/// in place without cloning surviving messages.
pub(crate) fn select_image_view_owned(mut view: Vec<ChatMessage>) -> Vec<ChatMessage> {
    if !view_has_images(&view) {
        return view;
    }
    let keep = compute_tool_image_keep(&view);

    let mut out = Vec::with_capacity(view.len());
    for (ix, mut message) in view.drain(..).enumerate() {
        let tool_images = message
            .content
            .iter()
            .filter(|p| matches!(p, MessageContent::ToolImage { .. }))
            .count();
        if tool_images == 0 || keep[ix] == tool_images {
            out.push(message);
            continue;
        }
        let mut kept = keep[ix];
        message.content.retain(|p| match p {
            MessageContent::ToolImage { .. } => {
                if kept > 0 {
                    kept -= 1;
                    true
                } else {
                    false
                }
            }
            _ => true,
        });
        if !message.content.is_empty() {
            out.push(message);
        }
    }
    out
}

/// Model-facing view: the trimmed history plus zero-cost micro-compaction.
/// Once the conversation reaches half of the compaction budget, large
/// `read_file`/`search_files` outputs older than the last few tool turns are
/// folded into one-line hints. This buys context headroom before the model
/// summary runs (which costs a model request).
pub(crate) fn model_request_view_from(
    view: Vec<ChatMessage>,
    texts: &TextPack,
    compact_threshold: Option<u64>,
    precomputed_tokens: Option<u64>,
) -> Vec<ChatMessage> {
    let Some(threshold) = compact_threshold else {
        return view;
    };
    let trigger = (threshold as f64 * MICRO_COMPACT_TRIGGER_RATIO) as u64;
    let est = precomputed_tokens.unwrap_or_else(|| estimate_tokens(&view));
    if est < trigger {
        return view;
    }
    micro_compact_view(view, texts)
}

#[cfg(test)]
pub(crate) fn model_request_view(
    messages: &[ChatMessage],
    texts: &TextPack,
    compact_threshold: Option<u64>,
) -> Vec<ChatMessage> {
    model_request_view_from(request_view(messages), texts, compact_threshold, None)
}

/// Fold stale, large read/search tool outputs into one-line hints. The
/// persistent history is untouched; only this model request's view changes.
pub(crate) fn micro_compact_view(mut view: Vec<ChatMessage>, texts: &TextPack) -> Vec<ChatMessage> {
    // Cutoff = the Nth most recent tool result. Results before it are stale
    // enough to fold; recent results stay verbatim regardless of how many user
    // messages the task contains.
    let mut results_seen = 0usize;
    let mut cutoff = 0usize;
    for (ix, message) in view.iter().enumerate().rev() {
        if message
            .content
            .iter()
            .any(|part| matches!(part, MessageContent::ToolResult { .. }))
        {
            results_seen += 1;
            if results_seen >= MICRO_COMPACT_KEEP_TOOL_RESULTS {
                cutoff = ix;
                break;
            }
        }
    }
    if results_seen < MICRO_COMPACT_KEEP_TOOL_RESULTS {
        return view;
    }

    // tool_call_id -> tool name, so a result can be classified without
    // guessing from its content.
    let mut tool_names: HashMap<String, String> = HashMap::new();
    for message in &view {
        for part in &message.content {
            if let MessageContent::ToolUse { call } = part {
                tool_names.insert(call.id.clone(), call.name.clone());
            }
        }
    }

    for message in &mut view[..cutoff] {
        for part in &mut message.content {
            let MessageContent::ToolResult {
                call_id,
                content,
                is_error,
            } = part
            else {
                continue;
            };
            if *is_error || content.len() < MICRO_COMPACT_MIN_BYTES {
                continue;
            }
            let Some(name) = tool_names.get(call_id) else {
                continue;
            };
            if !MICRO_COMPACT_TOOLS.contains(&name.as_str()) {
                continue;
            }
            let chars = content.chars().count();
            *content = texts.micro_compacted_output(name, chars);
        }
    }
    view
}

/// Text-bearing user messages before the compaction point, retained
/// newest-first within a byte budget
fn retained_user_messages_before(
    messages: &[ChatMessage],
    compaction_ix: usize,
) -> Vec<ChatMessage> {
    fn text_bytes(m: &ChatMessage) -> usize {
        m.content
            .iter()
            .map(|c| match c {
                MessageContent::Text { text } => text.len(),
                _ => 0,
            })
            .sum()
    }
    let mut remaining = RETAINED_USER_BYTE_BUDGET;
    let mut retained = Vec::new();
    for m in messages[..compaction_ix].iter().rev() {
        if m.role != Role::User {
            continue;
        }
        // Keep only user inputs that contain text; pure tool_result messages
        // belong to completed turns and go into the summary
        let bytes = text_bytes(m);
        if bytes == 0 {
            continue;
        }
        if bytes <= remaining {
            remaining -= bytes;
            // Older user and tool images are represented by the summary in the model
            // view, but remain intact in the append-only persistent history.
            let mut text_only = m.clone();
            text_only
                .content
                .retain(|c| matches!(c, MessageContent::Text { .. }));
            retained.push(text_only);
        } else {
            if remaining > 0 {
                let mut text_only = m.clone();
                text_only
                    .content
                    .retain(|c| matches!(c, MessageContent::Text { .. }));
                let mut truncated = truncate_messages_text(&text_only, remaining);
                truncated.content.truncate(1); // truncation keeps only the first text block
                if text_bytes(&truncated) > 0 {
                    retained.push(truncated);
                }
            }
            break;
        }
    }
    retained.reverse();
    retained
}

/// Truncate text blocks in the message to max_bytes (fallback for keeping recent verbatim content within budget)
pub(crate) fn truncate_messages_text(m: &ChatMessage, max_bytes: usize) -> ChatMessage {
    let mut out = m.clone();
    for c in &mut out.content {
        if let MessageContent::Text { text } = c {
            if text.len() > max_bytes {
                let mut end = max_bytes;
                while end > 0 && !text.is_char_boundary(end) {
                    end -= 1;
                }
                *text = text[..end].to_string();
            }
        }
    }
    out
}
