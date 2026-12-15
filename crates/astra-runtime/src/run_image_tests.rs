use super::*;

fn image_result() -> ChatMessage {
    ChatMessage {
        role: Role::User,
        content: vec![
            MessageContent::ToolResult {
                call_id: "image".into(),
                content: "PNG".into(),
                is_error: false,
            },
            MessageContent::ToolImage {
                call_id: "image".into(),
                image: astra_model::ImageContent::from_png(
                    include_bytes!("../../../tests/fixtures/pixel.png"),
                    1,
                    1,
                )
                .unwrap(),
            },
        ],
    }
}

fn user_image() -> ChatMessage {
    let MessageContent::ToolImage { image, .. } = image_result().content.remove(1) else {
        unreachable!()
    };
    ChatMessage {
        role: Role::User,
        content: vec![
            MessageContent::text("abcd"),
            MessageContent::Image { image },
        ],
    }
}

#[test]
fn user_image_tokens_and_truncation_preserve_whole_payload() {
    let message = user_image();
    assert_eq!(estimate_tokens(std::slice::from_ref(&message)), 256);
    let shortened = truncate_messages_text(&message, 1);
    assert_eq!(estimate_tokens(std::slice::from_ref(&shortened)), 256);
    assert_eq!(
        serde_json::to_value(&shortened.content[1]).unwrap(),
        serde_json::to_value(&message.content[1]).unwrap()
    );
}

#[test]
fn compacted_user_images_leave_view_but_not_history() {
    let messages = vec![
        user_image(),
        ChatMessage {
            role: Role::Compaction,
            content: vec![MessageContent::text("summary")],
        },
        user_image(),
    ];
    let before = serde_json::to_value(&messages).unwrap();
    let view = request_view(&messages);
    assert_eq!(view[0].content.len(), 1);
    assert!(matches!(view[0].content[0], MessageContent::Text { .. }));
    assert_eq!(
        serde_json::to_value(&view[2]).unwrap(),
        serde_json::to_value(&messages[2]).unwrap()
    );
    assert_eq!(serde_json::to_value(&messages).unwrap(), before);
}

#[test]
fn image_tokens_do_not_count_base64_as_text() {
    let message = image_result();
    let text = ChatMessage {
        role: Role::User,
        content: vec![message.content[0].clone()],
    };
    assert_eq!(estimate_tokens(&[message]) - estimate_tokens(&[text]), 255);
}

#[test]
fn truncation_never_slices_inline_image_data() {
    let message = image_result();
    let shortened = truncate_messages_text(&message, 1);
    assert_eq!(
        serde_json::to_value(&shortened).unwrap(),
        serde_json::to_value(&message).unwrap()
    );
}

#[test]
fn compacted_view_drops_whole_old_images_but_preserves_durable_history() {
    let messages = vec![
        image_result(),
        ChatMessage {
            role: Role::Compaction,
            content: vec![MessageContent::text("image summary")],
        },
        image_result(),
    ];
    let before = serde_json::to_value(&messages).unwrap();
    let view = request_view(&messages);
    assert_eq!(view.len(), 2);
    assert_eq!(
        serde_json::to_value(&view[1]).unwrap(),
        serde_json::to_value(&messages[2]).unwrap()
    );
    assert_eq!(serde_json::to_value(&messages).unwrap(), before);
}

// ===== select_image_view: per-request budget selection (MULTIMODAL.md §2) =====

fn pixel() -> astra_model::ImageContent {
    astra_model::ImageContent::from_png(include_bytes!("../../../tests/fixtures/pixel.png"), 1, 1)
        .unwrap()
}

/// Tool result message with `images` trailing ToolImage blocks.
fn tool_image_msg(call_id: &str, images: usize) -> ChatMessage {
    let pixel = pixel();
    ChatMessage {
        role: Role::User,
        content: std::iter::once(MessageContent::ToolResult {
            call_id: call_id.into(),
            content: "PNG".into(),
            is_error: false,
        })
        .chain((0..images).map(|_| MessageContent::ToolImage {
            call_id: call_id.into(),
            image: pixel.clone(),
        }))
        .collect(),
    }
}

/// User message with text plus `images` uploaded images.
fn user_images_msg(text: &str, images: usize) -> ChatMessage {
    let pixel = pixel();
    ChatMessage {
        role: Role::User,
        content: std::iter::once(MessageContent::text(text))
            .chain((0..images).map(|_| MessageContent::Image {
                image: pixel.clone(),
            }))
            .collect(),
    }
}

fn image_count(messages: &[ChatMessage]) -> usize {
    messages
        .iter()
        .map(|m| {
            m.content
                .iter()
                .filter(|p| {
                    matches!(
                        p,
                        MessageContent::Image { .. } | MessageContent::ToolImage { .. }
                    )
                })
                .count()
        })
        .sum()
}

#[test]
fn selection_user_images_take_priority_and_fill_the_budget_first() {
    let view = vec![
        user_images_msg("look", 2),
        tool_image_msg("a", 2),
        tool_image_msg("b", 3),
    ];
    let before = serde_json::to_value(&view).unwrap();
    let selected = select_image_view(&view);
    assert_eq!(image_count(&selected), 4, "user 2 + newest tool 2");
    // The newest tool message keeps its front blocks (inline order preserved).
    let newest = selected
        .iter()
        .find(|m| {
            m.content.iter().any(|p| {
                matches!(
                    p,
                    MessageContent::ToolImage { call_id, .. } if call_id == "b"
                )
            })
        })
        .unwrap();
    assert_eq!(
        newest
            .content
            .iter()
            .filter(|p| matches!(p, MessageContent::ToolImage { .. }))
            .count(),
        2
    );
    // The older tool message keeps its text but loses every image block.
    let older = selected
        .iter()
        .find(|m| {
            m.content.iter().any(|p| {
                matches!(
                    p,
                    MessageContent::ToolResult { call_id, .. } if call_id == "a"
                )
            })
        })
        .expect("tool result must survive selection");
    assert!(!older
        .content
        .iter()
        .any(|p| matches!(p, MessageContent::ToolImage { .. })));
    // Selection is view-only: the input is untouched.
    assert_eq!(serde_json::to_value(&view).unwrap(), before);
}

#[test]
fn selection_is_idempotent() {
    let view = vec![
        user_images_msg("hi", 1),
        tool_image_msg("a", 3),
        tool_image_msg("b", 2),
    ];
    let once = select_image_view(&view);
    let twice = select_image_view(&once);
    assert_eq!(
        serde_json::to_value(&once).unwrap(),
        serde_json::to_value(&twice).unwrap()
    );
}

#[test]
fn selection_prefers_a_fresh_on_demand_read_over_older_generated_images() {
    // Turn 1 inlined 4 generated images; turn 2 loads one image on demand:
    // the fresh read wins the budget, the oldest generated image leaves the
    // *view* (history keeps all five).
    let view = vec![tool_image_msg("gen", 4), tool_image_msg("read", 1)];
    let selected = select_image_view(&view);
    assert_eq!(image_count(&selected), 4);
    let read_kept = selected.iter().any(|m| {
        m.content.iter().any(|p| {
            matches!(
                p,
                MessageContent::ToolImage { call_id, .. } if call_id == "read"
            )
        })
    });
    assert!(read_kept, "the on-demand read must stay in the view");
    let gen_kept = selected
        .iter()
        .map(|m| {
            m.content
                .iter()
                .filter(|p| {
                    matches!(
                        p,
                        MessageContent::ToolImage { call_id, .. } if call_id == "gen"
                    )
                })
                .count()
        })
        .sum::<usize>();
    assert_eq!(gen_kept, 3, "the oldest generated image yields");
    // The generated tool result text survives with its trimmed images.
    assert!(selected.iter().any(|m| {
        m.content
            .iter()
            .any(|p| matches!(p, MessageContent::ToolResult { call_id, .. } if call_id == "gen"))
    }));
    // History itself still holds all five images.
    assert_eq!(image_count(&view), 5);
}

#[test]
fn selection_removes_a_message_that_loses_every_image_and_has_no_text() {
    let pixel = pixel();
    let image_only = ChatMessage {
        role: Role::User,
        content: (0..4)
            .map(|_| MessageContent::ToolImage {
                call_id: "old".into(),
                image: pixel.clone(),
            })
            .collect(),
    };
    // The fresh message consumes the whole budget; the older image-only
    // message keeps nothing and, having no text, disappears from the view.
    let view = vec![image_only, tool_image_msg("new", 4)];
    let selected = select_image_view(&view);
    assert_eq!(selected.len(), 1, "image-only message fully trimmed");
    assert_eq!(image_count(&selected), 4);
}

#[test]
fn selection_cannot_fix_user_upload_overflow_and_validation_fails_loudly() {
    let view = vec![
        user_images_msg("a", 3),
        user_images_msg("b", 2),
        tool_image_msg("t", 2),
    ];
    let selected = select_image_view(&view);
    // User uploads are never dropped: selection keeps all 5 and strips only
    // tool images; the residual overflow must fail loudly at validation.
    let user_kept = selected
        .iter()
        .map(|m| {
            m.content
                .iter()
                .filter(|p| matches!(p, MessageContent::Image { .. }))
                .count()
        })
        .sum::<usize>();
    assert_eq!(user_kept, 5);
    let error = astra_model::image::validate_images(&selected, true)
        .expect_err("overflow must be rejected loudly");
    assert!(error.to_string().contains("image count budget"));
}
