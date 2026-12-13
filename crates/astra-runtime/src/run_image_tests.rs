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
