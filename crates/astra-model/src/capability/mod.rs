//! Versioned, serializable model capability descriptor.
//!
//! The descriptor declares which multimodal operations a concrete model can
//! perform, bound to the operation itself (not inferred from a global
//! input/output set). Unknown capabilities default to unsupported; hosts must
//! never guess from model names. The legacy [`ModelCapability`] flags stay
//! untouched and keep their admission-control role for the chat loop.

use serde::{Deserialize, Serialize};
use thiserror::Error as ThisError;

use crate::image::ImageContent;

/// The multimodal operation kinds declared by a model descriptor.
///
/// Must stay a closed, versioned set: adding a variant is a deliberate
/// protocol change, not an additive field.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OperationKind {
    /// Text and/or image input, text output. The legacy chat loop operation.
    Chat,
    /// Text prompt plus optional reference image input, image output.
    ImageGeneration,
    /// Text prompt plus optional reference image input, video output.
    VideoGeneration,
}

impl OperationKind {
    /// Human-readable identifier used in configs and diagnostics.
    pub fn as_str(self) -> &'static str {
        match self {
            OperationKind::Chat => "chat",
            OperationKind::ImageGeneration => "image_generation",
            OperationKind::VideoGeneration => "video_generation",
        }
    }
}

/// A modality supported as operation input or output.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Modality {
    Text,
    Image,
    Video,
}

/// How a provider executes an operation for this model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExecutionMode {
    /// Result is returned inline in the same call.
    Immediate,
    /// Result is delivered later through a remote task handle.
    RemoteTask,
    /// The provider may answer inline or with a remote handle; the caller must
    /// inspect the submit outcome at runtime.
    Either,
}

/// Hard limits and provider features for one operation.
///
/// Every field is optional: absence means "unknown", which must be treated as
/// unsupported rather than unlimited. Monetary-relevant features (cancel,
/// idempotent resubmission) are declared explicitly so callers can make
/// recovery decisions without probing paid endpoints.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct OperationConstraints {
    /// Maximum number of accepted input images, if the operation takes any.
    pub max_input_images: Option<u32>,
    /// Maximum byte size per input image.
    pub max_input_image_bytes: Option<u64>,
    /// Maximum number of images a single request may generate.
    pub max_output_images: Option<u32>,
    /// Maximum number of videos a single request may generate.
    pub max_output_videos: Option<u32>,
    /// Allowed video durations in seconds (discrete set, e.g. 4/8/12).
    pub video_durations_secs: Option<Vec<u32>>,
    /// Allowed aspect ratios as `w:h` strings, e.g. `16:9`.
    pub aspect_ratios: Option<Vec<String>>,
    /// Allowed output resolutions, provider-defined strings.
    pub resolutions: Option<Vec<String>>,
    /// Whether the provider supports cancelling a submitted task.
    pub supports_cancel: bool,
    /// Whether submit accepts a client request id usable for idempotent
    /// recovery after an ambiguous submission.
    pub supports_idempotent_submit: bool,
    /// Whether an ambiguous submission can be resolved by polling status with
    /// the client request id alone (no remote handle required).
    pub supports_query_by_client_id: bool,
}

impl OperationConstraints {
    /// Returns true when `count` input images would be accepted.
    pub fn allows_input_images(&self, count: usize) -> bool {
        match self.max_input_images {
            Some(max) => count <= max as usize,
            None => count == 0,
        }
    }

    /// Returns true when each input image is within the byte budget.
    pub fn allows_input_image_bytes(&self, bytes: u64) -> bool {
        match self.max_input_image_bytes {
            Some(max) => bytes <= max,
            None => false,
        }
    }

    /// Returns true when a video duration is within an explicitly allowed set.
    pub fn allows_video_duration(&self, seconds: u32) -> bool {
        self.video_durations_secs
            .as_ref()
            .is_some_and(|set| set.contains(&seconds))
    }

    /// Returns true when an aspect ratio string is explicitly allowed.
    pub fn allows_aspect_ratio(&self, ratio: &str) -> bool {
        self.aspect_ratios
            .as_ref()
            .is_some_and(|set| set.iter().any(|allowed| allowed == ratio))
    }

    /// Returns true when a resolution string is explicitly allowed.
    pub fn allows_resolution(&self, resolution: &str) -> bool {
        self.resolutions
            .as_ref()
            .is_some_and(|set| set.iter().any(|allowed| allowed == resolution))
    }
}

/// Declaration of one operation for one model.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OperationDescriptor {
    /// Which operation this entry declares.
    pub kind: OperationKind,
    /// Accepted input modalities, in declaration order.
    pub input_modalities: Vec<Modality>,
    /// Produced output modalities, in declaration order.
    pub output_modalities: Vec<Modality>,
    /// How the provider executes the operation.
    pub execution_mode: ExecutionMode,
    /// Hard limits and feature flags; unknown means unsupported.
    pub constraints: OperationConstraints,
}

/// Versioned capability descriptor for one model.
///
/// `descriptor_version` lets hosts evolve the schema without breaking old
/// persisted configs. Descriptors come from versioned adapter declarations,
/// user overrides and explicit tests — never from automatic probing of paid
/// endpoints.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelDescriptor {
    /// Schema version of this descriptor document.
    pub descriptor_version: u32,
    /// Provider-defined model identifier, e.g. `"mock-image-large"`.
    pub model_id: String,
    /// Declared operations; a model must not declare the same kind twice.
    pub operations: Vec<OperationDescriptor>,
}

/// The legacy admission-control capability flags (unchanged).
///
/// Re-exported here so descriptor checks can require consistency between the
/// two sources from one place. The struct itself lives in `model.rs` and
/// keeps its existing serialization.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct LegacyCapabilityFlags {
    pub tool_call: bool,
    pub vision: bool,
}

impl From<crate::model::ModelCapability> for LegacyCapabilityFlags {
    fn from(c: crate::model::ModelCapability) -> Self {
        LegacyCapabilityFlags {
            tool_call: c.tool_call,
            vision: c.vision,
        }
    }
}

/// Errors produced while building or checking capability descriptors.
#[derive(Debug, Clone, PartialEq, ThisError)]
pub enum CapabilityError {
    /// The same operation kind was declared more than once.
    #[error("model '{model_id}' declares operation '{kind}' more than once")]
    DuplicateOperation { model_id: String, kind: String },
    /// A chat operation is required because the legacy flags imply chat use.
    #[error("model '{model_id}' has vision/tool_call legacy flags but no chat operation")]
    MissingChatOperation { model_id: String },
    /// The declared execution mode contradicts the operation kind.
    #[error(
        "operation '{kind}' on model '{model_id}' declares execution mode '{mode:?}', \
         which cannot produce the declared output modalities"
    )]
    ExecutionModeConflict {
        model_id: String,
        kind: String,
        mode: ExecutionMode,
    },
}

impl ModelDescriptor {
    /// Validates internal consistency without touching the network.
    ///
    /// Checks: duplicate operation kinds, and that generation operations do
    /// not claim `Immediate`-only execution while a video output modality is
    /// declared (video cannot be delivered inline in this protocol).
    pub fn validate(&self) -> Result<(), CapabilityError> {
        let mut seen = std::collections::HashSet::new();
        for op in &self.operations {
            if !seen.insert(op.kind) {
                return Err(CapabilityError::DuplicateOperation {
                    model_id: self.model_id.clone(),
                    kind: op.kind.as_str().to_string(),
                });
            }
            let has_video_output = op.output_modalities.contains(&Modality::Video);
            if has_video_output && op.execution_mode == ExecutionMode::Immediate {
                return Err(CapabilityError::ExecutionModeConflict {
                    model_id: self.model_id.clone(),
                    kind: op.kind.as_str().to_string(),
                    mode: op.execution_mode,
                });
            }
        }
        Ok(())
    }

    /// Returns the descriptor of the given operation kind, if declared.
    pub fn operation(&self, kind: OperationKind) -> Option<&OperationDescriptor> {
        self.operations.iter().find(|op| op.kind == kind)
    }

    /// Returns true only when the operation is declared with the given input
    /// and output modality combination. Capability is operation-bound; a
    /// global modality list must never be used to admit arbitrary combos.
    pub fn supports(&self, kind: OperationKind, input: &[Modality], output: Modality) -> bool {
        let Some(op) = self.operation(kind) else {
            return false;
        };
        input.iter().all(|m| op.input_modalities.contains(m))
            && op.output_modalities.contains(&output)
    }

    /// Cross-checks this descriptor against the legacy admission flags from
    /// the unified configuration source.
    ///
    /// A model advertising `vision` (or taking image input in the chat loop)
    /// must also declare the `chat` operation; otherwise the two sources
    /// disagree and the host should refuse to use the model.
    pub fn check_consistency_with_legacy(
        &self,
        legacy: impl Into<LegacyCapabilityFlags>,
    ) -> Result<(), CapabilityError> {
        let flags = legacy.into();
        if (flags.vision || flags.tool_call) && self.operation(OperationKind::Chat).is_none() {
            return Err(CapabilityError::MissingChatOperation {
                model_id: self.model_id.clone(),
            });
        }
        Ok(())
    }
}

/// Convenience builder entry for a descriptor with a single operation.
///
/// Hosts usually declare several operations per model; this keeps the common
/// single-operation case terse while `operations` stays the source of truth.
pub fn descriptor_with_operation(
    model_id: impl Into<String>,
    operation: OperationDescriptor,
) -> ModelDescriptor {
    ModelDescriptor {
        descriptor_version: 1,
        model_id: model_id.into(),
        operations: vec![operation],
    }
}

/// Standard descriptor operation for text-to-image generation.
pub fn image_generation_operation(constraints: OperationConstraints) -> OperationDescriptor {
    OperationDescriptor {
        kind: OperationKind::ImageGeneration,
        input_modalities: vec![Modality::Text, Modality::Image],
        output_modalities: vec![Modality::Image],
        execution_mode: ExecutionMode::Either,
        constraints,
    }
}

/// Standard descriptor operation for text-to-video generation.
pub fn video_generation_operation(constraints: OperationConstraints) -> OperationDescriptor {
    OperationDescriptor {
        kind: OperationKind::VideoGeneration,
        input_modalities: vec![Modality::Text, Modality::Image],
        output_modalities: vec![Modality::Video],
        execution_mode: ExecutionMode::RemoteTask,
        constraints,
    }
}

/// Validation error raised when an image payload exceeds a declared budget.
/// Kept here so request-side checks in astra-generation can reference the
/// same limits without duplicating message formats.
#[derive(Debug, Clone, PartialEq, ThisError)]
pub enum ImageBudgetError {
    /// Too many images for the declared budget.
    #[error("too many images: {count} exceeds budget {max}")]
    TooMany { count: usize, max: u32 },
    /// A single image exceeds the declared byte budget.
    #[error("image {index} is {bytes} bytes, over budget {max}")]
    TooLarge { index: usize, bytes: u64, max: u64 },
}

/// Shared entry point for enforcing image budgets over inline image content.
///
/// Used by astra-generation request validation; the same budget governs user
/// images and tool images in the chat loop per the multimodal spec. Byte
/// budgets are compared against the base64-encoded length, which is a
/// conservative upper bound of the raw image size.
pub fn check_image_budget(
    images: &[ImageContent],
    max_count: Option<u32>,
    max_bytes: Option<u64>,
) -> Result<(), ImageBudgetError> {
    if let Some(max) = max_count {
        if images.len() > max as usize {
            return Err(ImageBudgetError::TooMany {
                count: images.len(),
                max,
            });
        }
    }
    for (index, image) in images.iter().enumerate() {
        if let Some(max) = max_bytes {
            let bytes = image.encoded_len() as u64;
            if bytes > max {
                return Err(ImageBudgetError::TooLarge { index, bytes, max });
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image_descriptor() -> ModelDescriptor {
        descriptor_with_operation(
            "mock-image-large",
            image_generation_operation(OperationConstraints {
                max_input_images: Some(2),
                max_input_image_bytes: Some(1024),
                max_output_images: Some(4),
                ..Default::default()
            }),
        )
    }

    #[test]
    fn descriptor_round_trips_through_json() {
        let descriptor = image_descriptor();
        let json = serde_json::to_string(&descriptor).expect("serialize");
        let back: ModelDescriptor = serde_json::from_str(&json).expect("deserialize");
        assert_eq!(back, descriptor);
    }

    #[test]
    fn supports_is_operation_bound_not_global() {
        let descriptor = image_descriptor();
        // Image generation is declared: text-only input admitted.
        assert!(descriptor.supports(
            OperationKind::ImageGeneration,
            &[Modality::Text],
            Modality::Image
        ));
        // Video generation was never declared: must default to unsupported
        // even though the model handles images.
        assert!(!descriptor.supports(
            OperationKind::VideoGeneration,
            &[Modality::Text],
            Modality::Video
        ));
    }

    #[test]
    fn duplicate_operation_kind_is_rejected() {
        let mut descriptor = image_descriptor();
        descriptor
            .operations
            .push(image_generation_operation(OperationConstraints::default()));
        assert_eq!(
            descriptor.validate(),
            Err(CapabilityError::DuplicateOperation {
                model_id: "mock-image-large".into(),
                kind: "image_generation".into(),
            })
        );
    }

    #[test]
    fn immediate_video_output_is_rejected() {
        let descriptor = ModelDescriptor {
            descriptor_version: 1,
            model_id: "bad-video".into(),
            operations: vec![OperationDescriptor {
                kind: OperationKind::VideoGeneration,
                input_modalities: vec![Modality::Text],
                output_modalities: vec![Modality::Video],
                execution_mode: ExecutionMode::Immediate,
                constraints: OperationConstraints::default(),
            }],
        };
        assert!(matches!(
            descriptor.validate(),
            Err(CapabilityError::ExecutionModeConflict { .. })
        ));
    }

    #[test]
    fn legacy_consistency_requires_chat_operation_for_vision() {
        let mut descriptor = image_descriptor();
        assert!(descriptor
            .check_consistency_with_legacy(LegacyCapabilityFlags {
                tool_call: false,
                vision: true
            })
            .is_err());
        descriptor.operations.insert(
            0,
            OperationDescriptor {
                kind: OperationKind::Chat,
                input_modalities: vec![Modality::Text, Modality::Image],
                output_modalities: vec![Modality::Text],
                execution_mode: ExecutionMode::Immediate,
                constraints: OperationConstraints::default(),
            },
        );
        assert!(descriptor
            .check_consistency_with_legacy(LegacyCapabilityFlags {
                tool_call: true,
                vision: true
            })
            .is_ok());
    }

    #[test]
    fn unknown_constraints_default_to_unsupported() {
        let constraints = OperationConstraints::default();
        assert!(!constraints.allows_input_images(1));
        assert!(!constraints.allows_input_image_bytes(1));
        assert!(!constraints.allows_video_duration(4));
        assert!(!constraints.allows_aspect_ratio("16:9"));
        assert!(!constraints.allows_resolution("1080p"));
    }

    #[test]
    fn image_budget_rejects_count_and_size() {
        // Minimal valid 1x1 PNG; ImageContent validates the real header.
        const PNG_1X1_B64: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";
        let decode = || {
            use base64::Engine as _;
            base64::engine::general_purpose::STANDARD
                .decode(PNG_1X1_B64)
                .expect("valid test png")
        };
        let image = ImageContent::from_png(&decode(), 1, 1).expect("valid test png");
        let images = vec![image.clone(), image];
        assert_eq!(
            check_image_budget(&images, Some(1), Some(4096)),
            Err(ImageBudgetError::TooMany { count: 2, max: 1 })
        );
        let images = vec![ImageContent::from_png(&decode(), 1, 1).expect("valid test png")];
        assert!(matches!(
            check_image_budget(&images, Some(1), Some(4)),
            Err(ImageBudgetError::TooLarge { index: 0, .. })
        ));
    }
}
