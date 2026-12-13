//! Typed generation requests with operation-bound validation.

use std::collections::BTreeMap;

use astra_model::capability::{
    ExecutionMode as CapabilityExecutionMode, Modality, ModelDescriptor, OperationConstraints,
    OperationKind,
};
use astra_model::ImageContent;
use serde::{Deserialize, Serialize};

use crate::error::ValidationError;

/// How the request is expected to be executed, mirroring the descriptor's
/// execution mode. Kept as a request-side declaration so validation can
/// compare it against the descriptor instead of trusting the caller.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExpectedExecution {
    /// Caller expects an inline result.
    Immediate,
    /// Caller expects a remote task handle.
    RemoteTask,
    /// Caller accepts either; determined by the submit outcome.
    Either,
}

impl From<CapabilityExecutionMode> for ExpectedExecution {
    fn from(mode: CapabilityExecutionMode) -> Self {
        match mode {
            CapabilityExecutionMode::Immediate => ExpectedExecution::Immediate,
            CapabilityExecutionMode::RemoteTask => ExpectedExecution::RemoteTask,
            CapabilityExecutionMode::Either => ExpectedExecution::Either,
        }
    }
}

/// Operation-specific parameters for image generation.
///
/// Deserialized via `serde(flatten)` inside `RequestParameters`, so
/// `deny_unknown_fields` cannot be used here (serde limitation); unknown
/// keys are ignored at this layer and extension parameters must go through
/// `GenerationRequest::provider_params` where adapters validate them.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ImageParameters {
    /// Number of images to generate (validated against the descriptor).
    pub count: u32,
    /// Requested aspect ratio as `w:h`, e.g. `16:9` (must be declared).
    pub aspect_ratio: Option<String>,
    /// Requested resolution string (must be declared, provider-defined).
    pub resolution: Option<String>,
}

/// Operation-specific parameters for video generation.
/// Same flatten constraint as `ImageParameters`.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct VideoParameters {
    /// Requested duration in seconds (must be in the declared set).
    pub duration_secs: u32,
    /// Requested aspect ratio as `w:h` (must be declared).
    pub aspect_ratio: Option<String>,
    /// Requested resolution string (must be declared).
    pub resolution: Option<String>,
}

/// A reference image passed alongside the text prompt.
///
/// Inline payload validation reuses the shared image budget from
/// `astra-model`; external references (already-stored assets) are the
/// alternative for large inputs.
///
/// Note: no `PartialEq` derive because `ImageContent` (astra-model, frozen
/// API) does not implement it; compare via serialization when needed.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum InputResource {
    /// Inline image bytes (bounded, validated like chat-loop user images).
    InlineImage {
        /// The bounded inline PNG.
        image: ImageContent,
    },
    /// A reference to an already-persisted asset owned by the caller.
    AssetId {
        /// Storage-side asset identity.
        asset_id: String,
    },
}

impl InputResource {
    /// Number of input images this resource contributes to budgets.
    pub fn image_count(&self) -> usize {
        match self {
            InputResource::InlineImage { .. } | InputResource::AssetId { .. } => 1,
        }
    }
}

/// A fully typed generation request.
///
/// Built through [`GenerationRequest::try_new`], which validates the request
/// against the model descriptor before any network activity. `provider_params`
/// carries provider-specific extension parameters; adapters validate them and
/// may not use them to override destination or bypass permission checks.
///
/// No `PartialEq` derive: requests may embed `ImageContent`, which is not
/// comparable. Round-trip equality is checked via serialization in tests.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GenerationRequest {
    /// Target model id; must match a declared descriptor at validation time.
    pub model_id: String,
    /// Requested operation.
    pub operation: OperationKind,
    /// Text prompt. Must be non-empty.
    pub prompt: String,
    /// Optional ordered reference images.
    pub inputs: Vec<InputResource>,
    /// Operation-specific parameters.
    pub parameters: RequestParameters,
    /// Provider extension parameters (validated by adapters, opaque here).
    /// BTreeMap keeps serialization deterministic for snapshot-style tests.
    pub provider_params: BTreeMap<String, serde_json::Value>,
}

/// Operation-specific parameter payloads.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum RequestParameters {
    /// Parameters for image generation.
    Image {
        /// Image generation parameters.
        #[serde(flatten)]
        image: ImageParameters,
    },
    /// Parameters for video generation.
    Video {
        /// Video generation parameters.
        #[serde(flatten)]
        video: VideoParameters,
    },
}

impl GenerationRequest {
    /// Validates `self` against the model descriptor and returns it back on
    /// success. Purely local: no network, no provider call, deterministic
    /// errors — safe to call repeatedly and to persist the request first.
    ///
    /// Checks:
    /// - the descriptor declares the requested operation with the right
    ///   modality signature,
    /// - the declared execution mode can actually produce the output,
    /// - inputs stay within the declared image count/byte budgets,
    /// - parameters stay within the declared sets (count, durations,
    ///   aspect ratios, resolutions),
    /// - the prompt is non-empty.
    pub fn try_new(self, descriptor: &ModelDescriptor) -> Result<Self, ValidationError> {
        let Some(op) = descriptor.operation(self.operation) else {
            return Err(ValidationError::UnsupportedOperation {
                model_id: descriptor.model_id.clone(),
                operation: self.operation.as_str().to_string(),
            });
        };

        if self.prompt.trim().is_empty() {
            return Err(ValidationError::Constraint(
                "prompt must not be empty".into(),
            ));
        }

        // Modality signature: operation-bound, never inferred globally.
        let input_modalities: Vec<Modality> = if self.inputs.is_empty() {
            vec![Modality::Text]
        } else {
            vec![Modality::Text, Modality::Image]
        };
        let output_modality = match self.operation {
            OperationKind::Chat => Modality::Text,
            OperationKind::ImageGeneration => Modality::Image,
            OperationKind::VideoGeneration => Modality::Video,
        };
        if !descriptor.supports(self.operation, &input_modalities, output_modality) {
            return Err(ValidationError::UnsupportedOperation {
                model_id: descriptor.model_id.clone(),
                operation: self.operation.as_str().to_string(),
            });
        }

        // The declared execution mode must be able to produce the output.
        let has_video_output = output_modality == Modality::Video;
        if has_video_output && op.execution_mode == CapabilityExecutionMode::Immediate {
            return Err(ValidationError::Constraint(format!(
                "model '{}' declares immediate execution but video output cannot be inline",
                descriptor.model_id
            )));
        }

        self.validate_inputs(&op.constraints)?;
        self.validate_parameters(&op.constraints)?;

        Ok(self)
    }

    /// Validates input images against the descriptor budgets. Byte budgets
    /// apply to inline payloads; asset-id references have unknown local size
    /// and are only counted, not sized.
    fn validate_inputs(&self, constraints: &OperationConstraints) -> Result<(), ValidationError> {
        let image_count: usize = self.inputs.iter().map(|r| r.image_count()).sum();
        if !constraints.allows_input_images(image_count) {
            return Err(ValidationError::Constraint(format!(
                "input image count {image_count} exceeds declared maximum {:?}",
                constraints.max_input_images
            )));
        }
        for (index, resource) in self.inputs.iter().enumerate() {
            if let InputResource::InlineImage { image } = resource {
                if !constraints.allows_input_image_bytes(image.encoded_len() as u64) {
                    return Err(ValidationError::Constraint(format!(
                        "input image {index} ({} encoded bytes) exceeds declared maximum {:?}",
                        image.encoded_len(),
                        constraints.max_input_image_bytes
                    )));
                }
            }
        }
        Ok(())
    }

    /// Validates operation parameters against the declared constraint sets.
    fn validate_parameters(
        &self,
        constraints: &OperationConstraints,
    ) -> Result<(), ValidationError> {
        match (&self.parameters, self.operation) {
            (RequestParameters::Image { image }, OperationKind::ImageGeneration) => {
                let max = constraints.max_output_images;
                if let Some(max) = max {
                    if image.count == 0 || image.count > max {
                        return Err(ValidationError::Constraint(format!(
                            "output image count {} outside declared range 1..={max}",
                            image.count
                        )));
                    }
                }
                if let Some(ratio) = &image.aspect_ratio {
                    if !constraints.allows_aspect_ratio(ratio) {
                        return Err(ValidationError::Constraint(format!(
                            "aspect ratio '{ratio}' is not in the declared set"
                        )));
                    }
                }
                if let Some(res) = &image.resolution {
                    if !constraints.allows_resolution(res) {
                        return Err(ValidationError::Constraint(format!(
                            "resolution '{res}' is not in the declared set"
                        )));
                    }
                }
                Ok(())
            }
            (RequestParameters::Video { video }, OperationKind::VideoGeneration) => {
                if !constraints.allows_video_duration(video.duration_secs) {
                    return Err(ValidationError::Constraint(format!(
                        "video duration {}s is not in the declared set {:?}",
                        video.duration_secs, constraints.video_durations_secs
                    )));
                }
                if let Some(ratio) = &video.aspect_ratio {
                    if !constraints.allows_aspect_ratio(ratio) {
                        return Err(ValidationError::Constraint(format!(
                            "aspect ratio '{ratio}' is not in the declared set"
                        )));
                    }
                }
                if let Some(res) = &video.resolution {
                    if !constraints.allows_resolution(res) {
                        return Err(ValidationError::Constraint(format!(
                            "resolution '{res}' is not in the declared set"
                        )));
                    }
                }
                Ok(())
            }
            _ => Err(ValidationError::Constraint(
                "parameters do not match the requested operation".into(),
            )),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use astra_model::capability::{
        descriptor_with_operation, image_generation_operation, video_generation_operation,
        OperationConstraints,
    };

    fn image_descriptor() -> ModelDescriptor {
        descriptor_with_operation(
            "mock-image-large",
            image_generation_operation(OperationConstraints {
                max_input_images: Some(2),
                max_input_image_bytes: Some(4096),
                max_output_images: Some(4),
                aspect_ratios: Some(vec!["1:1".into(), "16:9".into()]),
                resolutions: Some(vec!["1024x1024".into()]),
                ..Default::default()
            }),
        )
    }

    fn video_descriptor() -> ModelDescriptor {
        descriptor_with_operation(
            "mock-video-basic",
            video_generation_operation(OperationConstraints {
                max_input_images: Some(1),
                max_output_videos: Some(1),
                video_durations_secs: Some(vec![4, 8]),
                aspect_ratios: Some(vec!["16:9".into()]),
                supports_cancel: true,
                supports_idempotent_submit: true,
                supports_query_by_client_id: true,
                ..Default::default()
            }),
        )
    }

    fn png_1x1() -> ImageContent {
        const PNG_1X1_B64: &str = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==";
        use base64::Engine as _;
        let bytes = base64::engine::general_purpose::STANDARD
            .decode(PNG_1X1_B64)
            .expect("valid test png");
        ImageContent::from_png(&bytes, 1, 1).expect("valid test png")
    }

    fn image_request() -> GenerationRequest {
        GenerationRequest {
            model_id: "mock-image-large".into(),
            operation: OperationKind::ImageGeneration,
            prompt: "a red apple on a table".into(),
            inputs: vec![],
            parameters: RequestParameters::Image {
                image: ImageParameters {
                    count: 2,
                    aspect_ratio: Some("1:1".into()),
                    resolution: Some("1024x1024".into()),
                },
            },
            provider_params: BTreeMap::new(),
        }
    }

    fn video_request() -> GenerationRequest {
        GenerationRequest {
            model_id: "mock-video-basic".into(),
            operation: OperationKind::VideoGeneration,
            prompt: "timelapse of a sunrise".into(),
            inputs: vec![],
            parameters: RequestParameters::Video {
                video: VideoParameters {
                    duration_secs: 8,
                    aspect_ratio: Some("16:9".into()),
                    resolution: None,
                },
            },
            provider_params: BTreeMap::new(),
        }
    }

    #[test]
    fn valid_image_request_passes_validation() {
        let request = image_request().try_new(&image_descriptor()).expect("valid");
        assert_eq!(request.model_id, "mock-image-large");
    }

    #[test]
    fn undeclared_operation_is_rejected_without_network() {
        let mut request = video_request();
        request.model_id = "mock-image-large".into();
        assert!(matches!(
            request.try_new(&image_descriptor()),
            Err(ValidationError::UnsupportedOperation { operation, .. })
                if operation == "video_generation"
        ));
    }

    #[test]
    fn empty_prompt_is_rejected() {
        let mut request = image_request();
        request.prompt = "   ".into();
        assert!(matches!(
            request.try_new(&image_descriptor()),
            Err(ValidationError::Constraint(_))
        ));
    }

    #[test]
    fn parameter_outside_declared_set_is_rejected() {
        let mut request = image_request();
        if let RequestParameters::Image { image } = &mut request.parameters {
            image.count = 8; // descriptor allows 1..=4
        }
        assert!(matches!(
            request.try_new(&image_descriptor()),
            Err(ValidationError::Constraint(_))
        ));

        let mut request = video_request();
        if let RequestParameters::Video { video } = &mut request.parameters {
            video.duration_secs = 6; // declared set is 4/8
        }
        let descriptor = video_descriptor();
        assert!(matches!(
            request.try_new(&descriptor),
            Err(ValidationError::Constraint(_))
        ));
    }

    #[test]
    fn mismatched_parameters_kind_is_rejected() {
        let mut request = image_request();
        request.parameters = RequestParameters::Video {
            video: VideoParameters {
                duration_secs: 4,
                ..Default::default()
            },
        };
        assert!(matches!(
            request.try_new(&image_descriptor()),
            Err(ValidationError::Constraint(_))
        ));
    }

    #[test]
    fn inline_images_are_budget_checked() {
        let mut request = image_request();
        // 3 inline images exceed the declared max of 2.
        request.inputs = vec![
            InputResource::InlineImage { image: png_1x1() },
            InputResource::InlineImage { image: png_1x1() },
            InputResource::InlineImage { image: png_1x1() },
        ];
        assert!(matches!(
            request.try_new(&image_descriptor()),
            Err(ValidationError::Constraint(_))
        ));

        // 2 inline images fit the count budget and are within byte budget.
        let mut request = image_request();
        request.inputs = vec![
            InputResource::InlineImage { image: png_1x1() },
            InputResource::InlineImage { image: png_1x1() },
        ];
        assert!(request.try_new(&image_descriptor()).is_ok());
    }

    #[test]
    fn request_json_round_trips() {
        let request = image_request();
        let json = serde_json::to_string(&request).expect("serialize");
        let back: GenerationRequest = serde_json::from_str(&json).expect("deserialize");
        // Compare via serialization: requests embed ImageContent, which does
        // not implement PartialEq (frozen astra-model API).
        let original = serde_json::to_value(&request).expect("serialize original");
        let round_tripped = serde_json::to_value(&back).expect("serialize round-trip");
        assert_eq!(original, round_tripped);
    }
}
