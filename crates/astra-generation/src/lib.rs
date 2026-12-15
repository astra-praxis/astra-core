//! # astra-generation
//!
//! Reusable multimodal generation protocol: typed image/video requests,
//! ordered generation outputs as asset references, and the
//! [`GenerationProvider`] trait with explicit submit/status/result/cancel
//! semantics.
//!
//! Layering: this crate depends only on `astra-error` and `astra-model`
//! (capability descriptors for request validation). It deliberately does not
//! depend on `astra-task` / `astra-events` / `astra-core`; the task manager
//! adapts provider observations into task states, not the other way around.
//!
//! Scope notes:
//! - One concrete adapter ships here: [`openai_images`] (OpenAI Images API
//!   style, `b64_json` responses). It is HTTP-mock tested only and has not
//!   been verified against the real gateway; adapters for other vendors live
//!   with their providers and must declare capabilities via `astra-model`
//!   descriptors.
//! - Media outputs are [`MediaRef`] asset references only; binary payloads
//!   never flow through this protocol.
//! - A remote task completing does not mean the asset is locally available;
//!   [`MediaLocation`] separates provider-temporary URLs from persisted
//!   assets and download remains the host's responsibility.

pub mod error;
pub mod media;
pub mod mock;
pub mod openai_images;
pub mod provider;
pub mod request;

pub use error::{GenerationError, SubmissionUnknown, ValidationError};
pub use media::{AssetSource, GenerationOutput, MediaKind, MediaLocation, MediaRef, OutputKind};
pub use openai_images::{ImageSink, OpenAIImageModel, OpenAIImagesConfig, OpenAIImagesProvider};
pub use provider::{
    CancelOutcome, GenerationProvider, ProviderObservation, ProviderTaskHandle, SubmitOutcome,
    TaskPhase,
};
pub use request::{
    GenerationRequest, ImageParameters, InputResource, RequestParameters, VideoParameters,
};
