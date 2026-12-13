//! # astra-model
//!
//! Model abstraction layer. `ModelBackend` is the trait any streaming backend
//! implements (rig / hand-rolled SSE / future external agent adapters); the
//! built-in `RigBackend` wraps rig-core's OpenAI-compatible chat completions.
//!
//! Tool-side protocol types (`ToolDefinition` / `ToolCall`) live here —
//! they are part of the model request/response wire format. The tool layer
//! (astra-tools) consumes them from this crate.

pub mod anthropic;
pub mod capability;
pub mod http;
pub mod image;
pub mod model;
pub mod openai_sse;
pub mod tool_call;

pub use anthropic::AnthropicBackend;
pub use capability::{
    check_image_budget, descriptor_with_operation, image_generation_operation,
    video_generation_operation, CapabilityError, ExecutionMode, ImageBudgetError,
    LegacyCapabilityFlags, Modality, ModelDescriptor, OperationConstraints, OperationDescriptor,
    OperationKind,
};
pub use image::{ImageContent, ImageEncoding};
pub use model::{
    ChatMessage, Delta, DeltaStream, MessageContent, ModelBackend, ModelCapability, ModelRequest,
    RigBackend, Role, ThinkingConfig, TokenUsage,
};
pub use tool_call::{ToolCall, ToolDefinition};
