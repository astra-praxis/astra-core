//! `[providers.<id>]` 段：具名模型服务商。
//!
//! 设计边界：
//! - 一个 provider = 一个模型的端点。`[model].active = "<provider>/<model>"`
//!   引用它，因此 UI / CLI / astra-serve 看到的是同一份结构。
//! - 密钥永不落进本段：`api_key` 只存**引用字符串**
//!   （`secret:<namespace>/<key>` → `~/.astra/secrets.json`（KEK 信封）；
//!   `env:<VAR>` → 环境变量）。明文会被校验拦下。
//! - `models` 支持两种写法：纯字符串（完全按内置字典推导能力）与内联表
//!   （只覆盖需要的那几项，其余仍走推导）。写回由宿主的 toml_edit 负责
//!   在两种形态间无损转换。
//! - 本地推理不再是产品能力：需要本地端点时配普通 `openai-compatible`
//!   provider 即可（不引入第二套生命周期）。

use std::collections::BTreeMap;

use serde::Deserialize;

/// provider 请求超时缺省值（秒）。仅 TOML 可配，不进 UI。
pub const DEFAULT_PROVIDER_TIMEOUT_SECS: u64 = 300;

/// 模型上下文窗口兜底值（字典推不出时）。
pub const DEFAULT_CONTEXT_WINDOW: u32 = 128_000;

/// 服务商协议形状。新增形状的前置条件：astra-model 先有对应 backend。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
pub enum ProviderKind {
    /// OpenAI 兼容 chat/completions（云端 API、网关、ollama、本地 llama-server）
    #[default]
    #[serde(rename = "openai-compatible")]
    OpenAiCompatible,
    /// Anthropic 原生 Messages API
    #[serde(rename = "anthropic")]
    Anthropic,
}

/// 推导 / 覆盖后的模型能力。
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ModelCapabilities {
    pub context_window: u32,
    pub max_output_tokens: Option<u32>,
    /// 支持工具调用（function calling）
    pub tools: bool,
    /// 支持图片输入
    pub vision: bool,
    /// 支持扩展思考（reasoning / thinking）
    pub reasoning: bool,
}

impl Default for ModelCapabilities {
    fn default() -> Self {
        Self {
            context_window: DEFAULT_CONTEXT_WINDOW,
            max_output_tokens: None,
            tools: true,
            vision: false,
            reasoning: false,
        }
    }
}

/// 内联表写法：只写需要覆盖的项，其余按字典推导。
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelSpec {
    pub id: String,
    pub context_window: Option<u32>,
    /// 单次输出上限（仅 TOML 可配）
    pub max_output_tokens: Option<u32>,
    pub tools: Option<bool>,
    pub vision: Option<bool>,
    pub reasoning: Option<bool>,
}

/// `models` 数组元素：`"gpt-5.2"` 或 `{ id = "gpt-5.2", vision = true }`。
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(untagged)]
pub enum ModelEntry {
    Simple(String),
    Detailed(ModelSpec),
}

impl ModelEntry {
    pub fn id(&self) -> &str {
        match self {
            Self::Simple(id) => id,
            Self::Detailed(spec) => spec.id.as_str(),
        }
    }

    pub fn is_simple(&self) -> bool {
        matches!(self, Self::Simple(_))
    }

    /// 能力解析：纯字符串 = 字典推导；内联表 = 显式值优先、缺项补推导。
    pub fn capabilities(&self) -> ModelCapabilities {
        match self {
            Self::Simple(id) => infer_model_capabilities(id),
            Self::Detailed(spec) => {
                let base = infer_model_capabilities(&spec.id);
                ModelCapabilities {
                    context_window: spec.context_window.unwrap_or(base.context_window),
                    max_output_tokens: spec.max_output_tokens.or(base.max_output_tokens),
                    tools: spec.tools.unwrap_or(base.tools),
                    vision: spec.vision.unwrap_or(base.vision),
                    reasoning: spec.reasoning.unwrap_or(base.reasoning),
                }
            }
        }
    }
}

/// 按模型 ID 推导主流模型能力（内置字典）。
///
/// 规则只做「前缀/子串 → 家族」的粗分类：
/// - 家族内差异（如 qwen-vl）用更具体的子串先匹配；
/// - 推不出的一律回落到 [`ModelCapabilities::default`]（128k / tools / 无视觉无思考）。
pub fn infer_model_capabilities(model_id: &str) -> ModelCapabilities {
    let id = model_id.trim().to_ascii_lowercase();
    let has = |needle: &str| id.contains(needle);
    let cap = |context_window: u32, tools: bool, vision: bool, reasoning: bool| ModelCapabilities {
        context_window,
        max_output_tokens: None,
        tools,
        vision,
        reasoning,
    };

    // Anthropic：Claude 3.7+ / 4 全系支持工具 + 视觉 + 扩展思考
    if has("claude") {
        return cap(200_000, true, true, true);
    }
    // OpenAI 推理模型 o1 / o3 / o4
    if has("o1") || has("o3") || has("o4") {
        return cap(200_000, true, true, true);
    }
    // GPT-5 家族
    if has("gpt-5") {
        return cap(400_000, true, true, true);
    }
    if has("gpt-4.1") {
        return cap(1_000_000, true, true, false);
    }
    if has("gpt-4o") || has("gpt-4-turbo") {
        return cap(128_000, true, true, false);
    }
    // DeepSeek：R1 / reasoner 有思考但无工具；V 系列反之
    if has("deepseek-r1") || has("deepseek-reasoner") || has("deepseek-r") {
        return cap(128_000, false, false, true);
    }
    if has("deepseek") {
        return cap(128_000, true, false, false);
    }
    // Qwen：VL 支持视觉，QWQ / thinking 支持思考
    if has("qwen") {
        let vision = has("vl");
        let reasoning = has("qwq") || has("thinking") || has("reasoner");
        return cap(128_000, true, vision, reasoning);
    }
    // Gemini：2.5 系列自带思考
    if has("gemini") {
        return cap(1_000_000, true, true, has("2.5"));
    }
    // 国内主流 OpenAI 兼容网关
    if has("kimi") || has("moonshot") || has("glm") {
        return cap(128_000, true, false, false);
    }
    if has("minimax") {
        return cap(200_000, true, false, false);
    }
    // 本地开源权重
    if has("llama") || has("mistral") || has("mixtral") {
        return cap(128_000, true, false, false);
    }

    ModelCapabilities::default()
}

/// `[providers.<id>]` 单条。
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProviderEntry {
    /// 展示名；缺省用 id
    pub label: Option<String>,
    #[serde(default)]
    pub kind: ProviderKind,
    pub base_url: Option<String>,
    /// 密钥引用：`secret:<ns>/<key>` / `env:<VAR>`
    pub api_key: Option<String>,
    /// 请求超时（秒）；缺省 [`DEFAULT_PROVIDER_TIMEOUT_SECS`]
    pub timeout_secs: Option<u64>,
    /// 候选模型清单（字符串或内联表混写）
    #[serde(default)]
    pub models: Vec<ModelEntry>,
}

impl ProviderEntry {
    pub fn display_name(&self, id: &str) -> String {
        self.label
            .clone()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| id.to_string())
    }

    /// 候选模型 id 清单（保持声明顺序）。
    pub fn model_ids(&self) -> Vec<String> {
        self.models.iter().map(|m| m.id().to_string()).collect()
    }

    pub fn model_entries(&self) -> &[ModelEntry] {
        &self.models
    }

    pub fn find_model(&self, model_id: &str) -> Option<&ModelEntry> {
        self.models.iter().find(|m| m.id() == model_id)
    }

    /// 解析后的能力：清单里有就用（含覆盖），没有就按 id 推导。
    pub fn model_capabilities(&self, model_id: &str) -> ModelCapabilities {
        self.find_model(model_id)
            .map(ModelEntry::capabilities)
            .unwrap_or_else(|| infer_model_capabilities(model_id))
    }

    pub fn timeout_secs(&self) -> u64 {
        self.timeout_secs
            .filter(|s| *s > 0)
            .unwrap_or(DEFAULT_PROVIDER_TIMEOUT_SECS)
    }

    /// 解析用的 base_url（去空白；空串 = 未配置）。
    pub fn resolved_base_url(&self) -> Option<String> {
        self.base_url
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
    }
}

/// `[providers]` 表：id → provider。
pub type ProvidersMap = BTreeMap<String, ProviderEntry>;

/// provider / model id 的字符约束（TOML 裸键安全，同时挡住明显误输入）。
pub fn is_valid_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
}

/// `api_key` 字段的引用形式（解析后）。
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ApiKeyRef {
    /// `secret:<namespace>/<key>` → `~/.astra/secrets.json`（KEK 信封）
    Secret { namespace: String, key: String },
    /// `env:<VAR>` → 环境变量
    Env { var: String },
    /// 裸值（明文）；校验期直接报错，不再容忍
    Literal(String),
}

impl ApiKeyRef {
    pub fn parse(raw: &str) -> Self {
        if let Some(rest) = raw.strip_prefix("secret:") {
            if let Some((namespace, key)) = rest.split_once('/') {
                if !namespace.is_empty() && !key.is_empty() {
                    return Self::Secret {
                        namespace: namespace.to_string(),
                        key: key.to_string(),
                    };
                }
            }
        }
        if let Some(var) = raw.strip_prefix("env:") {
            if !var.is_empty() {
                return Self::Env {
                    var: var.to_string(),
                };
            }
        }
        Self::Literal(raw.to_string())
    }

    /// 需要宿主从 secrets.json 取值的引用。
    pub fn secret_parts(&self) -> Option<(&str, &str)> {
        match self {
            Self::Secret { namespace, key } => Some((namespace, key)),
            _ => None,
        }
    }

    pub fn is_literal(&self) -> bool {
        matches!(self, Self::Literal(_))
    }
}

/// 段级校验：返回**必须修**的问题（严格入口转成错误，软加载转成告警）。
pub fn validate(providers: &ProvidersMap) -> Vec<String> {
    let mut errors = Vec::new();
    for (id, entry) in providers {
        if !is_valid_id(id) {
            errors.push(format!(
                "[providers.{id}] id 非法：只允许字母/数字/下划线/连字符，长度 1-64"
            ));
            continue;
        }
        if entry.resolved_base_url().is_none() {
            errors.push(format!("[providers.{id}] 缺少 base_url"));
        }
        if entry.kind == ProviderKind::Anthropic && entry.api_key.is_none() {
            errors.push(format!("[providers.{id}] anthropic 需要 api_key"));
        }
        if let Some(raw) = &entry.api_key {
            if let ApiKeyRef::Literal(_) = ApiKeyRef::parse(raw) {
                errors.push(format!(
                    "[providers.{id}] api_key 必须是引用：\"secret:{id}\" 或 \"env:YOUR_API_KEY\"（禁止明文）"
                ));
            }
        }
        let mut seen = std::collections::HashSet::new();
        for model in &entry.models {
            let mid = model.id().trim();
            if mid.is_empty() {
                errors.push(format!("[providers.{id}] models 里有空模型 id"));
            } else if !seen.insert(mid.to_string()) {
                errors.push(format!("[providers.{id}] 模型 '{mid}' 重复"));
            }
        }
    }
    errors
}
