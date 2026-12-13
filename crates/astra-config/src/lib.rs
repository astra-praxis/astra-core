//! # astra-config
//!
//! User configuration layer for the astra agent runtime.
//!
//! Boundary invariants:
//! - Config reads files, resolves defaults, produces typed values. It never
//!   participates in a Run and never snapshots into storage.
//! - `RunConfig`/`ThreadConfig` remain the runtime assembly params; this
//!   layer is one *source* for them, not a replacement.
//! - No config file = all defaults, zero disk footprint (`~/.astra` is never
//!   created implicitly) — hosts that ignore this crate see no change.
//! - Secrets never live in the config file: `api_key` stores a *reference*
//!   (`secret:<ns>/<key>` for `~/.astra/secrets.json`, `env:<VAR>` for an
//!   environment variable), never the key itself.
//!
//! Precedence: built-in defaults < config.toml < env (secrets only).

use std::path::{Path, PathBuf};

use astra_error::{Error, Result};
use serde::Deserialize;

// ===== Schema =====

/// 服务商协议形状（`[providers.<id>].kind` 的协议侧）。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
pub enum ModelProvider {
    #[serde(rename = "openai-compatible")]
    OpenAiCompatible,
    #[serde(rename = "anthropic")]
    Anthropic,
}

/// 推理强度（`[model].reasoning_effort`）。
/// `off` = 不向模型请求扩展思考；其余映射 reasoning_effort / thinking budget。
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
    Off,
    Low,
    #[default]
    Medium,
    High,
}

impl ReasoningEffort {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
        }
    }

    /// `off` 时不向请求体写 thinking / reasoning_effort 字段。
    pub fn is_enabled(self) -> bool {
        !matches!(self, Self::Off)
    }
}

/// `[model]` 段：只表达「默认用哪个模型」，端点细节在 `[providers.*]`。
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModelSection {
    /// 默认模型：`"<provider_id>/<model_id>"`
    pub active: String,
    /// 后台记忆摘要专用的便宜小模型（同格式）；缺省 = 不启用 agent 摘要
    pub summary: Option<String>,
    /// 推理强度；缺省 `medium`（模型不支持思考时由 backend 自行忽略）
    #[serde(default)]
    pub reasoning_effort: ReasoningEffort,
}

/// 已废弃但**仍然接受**的顶层键：写在这里只为不向老配置报「未知配置项」，
/// 不再有对应字段与消费者（项目树递归扫描随 WorkspacePage 一并下线）。
const IGNORED_TOP_LEVEL_KEYS: &[&str] = &["scan_depth"];

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StorageKind {
    #[default]
    Memory,
    Sqlite,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StorageSection {
    #[serde(rename = "type", default)]
    pub type_: StorageKind,
    pub path: Option<PathBuf>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PermissionPreset {
    #[default]
    /// `ToolPolicy::default` (wired in 5.2 via the astra-permission factory).
    Standard,
    /// `ToolPolicy::strict` (wired in 5.2): everything requires confirm.
    Strict,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PermissionSection {
    #[serde(default)]
    pub preset: PermissionPreset,
}

#[derive(Debug, Clone, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkspaceSection {
    pub root: PathBuf,
}

// ===== [tools]：内置工具的可配置项（收编旧 settings.json / generation.json）=====

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SearchEngine {
    #[default]
    Bing,
    Duckduckgo,
    Searxng,
}

/// `[tools.search]`：`search_web` 的搜索引擎。
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SearchToolSection {
    #[serde(default)]
    pub engine: SearchEngine,
    /// SearXNG 实例地址（engine = searxng 时必填）
    pub endpoint: Option<String>,
}

/// `[tools.image_gen]`：`generate_image` 的端点与密钥引用。
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImageGenSection {
    #[serde(default)]
    pub enabled: bool,
    pub base_url: Option<String>,
    pub model: Option<String>,
    /// 密钥引用：`secret:<ns>/<key>` / `env:<VAR>`
    pub api_key: Option<String>,
}

/// `[tools]` 段；整段可缺省。
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ToolsSection {
    #[serde(default)]
    pub search: SearchToolSection,
    #[serde(default)]
    pub image_gen: ImageGenSection,
}

/// `[relay]` 段：桌面端与云端守护进程共用的外出中继客户端。
/// 整段可缺省；`token` 只接受 `secret:<ns>/<key>` / `env:<VAR>` 引用。
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RelaySection {
    /// 中继域名（TLS 时必须是域名，不能是 IP）。
    pub host: Option<String>,
    /// 控制端口；缺省由宿主决定。
    pub control_port: Option<u16>,
    /// 接入令牌引用：`secret:relay/token` / `env:ASTRA_RELAY_TOKEN`。
    pub token: Option<String>,
    /// 服务器前置 TLS 终止（入口 URL 用 https）。
    #[serde(default)]
    pub tls: bool,
    /// 启动时自动重连（桌面自动恢复 / 守护进程自启）。
    #[serde(default)]
    pub auto: bool,
}

impl RelaySection {
    /// 解析接入令牌；`secret:` / `env:` 之外的字面值返回 `None`（配置 v2 规则）。
    pub fn resolve_token(&self, store: &crate::secret::SecretStore) -> Option<String> {
        self.token.as_deref().and_then(|raw| store.resolve(raw))
    }
}

/// `[daemon]` 段：无头 HTTP/SSE 守护端（`astra-daemon`）。
/// 整段可缺省；`token` 只接受 `secret:` / `env:` 引用。
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct DaemonSection {
    /// 监听地址，如 `127.0.0.1:8787`（缺省仅回环）。
    pub bind: Option<String>,
    /// Bearer 令牌引用：`secret:daemon/token` / `env:ASTRA_DAEMON_TOKEN`。
    pub token: Option<String>,
    /// 默认项目根；缺省回落 `[workspace].root`。
    pub project_root: Option<PathBuf>,
    /// 严格只读 shell 命令（git status/diff/log、cargo check 等）自动放行，
    /// 不弹审批。缺省 `true`。
    #[serde(default = "default_true")]
    pub readonly_shell_auto_allow: bool,
}

fn default_true() -> bool {
    true
}

impl Default for DaemonSection {
    fn default() -> Self {
        Self {
            bind: None,
            token: None,
            project_root: None,
            readonly_shell_auto_allow: true,
        }
    }
}

impl DaemonSection {
    pub fn resolve_token(&self, store: &crate::secret::SecretStore) -> Option<String> {
        self.token.as_deref().and_then(|raw| store.resolve(raw))
    }
}

/// Parsed + validated configuration. `astra_home` is resolved at load time
///  and carried along as the base for relative storage
/// paths; it is not part of the TOML schema.
#[derive(Debug, Clone, Deserialize)]
pub struct AstraConfig {
    #[serde(default)]
    pub model: Option<ModelSection>,
    /// 具名模型服务商；`[model].active` 引用这里。
    #[serde(default)]
    pub providers: ProvidersMap,
    /// 内置工具配置（搜索 / 生图）。
    #[serde(default)]
    pub tools: ToolsSection,
    #[serde(default)]
    pub storage: StorageSection,
    #[serde(default)]
    pub permission: PermissionSection,
    #[serde(default)]
    pub workspace: Option<WorkspaceSection>,
    #[serde(default)]
    pub logging: LoggingSection,
    /// MCP servers; absent or empty = MCP off.
    #[serde(default)]
    pub mcp: McpSection,
    /// 外出中继客户端（桌面 / 云端守护共用）；缺省 = 不启用中继。
    #[serde(default)]
    pub relay: RelaySection,
    /// 无头守护端监听与鉴权；缺省 = 仅命令行使用。
    #[serde(default)]
    pub daemon: DaemonSection,
    #[serde(skip)]
    pub astra_home: PathBuf,
}

impl Default for AstraConfig {
    fn default() -> Self {
        Self {
            model: None,
            providers: ProvidersMap::new(),
            tools: ToolsSection::default(),
            storage: StorageSection::default(),
            permission: PermissionSection::default(),
            workspace: None,
            logging: LoggingSection::default(),
            mcp: McpSection::default(),
            relay: RelaySection::default(),
            daemon: DaemonSection::default(),
            astra_home: PathBuf::new(),
        }
    }
}

// ===== Loading =====

/// Resolve the astra home directory: `ASTRA_HOME` env wins (tests / sandbox /
/// multi-instance), default `$HOME/.astra` (via the `home` crate).
pub fn resolve_astra_home() -> PathBuf {
    if let Ok(home) = std::env::var("ASTRA_HOME") {
        if !home.is_empty() {
            return PathBuf::from(home);
        }
    }
    match home::home_dir() {
        Some(h) => h.join(".astra"),
        None => PathBuf::from(".astra"),
    }
}

/// 软加载结果：语法错误不再让整个进程失去配置能力。
///
/// - `error` 只表示**文件整体不可解析**（TOML 语法错误 / 读盘失败）；此时
///   `config` 全默认，宿主应提示用户「已回退默认配置」并锁住配置写回。
/// - `warnings` 收集「已按默认处理」的单段失败、未知顶层键、夹紧与迁移建议。
///   某一段（如 `[providers]`）写错只降级该段，不再连带关掉 `[mcp]`。
#[derive(Debug, Clone)]
pub struct LoadOutcome {
    pub config: AstraConfig,
    pub warnings: Vec<String>,
    pub error: Option<String>,
    /// 实际读取的路径（不存在也会返回）
    pub path: PathBuf,
}

impl LoadOutcome {
    /// 严格语义：任何 error 转成 `Err`（CLI 等「配置必须正确」的调用方）。
    pub fn into_result(self) -> Result<AstraConfig> {
        match self.error {
            Some(e) => Err(Error::Config(e)),
            None => Ok(self.config),
        }
    }

    pub fn has_warnings(&self) -> bool {
        !self.warnings.is_empty()
    }

    /// 给宿主上报/落日志用的一行摘要（无问题 = None）。
    pub fn summary(&self) -> Option<String> {
        let mut parts = Vec::new();
        if let Some(e) = &self.error {
            parts.push(format!("配置文件不可解析，已回退默认配置：{e}"));
        }
        if !self.warnings.is_empty() {
            parts.push(self.warnings.join("；"));
        }
        if parts.is_empty() {
            None
        } else {
            Some(parts.join("；"))
        }
    }
}

/// Load `<astra_home>/config.toml`. Missing file = all defaults. 坏段降级为告警。
pub fn load() -> LoadOutcome {
    let astra_home = resolve_astra_home();
    load_at(&astra_home.join("config.toml"), astra_home)
}

/// Load an explicit config file path (CLI `--config`, tests). `astra_home`
/// is still resolved for relative storage-path basing.
pub fn load_from(path: &Path) -> LoadOutcome {
    let astra_home = resolve_astra_home();
    load_at(path, astra_home)
}

fn load_at(path: &Path, astra_home: PathBuf) -> LoadOutcome {
    let defaults = || AstraConfig {
        astra_home: astra_home.clone(),
        ..AstraConfig::default()
    };
    match std::fs::read_to_string(path) {
        Ok(text) => {
            let analysis = analyze(&text, astra_home);
            let mut warnings = analysis.warnings;
            warnings.extend(analysis.errors);
            LoadOutcome {
                config: analysis.config,
                warnings,
                error: analysis.syntax_error,
                path: path.to_path_buf(),
            }
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            tracing::debug!("no config file at {}; using defaults", path.display());
            LoadOutcome {
                config: defaults(),
                warnings: Vec::new(),
                error: None,
                path: path.to_path_buf(),
            }
        }
        Err(e) => LoadOutcome {
            config: defaults(),
            warnings: Vec::new(),
            error: Some(format!(
                "failed to read config file {}: {e}",
                path.display()
            )),
            path: path.to_path_buf(),
        },
    }
}

/// Parse TOML text against an explicit astra home (pure — no env, no IO).
/// **严格入口**：语法错误、未知键、坏段、语义校验失败都返回 `Err`
/// （MCP 配置写入前的校验闸门等「不能落坏配置」的调用方用）。
pub fn parse_str(text: &str, astra_home: PathBuf) -> Result<AstraConfig> {
    let analysis = analyze(text, astra_home);
    if let Some(err) = analysis.syntax_error {
        return Err(Error::Config(err));
    }
    if let Some(err) = analysis.errors.first() {
        return Err(Error::Config(err.clone()));
    }
    for warning in &analysis.warnings {
        tracing::warn!("{warning}");
    }
    Ok(analysis.config)
}

/// 软解析：与 [`parse_str`] 同一套分析，但把致命问题留在 `warnings`/`error`
/// 里交给调用方决定（`load` 用它对坏段做降级）。
pub fn parse_outcome(text: &str, astra_home: PathBuf) -> LoadOutcome {
    let analysis = analyze(text, astra_home);
    let mut warnings = analysis.warnings;
    warnings.extend(analysis.errors);
    LoadOutcome {
        config: analysis.config,
        warnings,
        error: analysis.syntax_error,
        path: PathBuf::new(),
    }
}

/// 单次分析的完整结果（纯数据）。
struct ConfigAnalysis {
    config: AstraConfig,
    warnings: Vec<String>,
    /// 致命级别的问题（严格入口返回 Err；软加载降级为告警）
    errors: Vec<String>,
    /// TOML 语法错误：整份文件不可解析
    syntax_error: Option<String>,
}

/// 已知的顶层键（其余顶层键 = 拼写错误告警）。
const KNOWN_TOP_LEVEL_KEYS: &[&str] = &[
    "model",
    "providers",
    "tools",
    "storage",
    "permission",
    "workspace",
    "logging",
    "mcp",
    "relay",
    "daemon",
];

/// 逐段反序列化：某一段失败只降级该段，不影响其他段。
fn section<'de, T: Deserialize<'de>>(
    table: &toml::Table,
    key: &str,
    errors: &mut Vec<String>,
) -> Option<T> {
    let value = table.get(key)?;
    match value.clone().try_into::<T>() {
        Ok(parsed) => Some(parsed),
        Err(e) => {
            errors.push(format!("[{key}] 段解析失败，已按默认处理：{e}"));
            None
        }
    }
}

fn analyze(text: &str, astra_home: PathBuf) -> ConfigAnalysis {
    let mut config = AstraConfig {
        astra_home,
        ..AstraConfig::default()
    };
    let mut warnings = Vec::new();
    let mut errors = Vec::new();

    let table: toml::Table = match text.parse() {
        Ok(t) => t,
        Err(e) => {
            return ConfigAnalysis {
                config,
                warnings,
                errors,
                syntax_error: Some(format!("failed to parse config: {e}")),
            }
        }
    };

    for key in table.keys() {
        if !KNOWN_TOP_LEVEL_KEYS.contains(&key.as_str())
            && !IGNORED_TOP_LEVEL_KEYS.contains(&key.as_str())
        {
            errors.push(format!(
                "未知配置项 `{key}`（可用顶层项：{}）",
                KNOWN_TOP_LEVEL_KEYS.join(" / ")
            ));
        }
    }

    if table
        .keys()
        .any(|k| IGNORED_TOP_LEVEL_KEYS.contains(&k.as_str()))
    {
        // 废弃键静默接受：不进 warnings（否则会被当成配置问题展示给用户）
        tracing::debug!(
            "ignoring deprecated top-level config keys: {}",
            IGNORED_TOP_LEVEL_KEYS.join(", ")
        );
    }

    if let Some(v) = section::<ModelSection>(&table, "model", &mut errors) {
        config.model = Some(v);
    }
    if let Some(v) = section::<ProvidersMap>(&table, "providers", &mut errors) {
        config.providers = v;
    }
    if let Some(v) = section::<ToolsSection>(&table, "tools", &mut errors) {
        config.tools = v;
    }
    if let Some(v) = section::<StorageSection>(&table, "storage", &mut errors) {
        config.storage = v;
    }
    if let Some(v) = section::<PermissionSection>(&table, "permission", &mut errors) {
        config.permission = v;
    }
    if let Some(v) = section::<WorkspaceSection>(&table, "workspace", &mut errors) {
        config.workspace = Some(v);
    }
    if let Some(v) = section::<LoggingSection>(&table, "logging", &mut errors) {
        config.logging = v;
    }
    if let Some(v) = section::<McpSection>(&table, "mcp", &mut errors) {
        config.mcp = v;
    }
    if let Some(v) = section::<RelaySection>(&table, "relay", &mut errors) {
        config.relay = v;
    }
    if let Some(v) = section::<DaemonSection>(&table, "daemon", &mut errors) {
        config.daemon = v;
    }

    let (mut semantic_errors, mut semantic_warnings) = validate(&config);
    errors.append(&mut semantic_errors);
    warnings.append(&mut semantic_warnings);

    ConfigAnalysis {
        config,
        warnings,
        errors,
        syntax_error: None,
    }
}

/// 语义校验：`(必须修的, 建议)`。
fn validate(config: &AstraConfig) -> (Vec<String>, Vec<String>) {
    let mut errors = Vec::new();
    let warnings = Vec::new();

    if let Err(e) = config.mcp.validate() {
        errors.push(e.to_string());
    }

    errors.extend(providers::validate(&config.providers));

    if let Some(model) = &config.model {
        if model.active.trim().is_empty() {
            errors.push("[model].active 不能为空（格式 \"<provider>/<model>\"）".into());
        } else if let Err(e) = config.resolve_active(&model.active) {
            errors.push(e.to_string());
        }
        if let Some(summary) = &model.summary {
            if summary.trim().is_empty() {
                errors.push("[model].summary 不能为空字符串（不需要就删掉）".into());
            } else if let Err(e) = config.resolve_active(summary) {
                errors.push(format!("[model].summary: {e}"));
            }
        }
    }

    let search = &config.tools.search;
    if search.engine == SearchEngine::Searxng
        && search
            .endpoint
            .as_deref()
            .map(str::trim)
            .unwrap_or("")
            .is_empty()
    {
        errors.push("[tools.search] engine = \"searxng\" 需要 endpoint".into());
    }
    let image_gen = &config.tools.image_gen;
    if image_gen.enabled {
        if image_gen
            .base_url
            .as_deref()
            .map(str::trim)
            .unwrap_or("")
            .is_empty()
        {
            errors.push("[tools.image_gen] enabled = true 需要 base_url".into());
        }
        if image_gen
            .model
            .as_deref()
            .map(str::trim)
            .unwrap_or("")
            .is_empty()
        {
            errors.push("[tools.image_gen] enabled = true 需要 model".into());
        }
    }
    if let Some(raw) = &image_gen.api_key {
        if providers::ApiKeyRef::parse(raw).is_literal() {
            errors.push(
                "[tools.image_gen] api_key 必须是引用：\"secret:tools/image_gen\" 或 \"env:VAR\""
                    .into(),
            );
        }
    }

    (errors, warnings)
}

// ===== Model resolution =====

/// `"<provider>/<model>"` 解析出的端点 + 能力——纯数据，不读 env、不碰磁盘。
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedModel {
    pub provider_id: String,
    pub provider_label: String,
    pub model_id: String,
    /// 实际协议（两种形状都走各自 backend）
    pub protocol: ModelProvider,
    pub base_url: String,
    /// 密钥引用原文（`secret:` / `env:` / None）
    pub api_key_ref: Option<String>,
    /// 上下文窗口（字典推导或用户覆盖）
    pub context_window: u32,
    pub max_output_tokens: Option<u32>,
    pub tools: bool,
    pub vision: bool,
    pub reasoning: bool,
    /// `[model].reasoning_effort`
    pub reasoning_effort: ReasoningEffort,
    /// provider 请求超时（秒）
    pub timeout_secs: u64,
}

impl ResolvedModel {
    /// 解析出可直接使用的密钥（`secret:` 通过注入的 [`SecretStore`] 解密）。
    /// 明文裸值不再接受（配置校验阶段已报错）。
    pub fn api_key_with(&self, secrets: &SecretStore) -> String {
        match self.api_key_ref.as_deref() {
            None => String::new(),
            Some(raw) => secrets.resolve_or_empty(raw),
        }
    }

    /// 解析出可直接使用的密钥。
    ///
    /// - `env:<VAR>` → 环境变量值（缺失 = 空串 + 告警，本地后端无需密钥）
    /// - `secret:<ns>/<key>` → **空串**：本 crate 不接触加密文件，宿主需先用
    ///   [`secret_ref`](Self::secret_ref) 从 secrets.json 取值。
    pub fn api_key(&self) -> String {
        match self.api_key_ref.as_deref() {
            None => String::new(),
            Some(raw) => match providers::ApiKeyRef::parse(raw) {
                providers::ApiKeyRef::Env { var } => match std::env::var(&var) {
                    Ok(k) if !k.is_empty() => k,
                    _ => {
                        tracing::warn!(
                            "env var {} not set; api_key is empty (fine for local backends; cloud backends will fail on first request)",
                            var
                        );
                        String::new()
                    }
                },
                providers::ApiKeyRef::Secret { .. } => {
                    tracing::warn!(
                        "api_key 引用 {raw} 需要宿主从 secrets.json 解析；astra-config 侧留空"
                    );
                    String::new()
                }
                providers::ApiKeyRef::Literal(key) => key,
            },
        }
    }

    /// `secret:<namespace>/<key>` 的解析目标（宿主查 secrets.json 用）。
    pub fn secret_ref(&self) -> Option<(String, String)> {
        let raw = self.api_key_ref.as_deref()?;
        let key_ref = providers::ApiKeyRef::parse(raw);
        let (ns, key) = key_ref.secret_parts()?;
        Some((ns.to_string(), key.to_string()))
    }
}

impl AstraConfig {
    /// 本配置对应的密钥存储（`<astra_home>/.astra-kek` + `secrets.json`）。
    pub fn secret_store(&self) -> SecretStore {
        SecretStore::new(self.astra_home.clone())
    }

    /// SQLite file location; `None` when storage type is `memory`.
    pub fn resolved_storage_path(&self) -> Option<PathBuf> {
        match self.storage.type_ {
            StorageKind::Memory => None,
            StorageKind::Sqlite => Some(match &self.storage.path {
                Some(p) if p.is_absolute() => p.clone(),
                Some(p) => self.astra_home.join(p),
                None => self.astra_home.join("data").join("astra.db"),
            }),
        }
    }

    /// Workspace root resolved to an absolute path (relative → process CWD).
    pub fn resolved_workspace_root(&self) -> Option<PathBuf> {
        self.workspace.as_ref().map(|w| {
            if w.root.is_absolute() {
                w.root.clone()
            } else {
                std::env::current_dir()
                    .unwrap_or_else(|_| PathBuf::from("."))
                    .join(&w.root)
            }
        })
    }

    /// 解析 `"<provider>/<model>"` 引用。
    pub fn resolve_active(&self, active: &str) -> Result<ResolvedModel> {
        let active = active.trim();
        let (provider_id, model_id) = active.split_once('/').ok_or_else(|| {
            Error::Config(format!(
                "模型引用 \"{active}\" 需要 \"<provider>/<model>\" 形式"
            ))
        })?;
        if provider_id.is_empty() || model_id.is_empty() {
            return Err(Error::Config(format!(
                "模型引用 \"{active}\" 的 provider / model 都不能为空"
            )));
        }
        let entry = self.providers.get(provider_id).ok_or_else(|| {
            Error::Config(format!(
                "模型引用 \"{active}\" 指向未定义的 provider '{provider_id}'（缺 [providers.{provider_id}]）"
            ))
        })?;
        let base_url = entry
            .resolved_base_url()
            .ok_or_else(|| Error::Config(format!("[providers.{provider_id}] 缺少 base_url")))?;
        let capabilities = entry.model_capabilities(model_id);
        let protocol = match entry.kind {
            providers::ProviderKind::Anthropic => ModelProvider::Anthropic,
            _ => ModelProvider::OpenAiCompatible,
        };
        Ok(ResolvedModel {
            provider_id: provider_id.to_string(),
            provider_label: entry.display_name(provider_id),
            model_id: model_id.to_string(),
            protocol,
            base_url,
            api_key_ref: entry.api_key.clone(),
            context_window: capabilities.context_window,
            max_output_tokens: capabilities.max_output_tokens,
            tools: capabilities.tools,
            vision: capabilities.vision,
            reasoning: capabilities.reasoning,
            reasoning_effort: self
                .model
                .as_ref()
                .map(|m| m.reasoning_effort)
                .unwrap_or_default(),
            timeout_secs: entry.timeout_secs(),
        })
    }

    /// `[model].active` → 可构造 backend 的模型。
    pub fn resolve_model(&self) -> Result<Option<ResolvedModel>> {
        match &self.model {
            None => Ok(None),
            Some(model) => self.resolve_active(&model.active).map(Some),
        }
    }

    /// `[model].summary` → 记忆摘要模型（缺省 = 不启用 agent 摘要）。
    pub fn resolve_summary_model(&self) -> Result<Option<ResolvedModel>> {
        match self.model.as_ref().and_then(|m| m.summary.as_deref()) {
            None => Ok(None),
            Some(summary) => self.resolve_active(summary).map(Some),
        }
    }
}

mod logging;
pub use logging::{init_tracing, LoggingLevel, LoggingSection};

mod mcp;
pub use mcp::{
    rules_for_server, McpLimits, McpPermissions, McpRuleProvider, McpSection, McpServerEntry,
};

pub mod providers;
pub use providers::{
    infer_model_capabilities, ApiKeyRef, ModelCapabilities, ModelEntry, ModelSpec, ProviderEntry,
    ProviderKind, ProvidersMap, DEFAULT_CONTEXT_WINDOW, DEFAULT_PROVIDER_TIMEOUT_SECS,
};

pub mod edit;

pub mod secret;
pub use secret::SecretStore;

pub mod assemble;
pub use assemble::{assemble, Assembly};

#[cfg(test)]
mod tests;
