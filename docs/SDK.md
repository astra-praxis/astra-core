# Astra SDK 文档（嵌入方指南）

> 适用版本：0.1.0 ｜ 最后更新：2026-10-30
>
> 验证状态：SDK 嵌入面已通过三层实证——offline 示例 8 场景（MockBackend）、
> live smoke（真实模型 + 真实工具调用）、CLI E2E（同一运行时链路完成 26 分钟
> 真实任务）。详见文末「验证状态」。

---

## 目录

1. [定位与分层](#一定位与分层)
2. [五分钟上手](#二五分钟上手)
3. [核心概念](#三核心概念)
4. [AgentRuntime 构建参考](#四agentruntime-构建参考)
5. [Thread API 参考](#五thread-api-参考)
6. [事件协议](#六事件协议)
7. [RunOutcome 终态判定](#七runoutcome-终态判定)
8. [权限模型](#八权限模型)
9. [工具系统](#九工具系统)
10. [模型接入](#十模型接入)
11. [持久化与恢复](#十一持久化与恢复)
12. [错误处理模型](#十二错误处理模型)
13. [配置文件路径与能力 crate](#十三配置文件路径与能力-crate)
14. [Skill / Memory / Artifact 注入](#十四skill--memory--artifact-注入)
15. [宿主纪律（关键不变量）](#十五宿主纪律关键不变量)
16. [验证状态与示例索引](#十六验证状态与示例索引)

---

## 一、定位与分层

Astra SDK 把一个完整的 Agent 运行时（模型流式交互、工具执行、权限管线、
事件协议、会话持久化）封装成一个可嵌入任意 Rust 宿主（Tauri 桌面端、
服务端、CLI）的库。**嵌入方只需要理解一个入口（`AgentRuntime`）、一个会话
对象（`Thread`）、一份事件流（`Envelope`）和一个终态（`RunOutcome`），
不需要了解内部 run loop 的任何实现细节。**

### crate 结构（依赖方向自下而上）

```text
astra-error ─→ astra-events ─→ astra-model ─→ astra-permission ─→ astra-tools
                                                                      │
              astra-runtime（run loop + Thread + AgentRuntime）──────────┤
                      │                                               │
              astra-agent（门面，宿主 import 这个）────────────────────┘
                      │
      astra-config（可选：config.toml → Assembly → builder）
      astra-store-sqlite（可选：SqliteThreadStore / SqliteArtifactRegistry）
      astra-mcp（可选：外部工具能力源）
      astra-workspace（可选：Git 检查点）
```

**宿主只依赖 `astra-agent` 门面**，从 `astra_agent::prelude::*` 一个 glob
import 拿到全部嵌入面。prelude 是已冻结根路径的策展 re-export，不引入任何
新类型——根路径始终是权威来源。

### 内置工具

注册表默认不含任何工具；宿主按需注册。`astra-tools` 提供的内置工具族：
`fs_basic`（list/read/write）、`fs_tools`（search/edit/move）、
`shell_tool`、`net_tools`（含 SSRF 门禁）、`skill_tools`、`doc_tools`、
`ask_tool`（向用户提问）、`plan_tools`（任务计划）。各 crate 有 feature
gate（fs / net / shell / skills），最小嵌入只拉需要的。

---

## 二、五分钟上手

### 2.0 接入（把 SDK 加进你的项目）

```toml
# Cargo.toml —— 宿主只依赖 astra-agent 门面（发布前形态；发布后即 crates.io 一行）
[dependencies]
astra-agent = { path = "<astra-core 仓库路径>" }

# 文档示例隐含需要的宿主侧依赖
 tokio = { version = "1", features = ["rt-multi-thread", "macros"] }
async-trait = "0.1"      # 实现 AgentTool / ModelBackend / PermissionBridge 时需要
serde_json = "1"
futures = "0.3"          # §10 自定义后端构造 DeltaStream 需要
```

> 事件排干用的 `events.next_event()` 由 prelude 提供，**无需**额外 `futures::StreamExt` 导入
> （多加了会有 unused import 警告）；futures crate 本身仅在自定义后端构造 `DeltaStream`（§10）时用到。

### 2.1 最小可运行示例（真实模型）

```rust
use astra_agent::prelude::*;
use std::sync::Arc;

#[tokio::main]
async fn main() -> Result<()> {
    // 1. 模型后端：任何 OpenAI 兼容端点（密钥只走环境变量，不落盘）
    let backend: Arc<dyn ModelBackend> = Arc::new(RigBackend::new(
        "https://ark.cn-beijing.volces.com/api/coding/v3",
        std::env::var("ASTRA_MODEL_API_KEY").expect("ASTRA_MODEL_API_KEY not set"),
        "glm-5.3-flash".to_string(),
    ));

    // 2. 组装运行时：backend / registry / bridge 三件必需，其余可选
    let runtime = AgentRuntime::builder()
        .backend(backend)
        .registry(ToolRegistry::new())
        .bridge(Arc::new(AutoBridge(Decision::Allow))) // 测试用自动放行桥
        .build()?;

    // 3. 建会话线程
    let thread = runtime
        .create_thread("session-1", "你是嵌入在宿主应用中的助手。")
        .await?;

    // 4. 发送输入 → 拿到 (运行句柄, 事件流)
    let (run, mut events) = thread.send_stream("用一句话介绍你自己。");

    // 5. 排干事件流（MessageDelta 是流式文本）
    while let Some(env) = events.next_event().await {
        if let RunEvent::MessageDelta { text } = &env.event {
            print!("{text}");
        }
    }

    // 6. 用 outcome() 判定终态——永远不要靠事件流关闭来推断成功。
    //    RunOutcome 是 #[non_exhaustive]：穷尽匹配后仍需 _ 分支。
    match run.outcome().await {
        RunOutcome::Completed { .. } => println!("\n[完成]"),
        RunOutcome::Cancelled { reason } => println!("\n[取消] {reason:?}"),
        RunOutcome::BudgetExceeded { limit } => println!("\n[预算到顶] {limit:?}"),
        RunOutcome::Failed { error } => eprintln!("\n[失败] {error}"),
        _ => unreachable!(),
    }

    // 7. 幂等关停（排干可选能力，之后拒绝新线程）
    runtime.shutdown().await;
    Ok(())
}
```

可编译、可直接运行的完整版本：`examples/live_sdk.rs`（真实后端，双场景）
与 `examples/offline.rs`（Mock 后端，8 场景覆盖全部边界）。

### 2.2 带一个自定义工具 + 权限配置

```rust
struct LengthTool;

#[async_trait::async_trait]
impl AgentTool for LengthTool {
    fn name(&self) -> &str { "text_length" }
    fn description(&self) -> &str { "Count characters in text" }
    fn parameters_schema(&self) -> serde_json::Value {
        serde_json::json!({
            "type": "object",
            "properties": { "text": { "type": "string" } },
            "required": ["text"]
        })
    }
    fn category(&self) -> ToolCategory { ToolCategory::Document }
    fn risk(&self) -> ToolRisk { ToolRisk::Low } // 必须显式声明（无默认）
    async fn call(&self, args: serde_json::Value, _ctx: &ToolContext) -> Result<ToolOutput> {
        let text = args.get("text").and_then(|v| v.as_str()).ok_or_else(|| {
            Error::Tool { tool: "text_length".into(), message: "missing 'text'".into() }
        })?;
        Ok(ToolOutput::from(format!("len={}", text.chars().count())))
    }
}

let policy = ToolPolicy {
    allowed_readonly: vec!["text_length".into()], // 白名单放行
    confirm_tools: vec![],
};
let runtime = AgentRuntime::builder()
    .backend(backend)
    .registry(ToolRegistry::new().register(LengthTool))
    .policy(policy)
    .bridge(Arc::new(AutoBridge(Decision::Allow)))
    .build()?;
```

> **注意**：默认 `ToolPolicy` 对**未列出的工具一律 Deny**（白名单语义）。
> 自定义工具必须显式进 `allowed_readonly`（自动执行）或 `confirm_tools`
> （确认后执行），否则运行时会拒绝——错误字符串会反馈给模型，模型会自行
> 恢复（通常改用其他方式回答），Run 不会失败。

---

## 三、核心概念

```text
AgentRuntime（1 个）── create_thread ──→ Thread（N 个，会话隔离）
                                           │
Thread.send_stream(input) ──────────────→ 1 个 Run（运行句柄 + 事件流）
                                           │
                ├─ RunEventStream：Envelope 流（过程：delta/工具/权限…）
                └─ RunHandle::outcome()：终态（权威成功判定）
```

| 概念 | 职责 | 关键规则 |
|---|---|---|
| `AgentRuntime` | 聚合 backend + registry + bridge（+ 可选 store/默认值），创建线程 | `shutdown()` 幂等终局；之后拒绝新线程 |
| `Thread` | 一个会话的消息序列与准入控制 | 多个 Run 天然隔离；旧 Run 被新输入取消（cancellation-first） |
| `Run` | 一次输入触发的完整执行（可多轮工具循环） | 终态写入恰好一次；`outcome()` 是唯一权威判定 |
| `Envelope` | 事件信封（schema v3，全 serde，快照锁定） | 事件是**过程**，不是状态；流关闭 ≠ 成功 |
| `ToolRegistry` | 工具的类型擦除注册表 | 传入的 registry 被**克隆**进每个线程；重复注册 first-wins |

**会话隔离**：每个 `Thread` 持有独立的配置克隆、注册表克隆、历史序列与
状态机（`Idle / Running / WaitingPermission`，经 watch channel 可订阅）。
两个线程共享同一个 runtime/store 互不影响——一个被取消，另一个照常运行
（`isolation-cancel` 场景实证）。

---

## 四、AgentRuntime 构建参考

```rust
let runtime = AgentRuntime::builder()
    // ── 必需（缺任何一个 build() 返回 Error::Config）──
    .backend(backend)            // Arc<dyn ModelBackend>
    .registry(registry)          // ToolRegistry（克隆进每个线程）
    .bridge(bridge)              // Arc<dyn PermissionBridge>
    // ── 可选 ──
    .store(store)                // Arc<dyn ThreadStore>：有 = 持久化，无 = 纯内存
    .policy(policy)              // 默认 ToolPolicy，合并进每个线程配置
    .project_root("/path")       // 文件工具的路径边界
    .temperature(Some(0.7))
    .max_tokens(Some(4096))
    .max_runtime(Some(Duration::from_secs(600)))  // 整 Run 墙钟预算
    .rule_provider(provider)     // 外部权限规则源（如 MCP 规则）
    .artifact_registry(reg)      // 工具产物持久化
    .skill_registry(reg)         // Skill 自动激活库
    .shutdown_hook(hook)         // 关停钩子（能力 crate 排干连接），按注册序执行
    .build()?;                   // 同步：外部能力装载必须在 build 之前完成
```

| 方法 | 类型 | 缺省行为 |
|---|---|---|
| `backend` | `Arc<dyn ModelBackend>` | **必需** |
| `registry` | `ToolRegistry` | **必需** |
| `bridge` | `Arc<dyn PermissionBridge>` | **必需** |
| `store` | `Arc<dyn ThreadStore>` | 无 = 线程纯内存 |
| `policy` | `ToolPolicy` | 不覆盖 = `ThreadConfig::new` 的默认表（见 §8） |
| `project_root` | 路径 | `None` = 纯聊天模式边界（不装文件工具也有定义） |
| `temperature` / `max_tokens` | `Option` | `None` = 模型默认 |
| `max_runtime` | `Option<Duration>` | `None` = 不限时；到点 → `BudgetExceeded(RunDeadline)` |
| `rule_provider` | `Arc<dyn RuleProvider>` | 无外部规则；provider 只能**收紧**不能放宽 |
| `artifact_registry` | `Arc<dyn ArtifactRegistry>` | 无 = 产物只存在于事件流 |
| `skill_registry` | `Arc<SkillRegistry>` | 无 = 不做 Skill 自动激活 |
| `shutdown_hook` | `Arc<dyn RuntimeShutdown>` | 无钩子；`shutdown()` 排干能力连接（MCP 5s/server 有界） |

**AgentRuntime 方法**：

- `create_thread(session_id, system_prompt) -> Result<Thread>` — 新会话；
  有 store 时持久化（`Thread::create`），无 store 时纯内存（`Thread::new`）。
  shutdown 后调用返回 `Error::Config`。
- `shutdown()` — 排干全部 shutdown hooks（有界），此后 `create_thread`
  永久拒绝。幂等：第二次调用是 no-op。**不强制取消已有 Run**——能力正在
  执行工具时的关停顺序是宿主的责任。

---

## 五、Thread API 参考

```rust
// ── 发送输入（三对 API，按需选择）─────────────────────────────
// 推荐：自动建 channel，拿到 (句柄, 事件流)
let (run, mut events) = thread.send_stream("帮我写个脚本");
// 需要 Result 的严格版（线程已删除等场景返回 Err 而不是假句柄）
let result: Result<(RunHandle, RunEventStream)> = thread.try_send_stream("...");
// 需要自持 channel 的场景（多订阅方 fan-out、跨任务转发）
let (tx, rx) = tokio::sync::mpsc::channel(256);
let run = thread.send("...", tx);            // 兼容包装：失败返回已终止句柄
let run = thread.try_send("...", tx)?;       // 严格版
// 多模态内容（图片等）
let run = thread.try_send_content(vec![MessageContent::text("..."), ...], tx)?;

// ── 运行中控制 ────────────────────────────────────────────────
thread.cancel();                              // 取消活动 Run（幂等，安全）
run.cancel();                                 // 等价（经 CancellationToken）
thread.steer("补充一句要求");                  
thread.state();                               // Idle / Running / WaitingPermission
thread.subscribe();                           // watch::Receiver<ThreadState>

// ── 思考模式（运行中可切换并持久化）───────────────────────────
thread.thinking();                            // (Option<bool>, Option<String>)
thread.set_thinking(Some(true), Some("high".into())).await?;

// ── 历史 / 检查点 / 删除 ──────────────────────────────────────
thread.messages();                            // 当前历史（同步快照）
thread.history_len();
let anchor = thread.anchor_before_user_turn(2).await?;  // 取回退锚点
thread.rewind_to(anchor).await?;              // 回退对话（破坏性，物理删除）
thread.create_checkpoint(store, workspace, kind, parent, events).await?;
thread.restore_checkpoint(store, id, workspace, events).await?; // → RestoreReport
thread.delete().await?;                       // 终结：清产物→清消息，幂等；之后 try_send 拒绝
```

**发送语义要点**：

- `send` 系列在准入前会**取消上一个活动 Run**（cancellation-first 竞态规则，
  旧 Run 的迟写不会覆盖新输入——有专门竞态测试锁定）。
- 持久化是 **Run 结束后的批量写穿**（write-through），事件流关闭即写穿完成；
  存储失败降级为告警不炸 Run，下轮补写。
- `steer` 消息进入**活动 Run** 的下一个回合边界；Run 已在收尾时消息被丢弃
  并返回错误——不是排队的「下一条输入」。
- 新建线程用 `runtime.create_thread`；**恢复历史线程**走
  `Thread::load(store, thread_id, config, backend, registry, bridge)`
  （宿主持有 store 时）。

---

## 六、事件协议

每个事件是一个 `Envelope`：

```rust
pub struct Envelope {
    pub schema_version: u32,   // 当前 3；旧载荷缺字段可反序列化
    pub event_id: String,      // evt_{run_id}_{sequence}，重放稳定、去重键
    pub timestamp: u64,        // 运行侧毫秒时钟
    pub session_id: String,
    pub run_id: String,
    pub sequence: Sequence,    // Run 内单调递增，从 1 开始
    pub event: RunEvent,       // flatten
}
```

### RunEvent 变体（按消费频率排序）

| 变体 | 字段 | 语义 |
|---|---|---|
| `MessageDelta` | `text` | 流式回复文本增量 |
| `ThinkingDelta` | `text` | 推理模型思考过程增量（前端折叠块） |
| `ToolCallArgsDelta` | `tool_call_id, tool_name, fragment` | 工具参数流式片段（大文件写入实时可见） |
| `StatusChanged` | `status: RunStatus` | analyzing / executing_tool / awaiting_permission / … |
| `ToolCallStarted` | `tool_call_id, tool_name, args_summary, args?` | 工具开始（Confirm 排队时也发，便于前端预览） |
| `ToolCallCompleted` | `tool_call_id, tool_name, result_summary, artifacts, raw_output?` | 工具成功；`raw_output` 为未截断全量（双视图） |
| `ToolCallFailed` | `tool_call_id, tool_name, error` | 工具失败；**error 会反馈给模型**，Run 继续 |
| `PermissionRequested` | `tool_call_id, tool_name, summary` | 等待用户确认（前端确认卡片） |
| `PermissionDecided` | … | 确认已决定（Allow/Deny，更新卡片状态） |
| `PlanUpdated` | `plan: Plan` | 任务计划结构化更新（update_plan 工具驱动） |
| `UsageUpdated` | `input_tokens, output_tokens…` | 网关返回可解析 usage 时才发 |
| `CompactionCompleted` | — | 上下文自动压缩完成（摘要已插入历史） |
| `CheckpointCreated` / `CheckpointRestored` | … | 检查点事件（Phase 11） |
| `RunCompleted` | `final_text` | Run 正常结束 |
| `RunFailed` | `error` | Run 失败 |
| `RunCancelled` | — | Run 被取消 |
| `TaskAccepted` … | … | 异步任务（需能力接线） |

事件形状是**快照锁定**的契约（`events_testdata/`）：任何形状变更必须
有意识地再生成快照——宿主可以放心按上面的字段写渲染代码。

### 排干模式

```rust
// 基本排干：流关闭 = 过程结束，然后再问 outcome
while let Some(env) = events.next_event().await { render(env); }
let outcome = run.outcome().await;

// 需要在多个事件流之间 select 的宿主：拿底层 receiver
let rx = events.into_receiver();
```

---

## 七、RunOutcome 终态判定

**规则：判定成功只用 `RunHandle::outcome()`。事件流关闭本身不证明成功。**
终态由 run 任务作为最后一步写入恰好一次（在事件流关闭、历史合并、写穿
完成之后）；`outcome()` 可多任务多调用，迟到者立即拿到已定值。
`RunOutcome` 不实现 `PartialEq`（进程内契约值），匹配用 `matches!`：

```rust
// #[non_exhaustive]：匹配所有现有变体后仍需一个 _ 分支（未来新增变体不 break 宿主）
match run.outcome().await {
    RunOutcome::Completed { final_message } => {
        // final_message: Option<ChatMessage>，本 Run 最后一条助手消息
        // （预取消/提前拒绝的 Run 也可能报 Completed 但 message 为 None）
    }
    RunOutcome::Cancelled { reason } => {
        // reason: CancelReason::UserRequested（宿主/用户/回退/删除）
        //                | CancelReason::SupersededByNewRun（新输入顶掉旧 Run）
    }
    RunOutcome::BudgetExceeded { limit } => {
        // 有界停止，不是失败！重试姿势：提高预算或拆任务。
        // limit: BudgetLimit::IdleTimeout { budget_secs }        // 空闲超时
        //      | BudgetLimit::RunDeadline { max_runtime_secs }   // max_runtime 到点
        //      | BudgetLimit::MaxTurns { max_turns }             // 轮次预算（默认 50）
        //      | BudgetLimit::MaxToolCalls { max_tool_calls }    // 工具次数（默认 200）
    }
    RunOutcome::Failed { error } => {
        // 模型/工具/权限/存储错误。Error::Cancelled 永不出现在这里。
    }
}
```

`Error → RunOutcome` 的映射是无通配符的穷尽 match（编译期锁定）：新增
Error 变体必须显式分类，否则编译失败。取消永远映射为 `Cancelled`，预算类
永远映射为 `BudgetExceeded`，其余全部映射为 `Failed`。

---

## 八、权限模型

### 决策链（三层，宿主无需实现前两层）

```text
① 安全否决（security_veto，硬编码危险规则，如 rm -rf）
      │ 命中 → 直接 Deny，绝不发确认请求（危险操作不进用户确认流）
      ▼
② RuleProvider 规则表（外部规则，如 MCP 白名单推导）
      │ 与 ③ 合并取最严（provider 只能收紧，不能放宽）
      ▼
③ ToolPolicy 工具名静态决策（decide 函数）
      │ allowed_readonly 命中 → Allow
      │ confirm_tools 命中   → Confirm（发 PermissionRequested，等桥决定）
      │ 未列出               → Deny   ← 白名单语义，记住这条！
      ▼
④ PermissionBridge（宿主实现）——只有 Confirm 到达这里
      async fn request(PermissionRequest) -> Decision
      // 拒绝/超时/Run 取消 → Deny；取消的 Run 永不消费过期批准
```

### 宿主要实现的：PermissionBridge

```rust
#[async_trait]
impl PermissionBridge for MyBridge {
    async fn request(&self, req: PermissionRequest) -> Decision {
        // req: { tool_call_id, tool_name, summary(人类可读参数摘要),
        //        arguments(完整参数，供智能放行策略用) }
        // 实现契约：向 UI 弹确认卡并等待决定（内部 oneshot channel）
        // 用户拒绝 / 超时 → Deny
        my_ui_confirm(&req.tool_name, &req.summary).await
    }
}
```

测试/探针用 `AutoBridge(Decision::Allow | Deny | Confirm)`——注意 Confirm
配 AutoBridge 等于自动放行。

### 默认策略表（`ToolPolicy::default()`）

| 类别 | 工具 | 决策 |
|---|---|---|
| 只读 | `list_files` `read_file` `search_files` `list_skills` `read_skill` `update_plan` | Allow |
| 写入 | `write_file` | Confirm |
| 其余全部（含自定义工具、MCP 工具） | — | **Deny** |

`ToolPolicy::strict()`：无自动放行——所有已知内置工具 Confirm，未列出仍
Deny。策略是工具**名**级的；路径级规则用 `RuleProvider`（`PolicyContext`
含路径参数）。

---

## 九、工具系统

### AgentTool trait（全部方法必需，编译期强制）

```rust
#[async_trait]
impl AgentTool for MyTool {
    fn name(&self) -> &str;                        // 模型可见名
    fn description(&self) -> &str;                 // 模型可见描述
    fn parameters_schema(&self) -> Value;          // JSON Schema（声明式契约）
    fn category(&self) -> ToolCategory;            // UI 分组（Read/Write/Shell/Net/…）
    fn risk(&self) -> ToolRisk;                    // Low/Medium/High：描述性元数据，
                                                   // 不进权限决策链（D3）
    async fn call(&self, args: Value, ctx: &ToolContext) -> Result<ToolOutput>;
}
```

`ToolContext` 提供执行环境：`project_root`（路径边界）、`bridge`（工具内部
发起子请求确认）、`cancelled`（CancellationToken，长任务工具应检查）、
`deadline` / `remaining_time()` / `is_expired()`（Run 预算感知）、`run_id`。

**参数校验**：注册表在调用前做 required 预检（schema 必填字段缺失直接拒绝，
不进入工具实现）；类型级校验是工具自己的责任。

**错误语义**：`call` 返回 `Err(Error::Tool{..})` ≠ Run 失败——错误字符串
作为工具结果反馈给模型，模型自行恢复（换工具/换方法/直接回答）。只有
panic（被 spawn 隔离捕获）或模型/存储层错误才会终止 Run。

### ToolRegistry

```rust
let registry = ToolRegistry::new()
    .register(MyTool)                      // 消费实现
    .register_arc(shared_tool);            // 共享 Arc<dyn AgentTool>
registry.get("name");                      // Option<Arc<dyn AgentTool>>
registry.definitions();                    // 模型可见的 ToolDefinition 列表
registry.manifests();                      // ToolManifest（category/risk 元数据）
// 重复注册 first-wins + 告警（不会向模型发重复 schema）
```

`ToolOutput`：`content: String` + 可选 `artifacts: Vec<Artifact>`（结构化
产物，7 种语义 kind）+ 可选 `images: Vec<ImageContent>`（多模态输出）。

---

## 十、模型接入

### 用现成的 RigBackend（OpenAI 兼容）

```rust
// prelude 直接导出；anthropic 协议走 astra-config 的 ModelProvider::anthropic
let backend: Arc<dyn ModelBackend> = Arc::new(RigBackend::new(
    base_url,       // 如 https://api.openai.com/v1
    api_key,        // 运行时获取；SDK 不落盘、不打日志
    model_id,       // 如 "gpt-4o" / "glm-5.3-flash"
));
```

### 自定义后端（本地推理、私有点网关、测试 mock）

```rust
#[async_trait]
impl ModelBackend for MyBackend {
    fn capabilities(&self) -> ModelCapability {
        // tool_call=false + 注册表非空 → Run 快速失败（不发请求、不烧轮次）
        ModelCapability { tool_call: true, vision: false, reasoning: false,
                          context_tokens: None }
    }
    async fn stream_completion(&self, req: ModelRequest) -> Result<DeltaStream> {
        // 返回 BoxStream<Result<Delta>>；Delta 变体：
        // Text{text} / Thinking{text} / ToolCalls{calls}（见下方构造契约）
        Ok(Box::pin(futures::stream::iter(vec![Ok(Delta::Text { text: "…".into() })])))
    }
}
```

#### Delta::ToolCalls 构造契约（mock / 自定义后端必读）

让 mock 触发一次真实的工具执行，只需要构造一个 `ToolCall`：

```rust
use astra_agent::prelude::*;

let call = ToolCall {
    id: "call-1".into(),          // 模型侧调用 id（tool_call_id 事件的来源）
    call_id: None,                // 运行时调度时才填；backend 恒为 None
    name: "text_length".into(),   // 必须与注册表中的工具名一致
    // ⚠️ arguments 是 serde_json::Value **对象**，不是 JSON 字符串！
    arguments: serde_json::json!({ "text": "你好" }),
};
// 随 Delta::ToolCalls { calls: vec![call] } 发出；
// 下一轮 stream_completion 再发文本，即可完成「调用→回灌→回答」两轮循环。
```

> **人体工学陷阱**：`arguments: "{\"text\":\"你好\"}".into()` **能编译**
> （`Value: From<&str>`），但得到的是「装着 JSON 文本的字符串」，参数预检
> 会拒绝并提示 arguments 必须是 JSON 对象。永远用 `json!({...})` 构造。
> 完整可运行范例：`examples/offline.rs`（8 场景全覆盖）。

流式错误直接 `Err(...)`：Run 循环对可重试错误分类后冒泡为
`RunOutcome::Failed`——**SDK 内部不自动重试模型请求**，重试是宿主的决策
（offline.rs `error` 场景演示了「失败 → 同线程重试成功」的完整姿势：
Run 失败不污染线程，直接再 send 一次即可）。

---

## 十一、持久化与恢复

### ThreadStore

```rust
// 内存版（prelude 导出，测试/无盘场景）
let store: Arc<dyn ThreadStore> = Arc::new(InMemoryThreadStore::new());
// SQLite 版（独立 crate，生产推荐；同文件还可开 SqliteArtifactRegistry）
let store = Arc::new(astra_store_sqlite::SqliteThreadStore::open(path).await?);

let runtime = AgentRuntime::builder()
    /* … */ .store(store).build()?;

// 有 store：create_thread 持久化；恢复历史线程：
let thread = Thread::load(store, &thread_id, config, backend, registry, bridge).await?;
// 之后照常 send_stream——历史从 store 重建，新消息写穿回去。
```

契约要点（共享测试套件锁定，Memory/SQLite 双实现全绿）：

- 持久化 = **Run 结束后的批量写穿**；取消的 Run 只落盘实际产生的增量。
- 消息格式 = 模型请求格式（ChatMessage JSON），零语义转换。
- 线程隔离 / 外键级联 / 迁移幂等（SQLite）/ 删除后 NotFound 均有套件场景。
- `Thread::delete()`：先清 artifact 注册表再清消息和线程记录，顺序保证
  中断不留孤儿；幂等；删除后 `try_send` 永久拒绝。

### 检查点（可选能力，需 astra-workspace 或自定义 WorkspaceCheckpoint）

```rust
thread.create_checkpoint(store, workspace, CheckpointKind::Manual, None, None).await?;
thread.restore_checkpoint(store, &id, workspace, None).await?; // → RestoreReport
```

恢复 = 取消活动 Run → 回退消息（seq 不复用）→ 还原工作区（Git 快照）→
内存真相从 store 重建。产物对账结果在 `RestoreReport` 里。

---

## 十二、错误处理模型

`Error` 是**冻结的扁平枚举**（CORE_FREEZE：新场景必须加具名变体）：

| 变体 | 何时出现 | 宿主应对 |
|---|---|---|
| `Model(String)` | 模型请求失败（网络/网关/协议） | `Failed` 终态；同线程直接重试 |
| `Tool { tool, message }` | 工具执行错误 | **不终止 Run**；错误反馈给模型自行恢复 |
| `PermissionDenied { message }` | 权限拒绝（含 veto） | 同上，模型会换路 |
| `Cancelled` | 取消 | 永远映射为 `RunOutcome::Cancelled`，不是 Failed |
| `BudgetExceeded / RunDeadlineExceeded / MaxTurnsExceeded / MaxToolCallsExceeded` | 四类预算到顶 | `BudgetExceeded`；提高预算或拆任务后重试 |
| `NotFound / Storage / Config / PathEscape / CompactionFailed / Other` | 存储/配置/路径逃逸等 | `Failed`；查具体 message |

**双通道经验法则**（实测结论）：

- 模型错误 → `Failed` 终态 → 同线程重试恢复（历史未污染）。
- 工具错误 → `ToolCallFailed` 事件 → 模型收到错误文本自行恢复 → Run 正常
  `Completed`。**不要把工具级失败当成 Run 失败处理。**

---

## 十三、配置文件路径与能力 crate

### astra-config（可选便利层，opt-in 零侵入）

```rust
// config.toml 四节：[model] [storage] [permission] [workspace]（+[mcp]）
// 密钥纪律：api_key_env 存环境变量名，值永不落盘
let assembly = astra_config::load()?;               // 缺文件 = 全默认，不报错
let builder = assembly
    .into_runtime_builder(host_registry, host_bridge)  // 异步：装载 MCP 进注册表
    .await?;
let runtime = builder.max_runtime(Some(Duration::from_secs(1800))).build()?;
```

`into_runtime_builder` 完成核心 builder 刻意不做的事：装载 MCP server /
MCP server（optional 失败降级、required 失败阻断）、注册有界 shutdown 钩子。
**无 config 文件 = 对现状零影响**——
宿主完全可以跳过 astra-config，直接手工 builder（§二的方式）。

### 直接接 MCP（不经 config）

```rust
let (registry, report) = mcp_manager.load_and_register(host_registry).await;
let runtime = AgentRuntime::builder()
    .backend(backend)
    .registry(registry)                       // mcp_{server}_{tool} 已命名空间化
    .bridge(bridge)
    .policy(policy_with_mcp_rules)            // manager.rule_provider() 推导的规则
    .shutdown_hook(Arc::new(mcp_manager))     // 关停时排干（5s/server 有界强杀）
    .build()?;
```

---

## 十四、Skill / Memory / Artifact 注入

| 能力 | 注入点 | 语义 |
|---|---|---|
| **Skill** | builder `.skill_registry(Arc<SkillRegistry>)` 或 ThreadConfig `.active_skill` | 用户输入命中触发词且无显式 active_skill 时自动激活；显式设置优先；激活失败降级不炸 Run |
| **Memory** | ThreadConfig `.memory(Arc<dyn MemoryProvider>)`（builder 暂未透出） | 每次 Run 召回相关条目注入系统提示（REMEMBERED CONTEXT）；写入/观察是宿主能力，不过 core |
| **Artifact** | builder `.artifact_registry(Arc<dyn ArtifactRegistry>)` | 成功工具调用的产物按线程归属记录；`Thread::delete` 级联清除 |
| **Execution Record** | ThreadConfig `.execution_recorder` | 有界脱敏的单 Run 执行记录；默认关闭 |

---

## 十五、宿主纪律（关键不变量）

这些是冻结契约，违反会出真实 bug：

1. **成功判定只用 `outcome()`**——事件流关闭 ≠ 成功；`RunCompleted` 事件
   也不行（最终真相以 outcome 写入为准）。
2. **`RunOutcome` 不 impl `PartialEq`**——用 `matches!` 匹配，不要
   `assert_eq!`（编译会失败）。
3. **`shutdown()` 顺序**——先等/取消活动 Run，再 `runtime.shutdown()`；
   能力排干是有界的（如 MCP 5s/server），Run 卡在工具里时宿主负责先取消。
4. **registry 是克隆语义**——builder 拿到的 registry 会克隆进每个线程；
   之后改原 registry 不影响已建线程。
5. **密钥不落盘**——`RigBackend` 的 api_key 走运行时获取（环境变量/密钥
   管理），SDK 不写日志不打点。
6. **默认 Deny**——未列入 `ToolPolicy` 的工具（包括你刚注册的自定义工具）
   一律拒绝；记得加白名单。
7. **危险操作不进确认流**——veto 命中直接 Deny；宿主的 bridge 只会收到
   非危险操作的 Confirm 请求。
8. **事件形状冻结**——按本文档字段写渲染代码；形状变更走快照再生成 +
   schema 版本语义，不会静默 break。
9. **旧 Run 迟写安全**——新 send 自动取消旧 Run，历史/持久化顺序有竞态
   测试锁定；宿主无需自己做 Run 互斥。

---

## 十六、验证状态与示例索引

### 验证矩阵（2026-10-30）

| 组合 | 验证方式 | 结果 |
|---|---|---|
| 运行时链路 + 真实模型 | CLI E2E：从空目录生成 Tauri+React 记账应用并构建/测试/启动（26 min，69 工具调用，自主修复 5 轮） | ✅ exit 0 |
| SDK 嵌入面 + Mock | `examples/offline.rs` 8 场景：chat / tool / deny / cancel / timeout / error / isolation / isolation-cancel | ✅ 全部符合预期 |
| SDK 嵌入面 + 真实模型 | `examples/live_sdk.rs`：两轮流式 chat + 真实工具调用（glm-5.3-flash / 火山方舟） | ✅ 全链路通 |
| **陌生开发者冷启动** | 全新目录、只看本文档、不读源码：最小应用 + mock 工具调用 + deny/cancel/timeout/isolation 边界套件 | ✅ 5/5（2026-10-30，v2 复验同过） |

offline 场景 → 文档章节的对照：`deny`→§8 白名单语义；`cancel`→§5/§7；
`timeout`→§4 `max_runtime`；`error`→§12 重试姿势；`isolation(-cancel)`→§3
会话隔离。

### 示例索引

| 文件 | 后端 | 覆盖 |
|---|---|---|
| `examples/offline.rs` | MockBackend（无网络） | 全部边界场景，CI 可跑 |
| `examples/live_sdk.rs` | 任意 OpenAI 兼容端点 | 真实流式 chat + 真实工具（key 走 `ASTRA_MODEL_API_KEY`） |
| `examples/e2e.rs` | providers.json（桌面端配置） | 老路径五场景探针（text/tool/plan/allow/deny/cancel） |

### 相关文档

- `docs/ARCHITECTURE.md` —— crate 分层、SessionHub 与权限链
- `docs/CONFIG.md` —— config.toml 参考
- `docs/SELF_HOSTING.md` —— 部署 astra-daemon
