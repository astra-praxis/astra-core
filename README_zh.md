# Astra Core

**纯 Rust 的无头编码 Agent 运行时 —— 带权限管线的工具执行、崩溃安全的会话，以及可以在手机上完成的远程审批。**

[English](README.md) · [架构](docs/ARCHITECTURE.md) · [配置](docs/CONFIG.md) · [自托管](docs/SELF_HOSTING.md) · [SDK 指南](docs/SDK.md)

[![crates.io](https://img.shields.io/crates/v/astra-agent.svg?logo=rust)](https://crates.io/crates/astra-agent)
[![docs.rs](https://img.shields.io/docsrs/astra-agent?logo=docsdotrs)](https://docs.rs/astra-agent)
[![CI](https://github.com/astra-praxis/astra-core/actions/workflows/ci.yml/badge.svg)](https://github.com/astra-praxis/astra-core/actions/workflows/ci.yml)
[![License](https://img.shields.io/crates/l/astra-agent.svg)](LICENSE)

Astra Core 是 [Astra 桌面端](https://github.com/astra-praxis/astra) 的内核。它以一组职责单一的 crate 提供，并附带两个二进制：

- **`astra`**（CLI）—— 检查配置、运行会话、脚本化运行时。
- **`astra-daemon`** —— 一个纯静态 Linux 二进制，在 VPS 上 7×24 跑会话，并通过 HTTP/SSE/WebSocket 服务手机 App。

模型侧支持 OpenAI 兼容协议与 Anthropic；工具、权限与持久化由宿主自由装配。

## 核心亮点

- **SDK 优先，而非聊天壳。** 一个入口（`AgentRuntime`）、一个会话对象（`Thread`）、一条事件流（`Envelope`）、一个权威终态（`RunOutcome`）；prelude 是冻结的策展面。
- **四层权限管线。** 硬编码否决 → 宿主 precheck → 规则提供者 → 工具策略；宿主只能收紧不能放宽。内置只读 shell 白名单与会话级免审。
- **崩溃安全的 SQLite 会话。** Run 内增量落盘、单调序列与确定性消息 id；进程被杀最多丢最后一段流式文本。
- **随时随地审批。** `SessionHub` 把权限请求与 `ask_user` 变成票据：first-wins、TTL 到期自动拒绝、`AllowForSession` 记忆永不覆盖 shell。daemon 可经中继把卡片推到手机。
- **不用系统钥匙串。** 密钥在 `~/.astra/.astra-kek`（0600）+ `secrets.json`（XChaCha20-Poly1305），配置只接受 `secret:` / `env:` 引用；无头 Linux 与 macOS 行为一致。

## 快速开始

两个二进制已发布到 crates.io，无需克隆仓库即可安装，也可从源码构建：

```sh
cargo install astra-daemon astra-cli      # 直接安装二进制，无需克隆
# 或从源码：
git clone https://github.com/astra-praxis/astra-core.git
cd astra-core
cargo test --workspace                    # 约 1100 个测试，无需联网
cargo install --path crates/astra-daemon  # 或：cargo run -p astra-daemon -- --help
```

配置模型（密钥不落配置文件）：

```toml
# ~/.astra/config.toml
[model]
active = "openai/gpt-5.2"

[providers.openai]
kind = "openai-compatible"
base_url = "https://api.openai.com/v1"
api_key = "env:OPENAI_API_KEY"
models = ["gpt-5.2"]

[storage]
type = "sqlite"
```

无头运行并配对手机：

```sh
export OPENAI_API_KEY=...
astra-daemon pair --bind 127.0.0.1:8787 --name "laptop"
astra-daemon
```

`pair` 会输出绑定链接、深链与终端二维码；设备密钥只保存 SHA-256 哈希。

## 嵌入

从 crates.io 添加门面 crate：

```sh
cargo add astra-agent
```

```rust
use astra_agent::prelude::*;
use std::sync::Arc;

let backend: Arc<dyn ModelBackend> = Arc::new(RigBackend::new(
    "https://api.openai.com/v1",
    std::env::var("OPENAI_API_KEY")?,
    "gpt-5.2".into(),
));

let runtime = AgentRuntime::builder()
    .backend(backend)
    .registry(ToolRegistry::new())
    .bridge(Arc::new(AutoBridge(Decision::Allow)))
    .build()?;

let thread = runtime.create_thread("session-1", "你是一个编码助手。").await?;
let (run, mut events) = thread.send_stream("总结这个仓库。");

while let Some(envelope) = events.next_event().await {
    if let RunEvent::MessageDelta { text } = &envelope.event {
        print!("{text}");
    }
}

match run.outcome().await {
    RunOutcome::Completed { .. } => println!("\n完成"),
    other => eprintln!("\n结束：{other:?}"),
}
runtime.shutdown().await;
```

可运行示例：`cargo run --example offline -- chat`（无需网络）、`cargo run --example live_sdk -- <base_url> <model>`。

## 架构

```mermaid
graph TD
    E[astra-error] --> EV[astra-events]
    EV --> M[astra-model]
    M --> P[astra-permission]
    P --> T[astra-tools]
    T --> R[astra-runtime]
    R --> A[astra-agent]
    C[astra-config] --> A
    S[astra-store-sqlite] --> A
    MEM[astra-memory] --> MP[astra-memory-provider]
    MP --> R
    A --> CLI[astra-cli]
    A --> D[astra-daemon]
    D --> REL[astra-relay]
```

`AgentRuntime` → 每会话一个 `Thread` → 每次输入一个 Run。事件描述*过程*；`RunOutcome` 是成功与否的唯一权威。并发模型与权限管线见 [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)。

## 文档

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) —— crate 分层、`SessionHub`、权限链
- [docs/CONFIG.md](docs/CONFIG.md) —— 带注释的 `config.toml` v2
- [docs/SELF_HOSTING.md](docs/SELF_HOSTING.md) —— systemd / Docker 部署
- [docs/SDK.md](docs/SDK.md) —— 完整嵌入指南

## 被桌面端使用

全部 crate 已发布到 [crates.io](https://crates.io/crates/astra-agent)，桌面端（及其他宿主）按版本号引用即可——单独克隆桌面端仓库就能直接构建：

```toml
agent-core = { package = "astra-agent", version = "0.1.0" }
```

若需要同时修改内核与宿主，用**不提交**的 `.cargo/config.toml` 把依赖指到本地目录
（提交它会把 lockfile 变成 path 源）：

```toml
[patch.crates-io]
astra-agent = { path = "../astra-core" }
# …每个 crate 一条
```

## 开发门槛

```sh
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --all --check
```

贡献说明见 [CONTRIBUTING.md](CONTRIBUTING.md)；安全问题见 [SECURITY.md](SECURITY.md)。

## 许可

Apache-2.0，见 [LICENSE](LICENSE)。
