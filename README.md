# Astra Core

**A headless, embeddable coding-agent runtime in Rust — with policy-gated tools, crash-safe sessions, and approvals that can be answered from your phone.**

[中文](README_zh.md) · [Architecture](docs/ARCHITECTURE.md) · [Config](docs/CONFIG.md) · [Self-hosting](docs/SELF_HOSTING.md) · [SDK guide](docs/SDK.md)

[![crates.io](https://img.shields.io/crates/v/astra-agent.svg?logo=rust)](https://crates.io/crates/astra-agent)
[![docs.rs](https://img.shields.io/docsrs/astra-agent?logo=docsdotrs)](https://docs.rs/astra-agent)
[![CI](https://github.com/astra-praxis/astra-core/actions/workflows/ci.yml/badge.svg)](https://github.com/astra-praxis/astra-core/actions/workflows/ci.yml)
[![License](https://img.shields.io/crates/l/astra-agent.svg)](https://github.com/astra-praxis/astra-core#license)

<!-- TODO(open-source): drop a 15–30s approval GIF here (assets/approval.gif). -->

Astra Core is the engine behind the [Astra desktop app](https://github.com/astra-praxis/astra). It ships as a workspace of focused crates plus two binaries:

- **`astra`** (CLI) — inspect configs, run sessions, script the runtime.
- **`astra-daemon`** — one static Linux binary that runs sessions 24/7 on a VPS and serves the existing mobile app over HTTP/SSE/WebSocket.

Model providers are OpenAI-compatible or Anthropic; tools, permissions and persistence are yours to wire.

## Why it is different

- **An SDK first, not a chat wrapper.** One entry point (`AgentRuntime`), one session object (`Thread`), one event stream (`Envelope`), one authoritative outcome (`RunOutcome`). The prelude is a frozen, curated surface.
- **Four-layer permission chain.** Hardcoded veto → host precheck → rule provider → tool policy. Hosts may only narrow, never loosen. A read-only shell allowlist and session-scoped approvals ship in the box.
- **Crash-safe SQLite sessions.** Incremental write-through during a run, monotonic sequence numbers and deterministic message ids; a killed process loses at most the in-flight stream tail.
- **Approvals from anywhere.** `SessionHub` turns permission requests and `ask_user` questions into tickets with first-wins decisions, TTL expiry and an `AllowForSession` memory that never covers shell commands. The daemon can reach your phone through an out-bound relay.
- **No OS keychain.** Secrets live in `~/.astra/.astra-kek` (0600) + `secrets.json` (XChaCha20-Poly1305), with `secret:` / `env:` references only. Works identically on headless Linux and macOS.

## Quick start

The two binaries are on crates.io — install without cloning, or build from source:

```sh
cargo install astra-daemon astra-cli      # binaries, no clone needed
# or from source:
git clone https://github.com/astra-praxis/astra-core.git
cd astra-core
cargo test --workspace                    # ~1100 tests, no network needed
cargo install --path crates/astra-daemon  # or: cargo run -p astra-daemon -- --help
```

Configure a model (secrets stay out of the file):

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

Run it headless and pair a phone:

```sh
export OPENAI_API_KEY=...
astra-daemon pair --bind 127.0.0.1:8787 --name "laptop"
astra-daemon
```

`pair` prints a pairing URL, a deep link and a terminal QR code; only the SHA-256 hash of the device key is stored.

## Embed it

Add the umbrella crate from crates.io:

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

let thread = runtime.create_thread("session-1", "You are a coding agent.").await?;
let (run, mut events) = thread.send_stream("Summarise this repository.");

while let Some(envelope) = events.next_event().await {
    if let RunEvent::MessageDelta { text } = &envelope.event {
        print!("{text}");
    }
}

match run.outcome().await {
    RunOutcome::Completed { .. } => println!("\ndone"),
    other => eprintln!("\nsettled: {other:?}"),
}
runtime.shutdown().await;
```

Runnable examples: `cargo run --example offline -- chat` (no network), `cargo run --example live_sdk -- <base_url> <model>`.

## Architecture

```mermaid
graph TD
    E[astra-error] --> EV[astra-events]
    EV --> M[astra-model]
    M --> P[astra-permission]
    P --> T[astra-tools]
    T --> R[astra-runtime]
    R --> A[astra-agent<br/>umbrella SDK]
    C[astra-config] --> A
    S[astra-store-sqlite] --> A
    MEM[astra-memory] --> MP[astra-memory-provider]
    MP --> R
    W[astra-workspace] --> A
    K[astra-skill] --> R
    MCP[astra-mcp] --> A
    A --> CLI[astra-cli]
    A --> D[astra-daemon]
    D --> REL[astra-relay<br/>transport + mobile protocol]
```

`AgentRuntime` → `Thread` per session → one Run per input. Events describe *process*; `RunOutcome` is the only authority for success. See [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the concurrency model and the permission pipeline.

## Workspace layout

| Crate | Responsibility |
|---|---|
| `astra-runtime` | Run loop, `Thread`, `AgentRuntime`, `SessionHub` |
| `astra-agent` | Umbrella crate; `astra_agent::prelude::*` |
| `astra-tools` | Tool registry + filesystem/shell/search/doc tools |
| `astra-permission` | Policy, approval bridge, prechecks, read-only shell |
| `astra-model` | OpenAI-compatible / Anthropic adapters, streaming |
| `astra-events` | Frozen event protocol (schema v3, snapshot-locked) |
| `astra-config` | `config.toml` v2, secrets envelope, model assembly |
| `astra-memory` | Locally encrypted long-term memory engine (CME) |
| `astra-memory-provider` | `MemoryProvider` adapter for the runtime |
| `astra-relay` | Relay transport, mobile wire protocol, entry projection |
| `astra-daemon` | Headless HTTP/SSE/WS server |
| `astra-cli` | Terminal host |

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — crate layers, `SessionHub`, permission chain
- [docs/CONFIG.md](docs/CONFIG.md) — annotated `config.toml` v2
- [docs/SELF_HOSTING.md](docs/SELF_HOSTING.md) — systemd / Docker on a VPS
- [docs/SDK.md](docs/SDK.md) — full embedding guide

## Consuming this workspace

All crates are published to [crates.io](https://crates.io/crates/astra-agent),
so the desktop app (and any other host) depends on them by version — a single
clone of the app repo builds out of the box:

```toml
agent-core = { package = "astra-agent", version = "0.2.0" }
```

When hacking on the runtime and a host together, point Cargo at a local
checkout with an uncommitted `.cargo/config.toml` (never commit it — it turns
the lockfile into path sources):

```toml
[patch.crates-io]
astra-agent = { path = "../astra-core" }
# …one entry per crate
```

## Development gates

```sh
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --all --check
```

See [CONTRIBUTING.md](CONTRIBUTING.md). Security reports: [SECURITY.md](SECURITY.md).

## License

Apache-2.0. See [LICENSE](LICENSE).
