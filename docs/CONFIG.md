# Configuration

Astra reads one file: `~/.astra/config.toml` (override the directory with
`ASTRA_HOME`). A missing file means “all defaults” and no disk writes. Secrets
are never stored here — only references.

## Annotated example

```toml
# ===== Model =====
[model]
# "<provider_id>/<model_id>"; provider_id refers to a [providers.*] table below.
active = "openai/gpt-5.2"
# Optional cheaper model for background memory summarisation.
# summary = "openai/gpt-4o-mini"
# off | low | medium | high
reasoning_effort = "medium"

# ===== Providers =====
[providers.openai]
label = "OpenAI"
# openai-compatible | anthropic
kind = "openai-compatible"
base_url = "https://api.openai.com/v1"
# Only `secret:<ns>/<key>` or `env:<VAR>` is accepted. Plaintext is rejected.
api_key = "env:OPENAI_API_KEY"
# Optional request timeout in seconds.
timeout_secs = 120
# Simple strings use the built-in capability dictionary. Inline tables pin
# capabilities explicitly (useful for self-hosted or new models):
models = [
  "gpt-5.2",
  { id = "my-local-model", context_window = 131072, tools = true, vision = false },
]

# ===== Storage =====
[storage]
# sqlite | memory
type = "sqlite"
# Optional; default is under the astra home.
# path = "/var/lib/astra/threads.db"

# ===== Permissions =====
[permission]
# standard | strict
preset = "standard"

# ===== Workspace =====
[workspace]
# File-tool boundary. Paths outside it are rejected after canonicalisation.
root = "/srv/project"

# ===== Built-in tools =====
[tools.search]
engine = "bing"          # bing | duckduckgo | searxng
# endpoint = "http://localhost:8888"   # required for searxng

[tools.image_gen]
enabled = false
# base_url = "https://api.openai.com/v1"
# model = "gpt-image-1"
# api_key = "secret:tools/image_gen"

# ===== Logging =====
[logging]
level = "info"           # error | warn | info | debug | trace
# dir = "/var/log/astra"

# ===== MCP =====
# [mcp.servers.example]
# enabled = true
# command = "npx"
# args = ["-y", "@modelcontextprotocol/server-filesystem", "/srv/project"]

# ===== Headless daemon (astra-daemon) =====
[daemon]
bind = "127.0.0.1:8787"
# Only a reference is accepted.
# token = "secret:daemon/token"
# project_root = "/srv/project"
# Automatically allow strictly read-only shell commands (git status/diff/log,
# cargo check/metadata/tree). Default: true.
readonly_shell_auto_allow = true

# ===== Out-bound relay (desktop + daemon) =====
[relay]
# host = "relay.example.com"
# control_port = 21000
# token = "env:ASTRA_RELAY_TOKEN"
# tls = true
# auto = true
```

## Secret references

| Reference | Resolution |
|---|---|
| `secret:<namespace>/<key>` | decrypted from `~/.astra/secrets.json` |
| `env:<VAR>` | read from the process environment |

Anything else fails validation. The envelope key lives in
`~/.astra/.astra-kek` with mode `0600`; back that file up together with
`secrets.json` — losing it makes encrypted secrets unrecoverable.

## Project rules

- `AGENTS.md` at the project root (walked upward) is injected into the system
  prompt.
- `.astra/rules/*.md` files are appended as project rules.
- Skills live under `~/.astra/skills/<name>/SKILL.md`. A project can add its
  own library at `<project>/.astra/skills/<name>/SKILL.md`; project skills
  take priority over the user library when names collide.

## Environment

| Variable | Effect |
|---|---|
| `ASTRA_HOME` | Overrides `~/.astra` (tests / multi-instance). |
| `ASTRA_LOG` | Tracing filter (e.g. `info,astra_runtime=debug`). |
| `ASTRA_DAEMON_TOKEN` | Daemon bearer token when `[daemon].token` is unset. |
| `ASTRA_RELAY_TOKEN` | Relay token when `[relay].token = "env:ASTRA_RELAY_TOKEN"`. |
