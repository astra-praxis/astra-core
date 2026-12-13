# Architecture

Astra Core is a layered Rust workspace. The rules below are enforced by the
dependency graph, not by convention alone.

## Crate layers

```mermaid
graph TD
    E[astra-error] --> EV[astra-events]
    E --> M[astra-model]
    EV --> P[astra-permission]
    EV --> M
    M --> P
    P --> T[astra-tools]
    K[astra-skill] --> T
    T --> R[astra-runtime]
    R --> A[astra-agent]
    C[astra-config] --> A
    S[astra-store-sqlite] --> A
    W[astra-workspace] --> A
    MCP[astra-mcp] --> A
    A --> CLI[astra-cli]
    A --> D[astra-daemon]
    D --> REL[astra-relay]
```

- **`astra-events`** is pure serde: the only contract between the runtime and a
  host. JSON shapes are locked by snapshot tests (schema v3).
- **`astra-model`** owns provider adapters and the streaming delta type.
- **`astra-permission`** owns policy decisions, the approval bridge and
  prechecks; it never executes tools.
- **`astra-runtime`** owns the run loop, `Thread` and `SessionHub`.
- **`astra-agent`** is the umbrella crate hosts import (`astra_agent::prelude::*`).

## Runtime model

```text
AgentRuntime (1)
  └── Thread (N, one per session)
        └── Run (one per admitted input)
              ├── RunEventStream : Envelope stream (process)
              └── RunHandle::outcome() : RunOutcome (terminal truth)
```

- A `Thread` serialises Runs: a new input cancels the in-flight Run
  (cancellation-first). `Send` while busy must go through `SessionHub`, which
  queues instead.
- A Run settles exactly once. Stream closure means “the tail finished”, not
  “the Run succeeded”.
- Message persistence is incremental: the run writes through to the store as
  messages are produced, guarded by a shared watermark so a slow cancelled Run
  can never persist out of order.

## Permission pipeline

Every tool call passes four layers, in order:

1. **Hardcoded veto** (`security_veto`): privilege escalation, destructive
   shell patterns, path escape. Cannot be overridden.
2. **Host precheck** (`PermissionPrecheck`): session allowlist and the strict
   read-only shell whitelist. May return `Allow` / `Deny`; `Confirm` falls
   through.
3. **Rule provider** (`RuleProvider`) merged with `ToolPolicy`: the stricter of
   the two wins.
4. **Approval bridge** (`PermissionBridge`): only reached for `Confirm`.

The hardcoded veto always wins, and no host-supplied layer can widen it.

## SessionHub

`SessionHub` is the multi-session orchestration layer used by both the desktop
host and `astra-daemon`. It owns:

- a lazily loaded pool of `Thread`s (SQLite-backed in production),
- a **server-side queue** per session (a remote “send” never cancels work),
- an **approval ticket centre**: permission requests and `ask_user` become
  tickets with a stable id; any authorised end may resolve one, first-wins,
  with TTL expiry into `Deny`,
- a **bounded replay ring** with a hub-global monotonic sequence, so a
  reconnecting client can resume after `last_sequence` or receive
  `ResyncRequired`.

Concurrency rules:

- Lock order is `active_run → queue`; locks are released before any `.await`
  that could observe back-pressure.
- `RunSettled` triggers the next queued input inside one `active_run` critical
  section, so two submissions can never start two Runs.
- `AllowForSession` never remembers `shell_execute`; path-scoped approvals are
  bound to the project root.

## Events and terminal state

`Envelope` (schema v3) fields: `schema_version`, `event_id`
(`evt_{run_id}_{sequence}`), `timestamp`, `session_id`, `run_id`, `sequence`,
and a flattened `RunEvent`. Event `sequence` is per-Run; the hub adds its own
global sequence for replay.

`RunOutcome` is `Completed | Cancelled | BudgetExceeded | Failed`. Budget stops
are not failures. Hosts must judge success through `outcome()`.

## Persistence

`ThreadStore` is the boundary: `InMemoryThreadStore` and `SqliteThreadStore`
share the same contract suite. SQLite mode also opens the artifact registry and
checkpoint store on the same file. The store holds no runtime config: a host
reassembles `ThreadConfig` from its own source of truth.

## Secrets

`~/.astra/.astra-kek` (0600) + `secrets.json` (XChaCha20-Poly1305 envelope).
Config values reference secrets as `secret:<ns>/<key>` or `env:<VAR>`; plaintext
literals are rejected. There is no OS keychain dependency, so a headless Linux
daemon and the desktop app read identical files.
