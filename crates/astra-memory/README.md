# astra-memory

User-owned, locally encrypted long-term memory for the [Astra](../..) agent
ecosystem: incremental session compression, provenance-tracked memories with
validity windows, and relation-based recall.

Memory is not chat history and not RAG. Threads already keep the full
conversation; this crate stores only *reusable* information — with a source
pointer, a confidence and a lifecycle.

## Design in one screen

```text
conversation (host events)
      ↓  ingest / process_pending(force)
cme/compactor      rolling session summary (open items + decisions survive
                   the next compression)
cme/extract        rules first: MemoryCandidate with provenance
cme/consolidate    exact/normalized dedup, reinforce, conservative supersede
cme/store          MemoryStore trait → InMemoryStore | CmeSqliteStore
cme/recall         exact match → alias expansion → 1-hop relations → ranking
cme/engine         MemoryEngine facade (host drives maintenance explicitly)
```

- **Raw conversation is not memory.** Session summary ≠ cross-session memory;
  they are different objects with different write paths.
- **Deterministic first.** Cursors, dedup, SQL filtering and ranking need no
  model. Models only enter through replaceable traits
  (`SummaryGenerator`, `MemoryExtractor`, `SupersedeReviewer`), so a missing
  model degrades quality, never correctness.
- **Memories are not static documents.** Facts expire (`valid_until`), get
  superseded (version chain kept), and logical forgetting leaves recall
  immediately while deleting only on explicit request.

## Modules

| Module | Contents |
| --- | --- |
| `cme::engine` | `MemoryEngine<S: MemoryStore>`, `MemoryEngineConfig`, `RememberRequest` |
| `cme::compactor` | `ConversationMessage`, `ConversationCompactor`, `AgentSummaryClient` seam |
| `cme::extract` | `MemoryExtractor` trait, rule extractor, `AgentExtractionClient` seam |
| `cme::consolidate` | dedup / reinforce / supersede rules, `SupersedeReviewer` seam |
| `cme::recall` | recall pipeline and `RecalledMemory` scoring |
| `cme::store` | `MemoryStore` trait, `InMemoryStore` |
| `cme::store_sqlite` | `CmeSqliteStore` — encrypted SQLite (feature `sqlite`) |
| `crypto` | `PayloadCipher` (XChaCha20-Poly1305), `KeyProvider` seam, keyed hashes |
| `error` | crate-wide `MemoryError` |

## Privacy boundary

- All semantic text lives in one AEAD payload blob per row; only non-semantic
  index fields (id / kind / thread / project / timestamps / validity /
  keyed hash) are plaintext.
- The master key is host-injected through `KeyProvider`; the crate has no
  secret-store dependency of any kind. Astra hosts keep it in a `0600` KEK
  file so desktop and headless `astra-daemon` behave identically.
- Wrong key or corrupted row fails loudly (`MemoryError::Crypto`) — never a
  silent plaintext fallback.

## Usage

```rust
use astra_memory::cme::engine::MemoryEngine;
use astra_memory::cme::store::InMemoryStore;

let engine = MemoryEngine::new(InMemoryStore::new());
engine.ingest("thread-1", messages);
let report = engine.process_pending(false).await?;
let hits = engine.recall(Some("thread-1"), "which database did we pick?").await;
```

Encrypted persistence:

```rust
use astra_memory::cme::store_sqlite::CmeSqliteStore;

// `master_key` is host-provided (>= 32 bytes); the store derives its
// subkeys and encrypts every payload row.
let store = CmeSqliteStore::open("memory.sqlite", &master_key)?;
```

## Features

| Feature | Effect |
| --- | --- |
| `sqlite` | Builds `CmeSqliteStore` (bundled SQLite, no system dependency) |

## Tests

```sh
cargo test -p astra-memory
cargo test -p astra-memory --features sqlite
```

The provider adapter (`crates/astra-memory-provider`) maps astra-core's frozen
`MemoryProvider` shape onto `MemoryEngine` + `CmeMemoryProvider`.
