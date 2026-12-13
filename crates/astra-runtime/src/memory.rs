//! Memory capability interface: the
//! `MemoryProvider` trait plus its data shapes.
//!
//! Boundary invariants:
//! - Retrieval strategy (keyword / embedding / recency) is an implementation
//!   decision; core assumes nothing beyond "most relevant first" (D4).
//! - Memory I/O never passes through the permission decision chain (D7):
//!   it is not a tool call. If memory operations ever become tools, they go
//!   through the normal `AgentTool` + PolicyEngine path.
//!
//! Wiring status (memory wiring, this revision): `RunConfig.memory` /
//! `ThreadConfig.memory` accept a host-injected provider; each Run recalls
//! entries relevant to the latest user input into the system prompt
//! (REMEMBERED CONTEXT, run.rs `recall_memory_section`) with degrade-on-error.
//! That is the ONLY core-side behavior: `store` has no core call site —
//! formation/observe semantics stay with the memory implementation (e.g.
//! `astra-memory`'s engine, driven by the host or by the
//! `astra-memory-provider` adapter).

use astra_error::Result;
use async_trait::async_trait;
use serde::{Deserialize, Serialize};

/// Retrieval scope label (D2/D3): a tag, never a runtime Session object —
/// the Session concept remains documentation-only (five reserved interfaces).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryScope {
    /// Cross-project ("user prefers Rust").
    User,
    /// Within one project ("this project uses Tauri").
    Project,
    /// Within one conversation ("the outline generated this session").
    Session,
}

/// A single memory record. `id` / `created_at` are assigned by the provider
/// on `store`; `metadata` is an opaque extension slot core never interprets.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MemoryEntry {
    pub id: String,
    pub scope: MemoryScope,
    pub content: String,
    /// Unix seconds.
    pub created_at: u64,
    pub metadata: serde_json::Map<String, serde_json::Value>,
}

/// Host-injected long-term memory capability (same pattern as
/// `ModelBackend` / `PermissionBridge` / `ThreadStore`): core defines the
/// shape, the host (or a storage crate) provides the implementation.
#[async_trait]
pub trait MemoryProvider: Send + Sync {
    /// Persist an entry; the implementation assigns `id` / `created_at` and
    /// returns the stored record (mirrors `ThreadStore::create`).
    async fn store(&self, entry: MemoryEntry) -> Result<MemoryEntry>;

    /// Natural-language search, most relevant first. `scope: None` searches
    /// all scopes; `limit` caps the result count (context-budget guard).
    async fn search(
        &self,
        query: &str,
        scope: Option<MemoryScope>,
        limit: usize,
    ) -> Result<Vec<MemoryEntry>>;
}

#[cfg(test)]
mod tests {
    use super::*;

    // Data shape roundtrip incl. snake_case scope vocabulary; unknown scope
    // strings must fail (fail-fast, same style as ToolCategory/ToolRisk).
    #[test]
    fn memory_entry_serde_roundtrip() {
        let entry = MemoryEntry {
            id: "m1".into(),
            scope: MemoryScope::Project,
            content: "本项目使用 Tauri".into(),
            created_at: 1_760_000_000,
            metadata: serde_json::Map::new(),
        };
        let json = serde_json::to_string(&entry).unwrap();
        assert!(json.contains("\"scope\":\"project\""));
        let back: MemoryEntry = serde_json::from_str(&json).unwrap();
        assert_eq!(back, entry);

        assert!(serde_json::from_value::<MemoryScope>(serde_json::json!("user")).is_ok());
        assert!(serde_json::from_value::<MemoryScope>(serde_json::json!("workspace")).is_err());
    }

    // Minimal fake proving the trait is object-safe and callable through
    // Arc<dyn MemoryProvider> — an interface-shape test, NOT a production
    // implementation (D1: no InMemory provider ships in this crate).
    struct FakeProvider;

    #[async_trait]
    impl MemoryProvider for FakeProvider {
        async fn store(&self, mut entry: MemoryEntry) -> Result<MemoryEntry> {
            entry.id = format!("fake-{}", entry.content.len());
            entry.created_at = 42;
            Ok(entry)
        }

        async fn search(
            &self,
            query: &str,
            _scope: Option<MemoryScope>,
            limit: usize,
        ) -> Result<Vec<MemoryEntry>> {
            Ok((0..limit.min(1))
                .map(|_| MemoryEntry {
                    id: "hit".into(),
                    scope: MemoryScope::User,
                    content: format!("match for {query}"),
                    created_at: 42,
                    metadata: serde_json::Map::new(),
                })
                .collect())
        }
    }

    #[tokio::test]
    async fn memory_provider_is_object_safe_and_callable() {
        let provider: std::sync::Arc<dyn MemoryProvider> = std::sync::Arc::new(FakeProvider);

        let entry = MemoryEntry {
            id: String::new(),
            scope: MemoryScope::User,
            content: "用户喜欢 Rust".into(),
            created_at: 0,
            metadata: serde_json::Map::new(),
        };
        let stored = provider.store(entry).await.unwrap();
        // "用户喜欢 Rust" = 9 chars / 17 bytes (UTF-8); fake ids by byte len
        assert_eq!(stored.id, "fake-17");
        assert_eq!(stored.created_at, 42);

        let hits = provider.search("rust", None, 5).await.unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].content, "match for rust");
    }
}
