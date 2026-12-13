//! Credential capability interface (protocol only, no backend): the
//! `CredentialStore` trait plus `CredentialRef` / `Secret` data shapes.
//!
//! Boundary invariants:
//! - Interface slot only — zero production implementations, zero Run/Thread
//!   wiring. A real credential backend (OS keychain, vault, ...) waits for an
//!   actual host adapter, same pattern as `MemoryProvider`.
//! - Core never learns where secrets live. Configuration may only reference a
//!   credential by id (`CredentialRef`); embedding a literal secret in config,
//!   events, tool arguments, or memory is forbidden by design — there is no
//!   API to put one there.
//! - `Secret` is opaque: `Debug`/`Display` render as `[REDACTED]` and it
//!   deliberately does not implement `Serialize`, so it cannot leak through
//!   serde, logging macros, or event payloads.
//! - Credential resolution is not a tool call and never passes through the
//!   permission decision chain (mirrors the `MemoryProvider` boundary).

use astra_error::Result;
use async_trait::async_trait;
use serde::{Deserialize, Serialize};

/// A named reference to a credential held in the host's credential store.
/// Carries only an identifier — never the secret itself — so it is safe to
/// appear in config files, thread state, events, and tool arguments.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CredentialRef {
    pub id: String,
}

impl CredentialRef {
    pub fn new(id: impl Into<String>) -> Self {
        Self { id: id.into() }
    }
}

/// An opaque secret value. Reading the underlying string is only possible via
/// [`Secret::expose_secret`], so host adapters (and only they) can hand the
/// value to the API that needs it; everything else — logging, events, debug
/// output, serialization — sees `[REDACTED]`.
pub struct Secret(String);

impl Secret {
    pub fn new(value: impl Into<String>) -> Self {
        Self(value.into())
    }

    /// The only way to read the underlying value. Intended for host adapters
    /// injecting the secret into the consumer that requires it (e.g. an MCP
    /// server's auth header). Never call this on a logging/formatting path.
    pub fn expose_secret(&self) -> &str {
        &self.0
    }
}

impl std::fmt::Debug for Secret {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("[REDACTED]")
    }
}

impl std::fmt::Display for Secret {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("[REDACTED]")
    }
}

/// Host-injected credential lookup (same pattern as `ModelBackend` /
/// `PermissionBridge` / `ThreadStore` / `MemoryProvider`): core defines the
/// shape, the host provides the implementation backed by the OS keychain,
/// a vault, or any other storage. Core must never implement this itself.
#[async_trait]
pub trait CredentialStore: Send + Sync {
    /// Resolve a credential reference to its secret value. A missing
    /// credential maps to `Error::NotFound` — no fallback, no prompt.
    async fn get(&self, credential: &CredentialRef) -> Result<Secret>;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn secret_debug_is_redacted() {
        let secret = Secret::new("sk-super-secret-value");
        assert_eq!(format!("{:?}", secret), "[REDACTED]");
    }

    #[test]
    fn secret_display_is_redacted() {
        let secret = Secret::new("sk-super-secret-value");
        assert_eq!(format!("{}", secret), "[REDACTED]");
        // tracing/log paths format via Display too
        assert!(!format!("{secret:?} {secret}").contains("sk-super"));
    }

    #[test]
    fn credential_ref_contains_no_secret() {
        let r = CredentialRef::new("openai-default");
        assert_eq!(r.id, "openai-default");
        // The ref is intentionally serializable — it must only ever carry the id
        let json = serde_json::to_string(&r).unwrap();
        assert_eq!(json, r#"{"id":"openai-default"}"#);
    }

    struct FakeStore;

    #[async_trait]
    impl CredentialStore for FakeStore {
        async fn get(&self, credential: &CredentialRef) -> Result<Secret> {
            if credential.id == "openai-default" {
                Ok(Secret::new("sk-test-123"))
            } else {
                Err(astra_error::Error::NotFound(credential.id.clone()))
            }
        }
    }

    // Interface-shape test, NOT a production implementation.
    #[tokio::test]
    async fn credential_store_is_object_safe_and_callable() {
        let store: std::sync::Arc<dyn CredentialStore> = std::sync::Arc::new(FakeStore);

        let secret = store
            .get(&CredentialRef::new("openai-default"))
            .await
            .unwrap();
        assert_eq!(secret.expose_secret(), "sk-test-123");
        // even the resolved value stays redacted in logs
        assert_eq!(format!("{secret:?}"), "[REDACTED]");

        let err = store.get(&CredentialRef::new("missing")).await.unwrap_err();
        assert!(matches!(err, astra_error::Error::NotFound(_)));
    }
}
