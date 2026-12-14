//! Daemon authentication: master bearer token, persistent `mbk_` device keys,
//! and short-lived tickets.
//!
//! Threat model: the daemon may listen on a public interface, so every
//! `/api/*` route requires a credential. A credential is either
//!   - the master token (`[daemon].token` → `secret:`/`env:`), or
//!   - a paired device key (`mbk_…`, only its SHA-256 hash is persisted).
//!
//! The master token is compared in constant time (SHA-256 digests, then
//! `subtle::ConstantTimeEq`) so the comparison cannot be used as a timing
//! oracle. A client exchanges a credential for a short-lived ticket at
//! `POST /api/ticket` and then uses `?ticket=` on HTTP/WS/SSE.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Mutex;

use sha2::{Digest, Sha256};
use subtle::ConstantTimeEq;

use astra_relay::keys::{self, BridgeKey, KeyScope};

/// Ticket lifetime (seconds). The phone re-exchanges when it expires.
pub const TICKET_TTL_SECS: u64 = 3600;

#[derive(Debug, Clone)]
struct Grant {
    scope: KeyScope,
    expires_at: u64,
}

/// Credential store shared by every connection.
pub struct Auth {
    master_token: Option<String>,
    keys_path: PathBuf,
    keys: Mutex<KeyCache>,
    tickets: Mutex<HashMap<String, Grant>>,
}

struct KeyCache {
    keys: Vec<BridgeKey>,
    mtime: Option<std::time::SystemTime>,
}

impl KeyCache {
    fn load(path: &std::path::Path) -> Self {
        Self {
            keys: keys::load_from(path).unwrap_or_default(),
            mtime: mtime_of(path),
        }
    }
}

fn mtime_of(path: &std::path::Path) -> Option<std::time::SystemTime> {
    std::fs::metadata(path)
        .ok()
        .and_then(|meta| meta.modified().ok())
}

impl Auth {
    /// Load paired device keys from disk (missing file = none).
    pub fn new(master_token: Option<String>, keys_path: PathBuf) -> Self {
        let cache = KeyCache::load(&keys_path);
        if cache.keys.is_empty() && keys_path.exists() {
            tracing::warn!(path = %keys_path.display(), "no usable mobile keys loaded");
        }
        Self {
            master_token,
            keys_path,
            keys: Mutex::new(cache),
            tickets: Mutex::new(HashMap::new()),
        }
    }

    pub fn has_credentials(&self) -> bool {
        self.refresh_keys();
        self.master_token.is_some()
            || self
                .keys
                .lock()
                .map(|cache| !cache.keys.is_empty())
                .unwrap_or(false)
    }

    pub fn has_master_token(&self) -> bool {
        self.master_token.is_some()
    }

    /// Reload `keys.json` when it changes on disk, so `astra-daemon pair` can
    /// run while the daemon is already serving.
    fn refresh_keys(&self) {
        let mtime = mtime_of(&self.keys_path);
        let mut cache = self
            .keys
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if cache.mtime == mtime {
            return;
        }
        match keys::load_from(&self.keys_path) {
            Ok(keys) => {
                cache.keys = keys;
                cache.mtime = mtime;
            }
            Err(error) => tracing::warn!(%error, "failed to reload mobile keys"),
        }
    }

    /// Authenticate a long-lived credential (master token or `mbk_` key).
    /// Tickets are **not** accepted here — `/api/ticket` must not renew itself
    /// from a ticket.
    pub fn authenticate(&self, secret: &str) -> Option<KeyScope> {
        let secret = secret.trim();
        if secret.is_empty() {
            return None;
        }
        if let Some(master) = &self.master_token {
            if constant_time_eq(secret, master) {
                return Some(KeyScope::All);
            }
        }
        self.refresh_keys();
        let now = keys::now_ms();
        let cache = self
            .keys
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        keys::validate_in_list(&cache.keys, secret, now).map(|key| key.scope)
    }

    /// Exchange a credential for a short-lived ticket.
    pub fn issue_ticket(&self, scope: &KeyScope) -> (String, u64) {
        let now = keys::now_ms();
        let expires_at = now.saturating_add(TICKET_TTL_SECS * 1000);
        let ticket = format!(
            "ast_{}{}",
            uuid::Uuid::new_v4().simple(),
            uuid::Uuid::new_v4().simple()
        );
        let mut tickets = self
            .tickets
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        tickets.retain(|_, grant| grant.expires_at > now);
        tickets.insert(
            ticket.clone(),
            Grant {
                scope: scope.clone(),
                expires_at,
            },
        );
        (ticket, expires_at)
    }

    /// Resolve a ticket (or, for convenience, a direct credential).
    pub fn resolve(&self, token: &str) -> Option<KeyScope> {
        let token = token.trim();
        if token.is_empty() {
            return None;
        }
        let now = keys::now_ms();
        {
            let mut tickets = self
                .tickets
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if let Some(grant) = tickets.get(token) {
                if grant.expires_at > now {
                    return Some(grant.scope.clone());
                }
                tickets.remove(token);
            }
        }
        // Convenience: allow the master token / device key directly on any
        // route (scripts, curl, the desktop app).
        self.authenticate(token)
    }

    /// Replace the persisted key list (pairing writes through this).
    pub fn save_keys(&self, keys: &[BridgeKey]) -> Result<(), String> {
        keys::save_to(&self.keys_path, keys)?;
        let mtime = mtime_of(&self.keys_path);
        *self
            .keys
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = KeyCache {
            keys: keys.to_vec(),
            mtime,
        };
        Ok(())
    }

    pub fn keys(&self) -> Vec<BridgeKey> {
        self.refresh_keys();
        self.keys
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .keys
            .clone()
    }
}

fn constant_time_eq(a: &str, b: &str) -> bool {
    let ha = Sha256::digest(a.as_bytes());
    let hb = Sha256::digest(b.as_bytes());
    ha.as_slice().ct_eq(hb.as_slice()).into()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn auth_with_master(token: &str) -> Auth {
        let dir = tempfile::tempdir().unwrap();
        Auth::new(Some(token.to_string()), keys::default_keys_path(dir.path()))
    }

    #[test]
    fn master_token_authenticates_and_tickets_resolve() {
        let auth = auth_with_master("super-secret-daemon-token");
        assert!(auth.has_master_token());
        assert_eq!(auth.authenticate("wrong"), None);
        assert_eq!(
            auth.authenticate("super-secret-daemon-token"),
            Some(KeyScope::All)
        );

        let (ticket, _expires) = auth.issue_ticket(&KeyScope::All);
        assert!(ticket.starts_with("ast_"));
        assert_eq!(auth.resolve(&ticket), Some(KeyScope::All));
        assert_eq!(auth.resolve("nope"), None);
    }

    #[test]
    fn device_keys_authenticate_with_scope() {
        let dir = tempfile::tempdir().unwrap();
        let auth = Auth::new(None, keys::default_keys_path(dir.path()));
        let mut list = Vec::new();
        let (_key, secret) = keys::create_in_list(
            &mut list,
            "phone",
            KeyScope::Session {
                session_id: "s1".into(),
            },
            None,
        );
        auth.save_keys(&list).unwrap();

        assert_eq!(
            auth.authenticate(&secret),
            Some(KeyScope::Session {
                session_id: "s1".into()
            })
        );
        assert!(auth.has_credentials());
    }

    #[test]
    fn expired_tickets_do_not_resolve() {
        let auth = auth_with_master("t");
        let (ticket, _) = auth.issue_ticket(&KeyScope::All);
        {
            let mut tickets = auth
                .tickets
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            if let Some(grant) = tickets.get_mut(&ticket) {
                grant.expires_at = 0;
            }
        }
        assert_eq!(auth.resolve(&ticket), None);
    }
}

#[cfg(test)]
mod hot_reload_tests {
    use super::*;

    /// Pairing after the daemon started must take effect without a restart.
    #[test]
    fn keys_written_after_start_are_picked_up() {
        let dir = tempfile::tempdir().unwrap();
        let path = keys::default_keys_path(dir.path());
        let auth = Auth::new(None, path.clone());
        assert!(!auth.has_credentials());

        let mut list = Vec::new();
        let (_key, secret) = keys::create_in_list(&mut list, "late", KeyScope::All, None);
        keys::save_to(&path, &list).unwrap();

        assert!(auth.has_credentials());
        assert_eq!(auth.authenticate(&secret), Some(KeyScope::All));
    }
}
