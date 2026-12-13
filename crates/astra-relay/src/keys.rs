//! Persistent mobile device keys (`mbk_`).
//!
//! A key is the long-lived credential that binds one phone to this host (the
//! GitHub-PAT model): the secret appears only in the pairing payload, and the
//! server stores just `SHA-256(secret)`. Sharing the implementation between
//! the desktop host and the headless daemon keeps key files interchangeable.
//!
//! Storage: `<astra_home>/mobile_bridge/keys.json` (atomic writes).

use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};

/// Visible range of a key: every session, or one bound session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum KeyScope {
    All,
    Session { session_id: String },
}

impl KeyScope {
    /// Wire tag used in `hello.scope` (`all` | `one`).
    pub fn tag(&self) -> &'static str {
        match self {
            Self::All => "all",
            Self::Session { .. } => "one",
        }
    }

    pub fn session_id(&self) -> Option<&str> {
        match self {
            Self::All => None,
            Self::Session { session_id } => Some(session_id),
        }
    }

    pub fn allows_session(&self, session_id: &str) -> bool {
        match self {
            Self::All => true,
            Self::Session { session_id: bound } => bound == session_id,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BridgeKey {
    pub key_id: String,
    /// Display name chosen at creation time.
    pub name: String,
    /// `SHA-256(secret)` hex; the secret itself is never persisted.
    pub key_hash: String,
    pub scope: KeyScope,
    pub created_at: u64,
    pub expires_at: Option<u64>,
    pub revoked_at: Option<u64>,
    pub last_used_at: Option<u64>,
    pub last_ip: Option<String>,
}

impl BridgeKey {
    pub fn usable(&self, now_ms: u64) -> bool {
        self.revoked_at.is_none() && self.expires_at.map(|e| e > now_ms).unwrap_or(true)
    }

    /// List view without the hash.
    pub fn to_view(&self) -> Value {
        serde_json::json!({
            "id": self.key_id,
            "name": self.name,
            "scope": self.scope,
            "scope_tag": self.scope.tag(),
            "created_at": self.created_at,
            "expires_at": self.expires_at,
            "revoked_at": self.revoked_at,
            "last_used_at": self.last_used_at,
            "last_ip": self.last_ip,
        })
    }
}

/// New secret: `mbk_` + 64 hex chars (two UUIDs).
pub fn new_secret() -> String {
    format!(
        "mbk_{}{}",
        uuid::Uuid::new_v4().simple(),
        uuid::Uuid::new_v4().simple()
    )
}

pub fn hash_secret(secret: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(secret.as_bytes());
    let digest = hasher.finalize();
    digest.iter().map(|byte| format!("{byte:02x}")).collect()
}

pub fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|duration| duration.as_millis() as u64)
        .unwrap_or(0)
}

/// Exponential auth-failure backoff seconds, capped at 5 minutes.
pub fn backoff_secs(failures: u32) -> u64 {
    if failures == 0 {
        return 0;
    }
    let exponent = 2u64.saturating_pow(failures.min(30));
    exponent.min(300)
}

/// Find the usable key matching `secret`.
pub fn validate_in_list(keys: &[BridgeKey], secret: &str, now_ms: u64) -> Option<BridgeKey> {
    let hash = hash_secret(secret);
    keys.iter()
        .find(|key| key.key_hash == hash && key.usable(now_ms))
        .cloned()
}

/// Create a key (not persisted); returns `(key, secret)`.
pub fn create_in_list(
    keys: &mut Vec<BridgeKey>,
    name: &str,
    scope: KeyScope,
    expires_at: Option<u64>,
) -> (BridgeKey, String) {
    let secret = new_secret();
    let key = BridgeKey {
        key_id: uuid::Uuid::new_v4().simple().to_string(),
        name: name.trim().to_string(),
        key_hash: hash_secret(&secret),
        scope,
        created_at: now_ms(),
        expires_at,
        revoked_at: None,
        last_used_at: None,
        last_ip: None,
    };
    keys.push(key.clone());
    (key, secret)
}

pub fn revoke_in_list(keys: &mut [BridgeKey], key_id: &str) -> bool {
    let now = now_ms();
    keys.iter_mut()
        .find(|key| key.key_id == key_id)
        .map(|key| {
            if key.revoked_at.is_some() {
                false
            } else {
                key.revoked_at = Some(now);
                true
            }
        })
        .unwrap_or(false)
}

pub fn delete_in_list(keys: &mut Vec<BridgeKey>, key_id: &str) -> bool {
    match keys.iter().position(|key| key.key_id == key_id) {
        Some(index) if keys[index].revoked_at.is_some() => {
            keys.remove(index);
            true
        }
        _ => false,
    }
}

/// Default key file under `<astra_home>/mobile_bridge/keys.json`.
pub fn default_keys_path(astra_home: &Path) -> PathBuf {
    astra_home.join("mobile_bridge").join("keys.json")
}

pub fn load_from(path: &Path) -> Result<Vec<BridgeKey>, String> {
    if !path.exists() {
        return Ok(Vec::new());
    }
    let text = std::fs::read_to_string(path).map_err(|e| format!("read keys failed: {e}"))?;
    serde_json::from_str(&text).map_err(|e| format!("parse keys failed: {e}"))
}

pub fn save_to(path: &Path, keys: &[BridgeKey]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("create key directory failed: {e}"))?;
    }
    let text =
        serde_json::to_string_pretty(keys).map_err(|e| format!("encode keys failed: {e}"))?;
    // Atomic: write a sibling temp file, then rename.
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, text).map_err(|e| format!("write keys failed: {e}"))?;
    std::fs::rename(&tmp, path).map_err(|e| format!("replace keys failed: {e}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn secret_roundtrip_and_lookup() {
        let mut keys = Vec::new();
        let (key, secret) = create_in_list(&mut keys, "my phone", KeyScope::All, None);
        assert!(secret.starts_with("mbk_"));
        assert_eq!(secret.len(), 68);
        let hit = validate_in_list(&keys, &secret, now_ms()).expect("valid secret");
        assert_eq!(hit.key_id, key.key_id);
        assert!(validate_in_list(&keys, "mbk_wrong", now_ms()).is_none());
        assert!(!keys[0].key_hash.contains(&secret));
    }

    #[test]
    fn expiry_and_revocation() {
        let mut keys = Vec::new();
        let now = now_ms();
        let (_expired, expired_secret) =
            create_in_list(&mut keys, "old", KeyScope::All, Some(now - 1));
        assert!(validate_in_list(&keys, &expired_secret, now).is_none());

        let (key, secret) = create_in_list(&mut keys, "live", KeyScope::All, None);
        assert!(revoke_in_list(&mut keys, &key.key_id));
        assert!(validate_in_list(&keys, &secret, now).is_none());
    }

    #[test]
    fn scope_session_roundtrip() {
        let mut keys = Vec::new();
        let (key, _secret) = create_in_list(
            &mut keys,
            "one session",
            KeyScope::Session {
                session_id: "s1".into(),
            },
            None,
        );
        assert_eq!(key.scope.tag(), "one");
        assert!(key.scope.allows_session("s1"));
        assert!(!key.scope.allows_session("s2"));
    }

    #[test]
    fn file_roundtrip_is_atomic() {
        let dir = tempfile::tempdir().unwrap();
        let path = default_keys_path(dir.path());
        let mut keys = Vec::new();
        let (_key, _secret) = create_in_list(&mut keys, "phone", KeyScope::All, None);
        save_to(&path, &keys).unwrap();
        let loaded = load_from(&path).unwrap();
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].key_id, keys[0].key_id);
    }
}
