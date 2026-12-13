//! 本地敏感数据加密（XChaCha20-Poly1305 信封 + 0600 主密钥文件）。
//!
//! 这是桌面端、CLI 与云端 daemon 共用的唯一密钥实现。明确**不使用 OS
//! Keychain / Secret Service**：无头 Linux 没有桌面钥匙串服务，且 macOS
//! 钥匙串在签名变化时会反复弹授权框。
//!
//! - 主密钥（KEK）：`<astra_home>/.astra-kek`，首次使用随机生成，Unix 下
//!   强制 0600；
//! - 加密信封：`{"v":1,"alg":"xchacha20poly1305","data":"<b64(nonce||ct)>"}`；
//! - `secrets.json`：`{ "<namespace>": { "<key>": "<value>" } }`，整表加密；
//! - 引用形式：`secret:<ns>/<key>` / `env:<VAR>`；**明文裸值不再接受**。
//!
//! 边界：不抵御同一 OS 用户下的恶意代码；解密失败一律返回 None/Err，绝不
//! 静默降级为明文写入。

use chacha20poly1305::{
    aead::{generic_array::typenum::U24, Aead, KeyInit},
    XChaCha20Poly1305,
};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::RwLock;

use crate::providers::ApiKeyRef;

/// XChaCha20-Poly1305 nonce 长度
pub(crate) type XNonceSize = U24;
use chacha20poly1305::aead::generic_array::GenericArray;
/// 便捷别名
pub(crate) type XNonce = GenericArray<u8, XNonceSize>;

const ENVELOPE_VERSION: u32 = 1;
const ENVELOPE_ALG: &str = "xchacha20poly1305";
/// 主密钥文件（0600，零交互）
pub const KEK_FILE: &str = ".astra-kek";

/// 进程内 KEK 缓存（按 astra_home 隔离：多账户/测试可能同时使用多个 home）
static KEK_CACHE: RwLock<Vec<(PathBuf, [u8; 32])>> = RwLock::new(Vec::new());

fn cached_kek(dir: &Path) -> Option<[u8; 32]> {
    KEK_CACHE
        .read()
        .ok()?
        .iter()
        .find(|(path, _)| path == dir)
        .map(|(_, kek)| *kek)
}

fn remember_kek(dir: &Path, kek: [u8; 32]) {
    if let Ok(mut cache) = KEK_CACHE.write() {
        if let Some((_, cached)) = cache.iter_mut().find(|(path, _)| path == dir) {
            *cached = kek;
        } else {
            cache.push((dir.to_path_buf(), kek));
        }
    }
}

fn b64_encode(data: &[u8]) -> String {
    use base64::Engine;
    base64::engine::general_purpose::STANDARD.encode(data)
}

fn b64_decode(data: &str) -> Option<Vec<u8>> {
    use base64::Engine;
    base64::engine::general_purpose::STANDARD.decode(data).ok()
}

/// 32 字节随机数：两个 UUIDv4 拼接（uuid crate 无 getrandom 特性也可用）。
fn random_bytes_32() -> [u8; 32] {
    let mut b = [0u8; 32];
    b[..16].copy_from_slice(uuid::Uuid::new_v4().as_bytes());
    b[16..].copy_from_slice(uuid::Uuid::new_v4().as_bytes());
    b
}

/// XChaCha20-Poly1305 的 24 字节随机 nonce。
fn random_nonce_24() -> [u8; 24] {
    let a = *uuid::Uuid::new_v4().as_bytes();
    let b = *uuid::Uuid::new_v4().as_bytes();
    let mut n = [0u8; 24];
    n[..16].copy_from_slice(&a);
    n[16..].copy_from_slice(&b[..8]);
    n
}

/// 判断内容是否为信封格式（供读取方区分密文与 legacy 明文）。
pub fn looks_like_envelope(content: &str) -> bool {
    serde_json::from_str::<serde_json::Value>(content)
        .ok()
        .and_then(|v| {
            let alg = v.get("alg").and_then(|a| a.as_str());
            let data = v.get("data").and_then(|d| d.as_str());
            match (v.get("v").and_then(|n| n.as_u64()), alg, data) {
                (Some(1), Some(a), Some(d)) if a == ENVELOPE_ALG && !d.is_empty() => Some(true),
                _ => None,
            }
        })
        .unwrap_or(false)
}

/// 加密为信封 JSON：`{"v":1,"alg":"xchacha20poly1305","data":"<b64(nonce||ct)>"}`。
pub fn encrypt_to_envelope(kek: &[u8; 32], plaintext: &[u8]) -> Result<String, String> {
    let cipher = XChaCha20Poly1305::new(kek.into());
    let nonce_bytes = random_nonce_24();
    let ct = cipher
        .encrypt(XNonce::from_slice(&nonce_bytes), plaintext)
        .map_err(|e| format!("encrypt: {e}"))?;

    let mut packed = Vec::with_capacity(nonce_bytes.len() + ct.len());
    packed.extend_from_slice(&nonce_bytes);
    packed.extend_from_slice(&ct);

    let envelope = serde_json::json!({
        "v": ENVELOPE_VERSION,
        "alg": ENVELOPE_ALG,
        "data": b64_encode(&packed),
    });
    serde_json::to_string(&envelope).map_err(|e| format!("serialize envelope: {e}"))
}

/// 解密信封 JSON；任何一步失败都返回 None（调用方自行决定降级策略）。
pub fn decrypt_envelope(kek: &[u8; 32], envelope: &str) -> Option<Vec<u8>> {
    if !looks_like_envelope(envelope) {
        return None;
    }
    let v: serde_json::Value = serde_json::from_str(envelope).ok()?;
    let packed = b64_decode(v.get("data")?.as_str()?)?;
    if packed.len() < 25 {
        return None; // 24B nonce + 至少 1B 密文
    }
    let (nonce_bytes, ct) = packed.split_at(24);
    let cipher = XChaCha20Poly1305::new(kek.into());
    cipher.decrypt(XNonce::from_slice(nonce_bytes), ct).ok()
}

// ===== 主密钥解析 =====

/// 取数据目录的主密钥（进程内缓存优先；缺失则生成并 0600 落盘）。
pub fn machine_kek(dir: &Path) -> Result<[u8; 32], String> {
    if let Some(kek) = cached_kek(dir) {
        return Ok(kek);
    }
    let kek = machine_kek_uncached(dir)?;
    remember_kek(dir, kek);
    Ok(kek)
}

fn machine_kek_uncached(dir: &Path) -> Result<[u8; 32], String> {
    let kek_path = dir.join(KEK_FILE);
    if let Ok(bytes) = std::fs::read(&kek_path) {
        if bytes.len() == 32 {
            let mut kek = [0u8; 32];
            kek.copy_from_slice(&bytes);
            return Ok(kek);
        }
        return Err(format!(
            "{} exists but has {} bytes, expected 32; refusing to silently rotate the KEK",
            kek_path.display(),
            bytes.len()
        ));
    }
    let kek = random_bytes_32();
    write_kek_file(&kek_path, &kek)?;
    tracing::info!(path = %kek_path.display(), "generated master KEK");
    Ok(kek)
}

fn write_kek_file(path: &Path, kek: &[u8; 32]) -> Result<(), String> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent).map_err(|e| format!("create kek dir: {e}"))?;
    }
    std::fs::write(path, kek).map_err(|e| format!("write {}: {e}", path.display()))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
    }
    Ok(())
}

// ===== secrets.json（`<astra_home>/secrets.json`）：所有密文的唯一落点 =====

/// secrets 表结构：`{ "<namespace>": { "<key>": "<value>" } }`。
type Secrets = BTreeMap<String, BTreeMap<String, String>>;

fn secrets_path(astra_home: &Path) -> PathBuf {
    astra_home.join("secrets.json")
}

/// 读整张表；文件不存在 = 空表；解密/解析失败降级为空表 + 日志。
fn load_secrets(astra_home: &Path) -> Secrets {
    let path = secrets_path(astra_home);
    let content = match std::fs::read_to_string(&path) {
        Ok(c) => c,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Secrets::new(),
        Err(e) => {
            tracing::error!(path = %path.display(), error = %e, "failed to read secrets.json");
            return Secrets::new();
        }
    };
    let plain = if looks_like_envelope(&content) {
        let Ok(kek) = machine_kek(astra_home) else {
            tracing::error!("KEK unavailable; secrets.json degraded to empty");
            return Secrets::new();
        };
        match decrypt_envelope(&kek, &content) {
            Some(p) => p,
            None => {
                tracing::error!("failed to decrypt secrets.json; degraded to empty");
                return Secrets::new();
            }
        }
    } else {
        content.into_bytes()
    };
    serde_json::from_slice(&plain).unwrap_or_else(|e| {
        tracing::error!(error = %e, "failed to parse secrets.json; degraded to empty");
        Secrets::new()
    })
}

/// 整表加密后原子落盘（0600）。
fn store_secrets(astra_home: &Path, secrets: &Secrets) -> Result<(), String> {
    let kek = machine_kek(astra_home)?;
    let plain = serde_json::to_vec_pretty(secrets)
        .map_err(|e| format!("failed to serialize secrets: {e}"))?;
    let envelope = encrypt_to_envelope(&kek, &plain)?;
    let path = secrets_path(astra_home);
    let tmp = path.with_extension(format!("json.tmp-{}", std::process::id()));
    std::fs::write(&tmp, envelope).map_err(|e| format!("failed to write secrets.json: {e}"))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600));
    }
    std::fs::rename(&tmp, &path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        format!("failed to replace secrets.json: {e}")
    })
}

/// 取一条密钥（解不开/不存在 = None）。
pub fn get_secret(astra_home: &Path, namespace: &str, key: &str) -> Option<String> {
    load_secrets(astra_home)
        .remove(namespace)
        .and_then(|mut ns| ns.remove(key))
        .filter(|v| !v.is_empty())
}

/// 写一条密钥（空值 = 删除该条）。
pub fn set_secret(
    astra_home: &Path,
    namespace: &str,
    key: &str,
    value: &str,
) -> Result<(), String> {
    let mut secrets = load_secrets(astra_home);
    if value.is_empty() {
        if let Some(ns) = secrets.get_mut(namespace) {
            ns.remove(key);
            if ns.is_empty() {
                secrets.remove(namespace);
            }
        }
    } else {
        secrets
            .entry(namespace.to_string())
            .or_default()
            .insert(key.to_string(), value.to_string());
    }
    store_secrets(astra_home, &secrets)
}

/// 删除一条密钥（不存在视为成功）。
pub fn delete_secret(astra_home: &Path, namespace: &str, key: &str) -> Result<(), String> {
    set_secret(astra_home, namespace, key, "")
}

/// 主密钥定位种子：老版本 KEK 在应用数据目录，新版本与 secrets.json 一起放
/// `<astra_home>`。目标缺失且源存在时复制一次（不删除源文件）——否则旧
/// `memory.key` 会变成解不开的孤儿密文。
pub fn seed_kek_from(legacy_dir: &Path, astra_home: &Path) {
    let legacy = legacy_dir.join(KEK_FILE);
    let target = astra_home.join(KEK_FILE);
    if target.exists() || !legacy.exists() {
        return;
    }
    if std::fs::create_dir_all(astra_home).is_err() {
        return;
    }
    match std::fs::copy(&legacy, &target) {
        Ok(_) => {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = std::fs::set_permissions(&target, std::fs::Permissions::from_mode(0o600));
            }
            tracing::info!(
                legacy = %legacy.display(),
                target = %target.display(),
                "seeded master KEK"
            );
        }
        Err(e) => tracing::warn!(error = %e, "failed to seed master KEK"),
    }
}

/// 把配置里的 `api_key` 引用解析成真实密钥。
///
/// 只接受 `secret:<ns>/<key>` 与 `env:<VAR>`；明文裸值返回空串（配置校验
/// 阶段已经会报错，这里绝不复活明文回退）。
pub fn resolve_key_ref(astra_home: &Path, raw: &str) -> String {
    SecretStore::new(astra_home).resolve_or_empty(raw)
}

/// 宿主共享的密钥存储句柄。
#[derive(Debug, Clone)]
pub struct SecretStore {
    home: PathBuf,
}

impl SecretStore {
    pub fn new(home: impl Into<PathBuf>) -> Self {
        Self { home: home.into() }
    }

    pub fn home(&self) -> &Path {
        &self.home
    }

    /// 确保 `.astra-kek` 存在且为 0600。
    pub fn ensure_kek(&self) -> Result<(), String> {
        machine_kek(&self.home).map(|_| ())
    }

    /// 解析 `secret:` / `env:` 引用。裸值返回 `None`（不复活明文回退）。
    pub fn resolve(&self, raw: &str) -> Option<String> {
        match ApiKeyRef::parse(raw) {
            ApiKeyRef::Secret { namespace, key } => get_secret(&self.home, &namespace, &key),
            ApiKeyRef::Env { var } => std::env::var(&var).ok().filter(|v| !v.is_empty()),
            ApiKeyRef::Literal(_) => {
                tracing::warn!(
                    "plaintext api_key is not accepted; use \"secret:<ns>/<key>\" or \"env:<VAR>\""
                );
                None
            }
        }
    }

    /// 同 [`resolve`](Self::resolve)，但失败时返回空串（宿主兼容入口）。
    pub fn resolve_or_empty(&self, raw: &str) -> String {
        self.resolve(raw).unwrap_or_default()
    }

    pub fn get(&self, namespace: &str, key: &str) -> Option<String> {
        get_secret(&self.home, namespace, key)
    }

    pub fn set(&self, namespace: &str, key: &str, value: &str) -> Result<(), String> {
        set_secret(&self.home, namespace, key, value)
    }

    pub fn delete(&self, namespace: &str, key: &str) -> Result<(), String> {
        delete_secret(&self.home, namespace, key)
    }

    pub fn seed_kek_from(&self, legacy_dir: &Path) {
        seed_kek_from(legacy_dir, &self.home);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_kek() -> [u8; 32] {
        random_bytes_32()
    }

    #[test]
    fn envelope_roundtrip() {
        let kek = test_kek();
        let plain = b"api-key-sk-123 hello".to_vec();
        let envelope = encrypt_to_envelope(&kek, &plain).unwrap();
        assert!(looks_like_envelope(&envelope));
        assert!(!envelope.contains("api-key-sk-123"));
        assert_eq!(decrypt_envelope(&kek, &envelope).unwrap(), plain);
    }

    #[test]
    fn envelope_rejects_wrong_kek_and_tampered_data() {
        let kek = test_kek();
        let envelope = encrypt_to_envelope(&kek, b"secret").unwrap();

        assert!(decrypt_envelope(&test_kek(), &envelope).is_none());

        let mut v: serde_json::Value = serde_json::from_str(&envelope).unwrap();
        v["data"] = serde_json::Value::String("AAAA".into());
        assert!(decrypt_envelope(&kek, &v.to_string()).is_none());
    }

    #[test]
    fn envelope_detected_but_plaintext_json_not() {
        assert!(looks_like_envelope(
            r#"{"v":1,"alg":"xchacha20poly1305","data":"AAAA"}"#
        ));
        assert!(!looks_like_envelope(r#"[{"id":"p1"}]"#));
        assert!(!looks_like_envelope("[]"));
    }

    #[test]
    fn kek_file_roundtrip_and_corrupt_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join(KEK_FILE);
        let kek = random_bytes_32();
        write_kek_file(&path, &kek).unwrap();
        let reread = std::fs::read(&path).unwrap();
        assert_eq!(reread, kek);

        std::fs::write(&path, b"short").unwrap();
        let bad = machine_kek_uncached(dir.path()).unwrap_err();
        assert!(bad.contains("refusing to silently rotate"), "{bad}");
    }

    #[test]
    fn machine_kek_generates_once_and_reuses() {
        let dir = tempfile::tempdir().unwrap();
        let first = machine_kek_uncached(dir.path()).unwrap();
        assert!(dir.path().join(KEK_FILE).exists());
        let second = machine_kek_uncached(dir.path()).unwrap();
        assert_eq!(first, second, "主密钥必须稳定，不能每次启动重新生成");
    }

    #[test]
    fn kek_cache_is_isolated_per_home() {
        let a = tempfile::tempdir().unwrap();
        let b = tempfile::tempdir().unwrap();
        let ka = machine_kek(a.path()).unwrap();
        let kb = machine_kek(b.path()).unwrap();
        assert_ne!(ka, kb, "不同 astra_home 必须使用不同 KEK");
    }

    #[cfg(unix)]
    #[test]
    fn kek_file_is_0600() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        machine_kek_uncached(dir.path()).unwrap();
        let mode = std::fs::metadata(dir.path().join(KEK_FILE))
            .unwrap()
            .permissions()
            .mode()
            & 0o777;
        assert_eq!(mode, 0o600);
    }

    #[test]
    fn secret_roundtrip_and_literal_rejected() {
        let dir = tempfile::tempdir().unwrap();
        let store = SecretStore::new(dir.path());
        store.set("providers", "p", "sk-live-123").unwrap();

        assert_eq!(
            store.resolve("secret:providers/p"),
            Some("sk-live-123".into())
        );
        assert_eq!(
            resolve_key_ref(dir.path(), "secret:providers/p"),
            "sk-live-123"
        );

        std::env::set_var("ASTRA_CONFIG_SECRET_TEST", "from-env");
        assert_eq!(
            store.resolve("env:ASTRA_CONFIG_SECRET_TEST"),
            Some("from-env".into())
        );
        std::env::remove_var("ASTRA_CONFIG_SECRET_TEST");

        // 明文裸值绝不回退
        assert_eq!(store.resolve("sk-plaintext"), None);
        assert_eq!(store.resolve_or_empty("sk-plaintext"), "");
    }

    #[test]
    fn seed_kek_copies_once_without_overwriting() {
        let legacy = tempfile::tempdir().unwrap();
        let home = tempfile::tempdir().unwrap();
        write_kek_file(&legacy.path().join(KEK_FILE), &[0x11u8; 32]).unwrap();

        seed_kek_from(legacy.path(), home.path());
        let copied = std::fs::read(home.path().join(KEK_FILE)).unwrap();
        assert_eq!(copied, [0x11u8; 32]);

        // 目标已存在时不再覆盖
        write_kek_file(&legacy.path().join(KEK_FILE), &[0x22u8; 32]).unwrap();
        seed_kek_from(legacy.path(), home.path());
        let kept = std::fs::read(home.path().join(KEK_FILE)).unwrap();
        assert_eq!(kept, [0x11u8; 32]);
    }
}
