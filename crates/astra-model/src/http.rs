//! HTTP 客户端构造：本地端点必须绕过系统代理。
//!
//! 本地模型（llama-server / LM Studio / Ollama 等）几乎都监听
//! `127.0.0.1` / `localhost`。`reqwest` 默认套用系统代理：macOS 读
//! SystemConfiguration 的代理设置时**不看 ExceptionList**，于是发往本机的
//! 请求也会被交给 Clash 之类的代理，代理再回 502 Bad Gateway —— 表现就是
//! 「本地模型起起来了，但对话一请求就 502」。
//!
//! 因此本机端点显式 `no_proxy()`；远端端点保持默认（企业代理场景不受影响）。

/// 端点是否指向本机（回环）地址。
///
/// 接受 `127.0.0.1`、`localhost`、`::1`、`0.0.0.0` 以及任意 `127.x.x.x`，
/// 端口 / userinfo / 路径都不参与判断。
fn is_loopback_url(url: &str) -> bool {
    let after_scheme = url.split_once("://").map_or(url, |(_, rest)| rest);
    let authority = after_scheme
        .split(['/', '?', '#'])
        .next()
        .unwrap_or_default();
    let host_port = authority.rsplit_once('@').map_or(authority, |(_, h)| h);
    let host = if let Some(rest) = host_port.strip_prefix('[') {
        // IPv6 字面量（如 [::1]:8080）
        rest.split(']').next().unwrap_or_default()
    } else {
        host_port.split(':').next().unwrap_or_default()
    };
    let host = host.trim().to_ascii_lowercase();
    host == "localhost" || host == "::1" || host == "0.0.0.0" || host.starts_with("127.")
}

/// 构造面向 `base_url` 的客户端：本机端点绕过代理，远端端点沿用默认。
pub fn client_for(base_url: &str) -> reqwest::Client {
    let mut builder = reqwest::Client::builder();
    if is_loopback_url(base_url) {
        builder = builder.no_proxy();
    }
    builder.build().unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detects_local_endpoints() {
        for url in [
            "http://127.0.0.1:8080/v1",
            "http://localhost:8080/v1/chat/completions",
            "http://127.0.0.1/v1",
            "http://[::1]:8080/v1",
            "http://0.0.0.0:8080",
            "HTTP://LOCALHOST:8080/v1",
            "http://user:pass@127.0.0.1:8080/v1",
        ] {
            assert!(is_loopback_url(url), "{url} 应识别为本机端点");
        }
    }

    #[test]
    fn keeps_remote_endpoints_on_default_proxy() {
        for url in [
            "https://api.openai.com/v1",
            "https://ark.cn-beijing.volces.com/api/coding/v3",
            "http://192.168.1.5:8080/v1",
            // 域名里含 localhost 但不是本机
            "https://localhost.example.com/v1",
            "https://api.example.com/localhost/v1",
        ] {
            assert!(!is_loopback_url(url), "{url} 不应绕过代理");
        }
    }

    #[test]
    fn client_builds_for_both_cases() {
        assert!(client_for("http://127.0.0.1:8080/v1")
            .get("http://127.0.0.1:8080/props")
            .build()
            .is_ok());
        assert!(client_for("https://api.openai.com/v1")
            .get("https://api.openai.com/v1/models")
            .build()
            .is_ok());
    }
}
