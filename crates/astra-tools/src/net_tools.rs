//! Network tools: fetch (fetch a web page and convert to Markdown) and search_web (web search).
//!
//! Security design modeled on Zed's fetch_tool, simplified for astra's host form:
//! - **SSRF protection**: every hop's URL is resolved via DNS and the IP is
//!   checked, blocking loopback / private / link-local / ULA addresses
//!   (not just the hostname string, to guard against DNS rebinding in the
//!   stable-resolution case; the "check-then-connect window" Zed mentions
//!   remains in this implementation too)
//! - **Redirects**: reqwest's auto-follow is disabled and redirects are
//!   followed manually hop by hop (limit 20); every hop re-passes the SSRF
//!   gate (aligning with Zed's "re-authorize every hop" — astra has no
//!   per-host authorization system, so a static SSRF gate + global Confirm
//!   is used instead)
//! - http/https only; response body cap 5MB; total timeout 30s
//! - search_web scrapes Bing or DuckDuckGo HTML results, or queries a SearXNG
//!   instance's JSON API (see `SearchEngine`; no API key needed);
//!   the parsers are pure functions (unit-testable offline)

use crate::manifest::{ToolCategory, ToolRisk};
use crate::tool::{AgentTool, ToolContext, ToolOutput};
use astra_error::{Error, Result};
use async_trait::async_trait;
use serde_json::{json, Value};
use std::net::IpAddr;
use std::time::Duration;
use url::Url;
// bytes_stream requires futures' StreamExt
use futures::StreamExt;

/// Redirect hop limit (mirrors Zed MAX_REDIRECTS)
const MAX_REDIRECTS: usize = 20;
/// Response body cap (bytes)
const MAX_BODY_BYTES: usize = 5 * 1024 * 1024;
/// Total timeout per request
const FETCH_TIMEOUT: Duration = Duration::from_secs(30);
/// Maximum number of search results
const SEARCH_MAX_RESULTS: usize = 8;

/// Adds `https://` when no scheme is present; keeps any existing scheme as-is
/// (non-http/https schemes are rejected later by the scheme check instead of
/// being assembled into a malformed URL)
fn normalize_url(url: &str) -> String {
    if url.contains("://") {
        url.to_string()
    } else {
        format!("https://{url}")
    }
}

/// IP blocklist for the SSRF gate: loopback / private / link-local / ULA /
/// unspecified addresses.
/// Any resolved address matching the list is rejected (more conservative than
/// requiring every address to match).
pub(crate) fn ip_is_forbidden(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v4) => {
            v4.is_loopback()
                || v4.is_private()
                || v4.is_link_local()
                || v4.is_unspecified()
                || v4.is_broadcast()
                || v4.octets()[0] == 0 // 0.0.0.0/8 "this network"
        }
        IpAddr::V6(v6) => {
            v6.is_loopback()
                || v6.is_unspecified()
                // IPv4-mapped: re-check via the embedded v4 address
                || v6.to_ipv4_mapped().is_some_and(|v4| ip_is_forbidden(IpAddr::V4(v4)))
                || (v6.segments()[0] & 0xfe00) == 0xfc00 // fc00::/7 ULA
                || (v6.segments()[0] & 0xffc0) == 0xfe80 // fe80::/10 link-local
        }
    }
}

/// Resolve the host and verify it is not in the blocklist (checked after DNS,
/// not just on the string). Returns the verified addresses so the caller can
/// pin the connection to them (closes the DNS-rebinding TOCTOU window).
async fn verify_host_allowed(parsed: &Url) -> Result<Vec<std::net::SocketAddr>> {
    let host = parsed
        .host_str()
        .ok_or_else(|| Error::tool("fetch", format!("URL has no host: {parsed}")))?;
    let port = parsed.port_or_known_default().unwrap_or(443);
    let addrs: Vec<std::net::SocketAddr> = tokio::net::lookup_host((host, port))
        .await
        .map_err(|e| Error::tool("fetch", format!("DNS resolution failed for {host}: {e}")))?
        .collect();
    if addrs.is_empty() {
        return Err(Error::tool(
            "fetch",
            format!("{host} did not resolve to any address"),
        ));
    }
    for addr in &addrs {
        if ip_is_forbidden(addr.ip()) {
            return Err(Error::tool(
                "fetch",
                format!(
                    "{host} resolved to a restricted address {} (intranet/loopback), refusing to connect",
                    addr.ip()
                ),
            ));
        }
    }
    Ok(addrs)
}

/// A single request (no redirect following). Returns the redirect target or the final text.
enum FetchStep {
    Redirect(String),
    Complete(String),
}

async fn fetch_step(url: &str) -> Result<FetchStep> {
    let normalized = normalize_url(url);
    let parsed = Url::parse(&normalized)
        .map_err(|e| Error::tool("fetch", format!("Invalid URL {normalized}: {e}")))?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return Err(Error::tool(
            "fetch",
            format!("Only http/https is supported, rejected: {normalized}"),
        ));
    }
    let addrs = verify_host_allowed(&parsed).await?;
    // Pin DNS: the connection must go to the exact addresses that passed the
    // SSRF gate, not to a second lookup (DNS rebinding TOCTOU).
    let client = pinned_client(&parsed, &addrs)?;

    let resp = client
        .get(parsed.clone())
        .send()
        .await
        .map_err(|e| Error::tool("fetch", format!("Request failed for {normalized}: {e}")))?;

    // Redirect: take Location and join into an absolute URL (the caller re-passes the gate for each hop)
    if resp.status().is_redirection() {
        let location = resp
            .headers()
            .get("location")
            .ok_or_else(|| {
                Error::tool("fetch", "redirect response is missing the Location header")
            })?
            .to_str()
            .map_err(|_| Error::tool("fetch", "Location header is not valid UTF-8"))?
            .to_string();
        let target = parsed.join(&location).map_err(|e| {
            Error::tool("fetch", format!("Invalid redirect target {location}: {e}"))
        })?;
        if !matches!(target.scheme(), "http" | "https") {
            return Err(Error::tool(
                "fetch",
                format!("Refusing to follow redirect to a non-HTTP(S) target: {target}"),
            ));
        }
        return Ok(FetchStep::Redirect(target.to_string()));
    }

    let status = resp.status();
    let content_type = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_string();
    // Size cap: check content-length first, then enforce while reading in chunks
    if let Some(len) = resp.content_length() {
        if len as usize > MAX_BODY_BYTES {
            return Err(Error::tool(
                "fetch",
                format!(
                    "Response body too large ({} MB), limit is 5 MB",
                    len / 1024 / 1024
                ),
            ));
        }
    }
    let mut body: Vec<u8> = Vec::new();
    let mut stream = resp.bytes_stream();
    while let Some(chunk) = stream.next().await {
        let chunk =
            chunk.map_err(|e| Error::tool("fetch", format!("Failed to read response: {e}")))?;
        if body.len() + chunk.len() > MAX_BODY_BYTES {
            return Err(Error::tool(
                "fetch",
                "response body exceeds the 5 MB limit, aborted",
            ));
        }
        body.extend_from_slice(&chunk);
    }
    if !status.is_success() {
        let text = String::from_utf8_lossy(&body);
        let snippet = truncate_utf8_prefix(&text, 500);
        return Err(Error::tool(
            "fetch",
            format!("HTTP {}, response snippet: {snippet}", status.as_u16()),
        ));
    }

    let text = convert_body(&body, &content_type)?;
    Ok(FetchStep::Complete(text))
}

/// Safely slice a prefix of at most `max_bytes` bytes without splitting a
/// multi-byte UTF-8 character.
pub(crate) fn truncate_utf8_prefix(s: &str, max_bytes: usize) -> &str {
    let mut end = s.len().min(max_bytes);
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

/// Convert the response body to text based on content-type (HTML → Markdown).
/// Binary / non-text MIME types (PDF, images, archives, octet-stream) are
/// rejected explicitly with their Content-Type instead of producing garbled
/// Markdown.
fn convert_body(body: &[u8], content_type: &str) -> Result<String> {
    let mime = content_type
        .split(';')
        .next()
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    if mime == "application/json" || mime.ends_with("+json") {
        let v: Value = serde_json::from_slice(body)
            .map_err(|e| Error::tool("fetch", format!("JSON parse failed: {e}")))?;
        let pretty = serde_json::to_string_pretty(&v)
            .map_err(|e| Error::tool("fetch", format!("JSON serialization failed: {e}")))?;
        return Ok(format!("```json\n{pretty}\n```"));
    }
    if mime.is_empty() || mime == "text/html" || mime == "application/xhtml+xml" {
        let html = String::from_utf8_lossy(body);
        return htmd::convert(&html)
            .map_err(|e| Error::tool("fetch", format!("HTML to Markdown conversion failed: {e}")));
    }
    if mime.starts_with("text/")
        || mime == "application/xml"
        || mime.ends_with("+xml")
        || mime == "application/javascript"
        || mime == "application/x-javascript"
    {
        return String::from_utf8(body.to_vec())
            .map_err(|_| Error::tool("fetch", "response is not valid UTF-8 text"));
    }
    Err(Error::tool(
        "fetch",
        format!(
            "unsupported binary or non-text content-type '{mime}'; fetch only supports HTML, plain text, JSON, and XML"
        ),
    ))
}

const FETCH_USER_AGENT: &str = "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36 AstraAgent/0.1";

/// Client bound to the verified addresses of one host (see `fetch_step`).
fn pinned_client(parsed: &Url, addrs: &[std::net::SocketAddr]) -> Result<reqwest::Client> {
    let host = parsed
        .host_str()
        .ok_or_else(|| Error::tool("fetch", format!("URL has no host: {parsed}")))?;
    reqwest::Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .timeout(FETCH_TIMEOUT)
        .user_agent(FETCH_USER_AGENT)
        .resolve_to_addrs(host, addrs)
        .build()
        .map_err(|e| Error::tool("fetch", format!("Failed to initialize HTTP client: {e}")))
}

pub struct FetchTool;

impl FetchTool {
    pub fn new() -> Result<Self> {
        // The HTTP client is built per request so it can be pinned to the
        // addresses that passed the SSRF gate (see `pinned_client`).
        Ok(Self)
    }
}

impl Default for FetchTool {
    fn default() -> Self {
        Self::new().expect("FetchTool::new should not fail")
    }
}

#[async_trait]
impl AgentTool for FetchTool {
    fn name(&self) -> &str {
        "fetch"
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Network
    }

    fn risk(&self) -> ToolRisk {
        ToolRisk::High
    }
    fn description(&self) -> &str {
        "Fetch a web page and return its content converted to Markdown. Use it to look up \
         web documentation or references; intranet/loopback addresses are always rejected; \
         redirects are validated hop by hop. Pass `grep` (a regex) to extract only the \
         matching lines with context from long pages"
    }
    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "url": { "type": "string", "description": "The URL to fetch (defaults to https:// when no scheme is given)" },
                "grep": { "type": "string", "description": "Optional case-insensitive regex; returns only matching lines with 2 lines of context (line-numbered) instead of the whole page. Use it to locate an API or section in long documentation pages. Very long lines (minified pages) are clipped to a window around the match; extra matches on the same line are counted in the output" }
            },
            "required": ["url"]
        })
    }
    async fn call(&self, args: Value, ctx: &ToolContext) -> Result<ToolOutput> {
        let url = args
            .get("url")
            .and_then(|v| v.as_str())
            .ok_or_else(|| Error::tool("fetch", "missing url"))?;

        let mut current = url.to_string();
        let mut redirects: usize = 0;
        let text = loop {
            if ctx.cancelled.is_cancelled() {
                return Err(Error::tool("fetch", "cancelled"));
            }
            let step = tokio::select! {
                _ = ctx.cancelled.cancelled() => {
                    return Err(Error::tool("fetch", "cancelled"));
                }
                r = fetch_step(&current) => r?,
            };
            match step {
                FetchStep::Complete(text) => break text,
                FetchStep::Redirect(target) => {
                    redirects += 1;
                    if redirects > MAX_REDIRECTS {
                        return Err(Error::tool(
                            "fetch",
                            format!("Redirect limit of {MAX_REDIRECTS} hops exceeded"),
                        ));
                    }
                    current = target;
                }
            }
        };

        if text.trim().is_empty() {
            return Err(Error::tool(
                "fetch",
                "the page has no extractable text content",
            ));
        }
        // grep mode: return only matching excerpts instead of the whole page.
        if let Some(pattern) = args.get("grep").and_then(|v| v.as_str()) {
            if !pattern.trim().is_empty() {
                let out = grep_excerpt(&text, pattern).map_err(|e| Error::tool("fetch", e))?;
                return Ok(ToolOutput::from(out));
            }
        }

        // Cap the content given to the model as well, so one page cannot blow up the context
        const FETCH_OUTPUT_CAP: usize = 40_000;
        let out = if text.chars().count() > FETCH_OUTPUT_CAP {
            let t: String = text.chars().take(FETCH_OUTPUT_CAP).collect();
            format!("{t}\n\n(Content truncated because it is too long; use a more specific page or a search engine to narrow the scope)")
        } else {
            text
        };
        Ok(ToolOutput::from(out))
    }
}

// ===== fetch grep excerpt =====

/// Max matching lines returned by grep_excerpt (context lines are extra).
const GREP_MAX_MATCHES: usize = 40;
/// Context lines shown around each match.
const GREP_CONTEXT: usize = 2;
/// Max chars rendered per output line; longer lines (minified pages often
/// collapse whole sections into one line) are windowed around the match.
const GREP_LINE_WINDOW: usize = 240;

/// Filter `text` down to lines matching `pattern` (case-insensitive regex),
/// each match padded with GREP_CONTEXT context lines. Pure function so the
/// grouping logic is unit-testable offline. Match lines are prefixed `>` and
/// context lines with a space, groups separated by `…` so the model can tell
/// excerpts apart. Errors are model-actionable (bad regex / no match), never
/// a fabricated excerpt.
pub(crate) fn grep_excerpt(text: &str, pattern: &str) -> std::result::Result<String, String> {
    let re = regex::Regex::new(&format!("(?i){pattern}"))
        .map_err(|e| format!("invalid grep regex {pattern:?}: {e}"))?;

    let lines: Vec<&str> = text.lines().collect();
    let n = lines.len();
    let is_match: Vec<bool> = lines.iter().map(|l| re.is_match(l)).collect();

    let mut match_count = 0usize;
    let mut truncated = false;
    let mut keep = vec![false; n];
    for (i, matched) in is_match.iter().enumerate() {
        if !matched {
            continue;
        }
        if match_count >= GREP_MAX_MATCHES {
            truncated = true;
            break;
        }
        match_count += 1;
        keep[i.saturating_sub(GREP_CONTEXT)..(i + GREP_CONTEXT + 1).min(n)].fill(true);
    }
    if match_count == 0 {
        return Err(format!(
            "no match for {pattern:?} on the page; drop grep to get the full content"
        ));
    }

    let width = n.to_string().len().max(3);
    let mut out = format!("grep excerpts for {pattern:?} ({match_count} matching lines):\n");
    let mut prev_kept = false;
    for i in 0..n {
        if !keep[i] {
            prev_kept = false;
            continue;
        }
        if !prev_kept && i > 0 {
            out.push_str("…\n");
        }
        let marker = if is_match[i] { "> " } else { "  " };
        let mut rendered = if lines[i].chars().count() > GREP_LINE_WINDOW {
            match re.find(lines[i]) {
                Some(m) => window_around(lines[i], m.start(), GREP_LINE_WINDOW),
                None => head_window(lines[i], GREP_LINE_WINDOW),
            }
        } else {
            lines[i].to_string()
        };
        // A single giant line can hold several matches; only the first is
        // windowed, so say so instead of silently hiding the rest.
        let hits = re.find_iter(lines[i]).count();
        if is_match[i] && hits > 1 {
            rendered.push_str(&format!(" [+{} more match(es) on this line]", hits - 1));
        }
        out.push_str(&format!(
            "{marker}L{:width$}: {rendered}\n",
            i + 1,
            width = width
        ));
        prev_kept = true;
    }
    if truncated {
        out.push_str(&format!(
            "…\n(showing the first {GREP_MAX_MATCHES} matching lines; refine the regex to narrow further)\n"
        ));
    }
    Ok(out)
}

/// Clip a long line to `width` chars centred on `start_byte`, adding
/// ellipsis markers where content was dropped. Byte offsets are snapped
/// to char boundaries.
fn window_around(line: &str, start_byte: usize, width: usize) -> String {
    let half = width / 2;
    let mut s = start_byte.saturating_sub(half);
    while s > 0 && !line.is_char_boundary(s) {
        s -= 1;
    }
    let mut e = (s + width).min(line.len());
    while e < line.len() && !line.is_char_boundary(e) {
        e += 1;
    }
    let mut out = String::new();
    if s > 0 {
        out.push('…');
    }
    out.push_str(&line[s..e]);
    if e < line.len() {
        out.push('…');
    }
    out
}

/// Head-clip a long line that has no match of its own (context line).
fn head_window(line: &str, width: usize) -> String {
    let mut e = width.min(line.len());
    while e < line.len() && !line.is_char_boundary(e) {
        e += 1;
    }
    if e < line.len() {
        format!("{}…", &line[..e])
    } else {
        line.to_string()
    }
}

// ===== search_web =====

/// A single search result (parser output; plain data for easy unit testing)
#[derive(Debug, PartialEq, Eq, Clone)]
pub struct SearchResult {
    pub title: String,
    pub url: String,
    pub snippet: String,
}

/// Strip HTML tags from a snippet and decode common entities (pure function)
pub(crate) fn strip_tags(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut in_tag = false;
    for ch in s.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => in_tag = false,
            c if !in_tag => out.push(c),
            _ => {}
        }
    }
    out.replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#x27;", "'")
        .replace("&#39;", "'")
        .replace("&nbsp;", " ")
}

/// Extract results from a DuckDuckGo HTML lite results page (pure function, for
/// offline unit tests).
/// Result links look like //duckduckgo.com/l/?uddg=<urlencode>&rut=... and the real
/// URL must be decoded; some results may also be direct http(s) links.
pub fn parse_ddg_results(html: &str) -> Vec<SearchResult> {
    use percent_encoding::percent_decode_str;

    let link_re =
        regex::Regex::new(r#"(?s)<a[^>]*class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>"#)
            .expect("built-in regex must compile");
    let snippet_re = regex::Regex::new(r#"(?s)<a[^>]*class="result__snippet"[^>]*>(.*?)</a>"#)
        .expect("built-in regex must compile");

    let snippets: Vec<String> = snippet_re
        .captures_iter(html)
        .map(|c| strip_tags(&c[1]).trim().to_string())
        .collect();

    link_re
        .captures_iter(html)
        .enumerate()
        .map(|(i, c)| {
            let raw_href = &c[1];
            let url = if let Some(idx) = raw_href.find("uddg=") {
                let enc = raw_href[idx + 5..].split('&').next().unwrap_or_default();
                percent_decode_str(enc)
                    .decode_utf8()
                    .map(|s| s.to_string())
                    .unwrap_or_else(|_| enc.to_string())
            } else if raw_href.starts_with("//") {
                format!("https:{raw_href}")
            } else {
                raw_href.to_string()
            };
            SearchResult {
                title: strip_tags(&c[2]).trim().to_string(),
                url,
                snippet: snippets.get(i).cloned().unwrap_or_default(),
            }
        })
        .collect()
}

/// Extract results from a SearXNG JSON API response (pure function, for offline unit tests).
/// Response shape: {"results": [{"title": ..., "url": ..., "content": snippet}, ...]}
pub fn parse_searx_json(json: &Value) -> Vec<SearchResult> {
    json.get("results")
        .and_then(|v| v.as_array())
        .map(|arr| {
            arr.iter()
                .filter_map(|r| {
                    let title = r.get("title")?.as_str()?.trim().to_string();
                    let url = r.get("url")?.as_str()?.trim().to_string();
                    if title.is_empty() || url.is_empty() {
                        return None;
                    }
                    Some(SearchResult {
                        title,
                        url,
                        snippet: r
                            .get("content")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .trim()
                            .to_string(),
                    })
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Decode a Bing redirect link (`bing.com/ck/a?...&u=a1<base64url>`) into the
/// real target URL; direct http(s) links (and undecodable tokens) pass through
/// unchanged.
fn decode_bing_url(raw: &str) -> String {
    let url = raw.replace("&amp;", "&");
    // find a real `u=` parameter (preceded by `?` or `&`, not mid-word)
    let token = url
        .match_indices("u=")
        .find(|(i, _)| {
            let bytes = url.as_bytes();
            *i == 0 || bytes[*i - 1] == b'&' || bytes[*i - 1] == b'?'
        })
        .map(|(i, _)| {
            let rest = &url[i + 2..];
            let end = rest.find('&').unwrap_or(rest.len());
            &rest[..end]
        });
    let Some(token) = token else {
        return url;
    };
    use base64::Engine as _;
    // `u=a1<base64url>` is Bing's current redirect form; tolerate stripped padding
    let decoded = token
        .strip_prefix("a1")
        .map(|t| t.trim_end_matches('='))
        .and_then(|t| {
            base64::engine::general_purpose::URL_SAFE_NO_PAD
                .decode(t)
                .ok()
        })
        .and_then(|bytes| String::from_utf8(bytes).ok());
    match decoded {
        Some(real) if real.starts_with("http") => real,
        _ => url,
    }
}

/// Extract results from a Bing web search page (pure function, for offline
/// unit tests). Result blocks are `<li class="b_algo">`; the title link is the
/// first `<h2><a href=...>` inside the block and the snippet is the first
/// `<p>` after it. Bing may wrap links in its redirector, which is decoded.
pub fn parse_bing_results(html: &str) -> Vec<SearchResult> {
    let block_start =
        regex::Regex::new(r#"<li class="b_algo""#).expect("built-in regex must compile");
    let title_re = regex::Regex::new(r#"(?s)<h2[^>]*>\s*<a[^>]*href="([^"]+)"[^>]*>(.*?)</a>"#)
        .expect("built-in regex must compile");
    let snippet_re =
        regex::Regex::new(r#"(?s)<p[^>]*>(.*?)</p>"#).expect("built-in regex must compile");

    // slice b_algo blocks by start positions: a non-greedy `</li>` match would
    // truncate blocks that legitimately contain nested lists
    let starts: Vec<usize> = block_start.find_iter(html).map(|m| m.start()).collect();
    let mut results = Vec::new();
    for (n, &start) in starts.iter().enumerate() {
        let end = starts.get(n + 1).copied().unwrap_or(html.len());
        let block = &html[start..end];
        let Some(title_c) = title_re.captures(block) else {
            continue;
        };
        let title = strip_tags(&title_c[2]).trim().to_string();
        if title.is_empty() {
            continue;
        }
        let snippet = snippet_re
            .captures(block)
            .map(|c| strip_tags(&c[1]).trim().to_string())
            .unwrap_or_default();
        results.push(SearchResult {
            title,
            url: decode_bing_url(&title_c[1]),
            snippet,
        });
    }
    results
}

/// Which backend `search_web` queries. Configurable because reachability
/// varies a lot by region: DuckDuckGo is unreachable in some networks without
/// a proxy, Bing is generally reachable, and a SearXNG instance can be
/// self-hosted or swapped.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum SearchEngine {
    /// Bing web results scraping (default; no API key needed)
    #[default]
    Bing,
    /// DuckDuckGo HTML lite scraping (no API key needed)
    DuckDuckGo,
    /// A SearXNG instance's JSON API; the instance must allow `format=json`
    Searxng(String),
}

impl SearchEngine {
    /// Resolve from host settings. `engine` accepts "bing" | "duckduckgo" (or
    /// "ddg") | "searxng" (or "searx"); unknown names fall back to the default
    /// (Bing). For backward compatibility, no explicit engine + a configured
    /// endpoint keeps the legacy SearXNG behavior.
    pub fn resolve(engine: Option<&str>, endpoint: Option<String>) -> Self {
        let endpoint = endpoint
            .map(|e| e.trim().trim_end_matches('/').to_string())
            .filter(|e| !e.is_empty());
        match engine.map(|e| e.trim().to_ascii_lowercase()).as_deref() {
            Some("duckduckgo" | "ddg") => Self::DuckDuckGo,
            Some("searxng" | "searx") => endpoint.map(Self::Searxng).unwrap_or_default(),
            Some("bing") => Self::Bing,
            // legacy: no engine configured but an endpoint exists => SearXNG;
            // anything unknown => default
            None if endpoint.is_some() => Self::Searxng(endpoint.unwrap()),
            _ => Self::default(),
        }
    }
}

pub struct WebSearchTool {
    client: reqwest::Client,
    /// Which search backend to query; see `SearchEngine`. Defaults to Bing
    /// (reachable in most regions), with DuckDuckGo and self-hosted SearXNG
    /// as alternatives.
    engine: SearchEngine,
}

impl WebSearchTool {
    pub fn new() -> Result<Self> {
        Self::with_engine(SearchEngine::default())
    }

    pub fn with_engine(engine: SearchEngine) -> Result<Self> {
        let client = reqwest::Client::builder()
            .timeout(Duration::from_secs(15))
            .user_agent("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/126.0 Safari/537.36")
            .build()
            .map_err(|e| Error::tool("search_web", format!("Failed to initialize HTTP client: {e}")))?;
        Ok(Self { client, engine })
    }

    /// Legacy constructor kept for compatibility: `Some(base)` selects a
    /// SearXNG instance, `None` the default engine.
    pub fn with_endpoint(endpoint: Option<String>) -> Result<Self> {
        let engine = match endpoint {
            Some(base) => SearchEngine::resolve(Some("searxng"), Some(base)),
            None => SearchEngine::default(),
        };
        Self::with_engine(engine)
    }
}

impl Default for WebSearchTool {
    fn default() -> Self {
        Self::new().expect("WebSearchTool::new should not fail")
    }
}

#[async_trait]
impl AgentTool for WebSearchTool {
    fn name(&self) -> &str {
        "search_web"
    }

    fn category(&self) -> ToolCategory {
        ToolCategory::Network
    }

    fn risk(&self) -> ToolRisk {
        ToolRisk::High
    }
    fn description(&self) -> &str {
        "Search the web with keywords and return titles, links and snippets. Use it when \
         you need real-time information or external references; after getting results you \
         can use fetch to grab a specific page"
    }
    fn parameters_schema(&self) -> Value {
        json!({
            "type": "object",
            "properties": {
                "query": { "type": "string", "description": "The search query or question" }
            },
            "required": ["query"]
        })
    }
    async fn call(&self, args: Value, ctx: &ToolContext) -> Result<ToolOutput> {
        let query = args
            .get("query")
            .and_then(|v| v.as_str())
            .ok_or_else(|| Error::tool("search_web", "missing query"))?
            .trim();
        if query.is_empty() {
            return Err(Error::tool("search_web", "query is empty"));
        }

        let encoded =
            percent_encoding::utf8_percent_encode(query, percent_encoding::NON_ALPHANUMERIC);
        let results = match &self.engine {
            SearchEngine::Bing => {
                let url = format!("https://www.bing.com/search?q={encoded}");
                self.search_html(&url, parse_bing_results, ctx).await?
            }
            SearchEngine::DuckDuckGo => {
                let url = format!("https://html.duckduckgo.com/html/?q={encoded}");
                self.search_html(&url, parse_ddg_results, ctx).await?
            }
            SearchEngine::Searxng(base) => {
                let url = format!("{base}/search?q={encoded}&format=json");
                self.search_searx(&url, ctx).await?
            }
        };
        if results.is_empty() {
            return Err(Error::tool(
                "search_web",
                "No search results found (the search engine may be rate-limiting, blocking the \
                 request, or the query may be too obscure; try again later, rephrase the query, \
                 or switch the search engine / use fetch to grab a known page directly)",
            ));
        }

        let mut out = String::new();
        for (i, r) in results.iter().take(SEARCH_MAX_RESULTS).enumerate() {
            out.push_str(&format!("{}. {}\n   {}\n", i + 1, r.title, r.url));
            if !r.snippet.is_empty() {
                out.push_str(&format!("   {}\n", r.snippet));
            }
        }
        Ok(ToolOutput::from(out))
    }
}

impl WebSearchTool {
    /// Stream a search response with the same 5 MB cap as `fetch`, so a
    /// hostile or misconfigured endpoint cannot exhaust daemon memory.
    async fn read_search_body(
        tool: &str,
        resp: reqwest::Response,
        cancelled: &tokio_util::sync::CancellationToken,
    ) -> Result<Vec<u8>> {
        if cancelled.is_cancelled() {
            return Err(Error::tool(tool, "cancelled"));
        }
        if let Some(len) = resp.content_length() {
            if len as usize > MAX_BODY_BYTES {
                return Err(Error::tool(
                    tool,
                    format!(
                        "Search response too large ({} MB), limit is 5 MB",
                        len / 1024 / 1024
                    ),
                ));
            }
        }
        let mut body: Vec<u8> = Vec::new();
        let mut stream = resp.bytes_stream();
        loop {
            let next = tokio::select! {
                _ = cancelled.cancelled() => {
                    return Err(Error::tool(tool, "cancelled"));
                }
                chunk = stream.next() => chunk,
            };
            let Some(chunk) = next else { break };
            let chunk = chunk
                .map_err(|e| Error::tool(tool, format!("Failed to read search results: {e}")))?;
            if body.len() + chunk.len() > MAX_BODY_BYTES {
                return Err(Error::tool(
                    tool,
                    "search response exceeds the 5 MB limit, aborted",
                ));
            }
            body.extend_from_slice(&chunk);
        }
        Ok(body)
    }

    /// Scrape an HTML results page (Bing / DuckDuckGo share the same flow;
    /// only the result extractor differs).
    async fn search_html(
        &self,
        url: &str,
        parse: fn(&str) -> Vec<SearchResult>,
        ctx: &ToolContext,
    ) -> Result<Vec<SearchResult>> {
        let resp = tokio::select! {
            _ = ctx.cancelled.cancelled() => {
                return Err(Error::tool("search_web", "cancelled"));
            }
            r = self.client.get(url).send() => r
                .map_err(|e| Error::tool("search_web", format!("Search request failed: {e}")))?,
        };
        if !resp.status().is_success() {
            return Err(Error::tool(
                "search_web",
                format!(
                    "Search service returned HTTP {} (possibly rate-limited; try again later)",
                    resp.status().as_u16()
                ),
            ));
        }
        let body = Self::read_search_body("search_web", resp, &ctx.cancelled).await?;
        let html = String::from_utf8_lossy(&body);
        Ok(parse(&html))
    }

    async fn search_searx(&self, url: &str, ctx: &ToolContext) -> Result<Vec<SearchResult>> {
        // The endpoint comes from host config, but still reject non-HTTP(S)
        // schemes early with a clear error.
        let parsed = Url::parse(url)
            .map_err(|e| Error::tool("search_web", format!("Invalid SearXNG endpoint URL: {e}")))?;
        if !matches!(parsed.scheme(), "http" | "https") {
            return Err(Error::tool(
                "search_web",
                format!("Only http/https SearXNG endpoints are supported, got: {url}"),
            ));
        }
        let resp = tokio::select! {
            _ = ctx.cancelled.cancelled() => {
                return Err(Error::tool("search_web", "cancelled"));
            }
            r = self.client.get(url).send() => r
                .map_err(|e| Error::tool("search_web", format!("Search request failed: {e}")))?,
        };
        if !resp.status().is_success() {
            return Err(Error::tool(
                "search_web",
                format!(
                    "Search service returned HTTP {} (check that the SearXNG instance URL is correct and JSON output is allowed)",
                    resp.status().as_u16()
                ),
            ));
        }
        let body = Self::read_search_body("search_web", resp, &ctx.cancelled).await?;
        let json: Value = serde_json::from_slice(&body).map_err(|e| {
            Error::tool(
                "search_web",
                format!("Search result is not JSON (SearXNG needs format=json enabled): {e}"),
            )
        })?;
        Ok(parse_searx_json(&json))
    }
}

/// Register the network tools (no project root needed; usable in plain chat).
/// `search` selects the search_web backend; see `SearchEngine`.
pub fn register_with_search(
    reg: crate::tool::ToolRegistry,
    search: SearchEngine,
) -> crate::tool::ToolRegistry {
    reg.register(FetchTool::new().expect("failed to construct FetchTool"))
        .register(WebSearchTool::with_engine(search).expect("failed to construct WebSearchTool"))
}

pub fn register(reg: crate::tool::ToolRegistry) -> crate::tool::ToolRegistry {
    register_with_search(reg, SearchEngine::default())
}

#[cfg(test)]
mod tests {
    use super::*;

    // ===== fetch grep_excerpt =====

    #[test]
    fn grep_excerpt_groups_matches_with_context_and_line_numbers() {
        let text = "alpha\nMATCH one\ngamma\ndelta\nepsilon\nzeta\neta\nsecond MATCH\ntheta\n";
        let out = grep_excerpt(text, "match").unwrap();
        // Case-insensitive; both matches found.
        assert!(out.contains("MATCH one"), "{out}");
        assert!(out.contains("second MATCH"), "{out}");
        // Match lines carry the `>` marker.
        assert!(out.contains("> L"), "{out}");
        // Context around each match is included (±2 lines).
        assert!(out.contains("alpha"), "{out}");
        assert!(out.contains("gamma"), "{out}");
        assert!(out.contains("zeta"), "{out}");
        assert!(out.contains("theta"), "{out}");
        // The gap between the two groups is marked, and the gap line itself
        // (epsilon) is excluded.
        assert!(out.contains("…"), "{out}");
        assert!(!out.contains("epsilon"), "{out}");
    }

    #[test]
    fn grep_excerpt_no_match_is_an_error() {
        let err = grep_excerpt("alpha\nbeta\n", "needle").unwrap_err();
        assert!(err.contains("no match"), "{err}");
        assert!(err.contains("drop grep"), "{err}");
    }

    #[test]
    fn grep_excerpt_invalid_regex_is_an_error() {
        let err = grep_excerpt("alpha\n", "([unclosed").unwrap_err();
        assert!(err.contains("invalid grep regex"), "{err}");
    }

    #[test]
    fn grep_excerpt_caps_match_count() {
        let text: String = (0..100).map(|i| format!("line {i} target\n")).collect();
        let out = grep_excerpt(&text, "target").unwrap();
        assert!(out.contains("40 matching lines"), "{out}");
        assert!(out.contains("showing the first 40"), "{out}");
    }

    #[test]
    fn grep_alternation_returns_all_branch_matches() {
        let text = "uses manualChunks here\nfiller line\nand chunkSizeWarningLimit note\n";
        let out = grep_excerpt(text, "manualChunks|chunkSizeWarningLimit").unwrap();
        // Both alternation branches are matched — never just the first.
        assert!(out.contains("2 matching lines"), "{out}");
        assert!(out.contains("manualChunks"), "{out}");
        assert!(out.contains("chunkSizeWarningLimit"), "{out}");
    }

    #[test]
    fn grep_long_lines_are_windowed_around_match() {
        let giant = format!("{}NEEDLE{}", "x".repeat(600), "y".repeat(600));
        let text = format!("{giant}\nshort NEEDLE line\n");
        let out = grep_excerpt(&text, "needle").unwrap();
        assert!(out.contains("NEEDLE"), "{out}");
        // The giant line is clipped, not returned whole.
        assert!(out.len() < 1_500, "output too long: {}", out.len());
        assert!(out.contains('…'), "{out}");
    }

    #[test]
    fn grep_reports_extra_matches_on_one_line() {
        let text = "NEEDLE one NEEDLE two NEEDLE three\n";
        let out = grep_excerpt(text, "needle").unwrap();
        assert!(out.contains("[+2 more match(es) on this line]"), "{out}");
    }

    // ===== SSRF gate =====

    #[test]
    fn forbidden_ips_cover_local_ranges() {
        for ip in [
            "127.0.0.1",
            "127.8.8.8",
            "10.1.2.3",
            "172.16.0.1",
            "172.31.255.255",
            "192.168.1.1",
            "169.254.1.1",
            "0.0.0.0",
            "::1",
            "fe80::1",
            "fc00::1",
            "fd12:3456::1",
            "::ffff:127.0.0.1",
            "::ffff:192.168.0.1",
        ] {
            let ip: IpAddr = ip.parse().unwrap();
            assert!(ip_is_forbidden(ip), "should be blocked: {ip}");
        }
    }

    #[test]
    fn public_ips_allowed() {
        for ip in ["8.8.8.8", "1.1.1.1", "172.32.0.1", "2606:4700::1111"] {
            let ip: IpAddr = ip.parse().unwrap();
            assert!(!ip_is_forbidden(ip), "should not be blocked: {ip}");
        }
    }

    // ===== normalize_url =====

    #[test]
    fn normalize_adds_https_default() {
        assert_eq!(normalize_url("example.com"), "https://example.com");
        assert_eq!(normalize_url("http://a.b"), "http://a.b");
        assert_eq!(normalize_url("https://a.b"), "https://a.b");
        // Other existing schemes are kept as-is and rejected by the scheme check
        assert_eq!(normalize_url("ftp://a.b/f"), "ftp://a.b/f");
    }

    // ===== DDG result parsing =====

    #[test]
    fn parse_ddg_extracts_title_url_snippet_and_decodes_uddg() {
        let html = r##"
        <div class="result">
          <a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Frust-lang.org%2Flearn&rut=abc">&amp;Rust 官方<b>教程</b></a>
          <a class="result__snippet" href="#">学习 <strong>Rust</strong> 的入门资料</a>
        </div>
        <div class="result">
          <a rel="nofollow" class="result__a" href="https://doc.rust-lang.org/book/">The Book</a>
          <a class="result__snippet" href="#">Rust &amp; 编程指南</a>
        </div>"##;
        let results = parse_ddg_results(html);
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].url, "https://rust-lang.org/learn");
        assert_eq!(results[0].title, "&Rust 官方教程");
        assert_eq!(results[0].snippet, "学习 Rust 的入门资料");
        assert_eq!(results[1].url, "https://doc.rust-lang.org/book/");
        assert_eq!(results[1].snippet, "Rust & 编程指南");
    }

    #[test]
    fn parse_ddg_empty_html_yields_no_results() {
        assert!(parse_ddg_results("<html><body>无结果</body></html>").is_empty());
        assert!(parse_ddg_results("").is_empty());
    }

    #[test]
    fn parse_searx_extracts_title_url_content() {
        let json: Value = serde_json::from_str(
            r##"{"results": [
                {"title": "Rust", "url": "https://rust-lang.org", "content": "官方站点 & 文档"},
                {"title": "", "url": "https://empty-title.example"},
                {"url": "https://no-title.example"}
            ]}"##,
        )
        .unwrap();
        let r = parse_searx_json(&json);
        assert_eq!(r.len(), 1);
        assert_eq!(r[0].title, "Rust");
        assert_eq!(r[0].url, "https://rust-lang.org");
        assert_eq!(r[0].snippet, "官方站点 & 文档");
        // missing "results" field → empty
        assert!(parse_searx_json(&serde_json::json!({})).is_empty());
    }

    // ===== Bing result parsing =====

    #[test]
    fn parse_bing_extracts_title_url_snippet_and_decodes_redirect() {
        let html = r##"
        <li class="b_algo" data-bm="1">
          <h2><a href="https://www.rust-lang.org/" h="ID=SERP,5171.1">Rust Programming Language</a></h2>
          <div class="b_caption">
            <p class="b_lineclamp b_lineclamp3">A language empowering everyone &amp; to build reliable software.</p>
          </div>
        </li>
        <li class="b_algo" data-bm="2">
          <h2><a href="https://www.bing.com/ck/a?!&amp;p=abc&amp;u=a1aHR0cHM6Ly9leGFtcGxlLm9yZy9kb2M&amp;ntb=1" h="ID=SERP,5172.1">Example Docs</a></h2>
          <p>Snippet &amp; more</p>
          <ul><li>nested item keeps the block intact</li></ul>
        </li>
        "##;
        let results = parse_bing_results(html);
        assert_eq!(results.len(), 2);
        assert_eq!(results[0].title, "Rust Programming Language");
        assert_eq!(results[0].url, "https://www.rust-lang.org/");
        assert_eq!(
            results[0].snippet,
            "A language empowering everyone & to build reliable software."
        );
        // bing.com/ck/a redirect with u=a1<base64url> is decoded to the real URL
        assert_eq!(results[1].url, "https://example.org/doc");
        assert_eq!(results[1].title, "Example Docs");
        assert_eq!(results[1].snippet, "Snippet & more");
    }

    #[test]
    fn parse_bing_empty_html_yields_no_results() {
        assert!(parse_bing_results("<html><body>无结果</body></html>").is_empty());
        assert!(parse_bing_results("").is_empty());
    }

    // ===== SearchEngine resolution =====

    #[test]
    fn search_engine_resolution_matches_settings_semantics() {
        // default (new semantics): Bing
        assert_eq!(SearchEngine::resolve(None, None), SearchEngine::Bing);
        assert_eq!(
            SearchEngine::resolve(Some("bing"), None),
            SearchEngine::Bing
        );
        assert_eq!(
            SearchEngine::resolve(Some("DUCKDUCKGO"), None),
            SearchEngine::DuckDuckGo
        );
        assert_eq!(
            SearchEngine::resolve(Some("searxng"), Some("https://searx.example.org/".into())),
            SearchEngine::Searxng("https://searx.example.org".into())
        );
        // legacy: no engine configured but an endpoint exists => SearXNG
        assert_eq!(
            SearchEngine::resolve(None, Some("https://searx.example.org".into())),
            SearchEngine::Searxng("https://searx.example.org".into())
        );
        // searxng selected without an endpoint => falls back to the default
        assert_eq!(
            SearchEngine::resolve(Some("searxng"), None),
            SearchEngine::Bing
        );
        // unknown engine name => default
        assert_eq!(
            SearchEngine::resolve(Some("baidu"), None),
            SearchEngine::Bing
        );
    }

    // ===== convert_body =====

    #[test]
    fn json_body_pretty_printed_in_code_block() {
        let out = convert_body(br#"{"a":1}"#, "application/json; charset=utf-8").unwrap();
        assert!(out.starts_with("```json"));
        assert!(out.contains("\"a\": 1"));
    }

    #[test]
    fn plaintext_body_passes_through() {
        let out = convert_body(b"hello\nworld", "text/plain; charset=utf-8").unwrap();
        assert_eq!(out, "hello\nworld");
    }

    #[test]
    fn html_body_converted_to_markdown() {
        let out = convert_body(
            b"<html><body><h1>Title</h1><p>para</p></body></html>",
            "text/html",
        )
        .unwrap();
        assert!(out.contains("Title"), "actual: {out}");
        assert!(out.contains("para"));
    }

    #[test]
    fn binary_content_types_are_rejected_with_mime() {
        for ct in [
            "application/pdf",
            "image/png",
            "application/octet-stream; charset=binary",
        ] {
            let err = convert_body(b"%PDF-1.7", ct).unwrap_err().to_string();
            assert!(err.contains("unsupported binary"), "got: {err}");
            assert!(err.contains(ct.split(';').next().unwrap()), "got: {err}");
        }
    }

    // ===== Tool argument validation (no real requests made) =====

    fn ctx() -> ToolContext {
        ToolContext {
            project_root: None,
            bridge: std::sync::Arc::new(astra_permission::AutoBridge(
                astra_permission::Decision::Allow,
            )),
            cancelled: tokio_util::sync::CancellationToken::new(),

            deadline: None,
            run_id: None,
            tool_call_id: None,
        }
    }

    #[tokio::test]
    async fn search_requires_query() {
        let tool = WebSearchTool::new().unwrap();
        let err = tool.call(json!({}), &ctx()).await.unwrap_err();
        assert!(err.to_string().contains("query"));

        let err = tool.call(json!({"query": "  "}), &ctx()).await.unwrap_err();
        assert!(err.to_string().contains("query"));
    }

    #[tokio::test]
    async fn fetch_requires_url() {
        let tool = FetchTool::new().unwrap();
        let err = tool.call(json!({}), &ctx()).await.unwrap_err();
        assert!(err.to_string().contains("url"));
    }

    #[tokio::test]
    async fn fetch_rejects_private_address_even_by_name() {
        // Domain that stably resolves to loopback via DNS (localhost) → blocked by the SSRF gate
        let tool = FetchTool::new().unwrap();
        let err = tool
            .call(json!({"url": "http://localhost:9/x"}), &ctx())
            .await
            .unwrap_err();
        assert!(err.to_string().contains("restricted") || err.to_string().contains("DNS"));
    }

    #[test]
    fn truncate_utf8_prefix_never_panics_mid_char() {
        // 200 Chinese chars = 600 bytes; byte 500 lands inside a 3-byte char.
        let text = "错".repeat(200);
        let snippet = truncate_utf8_prefix(&text, 500);
        assert!(snippet.len() <= 500);
        assert_eq!(snippet.len(), 498);
        assert!(snippet.chars().all(|c| c == '错'));
        assert_eq!(truncate_utf8_prefix("ascii", 500), "ascii");
    }

    #[tokio::test]
    async fn fetch_rejects_non_http_scheme_before_dns() {
        let tool = FetchTool::new().unwrap();
        // ftp cannot be normalized to https (it has a scheme); the URL is valid but the scheme is rejected
        let err = tool
            .call(json!({"url": "ftp://example.com/file"}), &ctx())
            .await
            .unwrap_err();
        assert!(err.to_string().contains("Only http/https is supported"));
    }
}
