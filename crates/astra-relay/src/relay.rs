//! Relay transport client.
//!
//! The desktop host and the headless cloud daemon both connect **out** to a
//! public relay (NAT traversal): `REGISTER` reserves a stable data port, then
//! a pool of `PIPE` connections carries phone traffic 1:1 to a local bridge
//! port. The relay parses nothing but the control lines.
//!
//! This module is transport only: no Tauri, no HTTP server, no application
//! state. Hosts own the bridge port and the persisted configuration.
//!
//! Port stability: the relay derives the data port from the token hash, so a
//! reconnect keeps the same URL / QR code / device key.

use std::fmt;
use std::sync::atomic::{AtomicUsize as StdAtomicUsize, Ordering};
use std::sync::{Arc, Mutex as StdMutex, OnceLock};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use tokio::io::{copy_bidirectional, AsyncRead, AsyncReadExt, AsyncWrite, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::watch;
use tokio_rustls::rustls::pki_types::ServerName;
use tokio_rustls::{rustls, TlsConnector};

/// Idle pipe pool target (browsers open ~6 HTTP/1.1 connections plus one WS).
pub const POOL_TARGET: usize = 12;
/// Consecutive failed pipes that mark the channel dead (relay released it but
/// the registration socket is half-open and its read never returns).
const MAX_CONSEC_PIPE_FAIL: usize = 8;
const REGISTER_TIMEOUT: Duration = Duration::from_secs(6);
const PIPE_READY_TIMEOUT: Duration = Duration::from_secs(6);
/// The relay reclaims a channel without traffic for 90s; keep well below it.
const HEARTBEAT_INTERVAL: Duration = Duration::from_secs(25);
/// How long `RelayClient::start` waits for the first successful registration.
const FIRST_REGISTER_WAIT: Duration = Duration::from_secs(12);

/// Connection parameters. The token is a secret: `Debug` redacts it.
#[derive(Clone)]
pub struct RelayEndpoint {
    pub host: String,
    pub control_port: u16,
    pub token: String,
    pub tls: bool,
}

impl RelayEndpoint {
    pub fn new(
        host: impl Into<String>,
        control_port: u16,
        token: impl Into<String>,
        tls: bool,
    ) -> Self {
        Self {
            host: host.into(),
            control_port,
            token: token.into(),
            tls,
        }
    }

    /// Same validation the relay server applies, so a bad endpoint fails fast
    /// instead of waiting out the registration timeout.
    pub fn validate(&self) -> Result<(), String> {
        if self.host.trim().is_empty() {
            return Err("relay host is empty".into());
        }
        if self.token.trim().is_empty() {
            return Err("relay token is empty".into());
        }
        if self.token.len() < 32 {
            return Err(format!(
                "relay token too short ({} < 32 chars); generate it with `openssl rand -hex 24`",
                self.token.len()
            ));
        }
        if self.tls && self.host.parse::<std::net::IpAddr>().is_ok() {
            return Err("TLS requires a domain name, not an IP address".into());
        }
        Ok(())
    }

    fn normalized_host(&self) -> String {
        self.host.trim().trim_end_matches('/').trim().to_string()
    }
}

impl fmt::Debug for RelayEndpoint {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RelayEndpoint")
            .field("host", &self.host)
            .field("control_port", &self.control_port)
            .field("tls", &self.tls)
            .field("token_len", &self.token.len())
            .finish_non_exhaustive()
    }
}

/// Public relay entry published to phones (QR / `hello`).
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RelayEntry {
    pub host: String,
    pub control_port: u16,
    pub data_port: u16,
    /// The server terminates TLS: entry URLs use `https://`.
    pub tls: bool,
}

/// A running relay client: keeps re-registering and refilling pipes until
/// [`RelayClient::shutdown`] (or drop) signals it.
pub struct RelayClient {
    entry: RelayEntry,
    shutdown: Option<watch::Sender<bool>>,
    join: Option<tokio::task::JoinHandle<()>>,
}

impl RelayClient {
    /// Register, wait for the first data port, then keep maintaining the
    /// channel in the background. Fails when no registration arrives within
    /// the startup window (bad token / blocked port / unreachable host).
    pub async fn start(endpoint: RelayEndpoint, bridge_port: u16) -> Result<Self, String> {
        endpoint.validate()?;
        let host = endpoint.normalized_host();
        if host.is_empty() {
            return Err("relay host is empty".into());
        }
        let token = endpoint.token.trim().to_string();

        let (shutdown_tx, shutdown_rx) = watch::channel(false);
        let port_slot = Arc::new(StdMutex::new(None::<u16>));
        let join = tokio::spawn(maintain(
            host.clone(),
            endpoint.control_port,
            token,
            bridge_port,
            endpoint.tls,
            Arc::clone(&port_slot),
            shutdown_rx,
        ));

        let deadline = tokio::time::Instant::now() + FIRST_REGISTER_WAIT;
        let mut data_port = None;
        while tokio::time::Instant::now() < deadline {
            if let Some(port) = port_slot.lock().map(|slot| *slot).unwrap_or(None) {
                data_port = Some(port);
                break;
            }
            tokio::time::sleep(Duration::from_millis(150)).await;
        }

        let Some(data_port) = data_port else {
            let _ = shutdown_tx.send(true);
            let _ = tokio::time::timeout(Duration::from_secs(2), join).await;
            return Err(format!(
                "relay registration failed: {}:{} did not answer or rejected the token",
                host, endpoint.control_port
            ));
        };

        let entry = RelayEntry {
            host,
            control_port: endpoint.control_port,
            data_port,
            tls: endpoint.tls,
        };
        tracing::info!(
            host = %entry.host,
            control_port = entry.control_port,
            data_port = entry.data_port,
            tls = entry.tls,
            "relay channel established"
        );
        Ok(Self {
            entry,
            shutdown: Some(shutdown_tx),
            join: Some(join),
        })
    }

    pub fn entry(&self) -> &RelayEntry {
        &self.entry
    }

    /// Stop maintaining the channel and wait (bounded) for the task to exit.
    pub async fn shutdown(mut self) {
        self.stop_inner().await;
    }

    async fn stop_inner(&mut self) {
        if let Some(tx) = self.shutdown.take() {
            let _ = tx.send(true);
        }
        if let Some(join) = self.join.take() {
            let _ = tokio::time::timeout(Duration::from_secs(3), join).await;
        }
    }
}

impl Drop for RelayClient {
    fn drop(&mut self) {
        // Best effort: the task observes the signal and exits shortly after.
        if let Some(tx) = self.shutdown.take() {
            let _ = tx.send(true);
        }
    }
}

/// relay control connection: plain TCP, or TLS when the server terminates TLS
/// (stunnel). The REGISTER/PIPE protocol is identical on both.
///
/// Public because [`register`] returns it: the caller must keep it alive (and
/// drop it) to hold or release the channel.
pub enum RelayConn {
    Plain(TcpStream),
    Tls(Box<tokio_rustls::client::TlsStream<TcpStream>>),
}

impl AsyncRead for RelayConn {
    fn poll_read(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
        buf: &mut tokio::io::ReadBuf<'_>,
    ) -> std::task::Poll<std::io::Result<()>> {
        match &mut *self {
            RelayConn::Plain(stream) => std::pin::Pin::new(stream).poll_read(cx, buf),
            RelayConn::Tls(stream) => std::pin::Pin::new(stream.as_mut()).poll_read(cx, buf),
        }
    }
}

impl AsyncWrite for RelayConn {
    fn poll_write(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
        buf: &[u8],
    ) -> std::task::Poll<std::io::Result<usize>> {
        match &mut *self {
            RelayConn::Plain(stream) => std::pin::Pin::new(stream).poll_write(cx, buf),
            RelayConn::Tls(stream) => std::pin::Pin::new(stream.as_mut()).poll_write(cx, buf),
        }
    }

    fn poll_flush(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<std::io::Result<()>> {
        match &mut *self {
            RelayConn::Plain(stream) => std::pin::Pin::new(stream).poll_flush(cx),
            RelayConn::Tls(stream) => std::pin::Pin::new(stream.as_mut()).poll_flush(cx),
        }
    }

    fn poll_shutdown(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<std::io::Result<()>> {
        match &mut *self {
            RelayConn::Plain(stream) => std::pin::Pin::new(stream).poll_shutdown(cx),
            RelayConn::Tls(stream) => std::pin::Pin::new(stream.as_mut()).poll_shutdown(cx),
        }
    }
}

/// Process-wide TLS connector (Mozilla roots via `webpki-roots`; the relay
/// presents a regular Let's Encrypt certificate).
fn tls_connector() -> TlsConnector {
    static CONNECTOR: OnceLock<TlsConnector> = OnceLock::new();
    CONNECTOR
        .get_or_init(|| {
            let mut roots = rustls::RootCertStore::empty();
            roots.extend(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
            let config = rustls::ClientConfig::builder()
                .with_root_certificates(roots)
                .with_no_client_auth();
            TlsConnector::from(Arc::new(config))
        })
        .clone()
}

/// Connect to the relay (plain or TLS). `host` must be a domain for TLS
/// certificate verification. TCP keepalive is enabled: the registration
/// socket is long-lived and idle, so silent path drops must surface early.
async fn connect_relay(host: &str, port: u16, tls: bool) -> Result<RelayConn, String> {
    let tcp = TcpStream::connect((host, port))
        .await
        .map_err(|error| format!("relay {host}:{port} connect failed: {error}"))?;
    let keepalive = socket2::TcpKeepalive::new()
        .with_time(Duration::from_secs(30))
        .with_interval(Duration::from_secs(10));
    let _ = socket2::SockRef::from(&tcp).set_tcp_keepalive(&keepalive);
    if !tls {
        return Ok(RelayConn::Plain(tcp));
    }
    let server_name = ServerName::try_from(host.to_string())
        .map_err(|_| format!("TLS requires a domain name; {host} is not one"))?;
    tls_connector()
        .connect(server_name, tcp)
        .await
        .map(|stream| RelayConn::Tls(Box::new(stream)))
        .map_err(|error| format!("relay {host}:{port} TLS handshake failed: {error}"))
}

/// Read one control line byte by byte (the relay hands the socket over as a
/// raw pipe after the first line, so nothing may be buffered past it).
pub async fn read_first_line(stream: &mut (impl AsyncRead + Unpin)) -> Option<String> {
    let mut buf = Vec::new();
    let mut byte = [0u8; 1];
    loop {
        match stream.read(&mut byte).await {
            Ok(0) | Err(_) => return None,
            Ok(_) => {
                if byte[0] == b'\n' {
                    break;
                }
                buf.push(byte[0]);
                if buf.len() > 256 {
                    return None;
                }
            }
        }
    }
    Some(String::from_utf8_lossy(&buf).trim().to_string())
}

/// Open the control connection and send `REGISTER`. The returned connection
/// keeps the channel alive: dropping it releases the channel on the relay.
pub async fn register(
    host: &str,
    control_port: u16,
    token: &str,
    tls: bool,
) -> Result<(RelayConn, u16), String> {
    let mut stream = connect_relay(host, control_port, tls).await?;
    stream
        .write_all(format!("REGISTER {token}\n").as_bytes())
        .await
        .map_err(|error| format!("REGISTER send failed: {error}"))?;
    let line = tokio::time::timeout(REGISTER_TIMEOUT, read_first_line(&mut stream))
        .await
        .map_err(|_| "REGISTER response timed out".to_string())?
        .ok_or("relay closed early (bad token or blocked port?)")?;
    let line = line.trim_end_matches('\r').to_string();
    let port = line
        .strip_prefix("PORT ")
        .and_then(|port| port.trim().parse::<u16>().ok())
        .ok_or_else(|| format!("relay rejected registration: {line}"))?;
    Ok((stream, port))
}

#[allow(clippy::too_many_arguments)]
async fn pipe_task(
    host: String,
    control_port: u16,
    token: String,
    data_port: u16,
    bridge_port: u16,
    tls: bool,
    alive: Arc<StdMutex<usize>>,
    consecutive_failures: Arc<StdAtomicUsize>,
) {
    // Counted from spawn time (in flight or established): the pool loop tops
    // up against this total, so a stalled pipe can never trigger a spawn storm.
    if let Ok(mut n) = alive.lock() {
        *n += 1;
    }
    let result: Result<(), String> = async {
        let mut control = connect_relay(&host, control_port, tls).await?;
        control
            .write_all(format!("PIPE {token} {data_port}\n").as_bytes())
            .await
            .map_err(|error| format!("PIPE send failed: {error}"))?;
        let line = tokio::time::timeout(PIPE_READY_TIMEOUT, read_first_line(&mut control))
            .await
            .map_err(|_| "PIPE response timed out".to_string())?
            .ok_or("relay closed early during PIPE")?;
        if line != "OK" {
            return Err(format!("PIPE rejected: {line}"));
        }
        let mut bridge = TcpStream::connect(("127.0.0.1", bridge_port))
            .await
            .map_err(|error| format!("local bridge connect failed: {error}"))?;
        copy_bidirectional(&mut control, &mut bridge)
            .await
            .map_err(|error| format!("pipe copy interrupted: {error}"))?;
        Ok(())
    }
    .await;

    match result {
        // Normal teardown (channel released) — debug, not warn.
        Err(error) => {
            tracing::debug!(%error, "relay pipe closed");
            consecutive_failures.fetch_add(1, Ordering::Relaxed);
        }
        Ok(()) => consecutive_failures.store(0, Ordering::Relaxed),
    }
    if let Ok(mut n) = alive.lock() {
        *n = n.saturating_sub(1);
    }
}

/// Keep the channel alive while the registration socket is open: refill pipes,
/// send the keepalive, and return when the channel must be re-registered.
#[allow(clippy::too_many_arguments)]
async fn pool_loop(
    mut registration: RelayConn,
    host: String,
    control_port: u16,
    token: String,
    data_port: u16,
    bridge_port: u16,
    tls: bool,
    mut shutdown: watch::Receiver<bool>,
) {
    let alive = Arc::new(StdMutex::new(0usize));
    let consecutive_failures = Arc::new(StdAtomicUsize::new(0));
    let mut refill = tokio::time::interval(Duration::from_millis(400));
    // Well below the relay's 90s idle reclamation.
    let mut heartbeat = tokio::time::interval(HEARTBEAT_INTERVAL);
    heartbeat.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Delay);
    let mut buf = [0u8; 256];

    loop {
        tokio::select! {
            _ = shutdown.changed() => {
                if *shutdown.borrow_and_update() {
                    return;
                }
            }
            result = registration.read(&mut buf) => {
                // EOF/error: the relay released the channel (including idle
                // reclamation). PONG bytes are ignored here.
                match result {
                    Ok(0) | Err(_) => {
                        tracing::warn!(
                            host = %host,
                            control_port,
                            "relay channel dropped; re-registering"
                        );
                        return;
                    }
                    Ok(_) => {}
                }
            }
            _ = heartbeat.tick() => {
                if let Err(error) = registration.write_all(b"PING\n").await {
                    tracing::warn!(%error, "relay heartbeat failed; re-registering");
                    return;
                }
            }
            _ = refill.tick() => {
                if consecutive_failures.load(Ordering::Relaxed) >= MAX_CONSEC_PIPE_FAIL {
                    tracing::warn!(
                        "relay pipes keep failing; treating the channel as dead"
                    );
                    return;
                }
                let current = alive.lock().map(|n| *n).unwrap_or(POOL_TARGET);
                for _ in current..POOL_TARGET {
                    tokio::spawn(pipe_task(
                        host.clone(),
                        control_port,
                        token.clone(),
                        data_port,
                        bridge_port,
                        tls,
                        Arc::clone(&alive),
                        Arc::clone(&consecutive_failures),
                    ));
                }
            }
        }
    }
}

/// Register → pool → reconnect with exponential backoff until shutdown.
/// Each successful registration publishes its data port into `port_slot`.
#[allow(clippy::too_many_arguments)]
pub async fn maintain(
    host: String,
    control_port: u16,
    token: String,
    bridge_port: u16,
    tls: bool,
    port_slot: Arc<StdMutex<Option<u16>>>,
    mut shutdown: watch::Receiver<bool>,
) {
    let mut backoff_secs = 1u64;
    loop {
        match tokio::time::timeout(REGISTER_TIMEOUT, register(&host, control_port, &token, tls))
            .await
        {
            Ok(Ok((registration, data_port))) => {
                backoff_secs = 1;
                if let Ok(mut slot) = port_slot.lock() {
                    *slot = Some(data_port);
                }
                tracing::info!(
                    host = %host,
                    control_port,
                    data_port,
                    tls,
                    "relay channel registered"
                );
                pool_loop(
                    registration,
                    host.clone(),
                    control_port,
                    token.clone(),
                    data_port,
                    bridge_port,
                    tls,
                    shutdown.clone(),
                )
                .await;
                if *shutdown.borrow() {
                    return;
                }
                if let Ok(mut slot) = port_slot.lock() {
                    *slot = None;
                }
            }
            Ok(Err(error)) => tracing::warn!(%error, "relay registration failed"),
            Err(_) => tracing::warn!(
                host = %host,
                control_port,
                "relay registration timed out (check the port and token)"
            ),
        }
        // Exponential backoff 1 → 30s, interruptible by shutdown.
        tokio::select! {
            _ = shutdown.wait_for(|value| *value) => return,
            _ = tokio::time::sleep(Duration::from_secs(backoff_secs)) => {
                backoff_secs = (backoff_secs * 2).min(30);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::net::TcpListener;

    /// Fake relay: `REGISTER` → `PORT`; `PIPE` → `OK` then 1:1 copies with one
    /// phone connection accepted on the data port.
    async fn spawn_fake_relay(token: &'static str) -> (u16, u16) {
        let control = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let data = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let data_port = data.local_addr().unwrap().port();
        let control_port = control.local_addr().unwrap().port();
        let token = token.to_string();
        let data = Arc::new(data);
        tokio::spawn(async move {
            loop {
                let Ok((mut socket, _)) = control.accept().await else {
                    break;
                };
                let token = token.clone();
                let data = Arc::clone(&data);
                tokio::spawn(async move {
                    let line = read_first_line(&mut socket).await.unwrap_or_default();
                    match line.split_whitespace().collect::<Vec<_>>().as_slice() {
                        ["REGISTER", got] if got == &token => {
                            let _ = socket
                                .write_all(format!("PORT {data_port}\n").as_bytes())
                                .await;
                            let mut buf = [0u8; 64];
                            loop {
                                match socket.read(&mut buf).await {
                                    Ok(0) | Err(_) => break,
                                    Ok(_) => {}
                                }
                            }
                        }
                        ["PIPE", got, port]
                            if got == &token && port.parse::<u16>() == Ok(data_port) =>
                        {
                            let _ = socket.write_all(b"OK\n").await;
                            if let Ok((phone, _)) = data.accept().await {
                                let (mut a, mut b) = (socket, phone);
                                let _ = copy_bidirectional(&mut a, &mut b).await;
                            }
                        }
                        _ => {}
                    }
                });
            }
        });
        (control_port, data_port)
    }

    async fn spawn_echo() -> u16 {
        let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let port = listener.local_addr().unwrap().port();
        tokio::spawn(async move {
            loop {
                let Ok((socket, _)) = listener.accept().await else {
                    break;
                };
                tokio::spawn(async move {
                    let (mut read, mut write) = tokio::io::split(socket);
                    let _ = tokio::io::copy(&mut read, &mut write).await;
                });
            }
        });
        port
    }

    /// Registration succeeds but every PIPE is rejected (channel released but
    /// the registration socket is half-open). Counts registrations and pipes.
    async fn spawn_rejecting_relay(
        token: &'static str,
    ) -> (u16, Arc<StdAtomicUsize>, Arc<StdAtomicUsize>) {
        let control = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let control_port = control.local_addr().unwrap().port();
        let token = token.to_string();
        let data_port = 21004u16;
        let registrations = Arc::new(StdAtomicUsize::new(0));
        let pipes = Arc::new(StdAtomicUsize::new(0));
        let regs = Arc::clone(&registrations);
        let counted_pipes = Arc::clone(&pipes);
        tokio::spawn(async move {
            loop {
                let Ok((mut socket, _)) = control.accept().await else {
                    break;
                };
                let token = token.clone();
                let regs = Arc::clone(&regs);
                let pipes = Arc::clone(&counted_pipes);
                tokio::spawn(async move {
                    let line = read_first_line(&mut socket).await.unwrap_or_default();
                    match line.split_whitespace().collect::<Vec<_>>().as_slice() {
                        ["REGISTER", got] if got == &token => {
                            regs.fetch_add(1, Ordering::Relaxed);
                            let _ = socket
                                .write_all(format!("PORT {data_port}\n").as_bytes())
                                .await;
                            let mut buf = [0u8; 64];
                            loop {
                                match socket.read(&mut buf).await {
                                    Ok(0) | Err(_) => break,
                                    Ok(_) => {}
                                }
                            }
                        }
                        ["PIPE", got, _] if got == &token => {
                            pipes.fetch_add(1, Ordering::Relaxed);
                            let _ = socket.write_all(b"ERR nope\n").await;
                        }
                        _ => {}
                    }
                });
            }
        });
        (control_port, registrations, pipes)
    }

    async fn wait_slot(slot: &StdMutex<Option<u16>>) -> u16 {
        for _ in 0..200 {
            if let Some(port) = slot
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .as_ref()
                .copied()
            {
                return port;
            }
            tokio::time::sleep(Duration::from_millis(25)).await;
        }
        panic!("maintain did not register in time");
    }

    #[tokio::test]
    async fn register_parses_port_reply() {
        let (control_port, _) = spawn_fake_relay("tk1").await;
        let (_registration, data_port) = register("127.0.0.1", control_port, "tk1", false)
            .await
            .unwrap();
        assert!(data_port > 0);
        assert!(register("127.0.0.1", control_port, "wrong", false)
            .await
            .is_err());
    }

    #[tokio::test]
    async fn maintain_pipe_roundtrip_then_shutdown() {
        let (control_port, _) = spawn_fake_relay("tk2").await;
        let echo_port = spawn_echo().await;
        let slot = Arc::new(StdMutex::new(None));
        let (tx, rx) = watch::channel(false);
        let join = tokio::spawn(maintain(
            "127.0.0.1".to_string(),
            control_port,
            "tk2".to_string(),
            echo_port,
            false,
            Arc::clone(&slot),
            rx,
        ));
        let data_port = wait_slot(&slot).await;

        let mut phone = TcpStream::connect(("127.0.0.1", data_port)).await.unwrap();
        phone.write_all(b"ping").await.unwrap();
        let mut buf = [0u8; 4];
        tokio::time::timeout(Duration::from_secs(5), phone.read_exact(&mut buf))
            .await
            .expect("echo timed out (pipe not established)")
            .unwrap();
        assert_eq!(&buf, b"ping");

        tx.send(true).unwrap();
        tokio::time::timeout(Duration::from_secs(3), join)
            .await
            .expect("maintain ignored shutdown")
            .unwrap();
    }

    #[tokio::test]
    async fn maintain_reregisters_when_pipes_rejected() {
        let (control_port, registrations, pipes) = spawn_rejecting_relay("tk4").await;
        let slot = Arc::new(StdMutex::new(None));
        let (tx, rx) = watch::channel(false);
        let join = tokio::spawn(maintain(
            "127.0.0.1".to_string(),
            control_port,
            "tk4".to_string(),
            1,
            false,
            Arc::clone(&slot),
            rx,
        ));
        let _ = wait_slot(&slot).await;
        tokio::time::sleep(Duration::from_secs(5)).await;
        tx.send(true).unwrap();
        let _ = tokio::time::timeout(Duration::from_secs(3), join).await;

        let registrations = registrations.load(Ordering::Relaxed);
        let pipes = pipes.load(Ordering::Relaxed);
        assert!(
            registrations >= 2,
            "channel was not re-registered ({registrations} registrations)"
        );
        assert!(
            pipes < registrations * POOL_TARGET * 2,
            "pipe spawn storm regression ({pipes} pipes / {registrations} registrations)"
        );
    }

    #[tokio::test]
    async fn client_start_exposes_entry_and_shuts_down() {
        let token = "0123456789abcdef0123456789abcdef"; // 32 chars
        let (control_port, data_port) = spawn_fake_relay_owned(token.to_string()).await;
        let echo_port = spawn_echo().await;
        let client = RelayClient::start(
            RelayEndpoint::new("127.0.0.1", control_port, token, false),
            echo_port,
        )
        .await
        .unwrap();
        assert_eq!(client.entry().data_port, data_port);
        client.shutdown().await;
    }

    #[tokio::test]
    async fn endpoint_validation_rejects_short_tokens() {
        assert!(RelayEndpoint::new("h", 1, "short", false)
            .validate()
            .is_err());
        assert!(RelayEndpoint::new("h", 1, "x".repeat(32), false)
            .validate()
            .is_ok());
    }

    /// `spawn_fake_relay` takes `&'static str`; this owned wrapper keeps the
    /// `RelayClient` test readable (only registration is exercised).
    async fn spawn_fake_relay_owned(token: String) -> (u16, u16) {
        let data_port = 21004u16; // PIPE is ignored here; only REGISTER matters
        let control = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let control_port = control.local_addr().unwrap().port();
        tokio::spawn(async move {
            loop {
                let Ok((mut socket, _)) = control.accept().await else {
                    break;
                };
                let token = token.clone();
                tokio::spawn(async move {
                    let line = read_first_line(&mut socket).await.unwrap_or_default();
                    match line.split_whitespace().collect::<Vec<_>>().as_slice() {
                        ["REGISTER", got] if got == &token => {
                            let _ = socket
                                .write_all(format!("PORT {data_port}\n").as_bytes())
                                .await;
                            let mut buf = [0u8; 64];
                            loop {
                                match socket.read(&mut buf).await {
                                    Ok(0) | Err(_) => break,
                                    Ok(_) => {}
                                }
                            }
                        }
                        _ => {}
                    }
                });
            }
        });
        (control_port, data_port)
    }
}
