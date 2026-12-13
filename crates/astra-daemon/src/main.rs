//! `astra-daemon` CLI.
//!
//! ```text
//! astra-daemon                 # serve (config.toml decides bind/token/relay)
//! astra-daemon serve           # same, explicit
//! astra-daemon pair            # create an mbk_ device key + print the QR link
//! astra-daemon --config PATH   # any command may point at a config file
//! ```

use std::net::{IpAddr, UdpSocket};
use std::path::PathBuf;

use astra_config::AstraConfig;
use astra_daemon::DaemonConfig;
use astra_relay::keys::{self, KeyScope};

fn main() {
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("tokio runtime");
    if let Err(error) = runtime.block_on(run()) {
        eprintln!("astra-daemon: {error}");
        std::process::exit(1);
    }
}

async fn run() -> Result<(), String> {
    init_tracing();
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("pair") => pair(&args[1..]).await,
        Some("serve") | None => serve(&args[1..]).await,
        Some("-h") | Some("--help") => {
            print_help();
            Ok(())
        }
        Some(other) => Err(format!(
            "unknown command `{other}` (commands: serve, pair; try --help)"
        )),
    }
}

async fn serve(args: &[String]) -> Result<(), String> {
    let config = load_config(args)?;
    let mut daemon = DaemonConfig::from_astra_config(&config).map_err(|error| error.to_string())?;
    if let Some(bind) = flag_value(args, "--bind") {
        daemon.bind = bind
            .parse()
            .map_err(|_| format!("invalid --bind `{bind}`"))?;
    }
    astra_daemon::run(config, daemon)
        .await
        .map_err(|error| error.to_string())
}

async fn pair(args: &[String]) -> Result<(), String> {
    let config = load_config(args)?;
    let mut daemon = DaemonConfig::from_astra_config(&config).map_err(|error| error.to_string())?;
    if let Some(bind) = flag_value(args, "--bind") {
        daemon.bind = bind
            .parse()
            .map_err(|_| format!("invalid --bind `{bind}`"))?;
    }
    let name = flag_value(args, "--name").unwrap_or_else(|| "手机".to_string());

    let keys_path = keys::default_keys_path(&daemon.astra_home);
    let mut list = keys::load_from(&keys_path)?;
    let (key, secret) = keys::create_in_list(&mut list, &name, KeyScope::All, None);
    keys::save_to(&keys_path, &list)?;

    let host =
        flag_value(args, "--entry-host").unwrap_or_else(|| advertised_host(daemon.bind.ip()));
    let port = flag_value(args, "--entry-port")
        .and_then(|port| port.parse::<u16>().ok())
        .unwrap_or_else(|| daemon.bind.port());
    let scheme = if config.relay.tls || flag_present(args, "--tls") {
        "https"
    } else {
        "http"
    };
    let entry = format!("{scheme}://{host}:{port}/m#{secret}");
    let deep_link = format!(
        "astra://bind?url={}",
        percent_encoding::utf8_percent_encode(&entry, percent_encoding::NON_ALPHANUMERIC)
    );

    println!();
    println!(
        "  设备密钥已创建：{}（{key_id}）",
        key.name,
        key_id = key.key_id
    );
    println!("  密钥文件：{}", keys_path.display());
    println!();
    println!("  绑定链接（粘贴到手机 App / 用它生成二维码）：");
    println!("    {entry}");
    println!("  深链（App 扫码格式）：");
    println!("    {deep_link}");
    println!();
    if let Some(relay) = &daemon.relay {
        let relay_scheme = if relay.tls { "https" } else { "http" };
        println!(
            "  中继模式：手机端入口 = {relay_scheme}://{}:<启动日志里的 data_port>/m#<上方的 mbk_ 密钥>",
            relay.host
        );
        println!("  （拿到 data_port 后可执行：astra-daemon pair --entry-host {} --entry-port <data_port>{} --name 手机）", relay.host, if relay.tls { " --tls" } else { "" });
        println!("  astra-daemon 启动日志会打印 `relay connected data_port=...`");
    } else if !daemon.bind.ip().is_loopback() {
        println!("  提示：请确认该地址从手机网络可达（防火墙 / 安全组放行）。");
    }
    println!("  仅保存 SHA-256 哈希；secret 只出现这一次，请立即扫码。");
    println!();

    match qrcode::QrCode::new(deep_link.as_bytes()) {
        Ok(code) => {
            let art = code.render::<qrcode::render::unicode::Dense1x2>().build();
            println!("{art}");
        }
        Err(error) => println!("  （二维码生成失败：{error}，请直接粘贴上面的链接）"),
    }

    let _ = daemon.token; // pairing does not require the master token
    Ok(())
}

fn load_config(args: &[String]) -> Result<AstraConfig, String> {
    let outcome = match flag_value(args, "--config") {
        Some(path) => astra_config::load_from(&PathBuf::from(path)),
        None => astra_config::load(),
    };
    if let Some(summary) = outcome.summary() {
        eprintln!("config: {summary}");
    }
    outcome.into_result().map_err(|error| error.to_string())
}

fn flag_value(args: &[String], flag: &str) -> Option<String> {
    args.iter()
        .position(|arg| arg == flag)
        .and_then(|index| args.get(index + 1))
        .cloned()
}

fn flag_present(args: &[String], flag: &str) -> bool {
    args.iter().any(|arg| arg == flag)
}

fn advertised_host(bind_ip: IpAddr) -> String {
    if bind_ip.is_unspecified() || bind_ip.is_loopback() {
        local_ip()
            .map(|ip| ip.to_string())
            .unwrap_or_else(|| "localhost".to_string())
    } else {
        bind_ip.to_string()
    }
}

fn local_ip() -> Option<IpAddr> {
    let socket = UdpSocket::bind("0.0.0.0:0").ok()?;
    socket.connect("8.8.8.8:80").ok()?;
    Some(socket.local_addr().ok()?.ip())
}

fn init_tracing() {
    use tracing_subscriber::EnvFilter;
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    let _ = tracing_subscriber::fmt().with_env_filter(filter).try_init();
}

fn print_help() {
    println!(
        r#"astra-daemon — headless Astra agent (HTTP + SSE + mobile WebSocket)

USAGE:
  astra-daemon [serve] [--config PATH] [--bind IP:PORT]
  astra-daemon pair    [--config PATH] [--name NAME] [--bind IP:PORT]
                       [--entry-host HOST] [--entry-port PORT] [--tls]

COMMANDS:
  serve   Start the daemon (default). Loads config.toml, opens SQLite,
          starts SessionHub, optionally connects the relay, and serves
          /api/* with Bearer authentication.
  pair    Create a persistent mbk_ device key and print a pairing link +
          terminal QR code for the Swift app. Only the SHA-256 hash is
          stored (~/.astra/mobile_bridge/keys.json).

CONFIG:
  [daemon] bind / token / project_root / readonly_shell_auto_allow
  [relay]  host / control_port / token / tls / auto

  token values must be `secret:<ns>/<key>` or `env:<VAR>`.

SECURITY:
  Binding a non-loopback address without a token or paired key is refused.
"#
    );
}
