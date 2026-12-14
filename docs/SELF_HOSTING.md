# Self-hosting `astra-daemon`

`astra-daemon` is a single binary: SQLite (bundled), rustls (no OpenSSL), no
Node.js, no desktop session. It serves HTTP, SSE and the mobile WebSocket
protocol, and can connect out through a relay so no inbound port is required.

## 0. Install

Take the prebuilt binary from GitHub Releases, install from crates.io, or
build from source:

```sh
# Option A: release tarball (astra-daemon + astra CLI, static musl)
curl -L -o astra.tgz \
  https://github.com/astra-praxis/astra-core/releases/latest/download/astra-core-x86_64-linux-musl.tar.gz
tar -xzf astra.tgz && sudo install -m 0755 ./astra-daemon /usr/local/bin/

# Option B: crates.io (needs a Rust toolchain on the server)
cargo install astra-daemon
```

## 1. Or build a static Linux binary yourself

```sh
rustup target add x86_64-unknown-linux-musl
# Debian/Ubuntu build host:
sudo apt-get install -y musl-tools

cargo build --release -p astra-daemon --target x86_64-unknown-linux-musl
scp target/x86_64-unknown-linux-musl/release/astra-daemon vps:/usr/local/bin/
```

## 2. Configure

`/var/lib/astra/config.toml`:

```toml
[model]
active = "openai/gpt-5.2"

[providers.openai]
kind = "openai-compatible"
base_url = "https://api.openai.com/v1"
api_key = "env:OPENAI_API_KEY"
models = ["gpt-5.2"]

[storage]
type = "sqlite"

[workspace]
root = "/srv/project"

[daemon]
bind = "127.0.0.1:8787"
token = "env:ASTRA_DAEMON_TOKEN"
readonly_shell_auto_allow = true

# Optional: connect out to your relay instead of exposing a port.
# [relay]
# host = "relay.example.com"
# control_port = 21000
# token = "env:ASTRA_RELAY_TOKEN"
# tls = true
# auto = true
```

Secrets stay out of the file. Either export `OPENAI_API_KEY` in the unit's
environment, or store it once:

```sh
ASTRA_HOME=/var/lib/astra astra-daemon --help   # creates nothing; just a check
# write the secret through any host using astra-config's SecretStore, or keep
# using env: references and an EnvironmentFile.
```

## 3. Pair your phone

```sh
ASTRA_HOME=/var/lib/astra \
  astra-daemon pair --bind 127.0.0.1:8787 --name "vps"
```

Scan the terminal QR with the Astra mobile app. Only `SHA-256(secret)` is
stored in `/var/lib/astra/mobile_bridge/keys.json`. The daemon hot-reloads this
file, so pairing works while it is running.

For a relay deployment, start the daemon once, read the logged `data_port`, then
regenerate a relay-scoped QR:

```sh
astra-daemon pair --entry-host relay.example.com --entry-port 21055 --tls --name phone
```

## 4. systemd

`/etc/systemd/system/astra-daemon.service`:

```ini
[Unit]
Description=Astra headless agent daemon
After=network-online.target
Wants=network-online.target

[Service]
Type=simple
User=astra
Group=astra
Environment=ASTRA_HOME=/var/lib/astra
EnvironmentFile=/etc/astra/env
ExecStart=/usr/local/bin/astra-daemon
Restart=always
RestartSec=3
NoNewPrivileges=true
PrivateTmp=true
ProtectSystem=strict
ProtectHome=true
ReadWritePaths=/var/lib/astra /srv/project

[Install]
WantedBy=multi-user.target
```

```sh
sudo systemctl daemon-reload
sudo systemctl enable --now astra-daemon
journalctl -u astra-daemon -f
```

`/etc/astra/env` (mode 0600):

```sh
OPENAI_API_KEY=sk-...
ASTRA_DAEMON_TOKEN=<openssl rand -hex 24>
ASTRA_RELAY_TOKEN=<openssl rand -hex 24>
```

## 5. Docker

```dockerfile
FROM rust:1-bookworm AS build
RUN apt-get update && apt-get install -y musl-tools
RUN rustup target add x86_64-unknown-linux-musl
WORKDIR /src
COPY . .
RUN cargo build --release -p astra-daemon --target x86_64-unknown-linux-musl

FROM debian:bookworm-slim
RUN apt-get update && apt-get install -y ca-certificates && rm -rf /var/lib/apt/lists/* \
    && useradd -r -u 10001 astra
COPY --from=build /src/target/x86_64-unknown-linux-musl/release/astra-daemon /usr/local/bin/astra-daemon
USER astra
ENV ASTRA_HOME=/data
VOLUME ["/data"]
EXPOSE 8787
ENTRYPOINT ["/usr/local/bin/astra-daemon"]
```

```sh
docker build -t astra-daemon .
docker run -d --name astra \
  -p 127.0.0.1:8787:8787 \
  -v astra-data:/data -v /srv/project:/srv/project \
  -e OPENAI_API_KEY -e ASTRA_DAEMON_TOKEN \
  astra-daemon
docker exec -it astra astra-daemon pair --name phone
```

## Security checklist

- Bind loopback unless you are behind TLS; the daemon **refuses** a
  non-loopback bind without a token or a paired key.
- Every `/api/*` route needs a ticket (or a direct token / device key). There is
  no unauthenticated web UI.
- `readonly_shell_auto_allow` only covers an exact allowlist (`git status`,
  `git diff`, `git log`, `cargo check`, `cargo metadata`, `cargo tree`) with no
  shell metacharacters.
- Back up `/data` (or `/var/lib/astra`): it holds `threads.db`, the entry
  sidecars, the KEK and `secrets.json`.
