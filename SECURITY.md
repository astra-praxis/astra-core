# Security Policy

Astra Core runs model-generated tool calls against real files and shells. We
treat the following as security issues:

- permission-chain bypasses (any path that reaches a tool without the policy
  decision it should have required),
- path-escape / symlink-escape from the configured project root,
- secret exposure (config, logs, event payloads, `secrets.json` handling),
- relay or daemon authentication bypasses (tickets, device keys, Bearer tokens),
- prompt-injection paths that gain capability rather than losing it.

## Reporting

Please **do not open a public issue**. Use GitHub's private vulnerability
reporting ("Security" → "Report a vulnerability") on the affected repository,
or email the maintainers listed in `Cargo.toml`.

Include: affected version/commit, a minimal reproduction, and the impact you
observed. We aim to acknowledge within 72 hours.

## Supported versions

Security fixes land on the latest release line. Older `1.0.0-rc` snapshots are
not maintained.

## Hardening notes

- `astra-daemon` refuses to bind a non-loopback address without a master token
  or a paired device key.
- Secrets never live in `config.toml`: `api_key` and tokens accept only
  `secret:<ns>/<key>` or `env:<VAR>` references.
- The read-only shell allowlist rejects every shell metacharacter and quotes;
  it is not a general shell parser and must not be relaxed into one.
