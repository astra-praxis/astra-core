# Contributing

Thanks for taking the time to improve Astra. This repository is a Rust
workspace; the desktop app lives in [`astra`](https://github.com/astra-praxis/astra)
and depends on it through a path dependency (clone both side by side).

## Before you open a PR

Run the same gates CI runs:

```sh
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings
cargo fmt --all --check
```

A PR that does not pass all three will not be reviewed.

## Design rules

- **Layering.** `astra-error → astra-events / astra-model / astra-permission →
  astra-skill → astra-tools → astra-runtime → astra-agent`. Lower layers never
  depend on higher ones, and core crates never name Tauri, HTTP servers or
  database drivers that belong to a host.
- **Permissions only narrow.** Host prechecks and rule providers may allow or
  deny, never widen the hardcoded veto. A new decision path must be exercised by
  the veto tests.
- **Events are a frozen contract.** `astra-events` is snapshot-locked at schema
  v3. A shape change requires bumping `EVENT_SCHEMA_VERSION` and regenerating
  the snapshot.
- **`RunOutcome` is the only success signal.** Never infer success from the
  event stream closing.
- **No OS keychain.** Secrets use the file envelope
  (`~/.astra/.astra-kek` + `secrets.json`), so headless Linux stays identical.

## Commit style

Short, imperative subject lines (`fix(permission): …`, `feat(daemon): …`).
Keep unrelated refactors out of a bug-fix commit.

## Tests

- Unit tests live next to the code; cross-crate contracts use the `test-suite`
  architecture suites.
- Prefer deterministic tests (no sleeps as synchronisation; use the project's
  `wait_until` helper).
- New tools must declare `category` and `risk` and add a manifest policy test.
