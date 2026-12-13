//! GUI-PATH resolution regression probe (manual): simulates a GUI-launched
//! host whose inherited `PATH` misses version-manager shims (the root cause
//! of `mcp: failed to spawn server: No such file or directory (os error 2)`
//! for bare `npx` in `~/.astra/config.toml`), then connects to the official
//! everything server through the bare name to prove the resolution chain
//! (host PATH + fallback dirs → login shell → version-manager shim dirs →
//! interactive login shell) recovers it.
//!
//! Ignored by default: mutates process env and needs node/npx on the machine.
//! Run manually:
//!
//! ```sh
//! cargo test -p astra-mcp --test gui_path_resolution -- --ignored --nocapture
//! ```

use astra_mcp::{McpClientOptions, McpConnection, McpSpawnConfig};
use std::time::Duration;

#[tokio::test]
#[ignore = "mutates process env; needs node/npx installed via a version manager"]
async fn bare_npx_connects_under_gui_like_path() {
    // Simulate the GUI launch environment: minimal PATH, no fnm shims, SHELL
    // still pointing at the user's login shell (as launchd provides).
    let saved_path = std::env::var_os("PATH");
    unsafe {
        std::env::set_var("PATH", "/usr/bin:/bin");
    }

    let result = McpConnection::connect(
        McpSpawnConfig {
            program: "npx".into(),
            args: vec![
                "-y".into(),
                "@modelcontextprotocol/server-everything".into(),
            ],
            env: vec![],
            cwd: None,
        },
        McpClientOptions {
            startup_timeout: Duration::from_secs(60),
            call_timeout: Duration::from_secs(30),
            ..Default::default()
        },
    )
    .await;

    // Restore before asserts so failures don't poison sibling test binaries
    // sharing this process env contract.
    unsafe {
        match saved_path {
            Some(p) => std::env::set_var("PATH", p),
            None => std::env::remove_var("PATH"),
        }
    }

    let conn = result.expect("connect via bare npx under GUI-like PATH");
    let tools = conn.list_tools().await.expect("list_tools");
    let names: Vec<String> = tools.iter().map(|t| t.name.to_string()).collect();
    assert!(
        names.iter().any(|n| n.contains("echo")),
        "expected everything-server tools, got: {names:?}"
    );
    println!("resolved and connected; {} tools discovered", names.len());
}
