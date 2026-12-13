//! In-repo minimal MCP test server (stdio, newline-delimited JSON-RPC).
//!
//! The repo ships a minimal MCP server driving test scenarios
//! (success / slow / crash / oversized / isError). Hand-rolled — no rmcp
//! dependency on the server side, which doubles as a check that our client
//! speaks plain JSON-RPC.
//!
//! Invocation: the integration test binary re-executes itself with the
//! filter arg `__astra-mcp-test-server` and a scenario env var; the
//! `astra_mcp_test_server_entry` test detects the arg and runs the server
//! loop (see tests/client.rs).

use std::io::{BufRead, Write};

pub const SERVER_ARG: &str = "astra_mcp_test_server";
pub const SCENARIO_ENV: &str = "ASTRA_MCP_TEST_SCENARIO";
pub const PIDFILE_ENV: &str = "ASTRA_MCP_TEST_PIDFILE";
/// Canary value echoable via the `env_echo` tool (D10 whitelist check).
pub const CANARY_ENV: &str = "ASTRA_MCP_CANARY";

/// Blocking server loop. Exits when stdin EOFs (parent closed the transport)
/// or a scenario forces a crash. On graceful exit the pidfile is removed.
pub fn run_server_blocking() {
    // Child mode is keyed on the scenario env: the filter arg doubles as the
    // test-name filter, so it cannot be the sole child signal.
    if std::env::var(SCENARIO_ENV).is_err() {
        return;
    }
    let scenario = std::env::var(SCENARIO_ENV).unwrap_or_default();

    if let Ok(pidfile) = std::env::var(PIDFILE_ENV) {
        let _ = std::fs::write(&pidfile, std::process::id().to_string());
    }

    // Scenario: stall before answering anything (startup timeout test).
    if scenario == "slow_init" {
        std::thread::sleep(std::time::Duration::from_secs(5));
    }

    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout();
    let mut reader = stdin.lock();
    let mut line = String::new();

    loop {
        line.clear();
        let read = match reader.read_line(&mut line) {
            Ok(0) => break,
            Ok(n) => n,
            Err(_) => break,
        };
        let _ = read;
        let msg: serde_json::Value = match serde_json::from_str(line.trim()) {
            Ok(v) => v,
            Err(_) => continue,
        };

        // Notifications (no id) get no response; "initialized" is expected.
        let id = match msg.get("id") {
            Some(id) => id.clone(),
            None => continue,
        };
        let method = msg.get("method").and_then(|m| m.as_str()).unwrap_or("");
        let params = msg.get("params").cloned().unwrap_or(serde_json::json!({}));

        let response = match method {
            "initialize" => {
                let result = serde_json::json!({
                    "protocolVersion": params
                        .get("protocolVersion")
                        .cloned()
                        .unwrap_or(serde_json::json!("2025-06-18")),
                    "capabilities": { "tools": {} },
                    "serverInfo": { "name": "astra-test-server", "version": "0.0.1" },
                });
                if scenario == "crash_after_init" {
                    respond(&mut stdout, &id, result);
                    std::process::exit(9);
                }
                Some(result)
            }
            "tools/list" => Some(tools_list(&scenario, &params)),
            "tools/call" => match tools_call(&scenario, &params) {
                CallOutcome::Result(r) => Some(r),
                CallOutcome::Crash => std::process::exit(9),
                // JSON-RPC error response (e.g. the taskSupport=required pre-execution rejection).
                CallOutcome::Error { code, message } => {
                    respond_error(&mut stdout, &id, code, &message);
                    continue;
                }
            },
            // SEP-2663 task polling: the fake `research` task completes after
            // three polls (wire shape mirrors rmcp's DetailedTaskWire: base
            // Task fields camelCase + `result` on completion).
            "tasks/get" => Some(tasks_get(&params)),
            "tasks/cancel" => Some(serde_json::json!({})),
            "ping" => Some(serde_json::json!({})),
            _ => Some(serde_json::json!({})),
        };

        if let Some(result) = response {
            respond(&mut stdout, &id, result);
        }
    }

    // Graceful exit: stdin EOF. Clean the pidfile so tests can assert death.
    if let Ok(pidfile) = std::env::var(PIDFILE_ENV) {
        let _ = std::fs::remove_file(&pidfile);
    }
    std::process::exit(0);
}

fn respond(stdout: &mut impl Write, id: &serde_json::Value, result: serde_json::Value) {
    let _ = writeln!(
        stdout,
        "{}",
        serde_json::json!({ "jsonrpc": "2.0", "id": id, "result": result })
    );
    let _ = stdout.flush();
}

fn respond_error(stdout: &mut impl Write, id: &serde_json::Value, code: i64, message: &str) {
    let _ = writeln!(
        stdout,
        "{}",
        serde_json::json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": { "code": code, "message": message, "data": null }
        })
    );
    let _ = stdout.flush();
}

fn tool(name: &str, description: &str, schema: &serde_json::Value) -> serde_json::Value {
    serde_json::json!({ "name": name, "description": description, "inputSchema": schema })
}

/// Poll counts for fake tasks (task_id → polls seen). Process-local: each
/// test spawns its own server, so there is no cross-test interference.
fn task_polls() -> &'static std::sync::Mutex<std::collections::HashMap<String, u32>> {
    static TASKS: std::sync::OnceLock<std::sync::Mutex<std::collections::HashMap<String, u32>>> =
        std::sync::OnceLock::new();
    TASKS.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()))
}

fn next_task_id() -> String {
    use std::sync::atomic::{AtomicU32, Ordering};
    static N: AtomicU32 = AtomicU32::new(0);
    format!("t_{}", N.fetch_add(1, Ordering::SeqCst) + 1)
}

/// `tasks/get`: the task reports `working` for the first three polls, then
/// `completed` with a text payload (exercising result_payload_text).
fn tasks_get(params: &serde_json::Value) -> serde_json::Value {
    let task_id = params
        .get("taskId")
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    let now = "2026-10-14T00:00:00Z";
    let polls = {
        let mut map = task_polls().lock().expect("task map");
        let n = map.entry(task_id.clone()).or_insert(0);
        *n += 1;
        *n
    };
    let mut result = serde_json::json!({
        "taskId": task_id,
        "status": if polls < 3 { "working" } else { "completed" },
        "createdAt": now,
        "lastUpdatedAt": now,
        "pollIntervalMs": 50,
        "ttlMs": serde_json::Value::Null,
    });
    if polls >= 3 {
        result["result"] = serde_json::json!({
            "content": [ { "type": "text", "text": "研究结论：星野任务链路 OK" } ],
        });
    }
    result
}

fn tools_list(scenario: &str, params: &serde_json::Value) -> serde_json::Value {
    let obj_schema = serde_json::json!({
        "type": "object",
        "properties": { "text": { "type": "string" } },
    });

    let mut list = match scenario {
        // Two tools whose names fold to the same normalized form (M3: the
        // manager must fail this server, never silently drop one).
        "dup_names" => serde_json::json!({
            "tools": [
                tool("My_Tool", "folds to my_tool", &obj_schema),
                tool("my-tool", "also folds to my_tool", &obj_schema),
            ],
        }),
        // Multi-page listing to exercise cursor draining.
        "paged" => {
            let cursor = params.get("cursor").and_then(|c| c.as_str()).unwrap_or("");
            if cursor.is_empty() {
                serde_json::json!({
                    "tools": [tool("echo_a", "a", &obj_schema), tool("echo_b", "b", &obj_schema)],
                    "nextCursor": "p2",
                })
            } else {
                serde_json::json!({
                    "tools": [tool("echo_c", "c", &obj_schema)],
                })
            }
        }
        _ => serde_json::json!({
            "tools": [
                tool("echo", "Echo the text argument", &obj_schema),
                tool("fail_tool", "Always fails with isError=true", &obj_schema),
                tool("boom", "Crashes the server process", &obj_schema),
                tool("env_echo", "Echoes the canary env value", &serde_json::json!({ "type": "object" })),
                tool("env_get", "Echoes an arbitrary env value by name", &serde_json::json!({
                    "type": "object",
                    "properties": { "name": { "type": "string" } },
                    "required": ["name"],
                })),
                tool("cwd_echo", "Reports the server process working directory", &serde_json::json!({
                    "type": "object"
                })),
                tool("mixed", "Returns text + image + text", &serde_json::json!({ "type": "object" })),
                tool("strict", "Requires the q argument", &serde_json::json!({
                    "type": "object",
                    "properties": { "q": { "type": "string" } },
                    "required": ["q"],
                })),
                tool("huge", "Returns a 300KB text blob", &serde_json::json!({ "type": "object" })),
            ],
        }),
    };

    if scenario == "tasks" {
        // D6 rev. scenario: one extra task-type tool, all other tools unchanged.
        let tools = list["tools"].as_array().cloned().unwrap_or_default();
        let mut tools = tools;
        tools.push(tool(
            "research",
            "Materializes a task that completes after a few polls",
            &serde_json::json!({ "type": "object" }),
        ));
        // taskSupport=required mirrors the official server-everything
        // simulate-research-query: rejected pre-execution when the request-side
        // `task` parameter is missing.
        tools.push(serde_json::json!({
            "name": "research_strict",
            "description": "Task tool that REQUIRES task augmentation",
            "inputSchema": { "type": "object" },
            "execution": { "taskSupport": "required" },
        }));
        // Also requires task augmentation, but rejects via a JSON-RPC error
        // (-32601) — covering the client's wire-error negotiation branch
        // (complementary to the in-band isError path).
        tools.push(serde_json::json!({
            "name": "research_strict_wire",
            "description": "Task tool rejecting non-augmented calls with a JSON-RPC error",
            "inputSchema": { "type": "object" },
            "execution": { "taskSupport": "required" },
        }));
        list = serde_json::json!({ "tools": tools });
    }
    list
}

enum CallOutcome {
    Result(serde_json::Value),
    Crash,
    /// JSON-RPC error response (server rejects the request before executing).
    Error {
        code: i64,
        message: String,
    },
}

fn tools_call(scenario: &str, params: &serde_json::Value) -> CallOutcome {
    let name = params.get("name").and_then(|n| n.as_str()).unwrap_or("");
    let text = |t: &str| {
        CallOutcome::Result(serde_json::json!({
            "content": [ { "type": "text", "text": t } ],
        }))
    };

    match name {
        "echo" | "echo_a" | "echo_b" | "echo_c" => {
            let arg = params
                .get("arguments")
                .and_then(|a| a.get("text"))
                .and_then(|t| t.as_str())
                .unwrap_or("");
            text(arg)
        }
        "fail_tool" => CallOutcome::Result(serde_json::json!({
            "content": [ { "type": "text", "text": "deliberate failure" } ],
            "isError": true,
        })),
        "boom" => CallOutcome::Crash,
        "env_echo" => {
            let v = std::env::var(CANARY_ENV).unwrap_or_default();
            text(&v)
        }
        "env_get" => {
            let var = params
                .get("arguments")
                .and_then(|a| a.get("name"))
                .and_then(|v| v.as_str())
                .unwrap_or("");
            text(&std::env::var(var).unwrap_or_default())
        }
        "cwd_echo" => {
            // Reports the server process cwd so spawn tests can verify the
            // configured working directory was actually applied.
            let cwd = std::env::current_dir()
                .map(|p| p.to_string_lossy().into_owned())
                .unwrap_or_default();
            text(&cwd)
        }
        "mixed" => CallOutcome::Result(serde_json::json!({
            "content": [
                { "type": "text", "text": "before" },
                { "type": "image", "data": "aGVsbG8=", "mimeType": "image/png" },
                { "type": "text", "text": "after" },
            ],
        })),
        "slow_tool" if scenario == "slow_call" => {
            std::thread::sleep(std::time::Duration::from_secs(3));
            text("finally done")
        }
        "huge" => text(&"x".repeat(300 * 1024)),
        // D6 rev.: materialize a task instead of answering inline. Wire
        // research_strict additionally forces taskSupport=required (mirrors the
        // official server-everything in-band behavior: the SDK catches the
        // McpError thrown by the tool handler and converts it into an
        // isError=true result instead of a JSON-RPC error): no `task` parameter →
        // isError result (text contains -32601/task augmentation); with it → task
        // materialized.
        "research" | "research_strict" | "research_strict_wire"
            if scenario == "tasks"
                && (name == "research"
                    || name == "research_strict"
                    || name == "research_strict_wire") =>
        {
            if name == "research_strict" && params.get("task").is_none_or(|t| !t.is_object()) {
                return CallOutcome::Result(serde_json::json!({
                    "content": [ { "type": "text", "text": "MCP error -32601: Tool research_strict requires task augmentation (taskSupport: 'required')" } ],
                    "isError": true,
                }));
            }
            if name == "research_strict_wire" && params.get("task").is_none_or(|t| !t.is_object()) {
                return CallOutcome::Error {
                    code: -32601,
                    message:
                        "Tool research_strict_wire requires task augmentation (taskSupport: 'required')"
                            .into(),
                };
            }
            let task_id = next_task_id();
            task_polls()
                .lock()
                .expect("task map")
                .insert(task_id.clone(), 0);
            CallOutcome::Result(serde_json::json!({
                "resultType": "task",
                "taskId": task_id,
                "status": "working",
                "createdAt": "2026-10-14T00:00:00Z",
                "lastUpdatedAt": "2026-10-14T00:00:00Z",
                "pollIntervalMs": 50,
                "ttlMs": serde_json::Value::Null,
            }))
        }
        _ => text("unknown tool"),
    }
}
