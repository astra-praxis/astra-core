//! Input-schema safety gate: MCP schemas are untrusted
//! remote data, so every schema is checked at load time and every call is
//! pre-checked for required arguments before touching the server.

use astra_error::{Error, Result};
use serde_json::Value;

/// Frozen defaults; astra-config overrides in M3.
pub const MAX_SCHEMA_DEPTH: usize = 16;
pub const MAX_SCHEMA_BYTES: usize = 64 * 1024;

/// Load-time schema validation. A rejected schema means the *tool* is
/// dropped (with a warning at the discovery site) — the rest of the
/// server's tools load normally; it never fails the whole server.
pub fn validate_schema(schema: &Value) -> Result<()> {
    let map = schema
        .as_object()
        .ok_or_else(|| Error::Other("mcp: tool inputSchema must be a JSON object".into()))?;

    let bytes = serde_json::to_vec(schema)
        .map_err(|e| Error::Other(format!("mcp: inputSchema not serializable: {e}")))?;
    if bytes.len() > MAX_SCHEMA_BYTES {
        return Err(Error::Other(format!(
            "mcp: inputSchema exceeds {} bytes (got {})",
            MAX_SCHEMA_BYTES,
            bytes.len()
        )));
    }
    if schema_depth(schema) > MAX_SCHEMA_DEPTH {
        return Err(Error::Other(format!(
            "mcp: inputSchema nesting exceeds depth {MAX_SCHEMA_DEPTH}"
        )));
    }

    // Minimal JSON-Schema sanity, not a full spec implementation:
    // object root, coherent `type`, and object/array shapes for the fields
    // the adapter actually relies on.
    if let Some(t) = map.get("type") {
        if t.as_str() != Some("object") {
            return Err(Error::Other(format!(
                "mcp: inputSchema root type must be \"object\", got {t}"
            )));
        }
    }
    if let Some(props) = map.get("properties") {
        if !props.is_object() {
            return Err(Error::Other(
                "mcp: inputSchema.properties must be an object".into(),
            ));
        }
    }
    if let Some(required) = map.get("required") {
        if !required.is_array() || required.as_array().unwrap().iter().any(|r| !r.is_string()) {
            return Err(Error::Other(
                "mcp: inputSchema.required must be an array of strings".into(),
            ));
        }
    }
    Ok(())
}

/// Pre-call argument check: every `required` property must
/// be present in the (object-shaped) arguments. Non-object arguments pass
/// through here only when the schema demands nothing.
pub fn check_required_arguments(schema: &Value, arguments: &Value) -> Result<()> {
    let Some(required) = schema.get("required").and_then(|r| r.as_array()) else {
        return Ok(());
    };
    let args = match arguments {
        Value::Object(map) => map,
        Value::Null if required.is_empty() => return Ok(()),
        other => {
            return Err(Error::Other(format!(
                "mcp: arguments must be a JSON object, got {other}"
            )))
        }
    };
    for name in required.iter().filter_map(|r| r.as_str()) {
        if !args.contains_key(name) {
            return Err(Error::Other(format!(
                "mcp: missing required argument \"{name}\""
            )));
        }
    }
    Ok(())
}

fn schema_depth(v: &Value) -> usize {
    match v {
        Value::Array(items) => 1 + items.iter().map(schema_depth).max().unwrap_or(0),
        Value::Object(map) => 1 + map.values().map(schema_depth).max().unwrap_or(0),
        _ => 1,
    }
}
