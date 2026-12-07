//! `transcript.json`: the conversation in the provider's own format, `{"messages": [...]}`. The model may edit it
//! with any command; the harness adopts the edit before its next request. What the items look like is the
//! provider dialect's business (`api::Dialect`).

use std::path::Path;

use anyhow::{Result, bail};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};

pub fn sha(bytes: &[u8]) -> String {
    let d = Sha256::digest(bytes);
    d.iter().map(|b| format!("{b:02x}")).collect()
}

/// Write the items; returns the hash of what was written, to tell a later edit from our own write.
pub fn save(path: &Path, messages: &[Value]) -> Result<String> {
    let bytes = serde_json::to_vec_pretty(&json!({ "messages": messages }))?;
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, &bytes)?;
    std::fs::rename(&tmp, path)?;
    Ok(sha(&bytes))
}

pub fn read_bytes(path: &Path) -> Option<Vec<u8>> {
    std::fs::read(path).ok()
}

/// Parse an edited transcript: `{"messages": [...]}` (or a bare list) of JSON objects.
pub fn parse(bytes: &[u8]) -> Result<Vec<Value>> {
    let v: Value = serde_json::from_slice(bytes)?;
    let messages = match v {
        Value::Object(mut o) => o.remove("messages").unwrap_or(Value::Null),
        other => other,
    };
    let Value::Array(messages) = messages else { bail!("expected {{\"messages\": [ ... ]}}") };
    if let Some(i) = messages.iter().position(|m| !m.is_object()) {
        bail!("messages[{i}] is not a JSON object");
    }
    Ok(messages)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_shapes() {
        assert_eq!(parse(br#"[{"role":"user","content":"hi"}]"#).unwrap().len(), 1);
        assert_eq!(parse(br#"{"messages":[{"type":"message"}]}"#).unwrap().len(), 1);
        assert!(parse(br#"{"messages":[1]}"#).is_err());
        assert!(parse(b"not json").is_err());
    }
}
