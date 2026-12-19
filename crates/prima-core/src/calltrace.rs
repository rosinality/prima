//! The call trace: what each request to the model sent, exactly, and what came back, cheap enough to keep for every
//! session (after Freehand's). It lives in the session's `state/trace/`, which sandboxed commands can neither read
//! nor write: it holds what the model removed from its context, so the model must not be able to look it up.
//!
//! Two files:
//!
//! - `blobs.jsonl`: every distinct JSON value once, by the sha256 of its JSON: `{"h": ..., "v": ...}`.
//! - `requests.jsonl`, a line per event:
//!   - `{"n", "kind": "request", "ts", "turn", "frame": h, "key", "keep", "add": [h...], "items", "sha", "bytes"}`:
//!     the body is its frame (everything but the item list) with the item list put back under `key`, the list
//!     being the first `keep` items of the previous request's followed by `add`; `sha` is the sha256 of the body's
//!     JSON as sent, so a rebuilt request can be checked;
//!   - `{"n", "kind": "response", "ts", "ok", "output": [h...], "usage", "error"}`;
//!   - `{"kind": "edit", "ts", "turn", "when", "removed": [h...], "added": [h...], "after": [h...]}`: a change to
//!     the context (the model's edit, or a compaction).
//!
//! Only bodies are kept: no headers, so no keys. Retries and the usual append-only growth cost a few hashes per call.

use std::collections::HashSet;
use std::io::Write;
use std::path::{Path, PathBuf};

use serde_json::{Value, json};

const HOLE: &str = "<items>";

fn sha(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    Sha256::digest(bytes).iter().map(|b| format!("{b:02x}")).collect()
}

fn now() -> f64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs_f64()).unwrap_or(0.0)
}

/// Where a session's trace is: `state/trace/`.
pub fn dir(state_dir: &Path) -> PathBuf {
    state_dir.join("trace")
}

pub struct Trace {
    dir: PathBuf,
    seen: HashSet<String>,
    n: u64,
    last: Vec<String>,
}

impl Trace {
    /// The trace in *dir*, carried on where an earlier run left it.
    pub fn open(dir: PathBuf) -> Self {
        let _ = std::fs::create_dir_all(&dir);
        let mut t = Self { dir, seen: HashSet::new(), n: 0, last: Vec::new() };
        for line in std::fs::read_to_string(t.dir.join("blobs.jsonl")).unwrap_or_default().lines() {
            if let Some(h) = line.strip_prefix("{\"h\":\"").and_then(|r| r.get(..64)) {
                t.seen.insert(h.to_string());
            }
        }
        for rec in lines(&t.dir.join("requests.jsonl")) {
            if rec["kind"] == "request" {
                t.n = rec["n"].as_u64().unwrap_or(t.n);
                let keep = rec["keep"].as_u64().unwrap_or(0) as usize;
                t.last.truncate(keep);
                t.last.extend(rec["add"].as_array().into_iter().flatten().filter_map(|h| h.as_str().map(String::from)));
            }
        }
        t
    }

    fn put(&mut self, v: &Value) -> String {
        let text = serde_json::to_string(v).unwrap_or_default();
        let h = sha(text.as_bytes());
        if self.seen.insert(h.clone()) {
            let _ = append(&self.dir.join("blobs.jsonl"), &format!("{{\"h\":\"{h}\",\"v\":{text}}}"));
        }
        h
    }

    fn write(&self, rec: Value) {
        let _ = append(&self.dir.join("requests.jsonl"), &rec.to_string());
    }

    /// A request about to be sent: its body, exactly. Returns its number, for [`response`].
    pub fn request(&mut self, body: &Value, turn: u32) -> u64 {
        let key = if body.get("messages").is_some() { "messages" } else { "input" };
        let items: Vec<Value> = body[key].as_array().cloned().unwrap_or_default();
        let hs: Vec<String> = items.iter().map(|it| self.put(it)).collect();
        let keep = hs.iter().zip(&self.last).take_while(|(a, b)| a == b).count();
        let mut frame = body.clone();
        frame[key] = json!(HOLE);
        let frame = self.put(&frame);
        let bytes = serde_json::to_vec(body).unwrap_or_default();
        self.n += 1;
        self.write(json!({"n": self.n, "kind": "request", "ts": now(), "turn": turn, "frame": frame, "key": key,
            "keep": keep, "add": hs[keep..], "items": hs.len(), "sha": sha(&bytes), "bytes": bytes.len()}));
        self.last = hs;
        self.n
    }

    /// What request *n* got back: the items the model wrote and the usage, or the error.
    pub fn response(&mut self, n: u64, ok: bool, output: &[Value], usage: Option<&crate::api::Usage>, error: Option<&str>) {
        let out: Vec<String> = output.iter().map(|it| self.put(it)).collect();
        let mut rec = json!({"n": n, "kind": "response", "ts": now(), "ok": ok, "output": out});
        if let Some(u) = usage {
            rec["usage"] = json!({"input_tokens": u.input_tokens, "output_tokens": u.output_tokens,
                "cache_read_input_tokens": u.cache_read_input_tokens, "cache_creation_input_tokens": u.cache_creation_input_tokens});
        }
        if let Some(e) = error {
            rec["error"] = json!(e);
        }
        self.write(rec);
    }

    /// A change to the context: the items before (*old*) and after (*new*).
    pub fn edit(&mut self, turn: u32, when: &str, old: &[Value], new: &[Value]) {
        let before: Vec<String> = old.iter().map(|it| self.put(it)).collect();
        let after: Vec<String> = new.iter().map(|it| self.put(it)).collect();
        let removed: Vec<&String> = before.iter().filter(|h| !after.contains(h)).collect();
        let added: Vec<&String> = after.iter().filter(|h| !before.contains(h)).collect();
        self.write(json!({"kind": "edit", "ts": now(), "turn": turn, "when": when, "removed": removed, "added": added, "after": after}));
    }
}

fn append(path: &Path, line: &str) -> std::io::Result<()> {
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(path)?;
    writeln!(f, "{line}")
}

/// The lines of a JSONL file; a line cut short by a crash is passed over.
fn lines(path: &Path) -> Vec<Value> {
    std::fs::read_to_string(path).unwrap_or_default().lines().filter_map(|l| serde_json::from_str(l).ok()).collect()
}

/// A trace read back: each request rebuilt, what came back, the edits.
pub struct Reader {
    blobs: std::collections::HashMap<String, Value>,
    pub requests: Vec<Value>,
    pub responses: Vec<Value>,
    pub edits: Vec<Value>,
    lists: Vec<Vec<String>>,
}

impl Reader {
    pub fn open(dir: &Path) -> Self {
        let blobs = lines(&dir.join("blobs.jsonl"))
            .into_iter()
            .filter_map(|r| Some((r["h"].as_str()?.to_string(), r["v"].clone())))
            .collect();
        let (mut requests, mut responses, mut edits, mut lists) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        let mut last: Vec<String> = Vec::new();
        for rec in lines(&dir.join("requests.jsonl")) {
            match rec["kind"].as_str() {
                Some("request") => {
                    last.truncate(rec["keep"].as_u64().unwrap_or(0) as usize);
                    last.extend(rec["add"].as_array().into_iter().flatten().filter_map(|h| h.as_str().map(String::from)));
                    lists.push(last.clone());
                    requests.push(rec);
                }
                Some("response") => responses.push(rec),
                Some("edit") => edits.push(rec),
                _ => {}
            }
        }
        Self { blobs, requests, responses, edits, lists }
    }

    /// Request *n* (from 1) as it was sent.
    pub fn body(&self, n: u64) -> Option<Value> {
        let i = self.requests.iter().position(|r| r["n"].as_u64() == Some(n))?;
        let rec = &self.requests[i];
        let mut body = self.blobs.get(rec["frame"].as_str()?)?.clone();
        let items: Option<Vec<Value>> = self.lists[i].iter().map(|h| self.blobs.get(h).cloned()).collect();
        body[rec["key"].as_str()?] = Value::Array(items?);
        Some(body)
    }

    /// Whether request *n* rebuilds to the bytes that were sent.
    pub fn check(&self, n: u64) -> bool {
        let Some(rec) = self.requests.iter().find(|r| r["n"].as_u64() == Some(n)) else { return false };
        self.body(n).is_some_and(|b| serde_json::to_vec(&b).is_ok_and(|bytes| Some(sha(&bytes).as_str()) == rec["sha"].as_str()))
    }

    /// The summary `prima trace` prints: one line per request, edits between.
    pub fn summary(&self) -> String {
        let mut out = Vec::new();
        for (i, rec) in self.requests.iter().enumerate() {
            let n = rec["n"].as_u64().unwrap_or(0);
            let turn = rec["turn"].as_u64().unwrap_or(0);
            for e in self.edits.iter().filter(|e| e["turn"].as_u64() == Some(turn.saturating_sub(1)) && i > 0 && self.requests[i - 1]["turn"] != rec["turn"]) {
                out.push(format!("      edit ({}): {} items removed, {} written, {} after it",
                    e["when"].as_str().unwrap_or(""), e["removed"].as_array().map_or(0, Vec::len), e["added"].as_array().map_or(0, Vec::len), e["after"].as_array().map_or(0, Vec::len)));
            }
            let outcome = match self.responses.iter().rev().find(|r| r["n"].as_u64() == Some(n)) {
                Some(r) if r["ok"] == true && r["usage"].is_object() => format!("ok · {} in, {} out", r["usage"]["input_tokens"], r["usage"]["output_tokens"]),
                Some(r) if r["ok"] == true => "ok".into(),
                Some(r) => format!("failed: {}", r["error"].as_str().unwrap_or("?").chars().take(80).collect::<String>()),
                None => "no outcome (cut short)".into(),
            };
            out.push(format!("{n:>4}  {turn:>4}  {:>5}  {:>4}  {outcome}", rec["items"].as_u64().unwrap_or(0), rec["add"].as_array().map_or(0, Vec::len)));
        }
        format!("   #  turn  items   new  outcome\n{}", out.join("\n"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn requests_rebuild_exactly_and_growth_costs_little() {
        let d = tempfile::tempdir().unwrap();
        let mut t = Trace::open(d.path().to_path_buf());
        let a = json!({"model": "m", "system": "s", "messages": [{"role": "user", "content": "hi"}], "stream": true});
        let n1 = t.request(&a, 1);
        t.response(n1, true, &[json!({"role": "assistant", "content": "yo"})], None, None);
        let b = json!({"model": "m", "system": "s", "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}, {"role": "user", "content": "more"}], "stream": true});
        let n2 = t.request(&b, 2);
        t.edit(2, "between turns", b["messages"].as_array().unwrap(), &[json!({"role": "user", "content": "more"})]);
        let c = json!({"model": "m", "system": "s", "messages": [{"role": "user", "content": "more"}], "stream": true});
        // Carried on by another process.
        let mut t = Trace::open(d.path().to_path_buf());
        let n3 = t.request(&c, 3);
        assert_eq!((n1, n2, n3), (1, 2, 3));
        let r = Reader::open(d.path());
        assert_eq!(r.body(2).unwrap(), b);
        assert_eq!(r.body(3).unwrap(), c);
        assert!((1..=3).all(|n| r.check(n)));
        assert_eq!(r.requests[1]["keep"], 1, "only the new items are stored for the second");
        assert_eq!(r.edits[0]["removed"].as_array().unwrap().len(), 2);
        let blobs = std::fs::read_to_string(d.path().join("blobs.jsonl")).unwrap();
        assert_eq!(blobs.matches("\"content\":\"hi\"").count(), 1, "each item once");
        assert!(r.summary().contains("   2     2      3     2  no outcome"), "{}", r.summary());
    }
}
