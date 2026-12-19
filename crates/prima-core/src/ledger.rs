//! The harness's own append-only record of what the person asked and which commands ran. The auto-mode classifier
//! reads this, never `transcript.json`: the model can rewrite its transcript, so a forged "the user approved this"
//! or a deleted refusal there must not reach the reviewer. Tool output and the model's own text are not recorded
//! here at all, so a hostile file or web page has no direct channel to the classifier.

use std::io::Write;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::Result;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Entry {
    /// A message the person typed.
    User { text: String },
    /// The task another prima agent (the parent) gave this one, when it runs as a subagent: the agent's words, not
    /// the person's.
    Delegated { text: String },
    /// A command the model ran or asked to run, with what was decided about it.
    Command { command: String, escalate: bool, decision: String, reason: Option<String> },
    /// MCP servers an ACP client (the editor) supplied for the session: their names and what each runs or reaches
    /// (no environment, header or argument values). Not the person's own setup: an editor may read them from a
    /// project's files.
    ClientMcp { servers: Vec<(String, String)> },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Line {
    ts: u64,
    #[serde(flatten)]
    entry: Entry,
}

#[derive(Debug, Clone)]
pub struct Ledger {
    path: PathBuf,
}

impl Ledger {
    pub fn new(path: PathBuf) -> Self {
        Self { path }
    }

    pub fn path(&self) -> &std::path::Path {
        &self.path
    }

    pub fn append(&self, entry: Entry) -> Result<()> {
        let ts = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default().as_secs();
        let mut f = std::fs::OpenOptions::new().create(true).append(true).open(&self.path)?;
        writeln!(f, "{}", serde_json::to_string(&Line { ts, entry })?)?;
        Ok(())
    }

    pub fn entries(&self) -> Result<Vec<Entry>> {
        let text = match std::fs::read_to_string(&self.path) {
            Ok(t) => t,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(vec![]),
            Err(e) => return Err(e.into()),
        };
        Ok(text.lines().filter_map(|l| serde_json::from_str::<Line>(l).ok()).map(|l| l.entry).collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip() {
        let d = tempfile::tempdir().unwrap();
        let l = Ledger::new(d.path().join("ledger.jsonl"));
        l.append(Entry::User { text: "fix the test".into() }).unwrap();
        l.append(Entry::Command { command: "ls".into(), escalate: false, decision: "sandboxed".into(), reason: None })
            .unwrap();
        let e = l.entries().unwrap();
        assert_eq!(e.len(), 2);
        assert_eq!(e[0], Entry::User { text: "fix the test".into() });
    }
}
