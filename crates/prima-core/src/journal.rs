//! What the person was shown, kept for showing it again. The transcript is the model's context, which the model
//! edits and compaction summarizes; the journal only grows, so a resumed session, an export or an editor's view of
//! it still has everything that happened. It lives in `state/`, out of the model's reach: it holds what the model
//! removed from its context.
//!
//! One JSON object per line. A rewind does not rewrite the file: it appends a marker that hides what came after the
//! point it went back to. A session from before the journal gets one, seeded from its transcript, when first opened.

use crate::api::Shown;
use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::io::Write;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Entry {
    /// A message: the person's as typed, or the parent agent's (a subagent's session). `id` is the message's for an
    /// editor (ACP), `key` the editor's idempotency key it came with; a line written before them has neither.
    User {
        text: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        key: Option<String>,
        /// The agent that started this session (a subagent's) said it, not the person.
        #[serde(default, skip_serializing_if = "std::ops::Not::not")]
        parent: bool,
    },
    Assistant {
        text: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<String>,
    },
    /// The context was summarized: what the person is told, and the summary the model now has instead.
    Compaction { id: String, text: String, summary: String },
    Call { id: String, input: Value },
    /// How a call was decided: whether it ran, and where (sandbox, outside it, refused and why).
    Decision { id: String, ran: bool, how: String },
    Result { id: String, output: String, ok: bool },
    /// Something the harness did to the conversation: an edit, a compaction, a subagent's report.
    Note { text: String },
    /// Hide everything from line *to* on (a rewind to before the message written there).
    Rewind { to: usize },
    /// Hide everything before this line (a rewind in a session whose journal was seeded from its transcript).
    Reset,
}

pub struct Journal {
    path: PathBuf,
}

impl Journal {
    pub fn new(state_dir: &Path) -> Self {
        Self { path: state_dir.join("journal.jsonl") }
    }

    pub fn exists(&self) -> bool {
        self.path.exists()
    }

    pub fn append(&self, e: &Entry) -> Result<()> {
        self.append_all(std::slice::from_ref(e))
    }

    pub fn append_all(&self, es: &[Entry]) -> Result<()> {
        let mut text = String::new();
        for e in es {
            text.push_str(&serde_json::to_string(e)?);
            text.push('\n');
        }
        // A line cut short by a crash is ended first, so the entry after it is not glued to it.
        let cut = std::fs::read(&self.path).is_ok_and(|b| b.last().is_some_and(|c| *c != b'\n'));
        if cut {
            text.insert(0, '\n');
        }
        let mut f = std::fs::OpenOptions::new().create(true).append(true).open(&self.path)?;
        f.write_all(text.as_bytes())?;
        Ok(())
    }

    /// How many lines it has: where the next entry goes.
    pub fn len(&self) -> usize {
        std::fs::read_to_string(&self.path).map(|t| t.lines().count()).unwrap_or(0)
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The entries still shown, each with its line, rewinds applied. A line cut short by a crash is skipped.
    pub fn entries(&self) -> Vec<(usize, Entry)> {
        let text = std::fs::read_to_string(&self.path).unwrap_or_default();
        let mut out: Vec<(usize, Entry)> = Vec::new();
        for (n, line) in text.lines().enumerate() {
            match serde_json::from_str::<Entry>(line) {
                Ok(Entry::Rewind { to }) => out.retain(|(m, _)| *m < to),
                Ok(Entry::Reset) => out.clear(),
                Ok(e) => out.push((n, e)),
                Err(_) => {}
            }
        }
        out
    }

    /// The message that came with idempotency key *key*, if one did.
    pub fn message_for_key(&self, key: &str) -> Option<String> {
        self.entries().into_iter().find_map(|(n, e)| match e {
            Entry::User { key: Some(k), id, .. } if k == key => Some(id.unwrap_or_else(|| line_id(n))),
            _ => None,
        })
    }

    /// The conversation as shown. A decision or result belongs to the latest call with its id: ids can repeat.
    pub fn shown(&self) -> Vec<Shown> {
        let mut out = Vec::new();
        let mut calls: std::collections::HashMap<String, usize> = Default::default();
        for (_, e) in self.entries() {
            match e {
                Entry::User { text, .. } => out.push(Shown::User(text)),
                Entry::Assistant { text, .. } => out.push(Shown::Assistant(text)),
                Entry::Compaction { text, .. } => out.push(Shown::Note(text)),
                Entry::Call { id, input } => {
                    calls.insert(id.clone(), out.len());
                    out.push(Shown::call(&id, input));
                }
                Entry::Decision { id, ran: r, how: h } => {
                    if let Some(Shown::Call { ran, how, .. }) = calls.get(&id).and_then(|i| out.get_mut(*i)) {
                        *ran = Some(r);
                        *how = Some(h);
                    }
                }
                Entry::Result { id, output, ok } => {
                    if let Some(Shown::Call { result, .. }) = calls.get(&id).and_then(|i| out.get_mut(*i)) {
                        *result = Some((output, ok));
                    }
                }
                Entry::Note { text } => out.push(Shown::Note(text)),
                Entry::Rewind { .. } | Entry::Reset => {}
            }
        }
        out
    }
}

/// The id of the message on line *n* when it was written without one.
pub fn line_id(n: usize) -> String {
    format!("j{n}")
}

/// A new message id: unique within this process and across runs.
pub fn new_id(prefix: &str) -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    static N: AtomicU64 = AtomicU64::new(0);
    let t = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos()).unwrap_or(0);
    format!("{prefix}{t:x}{:x}", N.fetch_add(1, Ordering::Relaxed))
}

/// Journal entries for a conversation shown from a transcript (a session from before the journal, or one
/// rewound past where its journal began).
pub fn from_shown(shown: &[Shown]) -> Vec<Entry> {
    shown
        .iter()
        .filter_map(|s| match s {
            Shown::User(t) if t.starts_with("<context>") || t.starts_with("[harness]") => None,
            Shown::User(t) => Some(Entry::User { text: t.clone(), id: None, key: None, parent: false }),
            Shown::Assistant(t) => Some(Entry::Assistant { text: t.clone(), id: None }),
            Shown::Call { id, input, .. } => Some(Entry::Call { id: id.clone(), input: input.clone() }),
            Shown::Note(t) => Some(Entry::Note { text: t.clone() }),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn rewinds_hide_what_came_after_and_a_cut_line_is_skipped() {
        let d = tempfile::tempdir().unwrap();
        let j = Journal::new(d.path());
        j.append(&Entry::User { text: "one".into(), id: None, key: None, parent: false }).unwrap();
        j.append(&Entry::Call { id: "c1".into(), input: json!({"command": "ls"}) }).unwrap();
        j.append(&Entry::Result { id: "c1".into(), output: "a b".into(), ok: true }).unwrap();
        let second = j.len();
        j.append(&Entry::User { text: "two".into(), id: None, key: None, parent: false }).unwrap();
        j.append(&Entry::Assistant { text: "reply".into(), id: None }).unwrap();
        j.append(&Entry::Rewind { to: second }).unwrap();
        j.append(&Entry::User { text: "two again".into(), id: None, key: None, parent: false }).unwrap();
        std::fs::OpenOptions::new().append(true).open(d.path().join("journal.jsonl")).unwrap().write_all(b"{\"kind\":\"assis").unwrap();
        j.append(&Entry::Assistant { text: "after the cut".into(), id: None }).unwrap();
        let shown = j.shown();
        assert_eq!(shown.len(), 4, "{shown:?}");
        assert_eq!(shown[0], Shown::User("one".into()));
        assert!(matches!(&shown[1], Shown::Call { result: Some((o, true)), ran: None, .. } if o == "a b"));
        assert_eq!(shown[2], Shown::User("two again".into()));
        assert_eq!(shown[3], Shown::Assistant("after the cut".into()));
    }

    #[test]
    fn a_repeated_call_id_gets_its_own_outcome() {
        let d = tempfile::tempdir().unwrap();
        let j = Journal::new(d.path());
        j.append_all(&[
            Entry::Call { id: "e1".into(), input: json!({"command": "a"}) },
            Entry::Result { id: "e1".into(), output: "first".into(), ok: true },
            Entry::Call { id: "e1".into(), input: json!({"command": "b"}) },
            Entry::Decision { id: "e1".into(), ran: false, how: "refused".into() },
        ])
        .unwrap();
        let shown = j.shown();
        assert!(matches!(&shown[0], Shown::Call { result: Some((o, true)), ran: None, .. } if o == "first"));
        assert!(matches!(&shown[1], Shown::Call { result: None, ran: Some(false), .. }), "{shown:?}");
    }

    #[test]
    fn a_reset_starts_over() {
        let d = tempfile::tempdir().unwrap();
        let j = Journal::new(d.path());
        j.append_all(&[Entry::User { text: "old".into(), id: None, key: None, parent: false }, Entry::Reset, Entry::User { text: "new".into(), id: None, key: None, parent: false }]).unwrap();
        assert_eq!(j.shown(), vec![Shown::User("new".into())]);
    }
}
