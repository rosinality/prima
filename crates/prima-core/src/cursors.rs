//! Points in a session's conversation it can be forked from or rewound to, for an editor (ACP's draft cursors).
//!
//! They are the points prima's own rewind has: just before each message the person sent (each has a snapshot
//! record saying how much of the transcript came before it, with its digest, and where its line is in the
//! journal), and just after each turn's last reply, which is the same place as before the next message, or the end.
//! A point is good only while the transcript before it is as it was: an edit or a compaction since leaves it
//! unusable.

use std::path::Path;

use anyhow::{Context, Result, bail};

use crate::journal::{Entry, Journal, line_id};
use crate::session::Session;
use crate::snapshot::{self, Record};
use crate::transcript;

#[derive(Debug, Clone, PartialEq)]
pub struct Cursor {
    pub id: String,
    /// `user_message` or `agent_message`.
    pub kind: &'static str,
    pub message_id: String,
    /// `before` or `after`.
    pub position: &'static str,
    /// The record to cut at (the person's message there and all after it go); `None` is the end: everything kept.
    pub at: Option<usize>,
    /// Whether the transcript before it is unchanged, so that it can be forked from or rewound to.
    pub intact: bool,
}

fn intact(r: &Record, messages: &[serde_json::Value]) -> bool {
    r.messages + usize::from(r.tail.is_some()) <= messages.len()
        && serde_json::to_vec(&messages[..r.messages]).is_ok_and(|b| transcript::sha(&b) == r.prefix)
        && !r.full.is_empty()
}

/// The session's cursors, in order. *messages* is its transcript.
pub fn cursors(state_dir: &Path, messages: &[serde_json::Value]) -> Vec<Cursor> {
    let records = snapshot::records(state_dir);
    let entries = Journal::new(state_dir).entries();
    // Where each record's message is in the journal, while it is still shown.
    let lines: Vec<Option<usize>> = records.iter().map(|r| r.journal.filter(|l| entries.iter().any(|(n, _)| n == l))).collect();
    let mut out = Vec::new();
    for (i, r) in records.iter().enumerate() {
        let Some(line) = lines[i] else { continue };
        let Some(user_id) = entries.iter().find_map(|(n, e)| match e {
            Entry::User { id, .. } if *n == line => Some(id.clone().unwrap_or_else(|| line_id(*n))),
            _ => None,
        }) else {
            continue;
        };
        out.push(Cursor { id: format!("m{i}"), kind: "user_message", message_id: user_id, position: "before", at: Some(i), intact: intact(r, messages) });
        // After this turn's last reply: before the next message, or the end.
        let next = lines.get(i + 1).copied().flatten();
        let last_reply = entries.iter().rev().find_map(|(n, e)| match e {
            Entry::Assistant { id, .. } if *n > line && next.is_none_or(|x| *n < x) => Some(id.clone().unwrap_or_else(|| line_id(*n))),
            _ => None,
        });
        if let Some(reply) = last_reply {
            let (at, ok) = match records.get(i + 1) {
                Some(nr) if next.is_some() => (Some(i + 1), intact(nr, messages)),
                _ => (None, true),
            };
            out.push(Cursor { id: format!("a{i}"), kind: "agent_message", message_id: reply, position: "after", at, intact: ok });
        }
    }
    out
}

/// A copy of *src* to go on from: the whole conversation, or (*at*) only what came before the person's message
/// there. In another folder (*cwd*) it works there; snapshots of the original's folder are left behind. The copy
/// does not take the original's subagents.
pub fn fork(home: &Path, src: &Session, at: Option<usize>, cwd: Option<&Path>) -> Result<Session> {
    let new = src.fork(home)?;
    let state = new.state_dir();
    let _ = std::fs::remove_file(state.join("subagents.json"));
    if let Some(i) = at {
        let records = snapshot::records(&state);
        let Some(r) = records.get(i).cloned() else { bail!("no such point in the conversation") };
        let messages = transcript::read_bytes(&new.transcript_path()).map(|b| transcript::parse(&b)).transpose()?.unwrap_or_default();
        if !intact(&r, &messages) {
            bail!("the conversation before that point has changed since (an edit or a compaction)");
        }
        transcript::save(&new.transcript_path(), &r.cut(&messages))?;
        let _ = std::fs::copy(new.transcript_path(), new.last_good_path());
        snapshot::truncate_records(&state, i)?;
        let line = r.journal.context("that point has no place in the journal")?;
        Journal::new(&state).append(&Entry::Rewind { to: line })?;
    }
    if let Some(cwd) = cwd
        && src.workdir().as_deref() != Some(cwd)
    {
        new.set_workdir(cwd)?;
        // The model learns of it at the copy's next message, whichever process opens it.
        if let Some(was) = src.workdir() {
            crate::session::add_pending_note(&state, &format!(
                "[harness] This session is a copy of another, and works in {} (the original was in {}): commands run here, and paths from before may not apply.",
                cwd.display(),
                was.display()
            ))?;
        }
        // The snapshots belong to the original folder: none of them is put back here.
        let records: Vec<String> = snapshot::records(&state)
            .into_iter()
            .map(|r| serde_json::to_string(&Record { tree: String::new(), ..r }))
            .collect::<Result<_, _>>()?;
        let mut text = records.join("\n");
        if !text.is_empty() {
            text.push('\n');
        }
        std::fs::write(snapshot::records_path(&state), text)?;
    }
    Ok(new)
}
