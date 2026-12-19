//! A session directory has two halves. `context/` holds what the model may read and change (its transcript, the
//! full output of its commands); sandboxed commands can write there, so tools that rewrite a file by renaming a
//! temporary one (`sed -i`, `jq … > t && mv t …`) work. `state/` holds what the harness alone owns (the ledger the
//! classifier reads, counters, the last transcript the API accepted); sandboxed commands can neither read nor
//! write it.

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result, bail};

#[derive(Debug, Clone)]
pub struct Session {
    pub id: String,
    pub dir: PathBuf,
}

impl Session {
    pub fn sessions_dir(home: &Path) -> PathBuf {
        home.join("sessions")
    }

    pub fn create(home: &Path) -> Result<Self> {
        let now = SystemTime::now().duration_since(UNIX_EPOCH).unwrap_or_default();
        let id = format!("{}-{:04x}", now.as_secs(), (now.subsec_nanos() ^ std::process::id()) & 0xffff);
        let dir = Self::sessions_dir(home).join(&id);
        let s = Self { id, dir };
        std::fs::create_dir_all(s.outputs_dir())?;
        std::fs::create_dir_all(s.state_dir())?;
        // Canonical paths: the sandbox matches resolved paths, and /tmp is /private/tmp on macOS.
        let dir = s.dir.canonicalize()?;
        Ok(Self { dir, ..s })
    }

    pub fn open(home: &Path, id: &str) -> Result<Self> {
        let dir = Self::sessions_dir(home).join(id);
        if !dir.join("state").is_dir() {
            bail!("no session {id} in {}", Self::sessions_dir(home).display());
        }
        Ok(Self { id: id.to_string(), dir: dir.canonicalize()? })
    }

    /// The most recent session the person had in *cwd* (a subagent's is not one).
    pub fn latest_for(home: &Path, cwd: &Path) -> Result<Option<Self>> {
        Ok(Self::list(home, Some(cwd)).into_iter().next().map(|i| i.session))
    }

    /// The person's sessions, most recently used first; in *cwd* only when given. Subagents' sessions and empty
    /// ones are left out.
    pub fn list(home: &Path, cwd: Option<&Path>) -> Vec<Info> {
        let Ok(entries) = std::fs::read_dir(Self::sessions_dir(home)) else { return vec![] };
        let mut out: Vec<Info> = entries
            .filter_map(|e| e.ok()?.file_name().into_string().ok())
            .filter_map(|id| Self::open(home, &id).ok())
            .filter(|s| !s.is_subagent())
            .filter_map(|s| {
                let workdir = s.workdir()?;
                if cwd.is_some_and(|c| c != workdir) {
                    return None;
                }
                let first = s.first_message()?;
                let used = std::fs::metadata(s.transcript_path()).and_then(|m| m.modified()).ok()?;
                Some(Info { title: s.title(), first, used, workdir, session: s })
            })
            .collect();
        out.sort_by(|a, b| b.used.cmp(&a.used).then(b.session.id.cmp(&a.session.id)));
        out
    }

    /// What the person first asked, from the ledger.
    pub fn first_message(&self) -> Option<String> {
        crate::ledger::Ledger::new(self.ledger_path()).entries().ok()?.into_iter().find_map(|e| match e {
            crate::ledger::Entry::User { text } => Some(text.lines().next().unwrap_or_default().chars().take(120).collect()),
            _ => None,
        })
    }

    pub fn title(&self) -> Option<String> {
        std::fs::read_to_string(self.state_dir().join("title")).ok().map(|t| t.trim().to_string()).filter(|t| !t.is_empty())
    }

    pub fn set_title(&self, title: &str) -> Result<()> {
        std::fs::write(self.state_dir().join("title"), title.trim()).context("naming the session")
    }

    /// Mark this session as a subagent's, which `-c` and the picker skip.
    pub fn mark_subagent(&self) -> Result<()> {
        std::fs::write(self.state_dir().join("subagent"), "").context("marking a subagent session")
    }

    /// A subagent's session: marked, or (from before the mark) a ledger with a delegated task.
    pub fn is_subagent(&self) -> bool {
        self.state_dir().join("subagent").exists()
            || std::fs::read_to_string(self.ledger_path()).is_ok_and(|l| l.contains("\"kind\":\"delegated\""))
    }

    /// A copy of this session under a new id, to go on from where it is; this one stays as it was. The copy keeps
    /// everything, the ledger and the auto-mode counters included.
    pub fn fork(&self, home: &Path) -> Result<Self> {
        let new = Self::create(home)?;
        copy_dir(&self.dir, &new.dir).context("copying the session")?;
        // Named as the original is shown: its title, else its first message.
        if let Some(t) = self.title().or_else(|| self.first_message().map(|m| m.lines().next().unwrap_or_default().chars().take(80).collect())) {
            new.set_title(&format!("{t} (fork)"))?;
        }
        Ok(new)
    }

    /// Move the session to `$PRIMA_HOME/trash/`.
    pub fn trash(&self, home: &Path) -> Result<()> {
        let dest = home.join("trash/sessions");
        std::fs::create_dir_all(&dest)?;
        std::fs::rename(&self.dir, dest.join(&self.id)).context("moving the session to the trash")
    }

    pub fn context_dir(&self) -> PathBuf {
        self.dir.join("context")
    }
    pub fn transcript_path(&self) -> PathBuf {
        self.context_dir().join("transcript.json")
    }
    pub fn outputs_dir(&self) -> PathBuf {
        self.context_dir().join("outputs")
    }
    pub fn state_dir(&self) -> PathBuf {
        self.dir.join("state")
    }
    pub fn ledger_path(&self) -> PathBuf {
        self.state_dir().join("ledger.jsonl")
    }
    pub fn last_good_path(&self) -> PathBuf {
        self.state_dir().join("transcript.last_good.json")
    }
    pub fn meta_path(&self) -> PathBuf {
        self.state_dir().join("meta.json")
    }

    pub fn set_workdir(&self, cwd: &Path) -> Result<()> {
        std::fs::write(self.state_dir().join("workdir"), cwd.to_string_lossy().as_bytes())
            .context("recording the session's working directory")
    }

    /// The provider a session's transcript is written for: recorded on first use, checked after. A transcript in one
    /// service's format cannot be sent to another.
    pub fn pin_provider(&self, provider: &str) -> Result<()> {
        let p = self.state_dir().join("provider");
        match std::fs::read_to_string(&p).ok().or_else(|| self.provider()) {
            Some(old) if old.trim() == provider => {
                if !p.exists() {
                    std::fs::write(&p, provider)?;
                }
                Ok(())
            }
            Some(old) => bail!(
                "session {} was written for provider {}, not {provider}; start a new session (or pass --provider {})",
                self.id,
                old.trim(),
                old.trim()
            ),
            None => std::fs::write(&p, provider).context("recording the session's provider"),
        }
    }

    /// The provider the transcript is written for. Sessions from before providers were recorded are Anthropic's.
    pub fn provider(&self) -> Option<String> {
        if let Ok(s) = std::fs::read_to_string(self.state_dir().join("provider")) {
            return Some(s.trim().to_string());
        }
        let has_history = std::fs::read(self.transcript_path())
            .ok()
            .and_then(|b| crate::transcript::parse(&b).ok())
            .is_some_and(|m| !m.is_empty());
        has_history.then(|| "anthropic".to_string())
    }

    pub fn workdir(&self) -> Option<PathBuf> {
        std::fs::read_to_string(self.state_dir().join("workdir")).ok().map(PathBuf::from)
    }
}

/// A session in a list: what it is called and when it was last used.
#[derive(Debug, Clone)]
pub struct Info {
    pub session: Session,
    pub title: Option<String>,
    pub first: String,
    pub used: SystemTime,
    pub workdir: PathBuf,
}

impl Info {
    pub fn name(&self) -> &str {
        self.title.as_deref().unwrap_or(&self.first)
    }
}

/// A note for the model at the session's next message, kept on disk until a process opens the session and takes it
/// up (`state/notes.json`, a list of strings).
pub fn add_pending_note(state_dir: &Path, note: &str) -> Result<()> {
    let path = state_dir.join("notes.json");
    let mut notes: Vec<String> = std::fs::read(&path).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
    notes.push(note.to_string());
    std::fs::write(&path, serde_json::to_vec(&notes)?)?;
    Ok(())
}

/// The notes waiting for the model; they stay on disk until [`clear_pending_notes`] (once given to it).
pub fn pending_notes(state_dir: &Path) -> Vec<String> {
    std::fs::read(state_dir.join("notes.json")).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default()
}

pub fn clear_pending_notes(state_dir: &Path) {
    let _ = std::fs::remove_file(state_dir.join("notes.json"));
}

fn copy_dir(from: &Path, to: &Path) -> std::io::Result<()> {
    std::fs::create_dir_all(to)?;
    for e in std::fs::read_dir(from)? {
        let e = e?;
        let (src, dst) = (e.path(), to.join(e.file_name()));
        let t = e.file_type()?;
        if t.is_dir() {
            copy_dir(&src, &dst)?;
        } else if t.is_file() {
            std::fs::copy(&src, &dst)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ledger::{Entry, Ledger};

    fn session_with(home: &Path, cwd: &Path, first: &str) -> Session {
        let s = Session::create(home).unwrap();
        s.set_workdir(cwd).unwrap();
        Ledger::new(s.ledger_path()).append(Entry::User { text: first.into() }).unwrap();
        std::fs::write(s.transcript_path(), "{\"messages\": []}").unwrap();
        std::thread::sleep(std::time::Duration::from_millis(20));
        s
    }

    #[test]
    fn listing_forking_naming_and_trashing() {
        let d = tempfile::tempdir().unwrap();
        let home = d.path();
        let (a, b) = (Path::new("/work/a"), Path::new("/work/b"));
        let one = session_with(home, a, "first in a");
        let sub = session_with(home, a, "a subagent's task");
        sub.mark_subagent().unwrap();
        let two = session_with(home, b, "first in b");
        Session::create(home).unwrap().set_workdir(a).unwrap(); // never used: left out
        assert_eq!(Session::latest_for(home, a).unwrap().unwrap().id, one.id, "a subagent's session is not continued");
        assert_eq!(Session::list(home, None).iter().map(|i| i.session.id.clone()).collect::<Vec<_>>(), [two.id.clone(), one.id.clone()]);
        one.set_title("refactor").unwrap();
        let f = one.fork(home).unwrap();
        assert_ne!(f.id, one.id);
        assert_eq!(f.title().as_deref(), Some("refactor (fork)"));
        assert_eq!(f.first_message().as_deref(), Some("first in a"));
        assert_eq!(f.workdir().as_deref(), Some(a));
        two.trash(home).unwrap();
        assert!(home.join("trash/sessions").join(&two.id).is_dir());
        assert!(Session::list(home, Some(b)).is_empty());
    }
}
