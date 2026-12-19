//! What prima tells the terminal about itself, for terminals that take it (artty, Rex):
//!
//! - OSC 7501 (Program Status Protocol, rev 0.4): whether prima is idle, working, waiting on the person
//!   (`blocked`, `kind=permission`), done or stopped by an error, with a line of what it is doing. Sent only to a
//!   terminal that answered the `ESC ] 7501 ; ?` query at start, and only on a change.
//! - OSC 7577 (Program Resume Protocol, rev 0.6): how to bring this session back (`prima --resume ID`) when the
//!   terminal restores the pane; sent only when the terminal gave the pane an `OSC7577_TOKEN`, signed with it, again
//!   when the session changes, and withdrawn (`clear=1`) when prima ends normally.

use std::io::Write;
use std::path::Path;

use base64::Engine;
use base64::engine::general_purpose::STANDARD as B64;

/// The query, sent with the start-up probe.
pub const QUERY_7501: &[u8] = b"\x1b]7501;?\x1b\\";

/// Whether the terminal's replies to the start-up probe include its answer to the 7501 query.
pub fn answered_7501(replies: &[u8]) -> bool {
    replies.windows(6).any(|w| w == b"]7501;")
}

/// The most a message may hold, in bytes of UTF-8 (the spec's limit; 2732 in base64).
pub const MSG_BYTES: usize = 2048;

/// The text of a field: no control characters (a line break becomes a space), at most *max* bytes of UTF-8,
/// ending in "…" when cut.
fn clean(text: &str, max: usize) -> String {
    let text: String = text.chars().map(|c| if c.is_control() { ' ' } else { c }).collect::<String>().trim().to_string();
    if text.len() <= max {
        return text;
    }
    let mut end = max - '…'.len_utf8();
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}…", text[..end].trim_end())
}

/// One status, as the terminal gets it.
pub fn status_sequence(state: &str, kind: Option<&str>, msg: &str) -> String {
    let mut s = format!("\x1b]7501;state={state}:app=prima");
    if let Some(k) = kind {
        s.push_str(&format!(":kind={k}"));
    }
    let msg = clean(msg, MSG_BYTES);
    if !msg.is_empty() {
        s.push_str(&format!(":msg={}", B64.encode(msg)));
    }
    s.push_str("\x1b\\");
    s
}

fn write(seq: &str) {
    let mut out = std::io::stdout();
    let _ = out.write_all(seq.as_bytes());
    let _ = out.flush();
}

/// Status kept between sends: only a change is sent.
pub struct Status {
    enabled: bool,
    last: String,
}

impl Status {
    /// Sends only when *enabled* (the terminal answered the query).
    pub fn new(enabled: bool) -> Self {
        Self { enabled, last: String::new() }
    }

    pub fn set(&mut self, state: &str, kind: Option<&str>, msg: &str) {
        if !self.enabled {
            return;
        }
        let seq = status_sequence(state, kind, msg);
        if seq != self.last {
            write(&seq);
            self.last = seq;
        }
    }
}

/// The signed body of a resume record, `<fields>:mac=<hex>`, where the mac is sha256 of the fields, ':' and the
/// token.
fn signed(fields: String, token: &str) -> String {
    use sha2::Digest;
    let mac = sha2::Sha256::digest(format!("{fields}:{token}").as_bytes());
    let hex: String = mac.iter().map(|b| format!("{b:02x}")).collect();
    format!("{fields}:mac={hex}")
}

pub fn resume_sequence(pid: u32, time: u64, argv: &[String], cwd: &Path, token: &str) -> String {
    let argv = argv.iter().map(|a| B64.encode(a)).collect::<Vec<_>>().join(",");
    let fields = format!("pid={pid}:time={time}:argv={argv}:cwd={}", B64.encode(cwd.display().to_string()));
    format!("\x1b]7577;{}\x1b\\", signed(fields, token))
}

pub fn clear_sequence(pid: u32, time: u64, token: &str) -> String {
    format!("\x1b]7577;{}\x1b\\", signed(format!("pid={pid}:time={time}:clear=1"), token))
}

fn now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// How prima is started again: `prima` when that is this program on PATH, else its full path.
fn program() -> String {
    let own = prima_core::mcp::own_command();
    if own == "prima" {
        return own;
    }
    std::env::current_exe().ok().and_then(|p| p.canonicalize().ok()).map(|p| p.display().to_string()).unwrap_or(own)
}

/// Resume records for this pane, when the terminal asked for them.
pub struct Resume {
    token: Option<String>,
    last: Option<String>,
}

impl Resume {
    pub fn from_env() -> Self {
        Self { token: std::env::var("OSC7577_TOKEN").ok().filter(|t| !t.is_empty()), last: None }
    }

    /// The session to resume is *id*, in *cwd*.
    pub fn session(&mut self, id: &str, cwd: &Path) {
        let Some(token) = &self.token else { return };
        if self.last.as_deref() == Some(id) {
            return;
        }
        write(&resume_sequence(std::process::id(), now(), &[program(), "--resume".into(), id.into()], cwd, token));
        self.last = Some(id.to_string());
    }

    /// prima ended as asked: nothing to bring back.
    pub fn clear(&mut self) {
        if let (Some(token), Some(_)) = (&self.token, &self.last) {
            write(&clear_sequence(std::process::id(), now(), token));
            self.last = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn statuses_are_clean_and_base64() {
        let s = status_sequence("blocked", Some("permission"), "run\u{7}it\noutside");
        assert!(s.starts_with("\x1b]7501;state=blocked:app=prima:kind=permission:msg=") && s.ends_with("\x1b\\"), "{s:?}");
        let msg = s.split(":msg=").nth(1).unwrap().trim_end_matches("\x1b\\");
        assert_eq!(String::from_utf8(B64.decode(msg).unwrap()).unwrap(), "run it outside");
        // Up to the spec's 2048 bytes, a longer one visibly cut, never in the middle of a character.
        let long = status_sequence("done", None, &"가".repeat(2000));
        assert!(long.len() <= 4096);
        let msg = String::from_utf8(B64.decode(long.split(":msg=").nth(1).unwrap().trim_end_matches("\x1b\\")).unwrap()).unwrap();
        assert!(msg.len() <= MSG_BYTES && msg.len() > MSG_BYTES - 6 && msg.ends_with('…'), "{}", msg.len());
        let whole = "word ".repeat(400);
        let s = status_sequence("done", None, &whole);
        let msg = String::from_utf8(B64.decode(s.split(":msg=").nth(1).unwrap().trim_end_matches("\x1b\\")).unwrap()).unwrap();
        assert_eq!(msg, whole.trim(), "2000 bytes fit whole");
    }

    #[test]
    fn resume_records_are_signed_as_the_spec_says() {
        // The spec's own example (rev 0.6, nvim), with its token: the mac must come out the same.
        let fields = "pid=74877:time=1795543200:argv=bnZpbQ==,LVM=,L2hvbWUvdXNlci8ubG9jYWwvc3RhdGUvbnZpbS9zZXNzaW9ucy84ZjJjMWQudmlt";
        assert_eq!(
            signed(fields.into(), "dummy-token-replace-me"),
            format!("{fields}:mac=9dbb99bfb856749a87563839d7ce9062818d78cf25909db93f309e0cd3b1909b")
        );
        let s = resume_sequence(42, 1795543200, &["prima".into(), "--resume".into(), "s1".into()], Path::new("/w"), "t");
        assert!(s.starts_with(&format!(
            "\x1b]7577;pid=42:time=1795543200:argv={},{},{}:cwd={}:mac=",
            B64.encode("prima"), B64.encode("--resume"), B64.encode("s1"), B64.encode("/w")
        )) && s.ends_with("\x1b\\"), "{s:?}");
        assert!(clear_sequence(42, 1, "t").contains("pid=42:time=1:clear=1:mac="));
    }
}
