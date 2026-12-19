//! Hooks: the person's own programs, called at fixed points with one JSON object on stdin, answering with one
//! JSON object on stdout. Set only in `$PRIMA_HOME/config.toml`, which commands cannot write, and run as the person,
//! outside the sandbox, in `$PRIMA_HOME`: a repository can neither name one nor plant code where one starts.
//!
//! A hook decides one thing; prima keeps everything around it. For `before_compact`, prima still chooses the cut,
//! archives the original, checks that the summary makes the context smaller, and never lets the summary near the
//! reviewer's ledger.
//!
//! `before_compact` gets `{"event": "before_compact", "session", "provider", "model", "context_tokens", "prompt",
//! "summarize": [items], "keep": [items], "rendered"}` (`rendered` is the summarized part as the built-in
//! summarizer sees it) and answers one of:
//! - `{"action": "summary", "summary": "...", "cost_usd": 0.01}`: use this summary (`cost_usd` is optional, and
//!   goes on the session's meter);
//! - `{"action": "skip", "reason": "..."}`: do not compact this time;
//! - `{"action": "default"}`, or nothing at all: let prima write the summary itself.
//!
//! A hook that fails, times out or answers something else skips the compaction: the transcript stays as it was.

use std::path::Path;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Hook {
    /// The program and its arguments; `~/` is expanded. Not run through a shell.
    pub command: Vec<String>,
    /// Unset: 300 s for `before_compact`, 30 s for `pre_bash`.
    #[serde(default)]
    pub timeout_s: Option<u64>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Hooks {
    pub before_compact: Option<Hook>,
    pub pre_bash: Option<Hook>,
    /// Observers: told, never asked. They run in the background, their output is ignored, and one that fails or
    /// times out changes nothing.
    pub session_start: Option<Hook>,
    pub turn_start: Option<Hook>,
    pub turn_end: Option<Hook>,
    pub post_bash: Option<Hook>,
}

/// Tell an observer hook *input*, in the background (30 s unless it sets its own timeout); nothing it says or does
/// comes back.
pub fn observe(hook: Option<&Hook>, home: &Path, input: Value) {
    let (Some(hook), Ok(rt)) = (hook.cloned(), tokio::runtime::Handle::try_current()) else { return };
    let home = home.to_path_buf();
    rt.spawn(async move {
        let _ = call(&hook, &home, &input, 30).await;
    });
}

/// What a `before_compact` hook decided.
#[derive(Debug, Clone, PartialEq)]
pub enum Compact {
    Summary { text: String, cost_usd: f64 },
    Skip(String),
    Default,
}

/// Most a hook may print: a summary, not a transcript.
const MAX_ANSWER: u64 = 4 << 20;

/// Run *hook* with *input* on stdin; its stdout parsed as one JSON value, or `Null` when it printed nothing.
/// *default_timeout* applies when the hook sets none.
pub async fn call(hook: &Hook, home: &Path, input: &Value, default_timeout: u64) -> Result<Value> {
    let timeout_s = hook.timeout_s.unwrap_or(default_timeout);
    let Some((exe, args)) = hook.command.split_first() else { bail!("the hook's command is empty") };
    std::fs::create_dir_all(home).ok();
    let mut child = tokio::process::Command::new(crate::config::expand(exe))
        .args(args.iter().map(|a| crate::config::expand(a)))
        .current_dir(home)
        .env("PRIMA_HOME", home)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .kill_on_drop(true)
        .spawn()
        .with_context(|| format!("starting {exe}"))?;
    let mut stdin = child.stdin.take().unwrap();
    let mut stdout = child.stdout.take().unwrap();
    let mut stderr = child.stderr.take().unwrap();
    let err_task = tokio::spawn(async move {
        let mut err = Vec::new();
        let _ = (&mut stderr).take(64 << 10).read_to_end(&mut err).await;
        String::from_utf8_lossy(&err).into_owned()
    });
    let body = format!("{input}\n").into_bytes();
    // Written while the answer is read: a large input would otherwise fill the pipe while the hook writes.
    let writer = async move {
        let _ = stdin.write_all(&body).await;
        drop(stdin);
    };
    let reader = async {
        let mut out = Vec::new();
        (&mut stdout).take(MAX_ANSWER + 1).read_to_end(&mut out).await?;
        let status = child.wait().await?;
        let err = err_task.await.unwrap_or_default();
        anyhow::Ok((out, err, status))
    };
    let run = async { tokio::join!(writer, reader).1 };
    let (out, err, status) = tokio::time::timeout(Duration::from_secs(timeout_s), run)
        .await
        .map_err(|_| anyhow::anyhow!("no answer within {timeout_s}s"))??;
    let tail: String = err.trim().chars().rev().take(500).collect::<Vec<_>>().into_iter().rev().collect();
    if !status.success() {
        bail!("it exited with {status}{}", if tail.is_empty() { String::new() } else { format!(": {tail}") });
    }
    if out.len() as u64 > MAX_ANSWER {
        bail!("its answer is over {} MB", MAX_ANSWER >> 20);
    }
    let text = String::from_utf8_lossy(&out);
    if text.trim().is_empty() {
        return Ok(Value::Null);
    }
    serde_json::from_str(text.trim()).context("its answer is not one JSON value")
}

/// Read a `pre_bash` answer: `Some(reason)` refuses the command. The hook can only refuse; anything it allows
/// still goes to the sandbox and the review as usual.
pub fn pre_bash_answer(v: &Value) -> Result<Option<String>> {
    if v.is_null() {
        return Ok(None);
    }
    match v["action"].as_str() {
        Some("refuse") => Ok(Some(v["reason"].as_str().filter(|r| !r.trim().is_empty()).unwrap_or("no reason given").to_string())),
        Some("continue") => Ok(None),
        other => bail!("unknown action {other:?}; expected refuse or continue"),
    }
}

/// Read a `before_compact` answer.
pub fn compact_answer(v: &Value) -> Result<Compact> {
    if v.is_null() {
        return Ok(Compact::Default);
    }
    Ok(match v["action"].as_str() {
        Some("summary") => {
            let text = v["summary"].as_str().map(str::trim).unwrap_or_default();
            if text.is_empty() {
                bail!("the action is summary but there is no summary");
            }
            let cost_usd = v["cost_usd"].as_f64().filter(|c| c.is_finite() && *c >= 0.0).unwrap_or(0.0);
            Compact::Summary { text: text.to_string(), cost_usd }
        }
        Some("skip") => Compact::Skip(v["reason"].as_str().unwrap_or("the hook said so").to_string()),
        Some("default") => Compact::Default,
        other => bail!("unknown action {other:?}; expected summary, skip or default"),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn sh(script: &str) -> Hook {
        Hook { command: vec!["/bin/sh".into(), "-c".into(), script.into()], timeout_s: Some(10) }
    }

    #[tokio::test]
    async fn a_hook_reads_its_input_and_answers() {
        let d = tempfile::tempdir().unwrap();
        // Big enough to fill a pipe: the input must be written while the answer is read.
        let input = json!({"event": "before_compact", "rendered": "r".repeat(300_000)});
        let h = sh(r#"n=$(wc -c | tr -d ' '); printf '{"action":"summary","summary":"got %s bytes in %s","cost_usd":0.5}' "$n" "$PWD""#);
        let v = call(&h, d.path(), &input, 300).await.unwrap();
        let Compact::Summary { text, cost_usd } = compact_answer(&v).unwrap() else { panic!("{v}") };
        assert!(text.starts_with("got 3000") && text.contains(&d.path().canonicalize().unwrap().display().to_string()), "{text}");
        assert_eq!(cost_usd, 0.5);
    }

    #[tokio::test]
    async fn silence_is_the_default_and_failures_are_errors() {
        let d = tempfile::tempdir().unwrap();
        let v = call(&sh("cat > /dev/null"), d.path(), &json!({}), 300).await.unwrap();
        assert_eq!(compact_answer(&v).unwrap(), Compact::Default);
        let v = call(&sh(r#"echo '{"action":"skip","reason":"busy"}'"#), d.path(), &json!({}), 300).await.unwrap();
        assert_eq!(compact_answer(&v).unwrap(), Compact::Skip("busy".into()));
        let e = call(&sh("echo oops >&2; exit 3"), d.path(), &json!({}), 300).await.unwrap_err().to_string();
        assert!(e.contains("oops"), "{e}");
        assert!(call(&sh("echo not json"), d.path(), &json!({}), 300).await.is_err());
        assert!(compact_answer(&json!({"action": "summary", "summary": " "})).is_err());
        assert!(compact_answer(&json!({"action": "rewrite"})).is_err());
        assert_eq!(pre_bash_answer(&json!({"action": "refuse", "reason": "no pushes"})).unwrap().as_deref(), Some("no pushes"));
        assert_eq!(pre_bash_answer(&Value::Null).unwrap(), None);
        assert_eq!(pre_bash_answer(&json!({"action": "continue"})).unwrap(), None);
        assert!(pre_bash_answer(&json!({"action": "allow"})).is_err(), "there is no allow: it cannot skip the review");
        let slow = Hook { command: vec!["/bin/sh".into(), "-c".into(), "sleep 30".into()], timeout_s: Some(1) };
        let t = std::time::Instant::now();
        assert!(call(&slow, d.path(), &json!({}), 300).await.unwrap_err().to_string().contains("within 1s"));
        assert!(t.elapsed() < Duration::from_secs(10));
    }
}
