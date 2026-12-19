//! Runs one bash command: combined output to a file the model can read later, the model's own timeout, the whole
//! process group killed on timeout or interrupt.

use std::path::{Path, PathBuf};
use std::process::Stdio;
use std::time::{Duration, Instant};

use anyhow::Result;
use tokio_util::sync::CancellationToken;

use crate::config::SandboxConfig;
use crate::sandbox::{self, Paths, Profile};

#[derive(Debug, Clone)]
pub struct Outcome {
    /// The output as the model sees it (truncated in the middle if long).
    pub shown: String,
    pub exit_code: Option<i32>,
    pub killed_after_s: Option<u64>,
    pub cancelled: bool,
    pub duration_s: f64,
    pub output_file: PathBuf,
}

impl Outcome {
    pub fn result_text(&self) -> String {
        let tail = if let Some(t) = self.killed_after_s {
            format!("[killed after {t}s timeout]")
        } else if self.cancelled {
            "[interrupted by the person]".to_string()
        } else {
            format!("[exit {}, {:.1}s]", self.exit_code.unwrap_or(-1), self.duration_s)
        };
        if self.shown.trim().is_empty() { tail } else { format!("{}\n{tail}", self.shown.trim_end_matches('\n')) }
    }
}

/// Variables that carry credentials are kept from every command; a sandboxed one also loses the common
/// secret-shaped names, since it has no network to use them on anyway.
pub fn child_env(profile: Profile, also: &[String]) -> Vec<(String, String)> {
    std::env::vars()
        .filter(|(k, _)| {
            let u = k.to_uppercase();
            // `also`: names, or patterns with `*` (the person's shell_environment_policy).
            let listed = also.iter().any(|a| a.eq_ignore_ascii_case(k) || (a.contains('*') && crate::gate::wildcard(&a.to_uppercase(), &u)));
            if crate::provider::KEY_ENVS.contains(&u.as_str()) || listed || u.starts_with("PRIMA_") && u != "PRIMA_SESSION" {
                return false;
            }
            if profile == Profile::Contained {
                return !["KEY", "SECRET", "TOKEN", "PASSWORD"].iter().any(|p| u.contains(p));
            }
            true
        })
        .collect()
}

pub fn truncate_middle(text: &str, limit: usize, full: &Path) -> String {
    if text.chars().count() <= limit {
        return text.to_string();
    }
    let half = limit / 2;
    let head: String = text.chars().take(half).collect();
    let tail: String = text.chars().rev().take(half).collect::<Vec<_>>().into_iter().rev().collect();
    let omitted = text.chars().count() - 2 * half;
    format!("{head}\n…[{omitted} characters omitted; full output: {}]…\n{tail}", full.display())
}

pub struct Run<'a> {
    /// More variables to keep from the command (a custom `api_key_env`).
    pub secret_envs: &'a [String],
    pub command: &'a str,
    pub timeout_s: u64,
    pub profile: Profile,
    pub paths: &'a Paths,
    pub sandbox: &'a SandboxConfig,
    pub output_file: PathBuf,
    pub max_chars: usize,
    pub session_dir: &'a Path,
    /// Answers the command's requests to prima itself (a subagent), on an inherited pair of pipes.
    pub broker: Option<std::sync::Arc<dyn crate::broker::Broker>>,
    /// Told the output as it is written, for an interface that shows it live.
    pub on_output: Option<OutputFn>,
    /// Set while the command waits on the person (a question it asked): its timeout does not run out meanwhile.
    pub hold: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    /// The proxy for listed hosts (with `paths.proxy_port`): a contained command reaches the network through it.
    pub proxy: Option<std::sync::Arc<crate::netproxy::Rules>>,
}

pub type OutputFn = std::sync::Arc<dyn Fn(&[u8]) + Send + Sync>;

/// Read what is added to *path* every 100 ms and hand it on; returns when *stop* is cancelled, after a last read.
async fn tail(path: PathBuf, on_output: OutputFn, stop: CancellationToken) {
    use tokio::io::{AsyncReadExt, AsyncSeekExt};
    let Ok(mut f) = tokio::fs::File::open(&path).await else { return };
    let mut pos = 0u64;
    let mut buf = vec![0u8; 64 * 1024];
    loop {
        let last = stop.is_cancelled();
        loop {
            if f.seek(std::io::SeekFrom::Start(pos)).await.is_err() {
                return;
            }
            match f.read(&mut buf).await {
                Ok(0) | Err(_) => break,
                Ok(n) => {
                    pos += n as u64;
                    on_output(&buf[..n]);
                }
            }
        }
        if last {
            return;
        }
        tokio::select! {
            _ = tokio::time::sleep(Duration::from_millis(100)) => {}
            _ = stop.cancelled() => {}
        }
    }
}

pub async fn run(r: Run<'_>, cancel: &CancellationToken) -> Result<Outcome> {
    let argv = sandbox::argv(r.profile, r.paths, r.sandbox, r.command);
    let out = std::fs::File::create(&r.output_file)?;
    let err = out.try_clone()?;
    let mut cmd = tokio::process::Command::new(&argv[0]);
    cmd.args(&argv[1..])
        .current_dir(&r.paths.workdir)
        .env_clear()
        .envs(child_env(r.profile, r.secret_envs))
        .env("PRIMA_SESSION", r.session_dir)
        .env("PRIMA_HOME", &r.paths.prima_home)
        .envs((r.profile == Profile::Contained).then_some(("PRIMA_SANDBOXED", "1")))
        // The listed hosts, through prima's proxy; everything else stays out of reach.
        .envs(
            r.paths
                .proxy_port
                .filter(|_| r.profile == Profile::Contained && r.proxy.is_some())
                .map(|p| {
                    let url = format!("http://127.0.0.1:{p}");
                    ["HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy"].map(|k| (k.to_string(), url.clone())).into_iter().chain([("NO_PROXY".to_string(), String::new()), ("no_proxy".to_string(), String::new())])
                })
                .into_iter()
                .flatten(),
        )
        .stdin(Stdio::null())
        .stdout(Stdio::from(out))
        .stderr(Stdio::from(err))
        .process_group(0)
        .kill_on_drop(true);
    // Descriptors the child needs at fixed numbers: bwrap's seccomp program at 10, the broker's pipes at 11 and 12.
    let mut moves: Vec<(i32, i32)> = Vec::new();
    #[cfg(target_os = "linux")]
    let _filter = if argv.iter().any(|a| a == "--seccomp") {
        let f = crate::sandbox::seccomp_file()?;
        moves.push((std::os::fd::AsRawFd::as_raw_fd(&f), crate::sandbox::SECCOMP_FD));
        Some(f)
    } else {
        None
    };
    // Linux: the sandbox's init hands connections to the proxy over a socket pair, its end at PROXY_FD.
    // Held until the command has started (it gets a copy); then the proxy keeps the other end.
    let _handed = match (&r.proxy, argv.iter().any(|a| a.starts_with("--proxy="))) {
        (Some(rules), true) => {
            let (ours, theirs) = std::os::unix::net::UnixStream::pair()?;
            moves.push((std::os::fd::AsRawFd::as_raw_fd(&theirs), crate::netproxy::PROXY_FD));
            crate::netproxy::serve_handed(rules.clone(), ours);
            Some(theirs)
        }
        _ => None,
    };
    let pipes = match &r.broker {
        Some(_) => Some(crate::broker::Pipes::new()?),
        None => None,
    };
    // Under the sandbox's init (Linux) the command's end is reported on a pipe: the sandbox itself lives on while
    // anything the command left running does.
    let status = if sandbox::has_init(&argv) { Some(crate::broker::pipe()?) } else { None };
    if let Some((_, w)) = &status {
        moves.push((std::os::fd::AsRawFd::as_raw_fd(w), sandbox::STATUS_FD));
    }
    if let Some(p) = &pipes {
        use std::os::fd::AsRawFd;
        moves.push((p.child_requests.as_raw_fd(), crate::broker::REQUEST_FD));
        moves.push((p.child_replies.as_raw_fd(), crate::broker::REPLY_FD));
        cmd.env("PRIMA_BROKER", "1");
    }
    if !moves.is_empty() {
        // SAFETY: only fcntl, dup2 and close, which are async-signal-safe. Every source is first copied above 100,
        // so putting one at its number cannot overwrite another source that happens to sit there.
        unsafe {
            cmd.pre_exec(move || {
                let mut high = Vec::with_capacity(moves.len());
                for (src, _) in &moves {
                    let h = libc::fcntl(*src, libc::F_DUPFD, 100);
                    if h < 0 {
                        return Err(std::io::Error::last_os_error());
                    }
                    high.push(h);
                }
                for (h, (_, target)) in high.iter().zip(&moves) {
                    if libc::dup2(*h, *target) < 0 {
                        return Err(std::io::Error::last_os_error());
                    }
                    libc::close(*h);
                }
                Ok(())
            });
        }
    }
    let start = Instant::now();
    let mut child = cmd.spawn()?;
    let pid = child.id();
    // The child has its copies; with ours closed, the request pipe ends when the command's processes are gone.
    let host_ends = pipes.map(|p| (p.host_requests, p.host_replies));
    let status = match status {
        Some((r, _w)) => Some(tokio::net::unix::pipe::Receiver::from_owned_fd(r)?),
        None => None,
    };
    let reported = async move {
        use tokio::io::AsyncBufReadExt;
        let mut line = String::new();
        if let Some(rx) = status {
            let _ = tokio::io::BufReader::new(rx).read_line(&mut line).await;
        }
        match line.trim().parse::<i32>() {
            Ok(code) => code,
            // No init, or it ended without a word: the sandbox's own exit says it.
            Err(_) => std::future::pending().await,
        }
    };
    tokio::pin!(reported);
    let kill_group = || {
        if let Some(pid) = pid {
            // SAFETY: killpg with a pid we spawned as its own group leader.
            unsafe { libc::killpg(pid as i32, libc::SIGKILL) };
        }
    };
    // The broker is served while the command runs, and after it, for as long as a process it left running holds
    // the channel (a `prima -p` started with `nohup … &`). A command that is killed takes those processes, and with
    // them the channel, along.
    let serving = match (r.broker.clone(), host_ends) {
        (Some(b), Some((rq, rp))) => Some(tokio::spawn(async move { crate::broker::serve(b.as_ref(), rq, rp).await })),
        _ => None,
    };
    let tail_stop = CancellationToken::new();
    let tailing = r.on_output.clone().map(|f| tokio::spawn(tail(r.output_file.clone(), f, tail_stop.clone())));
    // The timeout, which waits while the command waits on the person; then it has its full time again.
    let hold = r.hold.clone();
    let timeout = Duration::from_secs(r.timeout_s);
    let deadline = async move {
        let mut left = timeout;
        loop {
            tokio::time::sleep(left).await;
            match &hold {
                Some(h) if h.load(std::sync::atomic::Ordering::SeqCst) => {
                    while h.load(std::sync::atomic::Ordering::SeqCst) {
                        tokio::time::sleep(Duration::from_millis(200)).await;
                    }
                    left = timeout;
                }
                _ => return,
            }
        }
    };
    tokio::pin!(deadline);
    let mut done = false;
    let (exit_code, killed, cancelled) = tokio::select! {
        status = child.wait() => (status?.code(), false, false),
        code = &mut reported => { done = true; (Some(code), false, false) }
        _ = &mut deadline => { kill_group(); let _ = child.wait().await; (None, true, false) }
        _ = cancel.cancelled() => { kill_group(); let _ = child.wait().await; (None, false, true) }
    };
    if (killed || cancelled)
        && let Some(s) = &serving
    {
        s.abort();
    }
    tail_stop.cancel();
    if let Some(t) = tailing {
        let _ = t.await;
    }
    if done {
        // The command ended; what it left running goes on in the sandbox until it ends too (or prima does).
        tokio::spawn(async move {
            let _ = child.wait().await;
        });
    }
    let bytes = std::fs::read(&r.output_file).unwrap_or_default();
    let text = String::from_utf8_lossy(&bytes);
    Ok(Outcome {
        shown: truncate_middle(&text, r.max_chars, &r.output_file),
        exit_code,
        killed_after_s: killed.then_some(r.timeout_s),
        cancelled,
        duration_s: start.elapsed().as_secs_f64(),
        output_file: r.output_file,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn paths(d: &Path) -> Paths {
        Paths {
            workdir: d.to_path_buf(),
            context_dir: d.join("ctx"),
            state_dir: d.join("state"),
            prima_home: d.join("home"),
            proxy_port: None,
        }
    }

    async fn go(cmd: &str, timeout_s: u64) -> Outcome {
        let d = tempfile::tempdir().unwrap();
        let p = paths(d.path());
        let sb = SandboxConfig::default();
        let r = Run {
            command: cmd,
            timeout_s,
            profile: Profile::None,
            paths: &p,
            sandbox: &sb,
            output_file: d.path().join("out.txt"),
            max_chars: 100,
            session_dir: d.path(),
            secret_envs: &[],
            broker: None,
            on_output: None,
            hold: None,
            proxy: None,
        };
        run(r, &CancellationToken::new()).await.unwrap()
    }

    struct Echo;
    #[async_trait::async_trait]
    impl crate::broker::Broker for Echo {
        async fn handle(&self, request: serde_json::Value) -> serde_json::Value {
            serde_json::json!({"status": "done", "reply": format!("heard {}", request["say"])})
        }
    }

    /// The channel works through the real sandbox: fds 11 and 12 survive sandbox-exec, or bwrap with its seccomp
    /// program at fd 10, and `bash -lc`.
    #[tokio::test]
    async fn the_broker_channel_reaches_through_the_sandbox() {
        if !crate::sandbox::available() {
            return eprintln!("no sandbox on this system; skipped");
        }
        let base = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/bash-tests");
        std::fs::create_dir_all(&base).unwrap();
        let d = tempfile::tempdir_in(&base).unwrap();
        let p = paths(&d.path().canonicalize().unwrap());
        for dir in [&p.workdir, &p.context_dir, &p.state_dir, &p.prima_home] {
            std::fs::create_dir_all(dir).unwrap();
        }
        let sb = SandboxConfig::default();
        let cmd = r#"echo '{"say": "hi"}' >&11; head -n1 <&12; echo '{"say": 2}' >&11; head -n1 <&12"#;
        for profile in [Profile::Contained, Profile::Escalated] {
            let r = Run {
                command: cmd,
                timeout_s: 20,
                profile,
                paths: &p,
                sandbox: &sb,
                output_file: d.path().join("out.txt"),
                max_chars: 10_000,
                session_dir: d.path(),
                secret_envs: &[],
                broker: Some(std::sync::Arc::new(Echo)),
                on_output: None,
                hold: None,
                proxy: None,
            };
            let o = run(r, &CancellationToken::new()).await.unwrap();
            assert_eq!(o.exit_code, Some(0), "{profile:?}: {}", o.shown);
            assert!(o.shown.contains(r#"heard \"hi\""#) && o.shown.contains("heard 2"), "{profile:?}: {}", o.shown);
        }
    }

    #[tokio::test]
    async fn output_is_told_as_it_is_written() {
        let d = tempfile::tempdir().unwrap();
        let p = paths(d.path());
        let sb = SandboxConfig::default();
        let got: std::sync::Arc<std::sync::Mutex<Vec<(f64, String)>>> = Default::default();
        let (g, start) = (got.clone(), Instant::now());
        let r = Run {
            command: "echo one; sleep 0.5; echo two",
            timeout_s: 10,
            profile: Profile::None,
            paths: &p,
            sandbox: &sb,
            output_file: d.path().join("out.txt"),
            max_chars: 100,
            session_dir: d.path(),
            secret_envs: &[],
            broker: None,
            on_output: Some(std::sync::Arc::new(move |b: &[u8]| {
                g.lock().unwrap().push((start.elapsed().as_secs_f64(), String::from_utf8_lossy(b).into()))
            })),
            hold: None,
            proxy: None,
        };
        run(r, &CancellationToken::new()).await.unwrap();
        let got = got.lock().unwrap();
        let all: String = got.iter().map(|(_, s)| s.as_str()).collect();
        assert_eq!(all, "one\ntwo\n");
        assert!(got[0].1 == "one\n" && got[0].0 < 0.4, "the first line came before the command ended: {got:?}");
    }

    #[tokio::test]
    async fn exit_code_and_output() {
        let o = go("echo hello; echo err >&2; exit 3", 10).await;
        assert_eq!(o.exit_code, Some(3));
        assert!(o.result_text().contains("hello\nerr"), "{}", o.result_text());
        assert!(o.result_text().ends_with("s]"));
    }

    #[tokio::test]
    async fn timeout_kills_the_group() {
        let o = go("sleep 30 & sleep 30; echo never", 1).await;
        assert_eq!(o.killed_after_s, Some(1));
        assert!(o.duration_s < 5.0);
        assert!(!o.shown.contains("never"));
    }

    #[tokio::test]
    async fn long_output_is_truncated_in_the_middle() {
        let o = go("seq 1 1000", 10).await;
        assert!(o.shown.contains("characters omitted"));
        assert!(o.shown.starts_with("1\n2\n"));
        assert!(o.shown.trim_end().ends_with("1000"));
    }

    #[test]
    fn key_is_never_passed_on() {
        // SAFETY: test-only, single-threaded use of the environment.
        unsafe { std::env::set_var("ANTHROPIC_API_KEY", "sk-test") };
        unsafe { std::env::set_var("GH_TOKEN", "t") };
        let esc = child_env(Profile::Escalated, &[]);
        assert!(!esc.iter().any(|(k, _)| k == "ANTHROPIC_API_KEY"));
        assert!(esc.iter().any(|(k, _)| k == "GH_TOKEN"));
        assert!(!child_env(Profile::Contained, &[]).iter().any(|(k, _)| k == "GH_TOKEN"));
        unsafe { std::env::set_var("MY_GATEWAY_CRED", "g") };
        assert!(!child_env(Profile::Escalated, &["MY_GATEWAY_CRED".into()]).iter().any(|(k, _)| k == "MY_GATEWAY_CRED"));
        assert!(!child_env(Profile::Escalated, &["my_*".into()]).iter().any(|(k, _)| k == "MY_GATEWAY_CRED"), "patterns too");
    }
}
