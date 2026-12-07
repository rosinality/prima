//! A way out of the sandbox for one thing only: a command asking prima itself to do something it cannot do inside
//! (start a subagent, which needs the API key and the network). Each command gets an inherited pair of pipes:
//! requests go out on [`REQUEST_FD`], one JSON line each, and the answer comes back on [`REPLY_FD`]. The host reads
//! and writes only these pipes, never a path the command chose, and serves them only while the command runs.
//!
//! Every request is the model's action, to be judged like a command; the [`Broker`] that answers it decides.
//! Requests are answered one at a time; clients take a lock (`PRIMA_SESSION/context/.broker.lock`) so that two of
//! them in one command do not read each other's answers.

use std::io::{BufRead, Write};

use async_trait::async_trait;
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};

pub const REQUEST_FD: i32 = 11;
pub const REPLY_FD: i32 = 12;

#[async_trait]
pub trait Broker: Send + Sync {
    /// Answer one request. The answer is a JSON object with at least `status` ("done" or an error word) and `reply`.
    async fn handle(&self, request: Value) -> Value;
}

/// The host's ends of the two pipes, and the command's ends, which go to fds 11 and 12 in the child.
pub struct Pipes {
    pub host_requests: std::os::fd::OwnedFd,
    pub host_replies: std::os::fd::OwnedFd,
    pub child_requests: std::os::fd::OwnedFd,
    pub child_replies: std::os::fd::OwnedFd,
}

pub(crate) fn pipe() -> std::io::Result<(std::os::fd::OwnedFd, std::os::fd::OwnedFd)> {
    use std::os::fd::FromRawFd;
    let mut fds = [0; 2];
    // Close-on-exec: only the copies at 11 and 12 reach the command. Linux sets it atomically; macOS has no pipe2.
    // SAFETY: pipe writes two descriptors into the array; each is owned by an OwnedFd from here on.
    #[cfg(target_os = "linux")]
    let made = unsafe { libc::pipe2(fds.as_mut_ptr(), libc::O_CLOEXEC) };
    #[cfg(not(target_os = "linux"))]
    let made = unsafe { libc::pipe(fds.as_mut_ptr()) };
    if made != 0 {
        return Err(std::io::Error::last_os_error());
    }
    #[cfg(not(target_os = "linux"))]
    for fd in fds {
        // SAFETY: fcntl on a descriptor we own.
        unsafe { libc::fcntl(fd, libc::F_SETFD, libc::FD_CLOEXEC) };
    }
    // SAFETY: fresh descriptors from pipe().
    Ok(unsafe { (std::os::fd::OwnedFd::from_raw_fd(fds[0]), std::os::fd::OwnedFd::from_raw_fd(fds[1])) })
}

impl Pipes {
    pub fn new() -> std::io::Result<Self> {
        let (host_requests, child_requests) = pipe()?;
        let (child_replies, host_replies) = pipe()?;
        Ok(Self { host_requests, host_replies, child_requests, child_replies })
    }
}

/// Answer requests until every writer has gone (or the caller stops polling, when the command ends).
pub async fn serve(broker: &dyn Broker, requests: std::os::fd::OwnedFd, replies: std::os::fd::OwnedFd) {
    let (Ok(rx), Ok(mut tx)) = (
        tokio::net::unix::pipe::Receiver::from_owned_fd(requests),
        tokio::net::unix::pipe::Sender::from_owned_fd(replies),
    ) else {
        return;
    };
    let mut lines = BufReader::new(rx).lines();
    while let Ok(Some(line)) = lines.next_line().await {
        let answer = match serde_json::from_str::<Value>(&line) {
            Ok(v) if v.is_object() => broker.handle(v).await,
            _ => json!({"status": "error", "reply": "the request was not a JSON object"}),
        };
        if tx.write_all(format!("{answer}\n").as_bytes()).await.is_err() {
            return;
        }
    }
}

/// From inside a command: send one request and wait for its answer. `None` when the command has no channel (not
/// run by prima).
pub fn request(req: &Value) -> Option<std::io::Result<Value>> {
    use std::os::fd::FromRawFd;
    std::env::var_os("PRIMA_BROKER")?;
    // SAFETY: fcntl only asks whether the descriptor is open.
    if unsafe { libc::fcntl(REQUEST_FD, libc::F_GETFD) } < 0 || unsafe { libc::fcntl(REPLY_FD, libc::F_GETFD) } < 0 {
        return None;
    }
    let run = || -> std::io::Result<Value> {
        let lock = std::env::var_os("PRIMA_SESSION")
            .map(|s| std::path::Path::new(&s).join("context/.broker.lock"))
            .and_then(|p| std::fs::OpenOptions::new().create(true).truncate(false).write(true).open(p).ok());
        if let Some(l) = &lock {
            // SAFETY: flock on a file we opened; released when it is closed.
            unsafe { libc::flock(std::os::fd::AsRawFd::as_raw_fd(l), libc::LOCK_EX) };
        }
        // SAFETY: duplicates of the inherited descriptors, owned by these Files.
        let (mut out, inp) = unsafe {
            (std::fs::File::from_raw_fd(libc::dup(REQUEST_FD)), std::fs::File::from_raw_fd(libc::dup(REPLY_FD)))
        };
        out.write_all(format!("{req}\n").as_bytes())?;
        out.flush()?;
        let mut line = String::new();
        std::io::BufReader::new(inp).read_line(&mut line)?;
        if line.is_empty() {
            return Err(std::io::Error::other("prima closed the channel without answering"));
        }
        serde_json::from_str(&line).map_err(std::io::Error::other)
    };
    Some(run())
}
