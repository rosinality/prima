//! `prima web`: prima in a browser. The page speaks the Agent Client Protocol to the same server `prima acp` uses:
//! its requests come in by `POST /rpc`, and everything prima sends goes out on one server-sent event stream
//! (`GET /events`). Sessions are the terminal's, and the sandbox, the classifier and the ledger apply unchanged.
//!
//! Anyone who can reach the server can run commands as the person, so it listens on 127.0.0.1 only, every request
//! must carry a random token (in the address prima prints), and requests naming another host or coming from another
//! site's page are refused (DNS rebinding, cross-site requests).

use std::path::PathBuf;
use std::sync::Arc;

use anyhow::Result;
use prima_core::config::Config;
use serde_json::Value;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{broadcast, mpsc};

use crate::acp::Server;

const PAGE: &str = include_str!("web/index.html");
const MAX_BODY: usize = 24 << 20;

fn token() -> String {
    let mut b = [0u8; 24];
    if let Ok(mut f) = std::fs::File::open("/dev/urandom") {
        use std::io::Read;
        let _ = f.read_exact(&mut b);
    }
    b.iter().map(|x| format!("{x:02x}")).collect()
}

/// Constant-time comparison, so the token cannot be guessed a byte at a time.
fn same(a: &str, b: &str) -> bool {
    a.len() == b.len() && a.bytes().zip(b.bytes()).fold(0u8, |acc, (x, y)| acc | (x ^ y)) == 0
}

struct Request {
    method: String,
    path: String,
    query: Vec<(String, String)>,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl Request {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers.iter().find(|(k, _)| k.eq_ignore_ascii_case(name)).map(|(_, v)| v.as_str())
    }
    fn param(&self, name: &str) -> Option<&str> {
        self.query.iter().find(|(k, _)| k == name).map(|(_, v)| v.as_str())
    }
}

async fn read_request(stream: &mut TcpStream) -> Result<Option<Request>> {
    let mut buf = Vec::new();
    let mut chunk = [0u8; 8192];
    let head_end = loop {
        if let Some(i) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break i;
        }
        if buf.len() > 32 << 10 {
            anyhow::bail!("request head too long");
        }
        let n = stream.read(&mut chunk).await?;
        if n == 0 {
            return Ok(None);
        }
        buf.extend_from_slice(&chunk[..n]);
    };
    let head = String::from_utf8_lossy(&buf[..head_end]).into_owned();
    let mut lines = head.split("\r\n");
    let mut first = lines.next().unwrap_or_default().split(' ');
    let method = first.next().unwrap_or_default().to_string();
    let target = first.next().unwrap_or_default().to_string();
    let headers: Vec<(String, String)> =
        lines.filter_map(|l| l.split_once(':')).map(|(k, v)| (k.trim().to_string(), v.trim().to_string())).collect();
    let (path, q) = target.split_once('?').unwrap_or((&target, ""));
    let query = q.split('&').filter_map(|kv| kv.split_once('=')).map(|(k, v)| (k.to_string(), v.to_string())).collect();
    let len: usize = headers.iter().find(|(k, _)| k.eq_ignore_ascii_case("content-length")).and_then(|(_, v)| v.parse().ok()).unwrap_or(0);
    if len > MAX_BODY {
        anyhow::bail!("request body too large");
    }
    let mut body = buf[head_end + 4..].to_vec();
    while body.len() < len {
        let n = stream.read(&mut chunk).await?;
        if n == 0 {
            break;
        }
        body.extend_from_slice(&chunk[..n]);
    }
    body.truncate(len);
    Ok(Some(Request { method, path: path.to_string(), query, headers, body }))
}

async fn respond(stream: &mut TcpStream, status: &str, kind: &str, body: &[u8]) -> Result<()> {
    let head = format!(
        "HTTP/1.1 {status}\r\ncontent-type: {kind}\r\ncontent-length: {}\r\ncache-control: no-store\r\nx-content-type-options: nosniff\r\nreferrer-policy: no-referrer\r\nconnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(head.as_bytes()).await?;
    stream.write_all(body).await?;
    Ok(())
}

/// Whether a request may reach prima: for this server by name, with the token, and (for a change) from its own
/// page.
fn allowed(req: &Request, port: u16, token: &str) -> bool {
    let hosts = [format!("127.0.0.1:{port}"), format!("localhost:{port}")];
    if !req.header("host").is_some_and(|h| hosts.iter().any(|x| x == h)) {
        return false;
    }
    if let Some(origin) = req.header("origin")
        && !hosts.iter().any(|h| origin == format!("http://{h}"))
    {
        return false;
    }
    let given = req.header("x-prima-token").or(req.param("t")).unwrap_or_default();
    same(given, token)
}

async fn connection(mut stream: TcpStream, server: Arc<Server>, events: broadcast::Sender<String>, port: u16, token: Arc<String>, cwd: Arc<String>) -> Result<()> {
    let Some(req) = read_request(&mut stream).await? else { return Ok(()) };
    if !allowed(&req, port, &token) {
        return respond(&mut stream, "403 Forbidden", "text/plain", b"forbidden: open the address prima printed").await;
    }
    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/") => {
            // In a script: no `<` may end it early (`</script>` in a folder name).
            let cwd_js = serde_json::to_string(&*cwd)?.replace('<', "\\u003c");
            let page = PAGE.replace("__PRIMA_TOKEN__", &token).replace("__PRIMA_CWD__", &cwd_js);
            respond(&mut stream, "200 OK", "text/html; charset=utf-8", page.as_bytes()).await
        }
        ("GET", "/events") => {
            let mut rx = events.subscribe();
            stream
                .write_all(b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncache-control: no-store\r\nconnection: keep-alive\r\n\r\n: open\n\n")
                .await?;
            let mut ping = tokio::time::interval(std::time::Duration::from_secs(15));
            loop {
                tokio::select! {
                    m = rx.recv() => match m {
                        Ok(line) => stream.write_all(format!("data: {line}\n\n").as_bytes()).await?,
                        Err(broadcast::error::RecvError::Lagged(n)) => stream.write_all(format!(": {n} messages dropped\n\n").as_bytes()).await?,
                        Err(_) => return Ok(()),
                    },
                    _ = ping.tick() => stream.write_all(b": ping\n\n").await?,
                }
            }
        }
        ("POST", "/rpc") => {
            match serde_json::from_slice::<Value>(&req.body) {
                Ok(v) => server.incoming(v),
                Err(e) => server.parse_error(&e),
            }
            respond(&mut stream, "204 No Content", "text/plain", b"").await
        }
        _ => respond(&mut stream, "404 Not Found", "text/plain", b"not found").await,
    }
}

pub async fn run(base: Config, cli_provider: Option<String>, cli_model: Option<String>, home: PathBuf, port: u16, open: bool) -> Result<()> {
    let listener = TcpListener::bind(("127.0.0.1", port)).await?;
    let port = listener.local_addr()?.port();
    let token = Arc::new(token());
    let cwd = Arc::new(std::env::current_dir()?.display().to_string());
    let (tx, mut rx) = mpsc::unbounded_channel::<Value>();
    let (events, _) = broadcast::channel::<String>(8192);
    let fan = events.clone();
    tokio::spawn(async move {
        while let Some(v) = rx.recv().await {
            let _ = fan.send(v.to_string());
        }
    });
    let server = Server::new(tx, base, cli_provider, cli_model, home);
    let url = format!("http://127.0.0.1:{port}/?t={token}");
    eprintln!("prima web: {url}\nAnyone with this address can run commands as you while it runs; Ctrl-C stops it.");
    if open {
        let opener = if cfg!(target_os = "macos") { "open" } else { "xdg-open" };
        let _ = std::process::Command::new(opener).arg(&url).spawn();
    }
    loop {
        let (stream, _) = listener.accept().await?;
        let (server, events, token, cwd) = (server.clone(), events.clone(), token.clone(), cwd.clone());
        tokio::spawn(async move {
            let _ = connection(stream, server, events, port, token, cwd).await;
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn req(headers: &[(&str, &str)], query: &[(&str, &str)]) -> Request {
        Request {
            method: "POST".into(),
            path: "/rpc".into(),
            query: query.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect(),
            headers: headers.iter().map(|(a, b)| (a.to_string(), b.to_string())).collect(),
            body: vec![],
        }
    }

    #[test]
    fn only_this_page_with_the_token_gets_in() {
        let ok = req(&[("Host", "127.0.0.1:8000"), ("Origin", "http://127.0.0.1:8000"), ("X-Prima-Token", "abc")], &[]);
        assert!(allowed(&ok, 8000, "abc"));
        assert!(allowed(&req(&[("Host", "localhost:8000")], &[("t", "abc")]), 8000, "abc"));
        assert!(!allowed(&req(&[("Host", "127.0.0.1:8000")], &[("t", "abd")]), 8000, "abc"), "wrong token");
        assert!(!allowed(&req(&[("Host", "127.0.0.1:8000")], &[]), 8000, "abc"), "no token");
        assert!(!allowed(&req(&[("Host", "evil.example:8000")], &[("t", "abc")]), 8000, "abc"), "rebinding");
        let cross = req(&[("Host", "127.0.0.1:8000"), ("Origin", "https://evil.example"), ("X-Prima-Token", "abc")], &[]);
        assert!(!allowed(&cross, 8000, "abc"), "another site's page");
        assert_eq!(token().len(), 48);
        assert_ne!(token(), token());
    }
}
