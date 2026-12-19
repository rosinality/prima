//! MCP servers, reached from bash: `prima mcp tools <server> [<tool>]` and `prima mcp call <server> <tool> '<json>'`.
//!
//! prima gives the model one tool, bash, and MCP does not change that (as in Freehand). A session whose person has
//! set up servers is told their names and these commands in its first message; the model lists a server's tools
//! when it wants them, so no tool schema is in the context before that.
//!
//! Servers are kept in `$PRIMA_HOME/mcp.toml`, which commands cannot write:
//!
//! ```toml
//! [files]
//! command = "npx"
//! args = ["-y", "@modelcontextprotocol/server-filesystem", "/Users/me/notes"]
//! env = { TOKEN = "${MY_TOKEN}" }
//!
//! [docs]
//! url = "https://example.com/mcp"
//! headers = { Authorization = "Bearer ${DOCS_TOKEN}" }
//! ```
//!
//! A server with `command` is started for each call and spoken to over its standard input and output; one with
//! `url` over HTTP (streamable HTTP: a POST per message, answered as JSON or an event stream). `${NAME}` is read
//! from the environment at each call, so a secret need not be in the file. This client asks for tools only; a
//! server's own requests (sampling, roots, elicitation) are declined.
//!
//! Where a call runs is the gate's business, like any command: inside the sandbox a local server works but has no
//! network and no secrets; with `escalate: true` it runs as the person, after review.

use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::mpsc;

/// The revision with the `initialize` handshake prima speaks to servers of that era.
pub const PROTOCOL: &str = "2025-11-25";
/// The revision without a handshake (each request says its version in `_meta`), tried first.
pub const MODERN: &str = "2026-07-28";

/// How the person answers a server's question (an elicitation's params in, its result out:
/// `{"action": "accept", "content": {...}}`, `decline` or `cancel`).
pub type Elicit = Arc<dyn Fn(Value) -> std::pin::Pin<Box<dyn std::future::Future<Output = Value> + Send>> + Send + Sync>;
pub const TIMEOUT: Duration = Duration::from_secs(120);

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct Server {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub command: Option<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub args: Vec<String>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub env: BTreeMap<String, String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub url: Option<String>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub headers: BTreeMap<String, String>,
    /// Where a `command` server starts; unset, prima's home. Never the command's working directory, which the
    /// sandbox can write: a server started there (`python -m`, `npx`) could run what a sandboxed command left.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cwd: Option<String>,
    /// Kept running between calls (inside a prima session: prima holds it, see mcp_pool.rs), rather than started
    /// for each call. `${NAME}` is then read when it starts.
    #[serde(skip_serializing_if = "std::ops::Not::not")]
    pub persistent: bool,
    /// An ACP client's: its values are taken as given (no `${NAME}`), and it gets nothing of prima's environment
    /// beyond what a command gets.
    #[serde(skip)]
    pub supplied: bool,
}

/// How a stdio server is started when the caller decides (prima starting it inside the sandbox): the program and
/// its arguments, the whole environment, and the directory.
#[derive(Debug, Clone)]
pub struct Launch {
    pub argv: Vec<String>,
    pub env: Vec<(String, String)>,
    pub cwd: PathBuf,
}

impl Server {
    pub fn describe(&self) -> String {
        match (&self.url, &self.command) {
            (Some(u), _) => u.clone(),
            (None, Some(c)) => std::iter::once(c.clone()).chain(self.args.iter().cloned()).collect::<Vec<_>>().join(" "),
            (None, None) => "(no command or url)".into(),
        }
    }
}

pub fn path(home: &Path) -> PathBuf {
    home.join("mcp.toml")
}

pub fn load(home: &Path) -> Result<BTreeMap<String, Server>> {
    match std::fs::read_to_string(path(home)) {
        Ok(t) => {
            let all: BTreeMap<String, Server> = toml::from_str(&t).map_err(|e| anyhow!("{}: {e}", path(home).display()))?;
            Ok(all.into_iter().filter(|(_, s)| s.command.is_some() || s.url.is_some()).collect())
        }
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(BTreeMap::new()),
        Err(e) => Err(e.into()),
    }
}

pub fn save(home: &Path, servers: &BTreeMap<String, Server>) -> Result<()> {
    std::fs::create_dir_all(home)?;
    std::fs::write(path(home), toml::to_string_pretty(servers)?)?;
    Ok(())
}

/// `${NAME}` from the environment; a name that is not set becomes nothing.
pub fn expand(value: &str) -> String {
    expand_with(value, &|k| std::env::var(k).ok())
}

/// `${NAME}` read from *lookup* instead of this process's environment.
pub fn expand_with(value: &str, lookup: &dyn Fn(&str) -> Option<String>) -> String {
    let mut out = String::new();
    let mut rest = value;
    while let Some(i) = rest.find("${") {
        out.push_str(&rest[..i]);
        match rest[i + 2..].find('}') {
            Some(j) if rest[i + 2..i + 2 + j].chars().all(|c| c.is_ascii_alphanumeric() || c == '_') && j > 0 => {
                out.push_str(&lookup(&rest[i + 2..i + 2 + j]).unwrap_or_default());
                rest = &rest[i + 3 + j..];
            }
            _ => {
                out.push_str("${");
                rest = &rest[i + 2..];
            }
        }
    }
    out.push_str(rest);
    out
}

/// How a command reaches this prima: `prima` when that name on PATH is this program, else its full path.
pub fn own_command() -> String {
    let Ok(me) = std::env::current_exe().and_then(|p| p.canonicalize()) else { return "prima".into() };
    let on_path = std::env::var_os("PATH").and_then(|paths| {
        std::env::split_paths(&paths).map(|d| d.join("prima")).find(|p| p.is_file()).and_then(|p| p.canonicalize().ok())
    });
    if on_path.as_ref() == Some(&me) {
        return "prima".into();
    }
    let s = me.display().to_string();
    if s.chars().all(|c| c.is_ascii_alphanumeric() || "/._-+".contains(c)) { s } else { format!("'{}'", s.replace('\'', "'\\''")) }
}

/// What the first message says about the servers: their names, and how bash reaches them.
pub fn note(names: &[String], command: &str, sandboxed: bool) -> String {
    let where_ = if sandboxed {
        " Inside the sandbox a server has no network and no secrets; a server that needs either (any `url` server) \
         needs `escalate: true`."
    } else {
        ""
    };
    format!(
        "<mcp_servers>\nMCP servers the person has set up, reached from bash: `{command} tools <server>` lists a server's \
         tools, `{command} tools <server> <tool>` shows one with its input schema, and `{command} call <server> <tool> \
         '<JSON arguments>'` calls it; `{command} resources <server>` and `{command} read <server> <uri>` list and \
         read its resources, `{command} prompts <server>` and `{command} prompt <server> <name> '<JSON>'` its \
         prompts.{where_}\n{}\n</mcp_servers>",
        names.iter().map(|n| format!("- {n}")).collect::<Vec<_>>().join("\n")
    )
}

// ---- transports ---------------------------------------------------------------------------------------------- //

enum Transport {
    Stdio { child: tokio::process::Child, stdin: tokio::process::ChildStdin, inbox: mpsc::UnboundedReceiver<Value>, said: Arc<Mutex<VecDeque<String>>> },
    Http { client: reqwest::Client, url: String, headers: Vec<(String, String)>, session: Option<String>, version: Option<String>, inbox: VecDeque<Value> },
}

impl Transport {
    fn open(spec: &Server, launch: Option<&Launch>) -> Result<Self> {
        if let Some(url) = &spec.url {
            let headers = spec.headers.iter().map(|(k, v)| (k.clone(), if spec.supplied { v.clone() } else { expand(v) })).collect();
            let client = reqwest::Client::builder().timeout(TIMEOUT).build()?;
            return Ok(Transport::Http { client, url: url.clone(), headers, session: None, version: None, inbox: VecDeque::new() });
        }
        let command = spec.command.as_deref().ok_or_else(|| anyhow!("the server has neither a command nor a url"))?;
        // bwrap reads its seccomp program from a fixed descriptor; kept open until the server has started.
        #[cfg(target_os = "linux")]
        let mut _filter: Option<std::fs::File> = None;
        let mut cmd = match launch {
            Some(l) => {
                let mut c = tokio::process::Command::new(&l.argv[0]);
                c.args(&l.argv[1..]).current_dir(&l.cwd).env_clear().envs(l.env.iter().cloned());
                #[cfg(target_os = "linux")]
                if l.argv.iter().any(|a| a == "--seccomp") {
                    let f = crate::sandbox::seccomp_file()?;
                    let fd = std::os::fd::AsRawFd::as_raw_fd(&f);
                    // SAFETY: fcntl and dup2 only, between fork and exec; copied above 100 first, so that a file that
                    // already sits at the target does not stay close-on-exec.
                    unsafe {
                        c.pre_exec(move || {
                            let high = libc::fcntl(fd, libc::F_DUPFD, 100);
                            if high < 0 || libc::dup2(high, crate::sandbox::SECCOMP_FD) < 0 {
                                return Err(std::io::Error::last_os_error());
                            }
                            libc::close(high);
                            Ok(())
                        });
                    }
                    _filter = Some(f);
                }
                c
            }
            None => {
                let dir = start_dir(spec, &crate::config::home());
                if spec.cwd.is_none() {
                    let _ = std::fs::create_dir_all(&dir);
                }
                let mut c = tokio::process::Command::new(command);
                c.args(&spec.args).current_dir(&dir).envs(spec.env.iter().map(|(k, v)| (k.clone(), expand(v))));
                c
            }
        };
        let mut child = cmd
            .process_group(0)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .kill_on_drop(true)
            .spawn()
            .map_err(|e| anyhow!("could not start `{}` ({e})", spec.describe()))?;
        let stdin = child.stdin.take().unwrap();
        let stdout = child.stdout.take().unwrap();
        let stderr = child.stderr.take().unwrap();
        let said: Arc<Mutex<VecDeque<String>>> = Arc::default();
        let (tx, inbox) = mpsc::unbounded_channel();
        let noise = said.clone();
        tokio::spawn(async move {
            let mut lines = BufReader::new(stdout).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                match serde_json::from_str::<Value>(line.trim()) {
                    Ok(v) if v.is_object() => {
                        let _ = tx.send(v);
                    }
                    // A server that prints something else on stdout: not a message.
                    _ if !line.trim().is_empty() => push_said(&noise, line),
                    _ => {}
                }
            }
        });
        let errs = said.clone();
        tokio::spawn(async move {
            let mut lines = BufReader::new(stderr).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                push_said(&errs, line);
            }
        });
        Ok(Transport::Stdio { child, stdin, inbox, said })
    }

    fn said(&self) -> String {
        let Transport::Stdio { said, .. } = self else { return String::new() };
        let tail: Vec<String> = said.lock().unwrap().iter().cloned().collect();
        let tail = tail.join("\n");
        if tail.trim().is_empty() { String::new() } else { format!("; it said:\n{}", tail.chars().rev().take(2000).collect::<Vec<_>>().into_iter().rev().collect::<String>()) }
    }

    async fn send(&mut self, message: &Value) -> Result<()> {
        match self {
            Transport::Stdio { stdin, .. } => {
                let line = format!("{message}\n");
                if stdin.write_all(line.as_bytes()).await.is_err() || stdin.flush().await.is_err() {
                    bail!("the server stopped{}", self.said());
                }
                Ok(())
            }
            Transport::Http { client, url, headers, session, version, inbox } => {
                let mut req = client
                    .post(url.as_str())
                    .header("Content-Type", "application/json")
                    .header("Accept", "application/json, text/event-stream")
                    .header("User-Agent", concat!("prima/", env!("CARGO_PKG_VERSION")));
                for (k, v) in headers.iter() {
                    req = req.header(k.as_str(), v.as_str());
                }
                if let Some(s) = session {
                    req = req.header("Mcp-Session-Id", s.as_str());
                }
                if let Some(v) = version {
                    req = req.header("MCP-Protocol-Version", v.as_str());
                }
                let mut resp = req.json(message).send().await.map_err(|e| anyhow!("could not reach {url} ({e})"))?;
                if let Some(s) = resp.headers().get("mcp-session-id").and_then(|v| v.to_str().ok()) {
                    *session = Some(s.to_string());
                }
                let status = resp.status();
                if !status.is_success() {
                    let body: String = resp.text().await.unwrap_or_default().chars().take(500).collect();
                    bail!("the server answered HTTP {}{}", status.as_u16(), if body.trim().is_empty() { String::new() } else { format!(": {}", body.trim()) });
                }
                let kind = resp.headers().get("content-type").and_then(|v| v.to_str().ok()).unwrap_or("").to_string();
                let wanted = message.get("method").and(message.get("id")).cloned();
                if kind.starts_with("text/event-stream") {
                    // Read events until the reply to this request has come; the stream may stay open after it.
                    let mut buf = String::new();
                    let mut data: Vec<String> = Vec::new();
                    'read: while let Some(chunk) = resp.chunk().await? {
                        buf.push_str(&String::from_utf8_lossy(&chunk));
                        while let Some(i) = buf.find('\n') {
                            let line = buf[..i].trim_end_matches('\r').to_string();
                            buf.drain(..=i);
                            if let Some(d) = line.strip_prefix("data:") {
                                data.push(d.trim_start().to_string());
                            } else if line.is_empty() && !data.is_empty() {
                                take(inbox, &data.join("\n"));
                                data.clear();
                                if let Some(id) = &wanted
                                    && inbox.iter().any(|m| m.get("id") == Some(id) && m.get("method").is_none())
                                {
                                    break 'read;
                                }
                            }
                        }
                    }
                    if !data.is_empty() {
                        take(inbox, &data.join("\n"));
                    }
                } else {
                    let body = resp.text().await?;
                    if !body.trim().is_empty() {
                        take(inbox, &body);
                    }
                }
                Ok(())
            }
        }
    }

    async fn receive(&mut self) -> Result<Value> {
        match self {
            Transport::Stdio { inbox, child, .. } => match tokio::time::timeout(TIMEOUT, inbox.recv()).await {
                Ok(Some(m)) => Ok(m),
                Ok(None) => {
                    let code = tokio::time::timeout(Duration::from_millis(200), child.wait()).await.ok().and_then(|r| r.ok()).and_then(|s| s.code());
                    let how = code.map(|c| format!(" (exit status {c})")).unwrap_or_default();
                    bail!("the server stopped{how}{}", self.said())
                }
                Err(_) => bail!("no answer from the server in {} seconds{}", TIMEOUT.as_secs(), self.said()),
            },
            Transport::Http { inbox, .. } => inbox.pop_front().ok_or_else(|| anyhow!("the server's answer did not hold the reply that was asked for")),
        }
    }
}

fn push_said(said: &Mutex<VecDeque<String>>, line: String) {
    let mut s = said.lock().unwrap();
    s.push_back(line);
    while s.len() > 40 {
        s.pop_front();
    }
}

fn take(inbox: &mut VecDeque<Value>, text: &str) {
    match serde_json::from_str::<Value>(text) {
        Ok(Value::Array(a)) => inbox.extend(a.into_iter().filter(Value::is_object)),
        Ok(v) if v.is_object() => inbox.push_back(v),
        _ => {}
    }
}

// ---- client ---------------------------------------------------------------------------------------------------- //

pub struct Client {
    transport: Transport,
    n: u64,
    /// The server speaks the handshake-free revision: each request carries `_meta`.
    modern: bool,
    /// Who answers the server's questions; none: they are declined.
    elicit: Option<Elicit>,
}

impl Client {
    /// Start (or reach) the server and say hello.
    pub async fn connect(spec: &Server) -> Result<Self> {
        Self::connect_with(spec, None, None).await
    }

    fn capabilities(&self) -> Value {
        if self.elicit.is_some() { json!({"elicitation": {"form": {}}}) } else { json!({}) }
    }

    /// As [`connect`], a stdio server started as *launch* says, its questions answered by *elicit*. A server of the
    /// handshake-free revision is found by `server/discover`; any other answer (or none in a few seconds) means
    /// the `initialize` handshake.
    pub async fn connect_with(spec: &Server, launch: Option<&Launch>, elicit: Option<Elicit>) -> Result<Self> {
        let mut c = Client { transport: Transport::open(spec, launch)?, n: 0, modern: false, elicit };
        c.modern = true;
        if let Transport::Http { version, .. } = &mut c.transport {
            *version = Some(MODERN.to_string());
        }
        // A server of the older revision answers this with an error at once; one that says nothing costs a few seconds.
        let found = tokio::time::timeout(Duration::from_secs(3), c.request("server/discover", Some(json!({})))).await;
        match found {
            Ok(Ok(r)) if r["supportedVersions"].as_array().is_some_and(|v| v.iter().any(|x| x == MODERN)) => return Ok(c),
            // It stopped: say so as the handshake would.
            Ok(Err(e)) if e.to_string().starts_with("the server stopped") => return Err(e),
            _ => {}
        }
        c.modern = false;
        if let Transport::Http { version, .. } = &mut c.transport {
            *version = None;
        }
        let hello = c
            .request("initialize", Some(json!({"protocolVersion": PROTOCOL, "capabilities": c.capabilities(), "clientInfo": {"name": "prima", "version": env!("CARGO_PKG_VERSION")}})))
            .await?;
        if let Transport::Http { version, .. } = &mut c.transport {
            *version = Some(hello["protocolVersion"].as_str().unwrap_or(PROTOCOL).to_string());
        }
        c.transport.send(&json!({"jsonrpc": "2.0", "method": "notifications/initialized"})).await?;
        Ok(c)
    }

    /// A request that may need the person first (the handshake-free revision's `input_required`): the server's
    /// questions are answered and the request sent again with the answers, a few times at most.
    async fn request_with_input(&mut self, method: &str, mut params: Value) -> Result<Value> {
        for _ in 0..5 {
            let r = self.request(method, Some(params.clone())).await?;
            if r["resultType"] != "input_required" {
                return Ok(r);
            }
            let mut answers = serde_json::Map::new();
            for (key, ask) in r["inputRequests"].as_object().into_iter().flatten() {
                if ask["method"] != "elicitation/create" {
                    bail!("the server asked for {}, which prima does not do", ask["method"]);
                }
                answers.insert(key.clone(), self.answer(ask["params"].clone()).await);
            }
            params["inputResponses"] = Value::Object(answers);
            match r.get("requestState") {
                Some(state) => params["requestState"] = state.clone(),
                None => {
                    params.as_object_mut().map(|o| o.remove("requestState"));
                }
            }
        }
        bail!("the server kept asking for more")
    }

    async fn answer(&self, params: Value) -> Value {
        match &self.elicit {
            Some(f) => f(params).await,
            None => json!({"action": "decline"}),
        }
    }

    pub async fn request(&mut self, method: &str, params: Option<Value>) -> Result<Value> {
        self.n += 1;
        let id = self.n;
        let mut msg = json!({"jsonrpc": "2.0", "id": id, "method": method});
        if let Some(p) = params {
            msg["params"] = p;
        }
        // Without a handshake, each request says the revision, the client and what it can do.
        if self.modern {
            if !msg["params"].is_object() {
                msg["params"] = json!({});
            }
            msg["params"]["_meta"] = json!({
                "io.modelcontextprotocol/protocolVersion": MODERN,
                "io.modelcontextprotocol/clientInfo": {"name": "prima", "version": env!("CARGO_PKG_VERSION")},
                "io.modelcontextprotocol/clientCapabilities": self.capabilities(),
            });
        }
        self.transport.send(&msg).await?;
        loop {
            let m = self.transport.receive().await?;
            if let Some(method) = m.get("method").and_then(Value::as_str) {
                // The server's own request or notification, not our answer.
                if let Some(rid) = m.get("id") {
                    let reply = if method == "ping" {
                        json!({"jsonrpc": "2.0", "id": rid, "result": {}})
                    } else if method == "elicitation/create" {
                        // The server's question, while our request waits.
                        json!({"jsonrpc": "2.0", "id": rid, "result": self.answer(m["params"].clone()).await})
                    } else {
                        json!({"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": "not supported by this client"}})
                    };
                    self.transport.send(&reply).await?;
                }
                continue;
            }
            if m.get("id").and_then(Value::as_u64) != Some(id) {
                continue;
            }
            if let Some(err) = m.get("error") {
                bail!("{}", err.get("message").and_then(Value::as_str).map(String::from).unwrap_or_else(|| err.to_string()));
            }
            return Ok(m.get("result").cloned().filter(Value::is_object).unwrap_or_else(|| json!({})));
        }
    }

    pub async fn tools(&mut self) -> Result<Vec<Value>> {
        let mut found = Vec::new();
        let mut cursor: Option<String> = None;
        let mut seen = std::collections::HashSet::new();
        for _ in 0..50 {
            let page = self.request("tools/list", cursor.as_ref().map(|c| json!({"cursor": c}))).await?;
            found.extend(page["tools"].as_array().into_iter().flatten().filter(|t| t["name"].is_string()).cloned());
            match page["nextCursor"].as_str() {
                Some(c) if !seen.insert(c.to_string()) => bail!("the server repeated a tools/list cursor"),
                Some(c) => cursor = Some(c.to_string()),
                None => return Ok(found),
            }
        }
        bail!("the server's tool list ran past 50 pages")
    }

    pub async fn call(&mut self, tool: &str, arguments: Value) -> Result<Value> {
        self.request_with_input("tools/call", json!({"name": tool, "arguments": arguments})).await
    }

    /// Every page of a list (`resources/list`, `prompts/list`, …), the items under *key*.
    async fn list(&mut self, method: &str, key: &str) -> Result<Vec<Value>> {
        let mut found = Vec::new();
        let mut cursor: Option<String> = None;
        for _ in 0..50 {
            let page = match self.request(method, Some(cursor.as_ref().map(|c| json!({"cursor": c})).unwrap_or(json!({})))).await {
                Ok(p) => p,
                // A server without the feature says so with an error: nothing of it.
                Err(_) if found.is_empty() && cursor.is_none() => return Ok(found),
                Err(e) => return Err(e),
            };
            found.extend(page[key].as_array().into_iter().flatten().cloned());
            match page["nextCursor"].as_str() {
                Some(c) => cursor = Some(c.to_string()),
                None => return Ok(found),
            }
        }
        bail!("the server's {method} ran past 50 pages")
    }

    pub async fn resources(&mut self) -> Result<(Vec<Value>, Vec<Value>)> {
        Ok((self.list("resources/list", "resources").await?, self.list("resources/templates/list", "resourceTemplates").await?))
    }

    pub async fn read(&mut self, uri: &str) -> Result<Value> {
        self.request_with_input("resources/read", json!({"uri": uri})).await
    }

    pub async fn prompts(&mut self) -> Result<Vec<Value>> {
        self.list("prompts/list", "prompts").await
    }

    pub async fn prompt(&mut self, name: &str, arguments: Value) -> Result<Value> {
        self.request_with_input("prompts/get", json!({"name": name, "arguments": arguments})).await
    }

    /// The server's process (a stdio server), which leads its own process group.
    pub fn pid(&self) -> Option<u32> {
        match &self.transport {
            Transport::Stdio { child, .. } => child.id(),
            Transport::Http { .. } => None,
        }
    }

    pub async fn close(self) {
        if let Transport::Stdio { mut child, stdin, .. } = self.transport {
            drop(stdin);
            if tokio::time::timeout(Duration::from_secs(3), child.wait()).await.is_err() {
                let _ = child.kill().await;
            }
        }
    }
}

/// How a question is put to the person: the text in, their answer out (`None`: not answered).
pub type Ask = Arc<dyn Fn(String) -> std::pin::Pin<Box<dyn std::future::Future<Output = Option<String>> + Send>> + Send + Sync>;

/// A server's questions (form elicitations) put to the person one field at a time through *ask*, the answers typed
/// as the form says; a field not answered, or one that does not fit, declines the whole form.
pub fn elicit_by(server: String, ask: Ask) -> Elicit {
    Arc::new(move |params: Value| {
        let (server, ask) = (server.clone(), ask.clone());
        Box::pin(async move {
            if params["mode"].as_str().is_some_and(|m| m != "form") {
                return json!({"action": "decline"});
            }
            let message = params["message"].as_str().unwrap_or_default().to_string();
            let schema = &params["requestedSchema"];
            let mut content = serde_json::Map::new();
            for (name, field) in schema["properties"].as_object().into_iter().flatten() {
                let title = field["title"].as_str().unwrap_or(name);
                let kind = field["type"].as_str().unwrap_or("string");
                let choices = field["enum"].as_array().map(|e| format!(" (one of: {})", e.iter().filter_map(Value::as_str).collect::<Vec<_>>().join(", "))).unwrap_or_default();
                let q = format!("The MCP server {server} asks: {message}\n{title} ({kind}){choices}");
                let Some(a) = ask(q).await else { return json!({"action": "decline"}) };
                let a = a.trim();
                let value = match kind {
                    "number" => a.parse::<f64>().ok().map(Value::from),
                    "integer" => a.parse::<i64>().ok().map(Value::from),
                    "boolean" => match a.to_lowercase().as_str() {
                        "y" | "yes" | "true" => Some(Value::Bool(true)),
                        "n" | "no" | "false" => Some(Value::Bool(false)),
                        _ => None,
                    },
                    _ => Some(Value::from(a)),
                };
                let Some(value) = value else { return json!({"action": "decline"}) };
                content.insert(name.clone(), value);
            }
            json!({"action": "accept", "content": content})
        })
    })
}

/// A server's resources and templates, one line each.
pub fn resource_lines(resources: &[Value], templates: &[Value]) -> String {
    let line = |uri: &str, r: &Value| {
        let desc = r["description"].as_str().or(r["title"].as_str()).unwrap_or_default();
        let mime = r["mimeType"].as_str().map(|m| format!(" ({m})")).unwrap_or_default();
        format!("{uri}  {}{}{mime}", r["name"].as_str().unwrap_or_default(), if desc.is_empty() { String::new() } else { format!(" — {}", desc.lines().next().unwrap_or_default()) })
    };
    let mut out: Vec<String> = resources.iter().map(|r| line(r["uri"].as_str().unwrap_or_default(), r)).collect();
    out.extend(templates.iter().map(|t| line(t["uriTemplate"].as_str().unwrap_or_default(), t)));
    if out.is_empty() { "no resources".into() } else { out.join("\n") }
}

/// What `resources/read` gave: text as it is, anything else saved to a file and named.
pub fn read_text(result: &Value, save_dir: &Path) -> String {
    use base64::Engine;
    let mut out = Vec::new();
    for c in result["contents"].as_array().into_iter().flatten() {
        if let Some(t) = c["text"].as_str() {
            out.push(t.to_string());
        } else if let Some(b) = c["blob"].as_str() {
            let name: String = c["uri"].as_str().unwrap_or("resource").rsplit('/').next().unwrap_or("resource").chars().filter(|ch| ch.is_ascii_alphanumeric() || "._-".contains(*ch)).collect();
            let path = save_dir.join(format!("mcp-{}-{}", std::process::id(), if name.is_empty() { "resource".into() } else { name }));
            let _ = std::fs::create_dir_all(save_dir);
            match base64::engine::general_purpose::STANDARD.decode(b).map(|bytes| std::fs::write(&path, bytes)) {
                Ok(Ok(())) => out.push(format!("[{} saved to {}]", c["mimeType"].as_str().unwrap_or("binary"), path.display())),
                _ => out.push("[binary content that could not be saved]".into()),
            }
        }
    }
    out.join("\n")
}

/// A server's prompts, one line each, with their arguments (`*` required).
pub fn prompt_lines(prompts: &[Value]) -> String {
    let lines: Vec<String> = prompts
        .iter()
        .map(|p| {
            let args: Vec<String> = p["arguments"].as_array().into_iter().flatten()
                .map(|a| format!("{}{}", a["name"].as_str().unwrap_or_default(), if a["required"] == true { "*" } else { "" }))
                .collect();
            let desc = p["description"].as_str().unwrap_or_default().lines().next().unwrap_or_default();
            format!("{}({})  {desc}", p["name"].as_str().unwrap_or_default(), args.join(", "))
        })
        .collect();
    if lines.is_empty() { "no prompts".into() } else { lines.join("\n") }
}

/// A prompt's messages as text, each under its role.
pub fn prompt_text(result: &Value, save_dir: &Path) -> String {
    result["messages"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|m| format!("[{}]\n{}", m["role"].as_str().unwrap_or("user"), result_text(&json!({"content": [m["content"].clone()]}), save_dir)))
        .collect::<Vec<_>>()
        .join("\n\n")
}

/// A tool's result as text: its text parts, and for an image or audio part where it was saved.
pub fn result_text(result: &Value, save_dir: &Path) -> String {
    use base64::Engine;
    let mut out: Vec<String> = Vec::new();
    for part in result["content"].as_array().into_iter().flatten() {
        match part["type"].as_str() {
            Some("text") => out.push(part["text"].as_str().unwrap_or_default().to_string()),
            Some(kind @ ("image" | "audio")) if part["data"].is_string() => {
                let mime = part["mimeType"].as_str().unwrap_or("application/octet-stream");
                let ext: String = mime.split('/').nth(1).unwrap_or("bin").split(['+', ';']).next().unwrap_or("bin").to_lowercase();
                let ext = if !ext.is_empty() && ext.len() <= 10 && ext.chars().all(|c| c.is_ascii_alphanumeric()) { ext } else { "bin".into() };
                let _ = std::fs::create_dir_all(save_dir);
                let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis()).unwrap_or(0);
                let file = save_dir.join(format!("mcp-{kind}-{stamp}-{}.{ext}", out.len() + 1));
                match base64::engine::general_purpose::STANDARD.decode(part["data"].as_str().unwrap_or_default()) {
                    Ok(bytes) if std::fs::write(&file, &bytes).is_ok() => out.push(format!("[{kind} ({mime}) saved to {}]", file.display())),
                    _ => out.push(format!("[{kind} ({mime}) could not be saved]")),
                }
            }
            Some("resource") => match part["resource"]["text"].as_str() {
                Some(t) => out.push(t.to_string()),
                None => out.push(format!("[resource {}]", part["resource"]["uri"].as_str().unwrap_or("?"))),
            },
            Some("resource_link") => out.push(format!("[resource {}]", part["uri"].as_str().unwrap_or("?"))),
            _ => out.push(part.to_string()),
        }
    }
    if out.is_empty() && !result["structuredContent"].is_null() {
        out.push(serde_json::to_string_pretty(&result["structuredContent"]).unwrap_or_default());
    }
    out.join("\n")
}

/// One line per tool: its name and the first sentence of its description.
pub fn tool_lines(tools: &[Value]) -> String {
    tools
        .iter()
        .map(|t| {
            let d = t["description"].as_str().unwrap_or("").split_whitespace().collect::<Vec<_>>().join(" ");
            let first: String = d.split_inclusive(". ").next().unwrap_or("").chars().take(160).collect();
            format!("{}  {}", t["name"].as_str().unwrap_or("?"), first.trim())
        })
        .collect::<Vec<_>>()
        .join("\n")
}

/// Where a stdio server starts: its `cwd`, else prima's home, never the command's directory (which a sandboxed
/// command can write, and a server's interpreter would load code from).
pub fn start_dir(spec: &Server, home: &Path) -> PathBuf {
    spec.cwd.as_deref().map(crate::config::expand).unwrap_or_else(|| home.to_path_buf())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A server of the handshake-free revision: every request must carry `_meta`; a call needs the person first.
    const MODERN_SERVER: &str = r##"
import json, sys
def send(m): sys.stdout.write(json.dumps(m) + "\n"); sys.stdout.flush()
for line in sys.stdin:
    m = json.loads(line); meth, i, p = m.get("method"), m.get("id"), m.get("params") or {}
    meta = p.get("_meta") or {}
    if i is None: continue
    if meta.get("io.modelcontextprotocol/protocolVersion") != "2026-07-28":
        send({"jsonrpc": "2.0", "id": i, "error": {"code": -32022, "message": "no version"}}); continue
    if meth == "server/discover":
        send({"jsonrpc": "2.0", "id": i, "result": {"resultType": "complete", "supportedVersions": ["2026-07-28"], "capabilities": {"tools": {}}}})
    elif meth == "tools/call":
        if "inputResponses" in p:
            a = p["inputResponses"]["who"]
            send({"jsonrpc": "2.0", "id": i, "result": {"resultType": "complete", "content": [{"type": "text", "text": "hello " + a["content"]["name"] + " " + p.get("requestState", "")}]}})
        else:
            caps = meta["io.modelcontextprotocol/clientCapabilities"]
            assert "elicitation" in caps, caps
            send({"jsonrpc": "2.0", "id": i, "result": {"resultType": "input_required", "requestState": "s1",
                "inputRequests": {"who": {"method": "elicitation/create", "params": {"mode": "form", "message": "Who is it?",
                "requestedSchema": {"type": "object", "properties": {"name": {"type": "string", "title": "Name"}}, "required": ["name"]}}}}}})
    elif meth == "resources/list":
        send({"jsonrpc": "2.0", "id": i, "result": {"resources": [{"uri": "file:///notes.md", "name": "notes", "mimeType": "text/markdown"}]}})
    elif meth == "resources/templates/list":
        send({"jsonrpc": "2.0", "id": i, "result": {"resourceTemplates": [{"uriTemplate": "file:///{path}", "name": "any file"}]}})
    elif meth == "resources/read":
        send({"jsonrpc": "2.0", "id": i, "result": {"contents": [{"uri": p["uri"], "mimeType": "text/markdown", "text": "# Notes"},
            {"uri": "file:///pic.png", "mimeType": "image/png", "blob": "aGVsbG8="}]}})
    elif meth == "prompts/list":
        send({"jsonrpc": "2.0", "id": i, "result": {"prompts": [{"name": "review", "description": "Review code", "arguments": [{"name": "lang", "required": True}]}]}})
    elif meth == "prompts/get":
        send({"jsonrpc": "2.0", "id": i, "result": {"messages": [{"role": "user", "content": {"type": "text", "text": "Review this " + p["arguments"]["lang"]}}]}})
    else:
        send({"jsonrpc": "2.0", "id": i, "error": {"code": -32601, "message": "unknown"}})
"##;

    /// A server of the older revision: no discover, a handshake, and a question sent as its own request mid-call.
    const LEGACY_ASKING: &str = r##"
import json, sys
def send(m): sys.stdout.write(json.dumps(m) + "\n"); sys.stdout.flush()
lines = iter(sys.stdin)
for line in lines:
    m = json.loads(line); meth, i, p = m.get("method"), m.get("id"), m.get("params") or {}
    if meth == "initialize":
        assert p["protocolVersion"] == "2025-11-25", p
        assert p["capabilities"].get("elicitation") == {"form": {}}, p
        send({"jsonrpc": "2.0", "id": i, "result": {"protocolVersion": "2025-11-25", "capabilities": {}}})
    elif meth == "tools/call":
        send({"jsonrpc": "2.0", "id": "q1", "method": "elicitation/create", "params": {"message": "How many?",
            "requestedSchema": {"type": "object", "properties": {"n": {"type": "integer"}}}}})
        reply = json.loads(next(lines))
        send({"jsonrpc": "2.0", "id": i, "result": {"content": [{"type": "text", "text": "got " + json.dumps(reply["result"])}]}})
    elif i is not None:
        send({"jsonrpc": "2.0", "id": i, "error": {"code": -32601, "message": "unknown"}})
"##;

    fn script_server(d: &Path, name: &str, body: &str) -> Server {
        let script = d.join(name);
        std::fs::write(&script, body).unwrap();
        Server { command: Some("python3".into()), args: vec![script.display().to_string()], cwd: Some(d.display().to_string()), ..Default::default() }
    }

    fn answering(answer: &'static str) -> Option<Elicit> {
        let ask: Ask = Arc::new(move |_q: String| Box::pin(async move { Some(answer.to_string()) }));
        Some(elicit_by("srv".into(), ask))
    }

    #[tokio::test]
    async fn speaks_to_a_server_without_the_handshake_and_answers_its_questions() {
        let d = tempfile::tempdir().unwrap();
        let spec = script_server(d.path(), "modern.py", MODERN_SERVER);
        let start = std::time::Instant::now();
        let mut c = Client::connect_with(&spec, None, answering("Ada")).await.unwrap();
        assert!(c.modern && start.elapsed() < Duration::from_secs(2));
        let r = c.call("greet", json!({})).await.unwrap();
        assert_eq!(result_text(&r, d.path()), "hello Ada s1", "answered, and sent again with the state");
        let (res, tpl) = c.resources().await.unwrap();
        assert_eq!(resource_lines(&res, &tpl), "file:///notes.md  notes (text/markdown)\nfile:///{path}  any file");
        let read = read_text(&c.read("file:///notes.md").await.unwrap(), d.path());
        assert!(read.starts_with("# Notes\n[image/png saved to "), "{read}");
        assert_eq!(prompt_lines(&c.prompts().await.unwrap()), "review(lang*)  Review code");
        assert_eq!(prompt_text(&c.prompt("review", json!({"lang": "rust"})).await.unwrap(), d.path()), "[user]\nReview this rust");
        c.close().await;
    }

    #[tokio::test]
    async fn an_older_server_asks_mid_call_and_gets_a_typed_answer() {
        let d = tempfile::tempdir().unwrap();
        let spec = script_server(d.path(), "legacy.py", LEGACY_ASKING);
        let mut c = Client::connect_with(&spec, None, answering("3")).await.unwrap();
        assert!(!c.modern);
        let r = c.call("count", json!({})).await.unwrap();
        assert_eq!(result_text(&r, d.path()), r#"got {"action": "accept", "content": {"n": 3}}"#);
        c.close().await;
        // Not a number: the whole form is declined.
        let mut c = Client::connect_with(&spec, None, answering("lots")).await.unwrap();
        let r = c.call("count", json!({})).await.unwrap();
        assert_eq!(result_text(&r, d.path()), r#"got {"action": "decline"}"#);
    }

    #[test]
    fn expands_variables_from_the_environment() {
        // SAFETY: test-only use of the environment.
        unsafe { std::env::set_var("PRIMA_MCP_TEST_TOKEN", "t0k") };
        assert_eq!(expand("Bearer ${PRIMA_MCP_TEST_TOKEN}"), "Bearer t0k");
        assert_eq!(expand("${PRIMA_MCP_UNSET_VAR}x"), "x");
        assert_eq!(expand("a ${not closed"), "a ${not closed");
        assert_eq!(expand("$HOME ${}"), "$HOME ${}");
    }

    #[test]
    fn servers_round_trip_through_the_file() {
        let d = tempfile::tempdir().unwrap();
        let mut all = BTreeMap::new();
        all.insert("files".to_string(), Server { command: Some("npx".into()), args: vec!["-y".into(), "srv".into()], ..Default::default() });
        all.insert("docs".to_string(), Server { url: Some("https://x/mcp".into()), headers: [("A".to_string(), "${T}".to_string())].into(), ..Default::default() });
        save(d.path(), &all).unwrap();
        assert_eq!(load(d.path()).unwrap(), all);
        assert!(load(&d.path().join("none")).unwrap().is_empty());
    }

    #[test]
    fn results_become_text_and_files() {
        let d = tempfile::tempdir().unwrap();
        let r = json!({"content": [{"type": "text", "text": "hello"}, {"type": "image", "mimeType": "image/png", "data": "aGk="},
                                    {"type": "resource_link", "uri": "file:///a"}]});
        let t = result_text(&r, d.path());
        assert!(t.starts_with("hello\n[image (image/png) saved to "), "{t}");
        assert!(t.ends_with("[resource file:///a]"));
        assert_eq!(result_text(&json!({"content": [], "structuredContent": {"n": 1}}), d.path()), "{\n  \"n\": 1\n}");
    }

    /// A tiny stdio MCP server in Python: it answers initialize, tools/list (two pages) and tools/call, asks the
    /// client one question of its own, and writes noise to stdout and stderr.
    const SERVER: &str = r#"
import json, sys
def send(m): sys.stdout.write(json.dumps(m) + "\n"); sys.stdout.flush()
print("starting up", flush=True)
sys.stderr.write("log line\n"); sys.stderr.flush()
for line in sys.stdin:
    m = json.loads(line)
    if "method" not in m: continue
    meth, i = m["method"], m.get("id")
    if meth == "initialize":
        send({"jsonrpc": "2.0", "id": i, "result": {"protocolVersion": "2025-06-18", "capabilities": {"tools": {}}, "serverInfo": {"name": "t"}}})
    elif meth == "tools/list":
        if (m.get("params") or {}).get("cursor") == "p2":
            send({"jsonrpc": "2.0", "id": i, "result": {"tools": [{"name": "echo", "description": "Echo it back. More words.", "inputSchema": {"type": "object"}}]}})
        else:
            send({"jsonrpc": "2.0", "id": "srv-1", "method": "roots/list"})
            send({"jsonrpc": "2.0", "id": i, "result": {"tools": [{"name": "add", "description": "Add two numbers."}], "nextCursor": "p2"}})
    elif meth == "tools/call":
        a = m["params"]["arguments"]
        if m["params"]["name"] == "fail":
            send({"jsonrpc": "2.0", "id": i, "error": {"code": -32000, "message": "no such tool"}})
        else:
            send({"jsonrpc": "2.0", "id": i, "result": {"content": [{"type": "text", "text": "got " + json.dumps(a, sort_keys=True)}]}})
"#;

    #[tokio::test]
    async fn speaks_to_a_stdio_server() {
        let d = tempfile::tempdir().unwrap();
        let script = d.path().join("server.py");
        std::fs::write(&script, SERVER).unwrap();
        let cwd = Some(d.path().display().to_string());
        let spec = Server { command: Some("python3".into()), args: vec![script.display().to_string()], cwd: cwd.clone(), ..Default::default() };
        let mut c = Client::connect(&spec).await.unwrap();
        let tools = c.tools().await.unwrap();
        // Started in prima's home, not wherever the command was; or where it is told to.
        assert_eq!(start_dir(&Server::default(), Path::new("/h")), Path::new("/h"));
        let here = Server {
            command: Some("python3".into()),
            args: vec!["-c".into(), "import os,sys; sys.stderr.write(os.getcwd())".into()],
            cwd: Some(d.path().display().to_string()),
            ..Default::default()
        };
        assert_eq!(start_dir(&here, Path::new("/h")), d.path());
        let e = Client::connect(&here).await.err().unwrap().to_string();
        assert!(e.contains(&d.path().canonicalize().unwrap().display().to_string()), "{e}");
        assert_eq!(tool_lines(&tools), "add  Add two numbers.\necho  Echo it back.");
        let r = c.call("echo", json!({"x": 1})).await.unwrap();
        assert_eq!(result_text(&r, d.path()), "got {\"x\": 1}");
        let e = c.call("fail", json!({})).await.unwrap_err();
        assert_eq!(e.to_string(), "no such tool");
        c.close().await;

        let gone = Server { command: Some("python3".into()), args: vec!["-c".into(), "import sys; sys.stderr.write('bad config\\n')".into()], cwd, ..Default::default() };
        let e = Client::connect(&gone).await.err().unwrap().to_string();
        assert!(e.starts_with("the server stopped") && e.contains("bad config"), "{e}");
    }

    #[tokio::test]
    async fn speaks_to_an_http_server_answering_with_events() {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let seen: Arc<Mutex<Vec<String>>> = Arc::default();
        let log = seen.clone();
        tokio::spawn(async move {
            loop {
                let (mut s, _) = listener.accept().await.unwrap();
                let mut buf = vec![0u8; 65536];
                let mut n = 0;
                // Read headers and the body (by Content-Length).
                let (head, body) = loop {
                    n += s.read(&mut buf[n..]).await.unwrap();
                    let text = String::from_utf8_lossy(&buf[..n]).to_string();
                    if let Some(i) = text.find("\r\n\r\n") {
                        let len: usize = text.lines().find_map(|l| l.to_lowercase().strip_prefix("content-length:").map(|v| v.trim().parse().unwrap())).unwrap_or(0);
                        if n >= i + 4 + len {
                            break (text[..i].to_string(), text[i + 4..i + 4 + len].to_string());
                        }
                    }
                };
                log.lock().unwrap().push(head.clone());
                let m: Value = serde_json::from_str(&body).unwrap();
                let reply = match m["method"].as_str() {
                    Some("initialize") => Some(json!({"jsonrpc": "2.0", "id": m["id"], "result": {"protocolVersion": "2025-06-18", "capabilities": {}}})),
                    Some("tools/call") => Some(json!({"jsonrpc": "2.0", "id": m["id"], "result": {"content": [{"type": "text", "text": "pong"}]}})),
                    _ => None,
                };
                let resp = match reply {
                    // An event stream with a notification first; the connection stays open after the reply.
                    Some(r) => format!(
                        "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\nmcp-session-id: sess-9\r\n\r\ndata: {}\n\ndata: {}\n\n",
                        json!({"jsonrpc": "2.0", "method": "notifications/message", "params": {}}),
                        r
                    ),
                    None => "HTTP/1.1 202 Accepted\r\ncontent-length: 0\r\nconnection: close\r\n\r\n".to_string(),
                };
                s.write_all(resp.as_bytes()).await.unwrap();
                let keep = s;
                tokio::spawn(async move {
                    tokio::time::sleep(Duration::from_secs(30)).await;
                    drop(keep);
                });
            }
        });
        // SAFETY: test-only use of the environment.
        unsafe { std::env::set_var("PRIMA_MCP_HTTP_TOKEN", "abc") };
        let spec = Server {
            url: Some(format!("http://{addr}/mcp")),
            headers: [("Authorization".to_string(), "Bearer ${PRIMA_MCP_HTTP_TOKEN}".to_string())].into(),
            ..Default::default()
        };
        let mut c = tokio::time::timeout(Duration::from_secs(10), Client::connect(&spec)).await.unwrap().unwrap();
        let r = tokio::time::timeout(Duration::from_secs(10), c.call("ping", json!({}))).await.unwrap().unwrap();
        assert_eq!(result_text(&r, Path::new("/tmp")), "pong");
        let heads = seen.lock().unwrap().clone();
        assert!(heads[0].to_lowercase().contains("authorization: bearer abc"));
        assert!(heads.last().unwrap().to_lowercase().contains("mcp-session-id: sess-9"));
        assert!(heads.last().unwrap().to_lowercase().contains("mcp-protocol-version: 2025-06-18"));
    }
}
