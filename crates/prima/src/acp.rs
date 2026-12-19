//! `prima acp`: the Agent Client Protocol on stdin and stdout (newline-delimited JSON-RPC 2.0), so an editor that
//! speaks it (Zed, among others) can run prima as its agent. Sessions are prima's own, the same as in the terminal:
//! the sandbox, the classifier and the ledger apply unchanged. A command that needs the person's decision becomes
//! the editor's permission prompt; nothing else is asked of the editor (prima reads and writes files itself).

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use anyhow::{Context, Result, anyhow};
use prima_core::agent::{Attachment, Event, Status};
use prima_core::api::Shown;
use prima_core::config::{Config, Mode};
use prima_core::session::Session;
use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::{mpsc, oneshot};
use tokio_util::sync::CancellationToken;

use crate::RealAgent;

pub const PROTOCOL_VERSION: u64 = 1;
/// The newest version prima speaks; a client asking for it or newer gets it (see acp2.rs).
pub const PROTOCOL_VERSION_2: u64 = 2;

/// What goes out on stdout: one JSON value a line, written by one task.
#[derive(Clone)]
pub(crate) struct Out {
    tx: mpsc::UnboundedSender<Value>,
    /// Requests prima sent to the client, waiting for their answer.
    pending: Arc<Mutex<HashMap<u64, oneshot::Sender<Value>>>>,
    next_id: Arc<Mutex<u64>>,
}

impl Out {
    pub(crate) fn send(&self, v: Value) {
        let _ = self.tx.send(v);
    }

    pub(crate) fn notify(&self, session: &str, update: Value) {
        self.send(json!({"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": session, "update": update}}));
    }

    async fn request(&self, method: &str, params: Value) -> Result<Value> {
        let (_, rx) = self.start_request(method, params);
        rx.await.map_err(|_| anyhow!("the client went away"))
    }

    /// Send a request; its id (to cancel it by) and where its answer arrives.
    pub(crate) fn start_request(&self, method: &str, params: Value) -> (u64, oneshot::Receiver<Value>) {
        let id = {
            let mut n = self.next_id.lock().unwrap();
            *n += 1;
            *n
        };
        let (tx, rx) = oneshot::channel();
        self.pending.lock().unwrap().insert(id, tx);
        self.send(json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params}));
        (id, rx)
    }

    /// Withdraw a request prima sent (`$/cancel_request`), answering it here as *answer*.
    pub(crate) fn withdraw(&self, id: u64, answer: Value) {
        if let Some(tx) = self.pending.lock().unwrap().remove(&id) {
            self.send(json!({"jsonrpc": "2.0", "method": "$/cancel_request", "params": {"requestId": id}}));
            let _ = tx.send(answer);
        }
    }
}

/// Puts a command to the person through the client's permission prompt.
struct AcpApprover {
    out: Out,
    session: String,
    /// The tool call being decided, from the latest `tool_start`.
    current: Arc<Mutex<String>>,
    /// A v2 connection's state for this session (the request's shape, and its withdrawal on cancel).
    v2: Option<Arc<crate::acp2::V2>>,
}

#[async_trait::async_trait]
impl prima_core::gate::Approver for AcpApprover {
    fn can_ask(&self) -> bool {
        self.v2.as_ref().is_some_and(|v| v.elicit)
    }

    async fn ask(&self, question: &str) -> Option<Option<String>> {
        let v2 = self.v2.as_ref().filter(|v| v.elicit)?;
        let tool = self.current.lock().unwrap().clone();
        crate::acp2::ask(&self.out, &self.session, v2, &tool, question).await
    }

    async fn approve_child(&self, session: &str, tool: &str, command: &str, why: &str) -> Option<bool> {
        match &self.v2 {
            // Asked under the subagent's own session, where its command is shown.
            Some(v2) if !session.is_empty() => crate::acp2::approve(&self.out, session, v2, tool, command, why).await,
            _ => self.approve(command, why).await,
        }
    }

    async fn approve(&self, command: &str, why: &str) -> Option<bool> {
        if let Some(v2) = &self.v2 {
            let tool = self.current.lock().unwrap().clone();
            return crate::acp2::approve(&self.out, &self.session, v2, &tool, command, why).await;
        }
        let tool_call = json!({
            "toolCallId": self.current.lock().unwrap().clone(),
            "title": format!("Run outside the sandbox: {}", first_line(command)),
            "kind": "execute",
            "status": "pending",
            "rawInput": {"command": command, "why": why},
        });
        let options = json!([
            {"optionId": "allow", "name": "Run it outside the sandbox", "kind": "allow_once"},
            {"optionId": "reject", "name": "Refuse", "kind": "reject_once"},
        ]);
        let answer = self
            .out
            .request("session/request_permission", json!({"sessionId": self.session, "toolCall": tool_call, "options": options}))
            .await
            .ok()?;
        // Only an explicit allow runs it; anything else (cancelled, unknown) is a refusal.
        Some(answer["result"]["outcome"]["outcome"] == "selected" && answer["result"]["outcome"]["optionId"] == "allow")
    }
}

pub(crate) struct Live {
    pub(crate) agent: Arc<tokio::sync::Mutex<RealAgent>>,
    pub(crate) cancel: Arc<Mutex<CancellationToken>>,
    /// Reached without waiting for a running turn: messages for its next step, and a parent's limits.
    pub(crate) inbox: Arc<Mutex<Vec<prima_core::agent::Queued>>>,
    limits: Arc<Mutex<Option<prima_core::agent::ExternalLimits>>>,
    /// The session's v2 state, on a v2 connection.
    pub(crate) v2: Option<Arc<crate::acp2::V2>>,
}

/// Whether this process is a subagent of another prima (which alone writes to its stdin).
pub(crate) fn is_subagent() -> bool {
    std::env::var_os("PRIMA_PARENT_LEDGER").is_some()
}

pub(crate) fn first_line(s: &str) -> String {
    let l: String = s.lines().next().unwrap_or_default().chars().take(100).collect();
    if s.lines().count() > 1 { format!("{l} …") } else { l }
}

fn modes(current: Mode) -> Value {
    json!({
        "currentModeId": current.to_string(),
        "availableModes": [
            {"id": "auto", "name": "Auto", "description": "Commands run in the sandbox; leaving it is reviewed by the classifier"},
            {"id": "ask", "name": "Ask", "description": "Commands run in the sandbox; leaving it is put to you"},
            {"id": "yolo", "name": "Yolo", "description": "No sandbox and no review: every command runs as you"},
        ],
    })
}

/// What prima's events look like to the client.
fn update_for(e: &Event, current: &Mutex<String>) -> Option<Value> {
    let text = |kind: &str, t: &str| json!({"sessionUpdate": kind, "content": {"type": "text", "text": t}});
    Some(match e {
        Event::Text(t) => text("agent_message_chunk", t),
        Event::Thinking(t) => text("agent_thought_chunk", t),
        Event::Notice(n) => text("agent_thought_chunk", &format!("[prima] {n}\n")),
        Event::Retry { wait_s, reason } => text("agent_thought_chunk", &format!("[prima] retrying in {wait_s:.0}s: {reason}\n")),
        Event::Delivered(texts) => text("user_message_chunk", &texts.join("\n\n")),
        Event::ToolStart { id, command, escalate } => {
            *current.lock().unwrap() = id.clone();
            json!({
                "sessionUpdate": "tool_call",
                "toolCallId": id,
                "title": if *escalate { format!("{} (outside the sandbox)", first_line(command)) } else { first_line(command) },
                "kind": "execute",
                "status": "pending",
                "rawInput": {"command": command, "escalate": escalate},
            })
        }
        Event::ToolDecision { id, ran, how } => {
            if *ran {
                json!({"sessionUpdate": "tool_call_update", "toolCallId": id, "status": "in_progress"})
            } else {
                json!({"sessionUpdate": "tool_call_update", "toolCallId": id, "status": "failed",
                       "content": [{"type": "content", "content": {"type": "text", "text": format!("Not run: {how}")}}]})
            }
        }
        Event::ToolEnd { id, result, ok } => json!({
            "sessionUpdate": "tool_call_update",
            "toolCallId": id,
            "status": if *ok { "completed" } else { "failed" },
            "content": [{"type": "content", "content": {"type": "text", "text": result}}],
        }),
        Event::Reported(id) => text("agent_thought_chunk", &format!("[prima] subagent {id} reported; its report goes with the next message\n")),
        Event::Meter(_) | Event::TurnEnd { .. } | Event::Subagents(_) => return None,
        Event::Inserted(_) | Event::Usage { .. } | Event::Compaction { .. } | Event::Output { .. } | Event::Exited { .. } | Event::Child { .. } | Event::Image { .. } => return None,
    })
}

/// A prompt's content blocks as prima takes them: the typed text (the person's words), and what goes with it for
/// the model only (embedded files, images).
pub(crate) fn prompt_parts(blocks: &[Value]) -> (String, Vec<Attachment>) {
    use base64::Engine;
    let mut text = Vec::new();
    let mut attached = Vec::new();
    for b in blocks {
        match b["type"].as_str() {
            Some("text") => text.push(b["text"].as_str().unwrap_or_default().to_string()),
            // A mention: where the file is, for the model to read itself.
            Some("resource_link") => {
                let uri = b["uri"].as_str().unwrap_or_default();
                text.push(format!("@{}", uri.strip_prefix("file://").unwrap_or(uri)));
            }
            Some("resource") => {
                let r = &b["resource"];
                let uri = r["uri"].as_str().unwrap_or_default();
                if let Some(t) = r["text"].as_str() {
                    attached.push(Attachment::Text(format!("[the person attached {uri}]\n{t}")));
                }
            }
            Some("image") => {
                if let Ok(data) = base64::engine::general_purpose::STANDARD.decode(b["data"].as_str().unwrap_or_default()) {
                    attached.push(Attachment::Image { media_type: b["mimeType"].as_str().unwrap_or("image/png").to_string(), data });
                }
            }
            _ => {}
        }
    }
    (text.join("\n"), attached)
}

fn stop_reason(s: Status) -> &'static str {
    match s {
        Status::Done | Status::MaxCost => "end_turn",
        Status::Interrupted => "cancelled",
        Status::Refused => "refusal",
        Status::MaxTurns => "max_turn_requests",
        Status::ContextFull => "max_tokens",
        Status::Error => "end_turn",
    }
}

/// The protocol's side of prima, whatever carries the messages: stdio for an editor, HTTP for the web page.
pub struct Server {
    pub(crate) out: Out,
    pub(crate) sessions: Arc<Mutex<HashMap<String, Arc<Live>>>>,
    base: Config,
    cli_provider: Option<String>,
    cli_model: Option<String>,
    pub(crate) home: PathBuf,
    /// The version `initialize` settled on: 0 until then.
    version: std::sync::atomic::AtomicU64,
    /// Whether a request other than `initialize` has come, after which `initialize` is refused.
    started: std::sync::atomic::AtomicBool,
    /// The client said it can rewind a session (v2 draft `capabilities.session.rewind`): its cursors may offer it.
    pub(crate) client_rewind: std::sync::atomic::AtomicBool,
    /// The client can put a form to the person (v2 `capabilities.elicitation.form`): `prima ask` goes there.
    pub(crate) client_elicit: std::sync::atomic::AtomicBool,
}

impl Server {
    /// A server whose outgoing messages go to *tx*, one JSON value each.
    pub fn new(tx: mpsc::UnboundedSender<Value>, base: Config, cli_provider: Option<String>, cli_model: Option<String>, home: PathBuf) -> Arc<Self> {
        Arc::new(Self {
            out: Out { tx, pending: Default::default(), next_id: Default::default() },
            sessions: Default::default(),
            base,
            cli_provider,
            cli_model,
            home,
            version: Default::default(),
            started: Default::default(),
            client_rewind: Default::default(),
            client_elicit: Default::default(),
        })
    }

    pub(crate) fn v2(&self) -> bool {
        self.version.load(std::sync::atomic::Ordering::SeqCst) >= PROTOCOL_VERSION_2
    }

    fn reply(&self, id: Value, result: Reply) {
        self.out.send(match result {
            Ok(r) => json!({"jsonrpc": "2.0", "id": id, "result": r}),
            Err(e) => json!({"jsonrpc": "2.0", "id": id, "error": e.to_json()}),
        });
    }

    /// `initialize`, handled where it arrives so that what follows it is read under the version it set. A client
    /// asking for 2 or newer gets 2; one asking for 1 (or 0) gets 1, as before.
    fn initialize(&self, params: &Value) -> Reply {
        use std::sync::atomic::Ordering;
        let Some(asked) = params["protocolVersion"].as_u64().filter(|v| *v <= 65535) else {
            return Err((-32602, "protocolVersion must be an integer from 0 to 65535".to_string()).into());
        };
        let version = if asked >= PROTOCOL_VERSION_2 { PROTOCOL_VERSION_2 } else { PROTOCOL_VERSION };
        // Once other requests have come, the version stays: the same one is answered again (the web page, whose
        // every load initializes the one server), another is refused.
        if self.started.load(Ordering::SeqCst) && version != self.version.load(Ordering::SeqCst) {
            return Err((-32600, "initialize with another protocol version must come before any other request".to_string()).into());
        }
        self.version.store(version, Ordering::SeqCst);
        self.client_rewind.store(params["capabilities"]["session"]["rewind"].is_object(), Ordering::SeqCst);
        self.client_elicit.store(params["capabilities"]["elicitation"]["form"].is_object(), Ordering::SeqCst);
        if version == PROTOCOL_VERSION_2 {
            return Ok(crate::acp2::initialize_result());
        }
        Ok(json!({
            "protocolVersion": PROTOCOL_VERSION,
            "agentCapabilities": {
                "loadSession": true,
                "promptCapabilities": {"image": true, "audio": false, "embeddedContext": true},
                "mcpCapabilities": {"http": true, "sse": false},
            },
            "authMethods": [],
            "agentInfo": {"name": "prima", "title": "prima", "version": env!("CARGO_PKG_VERSION")},
        }))
    }

    /// One message from the client: a request or notification (handled in its own task, since a prompt runs for
    /// minutes while cancels and permission answers arrive), or the answer to a request prima sent.
    pub fn incoming(self: &Arc<Self>, msg: Value) {
        use std::sync::atomic::Ordering;
        if msg.is_array() {
            self.out.send(json!({"jsonrpc": "2.0", "id": null, "error": {"code": -32600, "message": "batches are not supported"}}));
            return;
        }
        if msg.get("method").is_none() {
            if let Some(id) = msg["id"].as_u64()
                && let Some(tx) = self.out.pending.lock().unwrap().remove(&id)
            {
                let _ = tx.send(msg);
            }
            return;
        }
        let method = msg["method"].as_str().unwrap_or_default().to_string();
        let id = msg.get("id").cloned().filter(|i| !i.is_null());
        if method == "initialize" {
            let r = self.initialize(&msg["params"]);
            if let Some(id) = id {
                self.reply(id, r);
            }
            return;
        }
        // Nothing before initialize: a request is refused, a notification dropped.
        if self.version.load(Ordering::SeqCst) == 0 && !self.started.load(Ordering::SeqCst) {
            if let Some(id) = id {
                self.reply(id, Err((-32600, "initialize first".to_string()).into()));
            }
            return;
        }
        if id.is_some() {
            self.started.store(true, Ordering::SeqCst);
        }
        let me = self.clone();
        tokio::spawn(async move {
            let result = if me.v2() {
                crate::acp2::handle(&method, msg["params"].clone(), &me).await
            } else {
                handle(&method, msg["params"].clone(), &me).await
            };
            let Some(id) = id else { return };
            me.reply(id, result);
        });
    }

    /// Stop every running turn and wait (at most five seconds) for them to end.
    pub async fn shutdown(&self) {
        let lives: Vec<Arc<Live>> = self.sessions.lock().unwrap().values().cloned().collect();
        for l in &lives {
            l.cancel.lock().unwrap().cancel();
        }
        let _ = tokio::time::timeout(std::time::Duration::from_secs(5), async {
            for l in &lives {
                let _ = l.agent.lock().await;
            }
        })
        .await;
    }

    pub fn parse_error(&self, e: &serde_json::Error) {
        self.out.send(json!({"jsonrpc": "2.0", "id": null, "error": {"code": -32700, "message": format!("parse error: {e}")}}));
    }
}

/// `prima acp`: the protocol on stdin and stdout.
pub async fn run(base: Config, cli_provider: Option<String>, cli_model: Option<String>, home: PathBuf) -> Result<()> {
    let (tx, mut rx) = mpsc::unbounded_channel::<Value>();
    tokio::spawn(async move {
        let mut stdout = tokio::io::stdout();
        while let Some(v) = rx.recv().await {
            if stdout.write_all(format!("{v}\n").as_bytes()).await.is_err() || stdout.flush().await.is_err() {
                break;
            }
        }
    });
    let server = Server::new(tx, base, cli_provider, cli_model, home);
    let mut lines = BufReader::new(tokio::io::stdin()).lines();
    loop {
        tokio::select! {
            line = lines.next_line() => match line? {
                Some(line) if line.trim().is_empty() => {}
                Some(line) => match serde_json::from_str::<Value>(&line) {
                    Ok(v) => server.incoming(v),
                    Err(e) => server.parse_error(&e),
                },
                None => break,
            },
            _ = tokio::signal::ctrl_c() => break,
        }
    }
    // The client is gone (or asked to stop): stop every turn, and with it every command, before leaving.
    server.shutdown().await;
    Ok(())
}

pub(crate) type Reply = std::result::Result<Value, RpcError>;

/// A JSON-RPC error; `data` only where v2 asks for it.
#[derive(Debug)]
pub(crate) struct RpcError {
    pub code: i64,
    pub message: String,
    pub data: Option<Value>,
}

impl RpcError {
    fn to_json(&self) -> Value {
        let mut e = json!({"code": self.code, "message": self.message});
        if let Some(d) = &self.data {
            e["data"] = d.clone();
        }
        e
    }
}

impl From<(i64, String)> for RpcError {
    fn from((code, message): (i64, String)) -> Self {
        Self { code, message, data: None }
    }
}

pub(crate) fn internal(e: anyhow::Error) -> (i64, String) {
    (-32603, format!("{e:#}"))
}

/// The MCP servers a client supplies (`mcpServers`), by name, and what was left out and why. Version 2 is strict
/// (an unknown transport, a relative stdio command or a name given twice is refused); version 1 leaves such a
/// server out and says so.
pub(crate) fn client_mcp(params: &Value, v2: bool) -> std::result::Result<(std::collections::BTreeMap<String, prima_core::mcp::Server>, Vec<String>), RpcError> {
    use prima_core::mcp::Server;
    let mut out = std::collections::BTreeMap::new();
    let mut skipped = Vec::new();
    let pairs = |v: &Value| -> std::collections::BTreeMap<String, String> {
        v.as_array().into_iter().flatten().filter_map(|p| Some((p["name"].as_str()?.to_string(), p["value"].as_str()?.to_string()))).collect()
    };
    for s in params["mcpServers"].as_array().into_iter().flatten() {
        let name = s["name"].as_str().unwrap_or_default().trim().to_string();
        let refuse = |why: String| -> std::result::Result<(), RpcError> { if v2 { Err((-32602, why).into()) } else { Ok(()) } };
        if name.is_empty() {
            refuse("an MCP server needs a name".into())?;
            skipped.push("an MCP server without a name".into());
            continue;
        }
        if out.contains_key(&name) {
            refuse(format!("the MCP server name {name} is given twice"))?;
            skipped.push(format!("{name} (given twice)"));
            continue;
        }
        let spec = match s["type"].as_str() {
            None | Some("stdio") if s["command"].is_string() => {
                let command = s["command"].as_str().unwrap().to_string();
                if !std::path::Path::new(&command).is_absolute() {
                    refuse(format!("the MCP server {name}'s command must be an absolute path"))?;
                }
                let args = s["args"].as_array().into_iter().flatten().filter_map(|a| a.as_str().map(String::from)).collect();
                Server { command: Some(command), args, env: pairs(&s["env"]), ..Default::default() }
            }
            Some("http") if s["url"].is_string() => {
                Server { url: Some(s["url"].as_str().unwrap().to_string()), headers: pairs(&s["headers"]), ..Default::default() }
            }
            other => {
                refuse(format!("the MCP server {name}: transport {} is not supported (stdio and http are)", other.unwrap_or("stdio without a command")))?;
                skipped.push(format!("{name} (transport {} is not supported)", other.unwrap_or("?")));
                continue;
            }
        };
        out.insert(name, spec);
    }
    Ok((out, skipped))
}

/// Open a session for the client: a new one, or (*load*) one of the person's from before, built as the terminal
/// builds one and put in the server's table. On a v2 connection (*v2*) its updates take v2's shapes.
pub(crate) async fn open(server: &Server, params: &Value, load: bool, v2: bool) -> std::result::Result<(String, Arc<Live>), RpcError> {
    let (out, sessions, home) = (&server.out, &server.sessions, server.home.as_path());
    let (base, cli_provider, cli_model) = (server.base.clone(), server.cli_provider.clone(), server.cli_model.clone());
    // An unknown session: v2 says which in the error's data.
    let missing = |id: &str, message: String| if v2 { crate::acp2::no_session(id, &message) } else { RpcError::from((-32002, message)) };
    let cwd = PathBuf::from(params["cwd"].as_str().ok_or((-32602, "cwd is required".to_string()))?);
    let cwd = cwd.canonicalize().map_err(|e| (-32602, format!("{}: {e}", cwd.display())))?;
    let session = if load {
        let id = params["sessionId"].as_str().unwrap_or_default();
        Session::open(home, id).map_err(|e| missing(id, format!("{e:#}")))?
    } else {
        Session::create(home).map_err(internal)?
    };
    let id = session.id.clone();
    let (cfg, spec, key) = crate::prepare(base, cli_provider.as_deref(), cli_model.as_deref(), home, &session)
        .map_err(|e| (-32000, format!("{e:#}")))?;
    if cfg.mode != Mode::Yolo && !prima_core::sandbox::available() {
        return Err((-32603, "no sandbox is available on this system; start prima acp --mode yolo to go without one".to_string()).into());
    }
    let current: Arc<Mutex<String>> = Default::default();
    let state = v2.then(|| {
        use std::sync::atomic::Ordering::SeqCst;
        Arc::new(crate::acp2::V2::new(cwd.clone(), server.client_rewind.load(SeqCst), server.client_elicit.load(SeqCst)))
    });
    let approver = Arc::new(AcpApprover { out: out.clone(), session: id.clone(), current: current.clone(), v2: state.clone() });
    let (o, sid, cur, st) = (out.clone(), id.clone(), current.clone(), state.clone());
    let events: prima_core::agent::EventFn = Arc::new(move |e| match &st {
        Some(st) => crate::acp2::event(&o, &sid, st, &cur, &e),
        None => {
            if let Some(u) = update_for(&e, &cur) {
                o.notify(&sid, u);
            }
        }
    });
    // A subagent's session: only its own parent's, and set up as the `prima -p` path sets one up.
    let parent = std::env::var("PRIMA_PARENT_SESSION").unwrap_or_default();
    if is_subagent() {
        let mark = session.state_dir().join("parent");
        if load {
            if std::fs::read_to_string(&mark).ok().as_deref() != Some(parent.as_str()) {
                return Err(missing(&id, "that session is not a subagent of this session".into()));
            }
        } else {
            std::fs::write(&mark, &parent).map_err(|e| internal(e.into()))?;
        }
    }
    let mut agent = crate::build_agent(cfg, &spec, home.to_path_buf(), session, cwd, &key, approver, events).map_err(internal)?;
    if let Some(parent_ledger) = std::env::var_os("PRIMA_PARENT_LEDGER") {
        let refuse = std::env::var("PRIMA_SUBAGENT_NO_ESCALATE").ok().filter(|r| !r.is_empty());
        let counters = std::env::var("PRIMA_PARENT_COUNTERS").ok().and_then(|c| serde_json::from_str(&c).ok());
        agent.make_subagent(Path::new(&parent_ledger), refuse, counters).map_err(internal)?;
        if std::env::var_os("PRIMA_SUBAGENT_PERSON").is_some() {
            agent.set_refuse_when_paused(false);
        }
        if let Ok(name) = std::env::var("PRIMA_AGENT") {
            let def = prima_core::skills::agent(home, &name).ok_or((-32602, format!("there is no agent `{name}`")))?;
            agent.apply_definition(def);
        }
    }
    // The client's MCP servers, for this session only; those left out are said.
    let (servers, mut left_out) = client_mcp(params, v2)?;
    let taken = agent.supply_mcp(servers).map_err(internal)?;
    left_out.extend(taken.into_iter().map(|n| format!("{n} (your own server of that name is used)")));
    if !left_out.is_empty() {
        let text = format!("MCP servers not used: {}", left_out.join("; "));
        out.notify(&id, if v2 { json!({"sessionUpdate": "notice", "severity": "warning", "title": text}) }
                        else { json!({"sessionUpdate": "agent_thought_chunk", "content": {"type": "text", "text": format!("[prima] {text}\n")}}) });
    }
    if let Some(st) = &state {
        *st.session.lock().unwrap() = id.clone();
        *st.reply_id.lock().unwrap() = Some(agent.reply_id_handle());
        *st.running_call.lock().unwrap() = Some(agent.running_call_handle());
        *st.manager.lock().unwrap() = agent.manager();
    }
    let (inbox, limits) = (agent.inbox(), agent.limits_handle());
    let live = Arc::new(Live { agent: Arc::new(tokio::sync::Mutex::new(agent)), cancel: Default::default(), inbox, limits, v2: state });
    sessions.lock().unwrap().insert(id.clone(), live.clone());
    if v2 {
        crate::acp2::wake_on_reports(out.clone(), &live, id.clone());
    }
    Ok((id, live))
}

pub(crate) async fn handle(method: &str, params: Value, server: &Server) -> Reply {
    let (out, sessions, home) = (&server.out, &server.sessions, server.home.as_path());
    let live = |id: &str| sessions.lock().unwrap().get(id).cloned().ok_or((-32002, format!("no session {id}")));
    match method {
        "authenticate" => Ok(json!({})),
        // Already open here: replay it as it is, mode included.
        "session/load" if sessions.lock().unwrap().contains_key(params["sessionId"].as_str().unwrap_or_default()) => {
            let id = params["sessionId"].as_str().unwrap_or_default().to_string();
            let l = live(&id)?;
            let agent = l.agent.try_lock().map_err(|_| (-32603, "a prompt is running in this session".to_string()))?;
            replay(out, &id, &agent.shown());
            Ok(json!({"modes": modes(agent.mode())}))
        }
        "session/new" | "session/load" => {
            let load = method == "session/load";
            let (id, l) = open(server, &params, load, false).await?;
            let agent = l.agent.lock().await;
            if load {
                replay(out, &id, &agent.shown());
            }
            let mode = agent.mode();
            Ok(if load { json!({"modes": modes(mode)}) } else { json!({"sessionId": id, "modes": modes(mode)}) })
        }
        "session/prompt" => {
            let id = params["sessionId"].as_str().unwrap_or_default();
            let l = live(id)?;
            let blocks = params["prompt"].as_array().cloned().unwrap_or_default();
            let (text, attached) = prompt_parts(&blocks);
            let token = {
                let mut c = l.cancel.lock().unwrap();
                *c = CancellationToken::new();
                c.clone()
            };
            let mut agent = l.agent.try_lock().map_err(|_| (-32603, "a prompt is already running in this session".to_string()))?;
            // In a subagent, a prompt is the parent agent's unless its parent says the person typed it.
            let person = !is_subagent() || params["_meta"]["prima/from"] == "person";
            let blocks_before = agent.counters().in_all;
            // prima's own parent names the message, so that what it shows of the subagent and the subagent's journal agree.
            let (mut status, mut reply) = match params["_meta"]["prima/messageId"].as_str() {
                Some(mid) => agent.submit_message(&text, &attached, person, mid.to_string(), None, &token).await,
                None => agent.submit_from(&text, &attached, person, &token).await,
            }
            .map_err(internal)?;
            // Anything queued as the turn ended is not left unread.
            while status == Status::Done {
                match agent.continue_queued(&token).await.map_err(internal)? {
                    Some((s, r)) => (status, reply) = (s, r),
                    None => break,
                }
            }
            if matches!(status, Status::Error | Status::ContextFull) {
                out.notify(id, json!({"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": format!("\n\n[prima stopped: {reply}]")}}));
            }
            let t = &agent.meter.totals;
            Ok(json!({"stopReason": stop_reason(status), "_meta": {
                "prima/reply": reply, "prima/costUsd": t.cost_usd,
                "prima/blocks": agent.counters().in_all.saturating_sub(blocks_before),
            }}))
        }
        "session/cancel" => {
            let id = params["sessionId"].as_str().unwrap_or_default();
            if let Ok(l) = live(id) {
                l.cancel.lock().unwrap().cancel();
            }
            Ok(Value::Null)
        }
        "session/set_mode" => {
            let id = params["sessionId"].as_str().unwrap_or_default();
            let l = live(id)?;
            let mode = match params["modeId"].as_str() {
                Some("auto") => Mode::Auto,
                Some("ask") => Mode::Ask,
                Some("yolo") => Mode::Yolo,
                other => return Err((-32602, format!("unknown mode {other:?}")).into()),
            };
            if mode != Mode::Yolo && !prima_core::sandbox::available() {
                return Err((-32603, "no sandbox on this system".to_string()).into());
            }
            // While a turn runs, the switch waits for it to end.
            l.agent.lock().await.set_mode(mode);
            Ok(json!({}))
        }
        // prima's own: a message for the session's next step (a parent's instruction, in a subagent).
        "_prima/queue" => {
            let l = live(params["sessionId"].as_str().unwrap_or_default())?;
            let text = params["text"].as_str().unwrap_or_default().to_string();
            let person = !is_subagent() || params["from"] == "person";
            l.inbox.lock().unwrap().push(prima_core::agent::Queued { text, person, ..Default::default() });
            Ok(Value::Null)
        }
        // A parent's limits, taken up before the subagent's next command.
        "_prima/limits" if is_subagent() => {
            let l = live(params["sessionId"].as_str().unwrap_or_default())?;
            let mode = match params["mode"].as_str() {
                Some("auto") => Some(Mode::Auto),
                Some("ask") => Some(Mode::Ask),
                Some("yolo") => Some(Mode::Yolo),
                _ => None,
            };
            *l.limits.lock().unwrap() = Some(prima_core::agent::ExternalLimits {
                mode,
                refuse: params["refuse"].as_str().map(String::from),
                paused: params["paused"].as_bool().unwrap_or(false),
                person: params["person"].as_bool().unwrap_or(false),
                counters: serde_json::from_value(params["counters"].clone()).ok(),
            });
            Ok(Value::Null)
        }
        // prima's own, for the web page: the person's sessions, most recent first.
        "_prima/sessions" => Ok(json!({"sessions": Session::list(home, None).into_iter().take(200).map(|i| json!({
            "sessionId": i.session.id, "title": i.name(), "cwd": i.workdir,
            "updatedAt": i.used.duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0),
        })).collect::<Vec<_>>()})),
        _ => Err((-32601, format!("prima does not handle {method}")).into()),
    }
}

/// An earlier conversation, as the client shows one.
fn replay(out: &Out, session: &str, shown: &[Shown]) {
    for (n, s) in shown.iter().enumerate() {
        let message_id = format!("m{n}");
        match s {
            Shown::User(t) if !t.starts_with("<context>") && !t.starts_with("[harness]") => out.notify(
                session,
                json!({"sessionUpdate": "user_message_chunk", "messageId": message_id, "content": {"type": "text", "text": t}}),
            ),
            Shown::User(_) => {}
            Shown::Assistant(t) => out.notify(
                session,
                json!({"sessionUpdate": "agent_message_chunk", "messageId": message_id, "content": {"type": "text", "text": t}}),
            ),
            Shown::Call { id, input, ran, how, result } => {
                let refused = (*ran == Some(false)).then(|| format!("Not run: {}", how.as_deref().unwrap_or_default()));
                let ok = refused.is_none() && result.as_ref().is_none_or(|r| r.1);
                let mut call = json!({"sessionUpdate": "tool_call", "toolCallId": id, "title": first_line(input["command"].as_str().unwrap_or_default()),
                       "kind": "execute", "status": if ok { "completed" } else { "failed" }, "rawInput": input});
                if let Some(text) = refused.or_else(|| result.as_ref().map(|r| r.0.clone())) {
                    call["content"] = json!([{"type": "content", "content": {"type": "text", "text": text}}]);
                }
                out.notify(session, call)
            }
            Shown::Note(t) => out.notify(
                session,
                json!({"sessionUpdate": "agent_thought_chunk", "messageId": message_id, "content": {"type": "text", "text": format!("[prima] {t}\n")}}),
            ),
        }
    }
}

/// For `prima acp` before anything runs: the settings in effect.
pub fn settings(home: &Path, mode: Option<Mode>, max_cost: Option<f64>) -> Result<Config> {
    let mut cfg = Config::load(home).context("reading the settings")?;
    if let Some(m) = mode {
        cfg.mode = m;
    }
    if let Some(c) = max_cost {
        cfg.max_cost_usd = Some(c);
    }
    Ok(cfg)
}
