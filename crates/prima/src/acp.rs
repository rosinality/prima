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

/// What goes out on stdout: one JSON value a line, written by one task.
#[derive(Clone)]
struct Out {
    tx: mpsc::UnboundedSender<Value>,
    /// Requests prima sent to the client, waiting for their answer.
    pending: Arc<Mutex<HashMap<u64, oneshot::Sender<Value>>>>,
    next_id: Arc<Mutex<u64>>,
}

impl Out {
    fn send(&self, v: Value) {
        let _ = self.tx.send(v);
    }

    fn notify(&self, session: &str, update: Value) {
        self.send(json!({"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": session, "update": update}}));
    }

    async fn request(&self, method: &str, params: Value) -> Result<Value> {
        let id = {
            let mut n = self.next_id.lock().unwrap();
            *n += 1;
            *n
        };
        let (tx, rx) = oneshot::channel();
        self.pending.lock().unwrap().insert(id, tx);
        self.send(json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params}));
        rx.await.map_err(|_| anyhow!("the client went away"))
    }
}

/// Puts a command to the person through the client's permission prompt.
struct AcpApprover {
    out: Out,
    session: String,
    /// The tool call being decided, from the latest `tool_start`.
    current: Arc<Mutex<String>>,
}

#[async_trait::async_trait]
impl prima_core::gate::Approver for AcpApprover {
    async fn approve(&self, command: &str, why: &str) -> Option<bool> {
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

struct Live {
    agent: Arc<tokio::sync::Mutex<RealAgent>>,
    cancel: Arc<Mutex<CancellationToken>>,
    /// Reached without waiting for a running turn: messages for its next step, and a parent's limits.
    inbox: Arc<Mutex<Vec<prima_core::agent::Queued>>>,
    limits: Arc<Mutex<Option<prima_core::agent::ExternalLimits>>>,
}

/// Whether this process is a subagent of another prima (which alone writes to its stdin).
fn is_subagent() -> bool {
    std::env::var_os("PRIMA_PARENT_LEDGER").is_some()
}

fn first_line(s: &str) -> String {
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
    })
}

/// A prompt's content blocks as prima takes them: the typed text (the person's words), and what goes with it for
/// the model only (embedded files, images).
fn prompt_parts(blocks: &[Value]) -> (String, Vec<Attachment>) {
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
    out: Out,
    sessions: Arc<Mutex<HashMap<String, Arc<Live>>>>,
    base: Config,
    cli_provider: Option<String>,
    cli_model: Option<String>,
    home: PathBuf,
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
        })
    }

    /// One message from the client: a request or notification (handled in its own task, since a prompt runs for
    /// minutes while cancels and permission answers arrive), or the answer to a request prima sent.
    pub fn incoming(self: &Arc<Self>, msg: Value) {
        if msg.get("method").is_none() {
            if let Some(id) = msg["id"].as_u64()
                && let Some(tx) = self.out.pending.lock().unwrap().remove(&id)
            {
                let _ = tx.send(msg);
            }
            return;
        }
        let me = self.clone();
        tokio::spawn(async move {
            let method = msg["method"].as_str().unwrap_or_default().to_string();
            let id = msg.get("id").cloned();
            let result = handle(&method, msg["params"].clone(), &me).await;
            let Some(id) = id else { return };
            me.out.send(match result {
                Ok(r) => json!({"jsonrpc": "2.0", "id": id, "result": r}),
                Err((code, message)) => json!({"jsonrpc": "2.0", "id": id, "error": {"code": code, "message": message}}),
            });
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

type Reply = std::result::Result<Value, (i64, String)>;

fn internal(e: anyhow::Error) -> (i64, String) {
    (-32603, format!("{e:#}"))
}

async fn handle(method: &str, params: Value, server: &Server) -> Reply {
    let (out, sessions, home) = (&server.out, &server.sessions, server.home.as_path());
    let (base, cli_provider, cli_model) = (server.base.clone(), server.cli_provider.clone(), server.cli_model.clone());
    let live = |id: &str| sessions.lock().unwrap().get(id).cloned().ok_or((-32002, format!("no session {id}")));
    match method {
        "initialize" => Ok(json!({
            "protocolVersion": PROTOCOL_VERSION,
            "agentCapabilities": {
                "loadSession": true,
                "promptCapabilities": {"image": true, "audio": false, "embeddedContext": true},
                "mcpCapabilities": {"http": false, "sse": false},
            },
            "authMethods": [],
            "agentInfo": {"name": "prima", "title": "prima", "version": env!("CARGO_PKG_VERSION")},
        })),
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
            let cwd = PathBuf::from(params["cwd"].as_str().ok_or((-32602, "cwd is required".to_string()))?);
            let cwd = cwd.canonicalize().map_err(|e| (-32602, format!("{}: {e}", cwd.display())))?;
            let session = if method == "session/new" {
                Session::create(home).map_err(internal)?
            } else {
                let id = params["sessionId"].as_str().unwrap_or_default();
                Session::open(home, id).map_err(|e| (-32002, format!("{e:#}")))?
            };
            let id = session.id.clone();
            let (cfg, spec, key) = crate::prepare(base, cli_provider.as_deref(), cli_model.as_deref(), home, &session)
                .map_err(|e| (-32000, format!("{e:#}")))?;
            if cfg.mode != Mode::Yolo && !prima_core::sandbox::available() {
                return Err((-32603, "no sandbox is available on this system; start prima acp --mode yolo to go without one".into()));
            }
            let current: Arc<Mutex<String>> = Default::default();
            let approver = Arc::new(AcpApprover { out: out.clone(), session: id.clone(), current: current.clone() });
            let (o, sid, cur) = (out.clone(), id.clone(), current.clone());
            let events: prima_core::agent::EventFn = Arc::new(move |e| {
                if let Some(u) = update_for(&e, &cur) {
                    o.notify(&sid, u);
                }
            });
            // A subagent's session: only its own parent's, and set up as the `prima -p` path sets one up.
            let parent = std::env::var("PRIMA_PARENT_SESSION").unwrap_or_default();
            if is_subagent() {
                let mark = session.state_dir().join("parent");
                if method == "session/load" {
                    if std::fs::read_to_string(&mark).ok().as_deref() != Some(parent.as_str()) {
                        return Err((-32002, "that session is not a subagent of this session".into()));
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
            let mode = agent.mode();
            if method == "session/load" {
                replay(out, &id, &agent.shown());
            }
            if !params["mcpServers"].as_array().is_none_or(|a| a.is_empty()) {
                out.notify(&id, json!({"sessionUpdate": "agent_thought_chunk", "content": {"type": "text",
                    "text": "[prima] MCP servers from the editor are not used; prima reaches yours (prima mcp add) through commands\n"}}));
            }
            let (inbox, limits) = (agent.inbox(), agent.limits_handle());
            sessions
                .lock()
                .unwrap()
                .insert(id.clone(), Arc::new(Live { agent: Arc::new(tokio::sync::Mutex::new(agent)), cancel: Default::default(), inbox, limits }));
            Ok(if method == "session/new" { json!({"sessionId": id, "modes": modes(mode)}) } else { json!({"modes": modes(mode)}) })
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
            let (mut status, mut reply) = agent.submit_from(&text, &attached, person, &token).await.map_err(internal)?;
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
                other => return Err((-32602, format!("unknown mode {other:?}"))),
            };
            if mode != Mode::Yolo && !prima_core::sandbox::available() {
                return Err((-32603, "no sandbox on this system".into()));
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
            l.inbox.lock().unwrap().push(prima_core::agent::Queued { text, person });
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
        _ => Err((-32601, format!("prima does not handle {method}"))),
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
