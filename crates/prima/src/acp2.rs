//! ACP version 2 (schema of 2026-12-15, Preview), for a client that asks for it in `initialize`; a client asking
//! for version 1 gets acp.rs as before, and so do prima's own subagents and its web page.
//!
//! What changes for prima: a prompt is answered with its message id as soon as it is in the conversation (a
//! prompt sent while the model works waits in the session's inbox and is answered when the model takes it), the
//! turn's end is a `state_update` to idle; every message has an id that is kept in the session's journal, so a
//! resumed session replays the same ids; modes become config options, with the model and effort beside them;
//! sessions can be listed, closed, deleted and titled; the meter, notices and compactions have their own updates.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use prima_core::agent::{Event, Queued, Status};
use prima_core::config::Mode;
use prima_core::journal::{Entry, Journal, line_id, new_id};
use prima_core::session::Session;
use serde_json::{Value, json};
use tokio::sync::oneshot;
use tokio_util::sync::CancellationToken;

use crate::acp::{Live, Out, Reply, RpcError, Server, first_line, internal, is_subagent, open, prompt_parts};

/// Told when a prompt's message is in, or the error the prompt fails with.
type Waiter = oneshot::Sender<Result<(), (i64, String)>>;

/// A v2 session's state on its connection.
pub struct V2 {
    /// The session's working directory (a permission request's `cwd`).
    pub cwd: PathBuf,
    /// While a resume replays the conversation, live updates wait here (with the session each is for).
    hold: Mutex<Option<Vec<(String, Value)>>>,
    /// Prompts waiting to be answered: by message id, told when the message is in (or why it never will be).
    waiters: Mutex<HashMap<String, Waiter>>,
    /// Idempotency keys of prompts not yet in the journal, and their message ids.
    keys: Mutex<HashMap<String, String>>,
    running: AtomicBool,
    /// Permission requests waiting for the person, withdrawn on cancel.
    permissions: Mutex<Vec<u64>>,
    /// The id of the reply the model is writing (the agent's handle).
    pub reply_id: Mutex<Option<Arc<Mutex<String>>>>,
    /// The session's config options as last sent, for a resume while a turn holds the agent.
    config: Mutex<Value>,
    /// The command running now and what cancels it alone (the agent's handle).
    pub running_call: Mutex<Option<prima_core::agent::RunningCall>>,
    /// Commands seen, by tool call id: what each runs, and whether the client cancelled it.
    commands: Mutex<HashMap<String, (String, bool)>>,
    /// This session's id.
    pub session: Mutex<String>,
    /// Its subagents' sessions as last announced: their prima id and the update sent.
    children: Mutex<HashMap<String, (String, Value)>>,
    /// Per subagent session, which of its messages is current (a command starts the next).
    child_messages: Mutex<HashMap<String, u64>>,
    /// The session's subagents, reached without waiting for its turn.
    pub manager: Mutex<Option<Arc<prima_core::subagents::Manager>>>,
    /// A subagent reported: an idle session wakes to take it up.
    reported: tokio::sync::Notify,
    /// The background last told, to tell an idle session's change of it.
    last_background: Mutex<Vec<Value>>,
    /// Whether the client has been told the session's title (its first message, unless it was named).
    titled: AtomicBool,
    /// The client can rewind: cursors that allow it say so.
    rewind: bool,
    /// The client takes forms (elicitation): the model's questions go to the person there.
    pub elicit: bool,
    /// Cursors as last told, by id.
    cursors_sent: Mutex<HashMap<String, Value>>,
}

impl V2 {
    pub fn new(cwd: PathBuf, rewind: bool, elicit: bool) -> Self {
        Self {
            cwd,
            hold: Default::default(),
            waiters: Default::default(),
            keys: Default::default(),
            running: Default::default(),
            permissions: Default::default(),
            reply_id: Default::default(),
            config: Mutex::new(json!([])),
            running_call: Default::default(),
            commands: Default::default(),
            session: Default::default(),
            children: Default::default(),
            child_messages: Default::default(),
            manager: Default::default(),
            reported: tokio::sync::Notify::new(),
            last_background: Default::default(),
            titled: AtomicBool::new(false),
            rewind,
            elicit,
            cursors_sent: Default::default(),
        }
    }

    fn send(&self, out: &Out, session: &str, update: Value) {
        match self.hold.lock().unwrap().as_mut() {
            Some(held) => held.push((session.to_string(), update)),
            None => out.notify(session, update),
        }
    }

    /// A subagent's session made known to the client (once), before anything of its own is shown.
    fn announce(&self, out: &Out, child: &str) {
        let new = !self.children.lock().unwrap().contains_key(child);
        if new {
            let u = json!({"sessionUpdate": "subagent_update", "sessionId": child, "state": {"state": "running"}, "cwd": self.cwd,
                           "capabilities": {"cancel": {}}});
            self.children.lock().unwrap().insert(child.to_string(), (String::new(), u.clone()));
            self.send(out, &self.parent(), u);
        }
    }

    fn parent(&self) -> String {
        self.session.lock().unwrap().clone()
    }

    /// Subagents working while this session waits: what goes on in the background.
    fn background(&self) -> Vec<Value> {
        let manager = self.manager.lock().unwrap().clone();
        manager
            .map(|m| m.info())
            .unwrap_or_default()
            .into_iter()
            .filter(|i| matches!(i.state.as_str(), "starting" | "working"))
            .filter_map(|i| i.session.map(|s| json!({"type": "subagent", "sessionId": s})))
            .collect()
    }

    fn reports_waiting(&self) -> bool {
        self.manager.lock().unwrap().as_ref().is_some_and(|m| !m.reports.lock().unwrap().is_empty())
    }

    fn reply_id(&self) -> String {
        self.reply_id.lock().unwrap().as_ref().map(|r| r.lock().unwrap().clone()).unwrap_or_default()
    }
}

pub fn initialize_result() -> Value {
    json!({
        "protocolVersion": crate::acp::PROTOCOL_VERSION_2,
        "info": {"name": "prima", "title": "prima", "version": env!("CARGO_PKG_VERSION")},
        "capabilities": {
            "session": {
                "prompt": {"image": {}, "embeddedContext": {}},
                "mcp": {"stdio": {}, "http": {}},
                // Draft: a session can be forked, whole or from a cursor.
                "fork": {},
                "delete": {},
                "title": {},
            },
        },
        "authMethods": [],
        // A prompt sent while the model works is taken at its next step (after the command it is running), not
        // after the turn: the client may send at once.
        "_meta": {"steering": {"supported": true}},
    })
}

/// An unknown session, as v2 reports one.
pub fn no_session(id: &str, message: &str) -> RpcError {
    RpcError { code: -32002, message: message.to_string(), data: Some(json!({"sessionId": id})) }
}

fn text(t: &str) -> Value {
    json!({"type": "text", "text": t})
}

fn state(state: &str, stop: Option<&str>, error: Option<&str>) -> Value {
    let mut u = json!({"sessionUpdate": "state_update", "state": state});
    if let Some(s) = stop {
        u["stopReason"] = json!(s);
    }
    if let Some(e) = error {
        u["error"] = json!({"code": -32603, "message": e});
    }
    u
}

/// The terminal a command's output is shown in: one per tool call.
fn terminal_id(tool: &str) -> String {
    format!("t-{tool}")
}

fn with_background(mut u: Value, st: &V2) -> Value {
    let background = st.background();
    *st.last_background.lock().unwrap() = background.clone();
    if !background.is_empty() {
        u["background"] = json!(background);
    }
    u
}

/// Wake the session whenever a subagent reports, as long as the session is open.
pub fn wake_on_reports(out: Out, live: &Arc<Live>, session: String) {
    let Some(st) = live.v2.clone() else { return };
    let weak = Arc::downgrade(live);
    tokio::spawn(async move {
        loop {
            st.reported.notified().await;
            let Some(live) = weak.upgrade() else { return };
            run_turns(out.clone(), session.clone(), live, Start::Reports).await;
        }
    });
}

fn tool_title(command: &str, escalate: bool) -> String {
    if escalate { format!("{} (outside the sandbox)", first_line(command)) } else { first_line(command) }
}

/// What prima's events look like to a v2 client.
pub fn event(out: &Out, session: &str, st: &V2, current: &Mutex<String>, e: &Event) {
    let update = match e {
        Event::Text(t) => json!({"sessionUpdate": "agent_message_chunk", "messageId": st.reply_id(), "content": text(t)}),
        Event::Thinking(t) => {
            json!({"sessionUpdate": "agent_thought_chunk", "messageId": format!("t{}", st.reply_id()), "content": text(t)})
        }
        Event::Notice(n) => json!({"sessionUpdate": "notice", "severity": "info", "title": n}),
        Event::Image { media_type, data } => {
            use base64::Engine;
            json!({"sessionUpdate": "agent_message_chunk", "messageId": st.reply_id(), "content": {"type": "image", "mimeType": media_type,
                   "data": base64::engine::general_purpose::STANDARD.encode(data), "_meta": {"name": "the image the model looked at"}}})
        }
        Event::Retry { wait_s, reason } => {
            json!({"sessionUpdate": "notice", "severity": "warning", "title": format!("retrying in {wait_s:.0}s: {reason}")})
        }
        Event::Inserted(messages) => {
            // A session without a name is called by its first message, as prima's lists call it.
            if let Some((_, first)) = messages.first()
                && !st.titled.swap(true, Ordering::SeqCst)
            {
                let title: String = first.lines().next().unwrap_or_default().chars().take(80).collect();
                st.send(out, session, json!({"sessionUpdate": "session_info_update", "title": title}));
            }
            for (id, t) in messages {
                st.send(out, session, json!({"sessionUpdate": "user_message", "messageId": id, "content": [text(t)]}));
                if let Some(w) = st.waiters.lock().unwrap().remove(id) {
                    let _ = w.send(Ok(()));
                }
            }
            return;
        }
        Event::ToolStart { id, command, escalate } => {
            *current.lock().unwrap() = id.clone();
            st.commands.lock().unwrap().insert(id.clone(), (command.clone(), false));
            json!({"sessionUpdate": "tool_call_update", "toolCallId": id, "name": "bash", "title": tool_title(command, *escalate),
                   "kind": "execute", "status": "pending", "rawInput": {"command": command, "escalate": escalate}})
        }
        Event::ToolDecision { id, ran: true, .. } => {
            // It runs: its output goes to a terminal of its own, and it can be cancelled alone.
            let command = st.commands.lock().unwrap().get(id).map(|c| c.0.clone()).unwrap_or_default();
            st.send(out, session, json!({"sessionUpdate": "terminal_update", "terminalId": terminal_id(id), "command": command,
                "cwd": st.cwd, "capabilities": {"cancel": {}}}));
            json!({"sessionUpdate": "tool_call_update", "toolCallId": id, "status": "in_progress", "capabilities": {"cancel": {}},
                   "content": [{"type": "terminal", "terminalId": terminal_id(id)}]})
        }
        Event::Output { id, data } => {
            use base64::Engine;
            json!({"sessionUpdate": "terminal_output_chunk", "terminalId": terminal_id(id),
                   "data": base64::engine::general_purpose::STANDARD.encode(data)})
        }
        Event::Exited { id, code } => {
            let status = match code {
                Some(c) => json!({"exitCode": c}),
                None => json!({"signal": "SIGKILL"}),
            };
            json!({"sessionUpdate": "terminal_update", "terminalId": terminal_id(id), "exitStatus": status})
        }
        Event::ToolDecision { id, ran: false, how } => {
            st.commands.lock().unwrap().remove(id);
            json!({"sessionUpdate": "tool_call_update", "toolCallId": id, "status": "failed",
                   "content": [{"type": "content", "content": text(&format!("Not run: {how}"))}]})
        }
        Event::ToolEnd { id, result, ok } => {
            let (ran, cancelled) = st.commands.lock().unwrap().remove(id).map(|c| (true, c.1)).unwrap_or((false, false));
            let mut content = vec![json!({"type": "content", "content": text(result)})];
            if ran {
                content.insert(0, json!({"type": "terminal", "terminalId": terminal_id(id)}));
            }
            let status = if cancelled { "cancelled" } else if *ok { "completed" } else { "failed" };
            json!({"sessionUpdate": "tool_call_update", "toolCallId": id, "status": status, "content": content})
        }
        Event::Reported(id) => {
            st.reported.notify_one();
            json!({"sessionUpdate": "notice", "severity": "info", "title": format!("subagent {id} reported")})
        }
        Event::Usage { used, size, cost_usd } => usage(*used, *size, *cost_usd),
        Event::Compaction { id, status, summary } => {
            let mut u = json!({"sessionUpdate": "compaction_update", "compactionId": id, "status": status});
            if let Some(s) = summary {
                u["summary"] = json!([text(s)]);
            }
            u
        }
        Event::Subagents(list) => {
            // An idle session whose background changed says so: the state is a snapshot, told again.
            if !st.running.load(Ordering::SeqCst) && *st.last_background.lock().unwrap() != st.background() {
                st.send(out, session, with_background(state("idle", Some("end_turn"), None), st));
            }
            for info in list {
                let Some(child) = &info.session else { continue };
                let u = subagent_update(info, &st.cwd);
                let mut children = st.children.lock().unwrap();
                if children.get(child).map(|c| &c.1) != Some(&u) {
                    children.insert(child.clone(), (info.id.clone(), u.clone()));
                    drop(children);
                    st.send(out, session, u);
                }
            }
            return;
        }
        Event::Child { session: child, update } => {
            st.announce(out, child);
            if let Some(u) = child_update(st, session, child, update) {
                st.send(out, child, u);
            }
            return;
        }
        Event::Delivered(_) | Event::Meter(_) | Event::TurnEnd { .. } => return,
    };
    st.send(out, session, update);
}

/// The session's cursors as `cursor_update`s (a draft of v2): one before each message the person sent and one
/// after each turn's last reply, each offering a fork, and a rewind when the client can do one, while the
/// conversation before it is unchanged.
fn cursor_updates(session: &Session, rewind: bool) -> Vec<Value> {
    let messages = prima_core::transcript::read_bytes(&session.transcript_path())
        .and_then(|b| prima_core::transcript::parse(&b).ok())
        .unwrap_or_default();
    prima_core::cursors::cursors(&session.state_dir(), &messages)
        .into_iter()
        .map(|c| {
            let mut caps = json!({});
            if c.intact {
                caps["fork"] = json!({});
                if rewind && c.at.is_some() {
                    caps["rewind"] = json!({});
                }
            }
            json!({"sessionUpdate": "cursor_update", "cursorId": c.id, "capabilities": caps,
                   "anchor": {"type": c.kind, "messageId": c.message_id, "position": c.position}})
        })
        .collect()
}

/// Tell the client the cursors that are new or changed since it was last told.
fn send_cursors(out: &Out, sid: &str, st: &V2, session: &Session) {
    // A draft update: only for a client that said it takes the draft's cursors (by declaring rewind).
    if !st.rewind {
        return;
    }
    for u in cursor_updates(session, st.rewind) {
        let id = u["cursorId"].as_str().unwrap_or_default().to_string();
        let mut sent = st.cursors_sent.lock().unwrap();
        if sent.get(&id) != Some(&u) {
            sent.insert(id, u.clone());
            drop(sent);
            st.send(out, sid, u);
        }
    }
}

/// A subagent as v2 shows one: its session, task and state.
fn subagent_update(info: &prima_core::subagents::Info, cwd: &std::path::Path) -> Value {
    let state = match info.state.as_str() {
        "starting" | "working" => json!({"state": "running"}),
        "paused" | "stopped" => json!({"state": "idle", "stopReason": "cancelled"}),
        s if s.starts_with("failed") => json!({"state": "idle", "stopReason": "error", "error": {"code": -32603, "message": s}}),
        _ => json!({"state": "idle", "stopReason": "end_turn"}),
    };
    let cwd = if info.cwd.as_os_str().is_empty() { cwd.to_path_buf() } else { info.cwd.clone() };
    let title = match &info.agent {
        Some(a) => format!("{} ({a}): {}", info.id, info.task),
        None => format!("{}: {}", info.id, info.task),
    };
    json!({"sessionUpdate": "subagent_update", "sessionId": info.session, "title": title, "state": state, "cwd": cwd,
           "capabilities": {"cancel": {}}})
}

/// A subagent's own update (version 1's shape, from its process) as version 2's, under its session.
fn child_update(st: &V2, parent: &str, child: &str, u: &Value) -> Option<Value> {
    let current = |bump: bool| {
        let mut m = st.child_messages.lock().unwrap();
        let n = m.entry(child.to_string()).or_insert(0);
        if bump {
            *n += 1;
        }
        *n
    };
    Some(match u["sessionUpdate"].as_str()? {
        "_prima/task" => {
            current(true);
            let content = json!([text(u["text"].as_str().unwrap_or_default())]);
            let id = u["messageId"].clone();
            if u["fromPerson"] == true {
                json!({"sessionUpdate": "user_message", "messageId": id, "content": content})
            } else {
                json!({"sessionUpdate": "session_message", "messageId": id, "senderSessionId": parent, "recipientSessionId": child, "content": content})
            }
        }
        "agent_message_chunk" => json!({"sessionUpdate": "agent_message_chunk", "messageId": format!("{child}-a{}", current(false)), "content": u["content"]}),
        "agent_thought_chunk" => json!({"sessionUpdate": "agent_thought_chunk", "messageId": format!("{child}-t{}", current(false)), "content": u["content"]}),
        "user_message_chunk" => {
            let n = current(true);
            json!({"sessionUpdate": "user_message", "messageId": format!("{child}-u{n}"), "content": [u["content"]]})
        }
        "tool_call" => {
            current(true);
            let mut t = json!({"sessionUpdate": "tool_call_update", "name": "bash"});
            for k in ["toolCallId", "title", "kind", "status", "rawInput", "content"] {
                if !u[k].is_null() {
                    t[k] = u[k].clone();
                }
            }
            t
        }
        "tool_call_update" => {
            let mut t = json!({"sessionUpdate": "tool_call_update"});
            for k in ["toolCallId", "status", "content"] {
                if !u[k].is_null() {
                    t[k] = u[k].clone();
                }
            }
            t
        }
        _ => return None,
    })
}

fn usage(used: u64, size: Option<u64>, cost: Option<f64>) -> Value {
    let mut u = json!({"sessionUpdate": "usage_update", "used": used});
    if let Some(s) = size {
        u["size"] = json!(s);
    }
    if let Some(c) = cost {
        u["cost"] = json!({"amount": c, "currency": "USD"});
    }
    u
}

/// A command outside the sandbox put to the person: the session waits on them (`requires_action`) meanwhile.
pub async fn approve(out: &Out, session: &str, st: &V2, tool: &str, command: &str, why: &str) -> Option<bool> {
    let params = json!({
        "sessionId": session,
        "title": format!("Run outside the sandbox: {}", first_line(command)),
        "description": why,
        "subject": {"type": "command", "command": command, "cwd": st.cwd, "toolCallId": tool},
        "options": [
            {"optionId": "allow", "name": "Run it outside the sandbox", "kind": "allow_once"},
            {"optionId": "reject", "name": "Refuse", "kind": "reject_once"},
        ],
    });
    st.send(out, session, state("requires_action", None, None));
    let (id, rx) = out.start_request("session/request_permission", params);
    st.permissions.lock().unwrap().push(id);
    let answer = rx.await.ok();
    st.permissions.lock().unwrap().retain(|p| *p != id);
    st.send(out, session, state("running", None, None));
    let answer = answer?;
    // Only an explicit allow runs it; anything else (cancelled, unknown) is a refusal.
    Some(answer["result"]["outcome"]["outcome"] == "selected" && answer["result"]["outcome"]["optionId"] == "allow")
}

/// The model's question (`prima ask`) as a form with one answer: the session waits on the person meanwhile, and a
/// cancel withdraws it. `Some(None)` when they declined or cancelled.
pub async fn ask(out: &Out, session: &str, st: &V2, tool: &str, question: &str) -> Option<Option<String>> {
    let mut params = json!({
        "sessionId": session,
        "mode": "form",
        "message": question,
        "requestedSchema": {"type": "object", "properties": {"answer": {"type": "string", "title": "Your answer"}}, "required": ["answer"]},
    });
    if !tool.is_empty() {
        params["toolCallId"] = json!(tool);
    }
    st.send(out, session, state("requires_action", None, None));
    let (id, rx) = out.start_request("elicitation/create", params);
    st.permissions.lock().unwrap().push(id);
    let answer = rx.await.ok();
    st.permissions.lock().unwrap().retain(|p| *p != id);
    st.send(out, session, state("running", None, None));
    let r = &answer?["result"];
    Some(match (r["action"].as_str(), r["content"]["answer"].as_str()) {
        (Some("accept"), Some(a)) if !a.trim().is_empty() => Some(a.trim().to_string()),
        _ => None,
    })
}

fn mode_of(v: &str) -> Option<Mode> {
    match v {
        "auto" => Some(Mode::Auto),
        "ask" => Some(Mode::Ask),
        "yolo" => Some(Mode::Yolo),
        _ => None,
    }
}

/// The session's settings as config options: the mode, the model and the effort.
fn config_options(agent: &crate::RealAgent) -> Value {
    let select = |id: &str, name: &str, category: &str, current: &str, options: Vec<(String, String)>| {
        json!({"configId": id, "name": name, "category": category, "type": "select", "currentValue": current,
               "options": options.into_iter().map(|(v, d)| json!({"value": v, "name": v, "description": d})).collect::<Vec<_>>()})
    };
    let mut models: Vec<String> = prima_core::provider::known_models(agent.provider_name()).iter().map(|m| m.to_string()).collect();
    if !models.contains(&agent.model_name) {
        models.insert(0, agent.model_name.clone());
    }
    json!([
        select("mode", "Mode", "mode", &agent.mode().to_string(), vec![
            ("auto".into(), "Commands run in the sandbox; leaving it is reviewed by the classifier".into()),
            ("ask".into(), "Commands run in the sandbox; leaving it is put to you".into()),
            ("yolo".into(), "No sandbox and no review: every command runs as you".into()),
        ]),
        select("model", "Model", "model", &agent.model_name.clone(), models.into_iter().map(|m| (m, String::new())).collect()),
        select("effort", "Effort", "thought_level", agent.effort(),
            ["low", "medium", "high", "xhigh", "max"].iter().map(|e| (e.to_string(), String::new())).collect()),
    ])
    .as_array()
    .map(|a| {
        // Options without a description leave it out.
        Value::Array(a.iter().cloned().map(|mut o| {
            for opt in o["options"].as_array_mut().into_iter().flatten() {
                if opt["description"] == "" {
                    opt.as_object_mut().unwrap().remove("description");
                }
            }
            o
        }).collect())
    })
    .unwrap()
}

/// What the person can type with `/`: prima's own and their skills.
fn available_commands(home: &std::path::Path, cwd: &std::path::Path) -> Value {
    let mut cmds = vec![
        json!({"type": "command", "name": "init", "description": "Write or improve AGENTS.md for this repository"}),
        json!({"type": "command", "name": "review", "description": "Review the uncommitted changes", "input": {"type": "text", "hint": "what to focus on"}}),
    ];
    for s in prima_core::skills::skills(home, cwd).into_iter().filter(|s| s.user_invocable) {
        cmds.push(json!({"type": "command", "name": s.name, "description": s.description, "input": {"type": "text", "hint": "arguments"}}));
    }
    Value::Array(cmds)
}

async fn session_setup(live: &Live) -> (Value, Value) {
    let agent = live.agent.lock().await;
    let config = config_options(&agent);
    *live.v2.as_ref().unwrap().config.lock().unwrap() = config.clone();
    (config, available_commands(&agent.home, &agent.workdir))
}

/// Seconds since 1970 as RFC 3339 (UTC).
fn rfc3339(t: std::time::SystemTime) -> String {
    let secs = t.duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0);
    let (days, rem) = (secs.div_euclid(86_400), secs.rem_euclid(86_400));
    // Howard Hinnant's civil_from_days.
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02}T{:02}:{:02}:{:02}Z", rem / 3600, rem % 3600 / 60, rem % 60)
}

/// A session's conversation from its journal, as v2's whole-message upserts, with the ids it was shown with.
/// A decision or result patches the latest call with its id (ids can repeat).
fn replay(out: &Out, session: &str, journal: &Journal, parent: Option<&str>) {
    let mut updates: Vec<Value> = Vec::new();
    let mut calls: HashMap<String, usize> = HashMap::new();
    for (n, e) in journal.entries() {
        match e {
            Entry::User { text: t, id, parent: true, .. } if parent.is_some() => updates.push(json!({"sessionUpdate": "session_message",
                "messageId": id.unwrap_or_else(|| line_id(n)), "senderSessionId": parent, "recipientSessionId": session, "content": [text(&t)]})),
            Entry::User { text: t, id, .. } => updates.push(
                json!({"sessionUpdate": "user_message", "messageId": id.unwrap_or_else(|| line_id(n)), "content": [text(&t)]}),
            ),
            Entry::Assistant { text: t, id } => updates.push(
                json!({"sessionUpdate": "agent_message", "messageId": id.unwrap_or_else(|| line_id(n)), "content": [text(&t)]}),
            ),
            Entry::Call { id, input } => {
                let command = input["command"].as_str().unwrap_or_default();
                calls.insert(id.clone(), updates.len());
                updates.push(json!({"sessionUpdate": "tool_call_update", "toolCallId": id, "name": "bash",
                    "title": tool_title(command, input["escalate"].as_bool().unwrap_or(false)), "kind": "execute",
                    "status": "completed", "rawInput": input}));
            }
            Entry::Decision { id, ran: false, how } => {
                if let Some(u) = calls.get(&id).map(|i| &mut updates[*i]) {
                    u["status"] = json!("failed");
                    u["content"] = json!([{"type": "content", "content": text(&format!("Not run: {how}"))}]);
                }
            }
            Entry::Result { id, output, ok } => {
                // A refusal already says why it did not run.
                if let Some(u) = calls.get(&id).map(|i| &mut updates[*i])
                    && u["status"] != "failed"
                {
                    u["status"] = json!(if ok { "completed" } else { "failed" });
                    u["content"] = json!([{"type": "content", "content": text(&output)}]);
                }
            }
            Entry::Compaction { id, summary, .. } => updates.push(
                json!({"sessionUpdate": "compaction_update", "compactionId": id, "status": "completed", "summary": [text(&summary)]}),
            ),
            // Notices are not replayed.
            Entry::Note { .. } | Entry::Decision { .. } | Entry::Rewind { .. } | Entry::Reset => {}
        }
    }
    for u in updates {
        out.notify(session, u);
    }
}

fn cursor(session: &Session, id: &str) -> Result<prima_core::cursors::Cursor, RpcError> {
    let messages = prima_core::transcript::read_bytes(&session.transcript_path())
        .and_then(|b| prima_core::transcript::parse(&b).ok())
        .unwrap_or_default();
    prima_core::cursors::cursors(&session.state_dir(), &messages)
        .into_iter()
        .find(|c| c.id == id)
        .ok_or_else(|| (-32602, format!("no cursor {id} in this session")).into())
}

fn live_session(server: &Server, id: &str) -> Result<Arc<Live>, RpcError> {
    if is_child(server, id) {
        return Err(child_refused());
    }
    server.sessions.lock().unwrap().get(id).cloned().ok_or_else(|| no_session(id, &format!("no session {id}")))
}

/// Whether *id* is a subagent's session shown on this connection.
fn is_child(server: &Server, id: &str) -> bool {
    server.sessions.lock().unwrap().values().any(|l| l.v2.as_ref().is_some_and(|st| st.children.lock().unwrap().contains_key(id)))
}

/// A request that names a subagent's session (other than a cancel): the protocol has the agent refuse it so.
fn child_refused() -> RpcError {
    (-32602, "that is a subagent's session: only session/cancel and the cancels of its items may name it".to_string()).into()
}

/// A prompt on its way in.
struct Prompt {
    text: String,
    attached: Vec<prima_core::agent::Attachment>,
    person: bool,
    id: String,
    key: Option<String>,
}

/// Run what the session has to do: the prompt *first* when there is one, then whatever waits in its inbox, as long
/// as there is something; each round ends with the session idle and why.
/// What starts a round of work: a prompt, what waits in the inbox, or subagents' reports.
enum Start {
    Prompt(Prompt),
    Queued,
    Reports,
}

async fn run_turns(out: Out, session: String, live: Arc<Live>, mut first: Start) {
    let st = live.v2.clone().unwrap();
    loop {
        let mut agent = live.agent.clone().lock_owned().await;
        let reports = matches!(first, Start::Reports) && st.reports_waiting();
        if !matches!(first, Start::Prompt(_)) && !reports && live.inbox.lock().unwrap().is_empty() {
            return;
        }
        let token = {
            let mut c = live.cancel.lock().unwrap();
            *c = CancellationToken::new();
            c.clone()
        };
        st.running.store(true, Ordering::SeqCst);
        st.send(&out, &session, with_background(state("running", None, None), &st));
        let mut result = match std::mem::replace(&mut first, Start::Queued) {
            Start::Prompt(Prompt { text, attached, person, id, key }) => {
                let r = agent.submit_message(&text, &attached, person, id.clone(), key, &token).await;
                if let Err(e) = &r
                    && let Some(w) = st.waiters.lock().unwrap().remove(&id)
                {
                    // It never went in: the prompt itself fails.
                    let _ = w.send(Err((-32603, format!("{e:#}"))));
                }
                r.map(Some)
            }
            Start::Reports if reports => agent.wake(&token).await.map(Some),
            _ => agent.continue_queued(&token).await,
        };
        while let Ok(Some((Status::Done, _))) = result {
            match agent.continue_queued(&token).await {
                Ok(None) => break,
                r => result = r,
            }
        }
        let update = match &result {
            Ok(Some((status, reply))) => match status {
                Status::Done => state("idle", Some("end_turn"), None),
                Status::Interrupted => state("idle", Some("cancelled"), None),
                Status::Refused => state("idle", Some("refusal"), None),
                Status::MaxTurns => state("idle", Some("max_turn_requests"), None),
                Status::ContextFull => state("idle", Some("max_tokens"), None),
                Status::MaxCost => {
                    st.send(&out, &session, json!({"sessionUpdate": "notice", "severity": "warning", "title": reply}));
                    state("idle", Some("max_turn_requests"), None)
                }
                Status::Error => state("idle", Some("error"), Some(reply)),
            },
            Ok(None) => state("idle", Some("end_turn"), None),
            Err(e) => state("idle", Some("error"), Some(&format!("{e:#}"))),
        };
        // Where the conversation can now be forked from or rewound to.
        if let Ok(s) = Session::open(&agent.home, &session) {
            send_cursors(&out, &session, &st, &s);
        }
        // What the files changed in this message, as one diff.
        if let Some((changes, patch)) = agent.message_changes().await {
            let changes: Vec<Value> = changes
                .into_iter()
                .map(|(op, path, old)| match old {
                    Some(o) => json!({"operation": op, "oldPath": o, "path": path}),
                    None => json!({"operation": op, "path": path}),
                })
                .collect();
            let mut diff = json!({"type": "diff", "changes": changes});
            if !patch.trim().is_empty() {
                diff["patch"] = json!({"format": "git_patch", "text": patch});
            }
            st.send(&out, &session, json!({"sessionUpdate": "tool_call_update", "toolCallId": new_id("changes-"), "name": "changes",
                "title": "Files changed", "kind": "edit", "status": "completed", "content": [diff]}));
        }
        st.running.store(false, Ordering::SeqCst);
        st.send(&out, &session, with_background(update, &st));
        drop(agent);
    }
}

pub async fn handle(method: &str, params: Value, server: &Server) -> Reply {
    let out = &server.out;
    let sid = params["sessionId"].as_str().unwrap_or_default().to_string();
    match method {
        "session/new" => {
            check_setup(&params)?;
            let (id, live) = open(server, &params, false, true).await?;
            apply_initial_options(&live, &params).await?;
            let (config, commands) = session_setup(&live).await;
            Ok(json!({"sessionId": id, "configOptions": config, "availableCommands": commands}))
        }
        "session/resume" => {
            check_setup(&params)?;
            let replay_from = &params["replayFrom"];
            let replay_all = match replay_from["type"].as_str() {
                _ if replay_from.is_null() => false,
                Some("start") => true,
                _ => return Err((-32602, "replayFrom: only {\"type\": \"start\"} is known".to_string()).into()),
            };
            if is_child(server, &sid) || (!is_subagent() && Session::open(&server.home, &sid).is_ok_and(|s| s.is_subagent())) {
                return Err(child_refused());
            }
            let open_already = server.sessions.lock().unwrap().get(&sid).cloned();
            let open_already_was = open_already.is_some();
            let live = match open_already {
                Some(l) => l,
                None => {
                    let (_, l) = Box::pin(open(server, &params, true, true)).await?;
                    l
                }
            };
            let st = live.v2.clone().ok_or_else(|| no_session(&sid, "the session is open on a version 1 connection"))?;
            if open_already_was {
                // Already open here: the servers this resume names replace the earlier ones.
                if let Ok(mut agent) = live.agent.try_lock() {
                    let (servers, _) = crate::acp::client_mcp(&params, true)?;
                    agent.supply_mcp(servers).map_err(internal)?;
                }
            }
            let session = Session::open(&server.home, &sid).map_err(|e| no_session(&sid, &format!("{e:#}")))?;
            *st.hold.lock().unwrap() = Some(Vec::new());
            if replay_all {
                replay(out, &sid, &Journal::new(&session.state_dir()), None);
                st.cursors_sent.lock().unwrap().clear();
                send_cursors(out, &sid, &st, &session);
                // Its subagents, each with its own conversation and its own replay_complete.
                let manager = st.manager.lock().unwrap().clone();
                let children = manager.map(|m| m.info()).unwrap_or_default();
                for info in children {
                    let Some(child) = info.session.clone() else { continue };
                    let u = subagent_update(&info, &st.cwd);
                    st.children.lock().unwrap().insert(child.clone(), (info.id.clone(), u.clone()));
                    out.notify(&sid, u);
                    if let Ok(cs) = Session::open(&server.home, &child) {
                        replay(out, &child, &Journal::new(&cs.state_dir()), Some(&sid));
                    }
                    out.notify(&child, json!({"sessionUpdate": "replay_complete"}));
                }
                out.notify(&sid, json!({"sessionUpdate": "replay_complete"}));
            }
            // Where the session is now, with the current state of each subagent still at work.
            if !replay_all {
                let manager = st.manager.lock().unwrap().clone();
                for info in manager.map(|m| m.info()).unwrap_or_default().iter().filter(|i| matches!(i.state.as_str(), "starting" | "working")) {
                    if let Some(child) = &info.session {
                        let u = subagent_update(info, &st.cwd);
                        st.children.lock().unwrap().insert(child.clone(), (info.id.clone(), u.clone()));
                        out.notify(&sid, u);
                    }
                }
            }
            let running = st.running.load(Ordering::SeqCst);
            let now = if running { state("running", None, None) } else { state("idle", Some("end_turn"), None) };
            out.notify(&sid, with_background(now, &st));
            let mut info = json!({"sessionUpdate": "session_info_update"});
            if let Some(t) = session.title().or_else(|| session.first_message()) {
                info["title"] = json!(t);
            }
            if let Ok(m) = std::fs::metadata(session.transcript_path()).and_then(|m| m.modified()) {
                info["updatedAt"] = json!(rfc3339(m));
            }
            st.titled.store(true, Ordering::SeqCst);
            out.notify(&sid, info);
            let (config, commands) = match live.agent.try_lock() {
                Ok(agent) => {
                    let t = &agent.meter.totals;
                    out.notify(&sid, usage(agent.context_estimate(), agent.context_window(), t.cost_known.then_some(t.cost_usd)));
                    let c = config_options(&agent);
                    *st.config.lock().unwrap() = c.clone();
                    (c, available_commands(&agent.home, &agent.workdir))
                }
                Err(_) => (st.config.lock().unwrap().clone(), available_commands(&server.home, &st.cwd)),
            };
            for (s, u) in st.hold.lock().unwrap().take().unwrap_or_default() {
                out.notify(&s, u);
            }
            Ok(json!({"configOptions": config, "availableCommands": commands}))
        }
        "session/list" => {
            // Compared as the sessions record theirs: resolved (macOS's /var is /private/var).
            let cwd = params["cwd"].as_str().map(|c| PathBuf::from(c).canonicalize().unwrap_or_else(|_| PathBuf::from(c)));
            let skip = match params["cursor"].as_str() {
                None => 0,
                Some(c) => c.strip_prefix("o").and_then(|n| n.parse::<usize>().ok()).ok_or((-32602, "unknown cursor".to_string()))?,
            };
            const PAGE: usize = 50;
            let all = Session::list(&server.home, cwd.as_deref());
            let sessions: Vec<Value> = all
                .iter()
                .skip(skip)
                .take(PAGE)
                .map(|i| json!({"sessionId": i.session.id, "cwd": i.workdir, "title": i.name(), "updatedAt": rfc3339(i.used)}))
                .collect();
            let mut r = json!({"sessions": sessions});
            if all.len() > skip + PAGE {
                r["nextCursor"] = json!(format!("o{}", skip + PAGE));
            }
            Ok(r)
        }
        "session/close" => {
            close(server, &sid).await;
            Ok(json!({}))
        }
        // Draft: a copy of the session, whole or up to a cursor, in the folder given; opened here, to be resumed.
        "session/fork" => {
            if is_child(server, &sid) {
                return Err(child_refused());
            }
            check_setup(&params)?;
            let cwd = params["cwd"].as_str().map(PathBuf::from).filter(|p| p.is_absolute()).ok_or((-32602, "cwd must be an absolute path".to_string()))?;
            let cwd = cwd.canonicalize().map_err(|e| (-32602, format!("{}: {e}", cwd.display())))?;
            let src = Session::open(&server.home, &sid).map_err(|e| no_session(&sid, &format!("{e:#}")))?;
            let at = match params["cursorId"].as_str() {
                None => None,
                Some(c) => {
                    let found = cursor(&src, c)?;
                    if !found.intact {
                        return Err((-32602, "the conversation before that cursor has changed since (an edit or a compaction)".to_string()).into());
                    }
                    found.at
                }
            };
            let copy = prima_core::cursors::fork(&server.home, &src, at, Some(&cwd)).map_err(|e| (-32602, format!("{e:#}")))?;
            let mut p = params.clone();
            p["sessionId"] = json!(copy.id);
            p["cwd"] = json!(cwd);
            let (id, live) = Box::pin(open(server, &p, true, true)).await?;
            let (config, commands) = session_setup(&live).await;
            if let Some(t) = copy.title() {
                let st = live.v2.clone().unwrap();
                st.titled.store(true, Ordering::SeqCst);
                st.send(out, &id, json!({"sessionUpdate": "session_info_update", "title": t}));
            }
            Ok(json!({"sessionId": id, "configOptions": config, "availableCommands": commands}))
        }
        // Draft: back to a cursor; the conversation after it goes (the files stay), and the session keeps its id.
        "session/rewind" => {
            let live = live_session(server, &sid)?;
            let st = live.v2.clone().unwrap();
            let session = Session::open(&server.home, &sid).map_err(|e| no_session(&sid, &format!("{e:#}")))?;
            let cursor_id = params["cursorId"].as_str().ok_or((-32602, "cursorId is required".to_string()))?;
            let found = cursor(&session, cursor_id)?;
            let index = match (found.at, found.intact && st.rewind) {
                (Some(i), true) => i,
                _ => return Err((-32602, "that cursor cannot be rewound to".to_string()).into()),
            };
            cancel(out, &live);
            let mut agent = live.agent.lock().await;
            agent.rewind_conversation(index).await.map_err(|e| (-32602, format!("{e:#}")))?;
            drop(agent);
            st.cursors_sent.lock().unwrap().clear();
            out.notify(&sid, json!({"sessionUpdate": "session_rewound", "cursorId": cursor_id}));
            Ok(json!({}))
        }
        "session/delete" => {
            let session = Session::open(&server.home, &sid).map_err(|e| no_session(&sid, &format!("{e:#}")))?;
            close(server, &sid).await;
            session.trash(&server.home).map_err(internal)?;
            Ok(json!({}))
        }
        "session/set_title" => {
            let title = params["title"].as_str().ok_or((-32602, "title is required".to_string()))?.trim().to_string();
            let session = Session::open(&server.home, &sid).map_err(|e| no_session(&sid, &format!("{e:#}")))?;
            session.set_title(&title).map_err(internal)?;
            if let Some(st) = server.sessions.lock().unwrap().get(&sid).and_then(|l| l.v2.clone()) {
                st.titled.store(true, Ordering::SeqCst);
                st.send(out, &sid, json!({"sessionUpdate": "session_info_update", "title": title}));
            }
            Ok(json!({"title": title}))
        }
        "session/prompt" => prompt(server, &sid, &params).await,
        "session/cancel" => {
            if let Ok(l) = live_session(server, &sid) {
                cancel(out, &l);
            } else {
                // A subagent's session: pausing it stops its turn.
                let lives: Vec<Arc<Live>> = server.sessions.lock().unwrap().values().cloned().collect();
                for l in lives {
                    let ours = l.v2.as_ref().is_some_and(|st| st.children.lock().unwrap().contains_key(&sid));
                    if !ours {
                        continue;
                    }
                    let manager = l.v2.as_ref().and_then(|st| st.manager.lock().unwrap().clone());
                    if let Some(m) = manager
                        && let Some(info) = m.info().into_iter().find(|i| i.session.as_deref() == Some(sid.as_str()))
                    {
                        let _ = m.pause(&info.id).await;
                    }
                }
            }
            Ok(Value::Null)
        }
        "session/set_config_option" => {
            let live = live_session(server, &sid)?;
            let value = params["value"].as_str().ok_or((-32602, "value must be a string".to_string()))?;
            let mut agent = live.agent.lock().await;
            match params["configId"].as_str() {
                Some("mode") => {
                    let mode = mode_of(value).ok_or((-32602, format!("unknown mode {value:?}")))?;
                    if mode != Mode::Yolo && !prima_core::sandbox::available() {
                        return Err((-32603, "no sandbox on this system".to_string()).into());
                    }
                    agent.set_mode(mode);
                }
                Some("model") => agent.set_model(value).map_err(|e| (-32602, format!("{e:#}")))?,
                Some("effort") => agent.set_effort(value).map_err(|e| (-32602, format!("{e:#}")))?,
                other => return Err((-32602, format!("unknown config option {other:?}")).into()),
            }
            let config = config_options(&agent);
            *live.v2.as_ref().unwrap().config.lock().unwrap() = config.clone();
            Ok(json!({"configOptions": config}))
        }
        // One command stopped; the turn goes on, and the model is told it was interrupted.
        "tool_call/cancel" | "terminal/cancel" => {
            let live = live_session(server, &sid)?;
            let st = live.v2.clone().unwrap();
            let wanted = match method {
                "tool_call/cancel" => params["toolCallId"].as_str().map(String::from),
                _ => params["terminalId"].as_str().and_then(|t| t.strip_prefix("t-")).map(String::from),
            };
            let running = st.running_call.lock().unwrap().as_ref().and_then(|h| h.lock().unwrap().clone());
            match (wanted, running) {
                (Some(w), Some((id, token))) if w == id => {
                    if let Some(c) = st.commands.lock().unwrap().get_mut(&id) {
                        c.1 = true;
                    }
                    token.cancel();
                    Ok(json!({}))
                }
                _ => Err((-32602, "that is not running, or cannot be cancelled".to_string()).into()),
            }
        }
        "$/cancel_request" => Ok(Value::Null),
        m if m.starts_with("_prima/") => Box::pin(crate::acp::handle(method, params, server)).await,
        _ => Err((-32601, format!("prima does not handle {method}")).into()),
    }
}

/// What prima checks at session setup: the client's MCP servers are well formed, and no additional directories
/// (not supported).
fn check_setup(params: &Value) -> Result<(), RpcError> {
    crate::acp::client_mcp(params, true)?;
    if params["additionalDirectories"].as_array().is_some_and(|a| !a.is_empty()) {
        return Err((-32602, "additional directories are not supported".to_string()).into());
    }
    Ok(())
}

async fn apply_initial_options(live: &Live, params: &Value) -> Result<(), RpcError> {
    let Some(options) = params["configOptions"].as_array() else { return Ok(()) };
    let mut agent = live.agent.lock().await;
    for o in options {
        let value = o["value"].as_str().unwrap_or_default();
        match o["configId"].as_str() {
            Some("mode") => agent.set_mode(mode_of(value).ok_or((-32602, format!("unknown mode {value:?}")))?),
            Some("model") => agent.set_model(value).map_err(|e| (-32602, format!("{e:#}")))?,
            Some("effort") => agent.set_effort(value).map_err(|e| (-32602, format!("{e:#}")))?,
            _ => {}
        }
    }
    Ok(())
}

/// Stop the turn, withdraw what waits on the person, and drop prompts not yet in.
fn cancel(out: &Out, live: &Live) {
    live.cancel.lock().unwrap().cancel();
    let st = live.v2.as_ref().unwrap();
    for id in std::mem::take(&mut *st.permissions.lock().unwrap()) {
        out.withdraw(id, json!({"result": {"outcome": {"outcome": "cancelled"}}}));
    }
}

async fn close(server: &Server, id: &str) {
    let Some(live) = server.sessions.lock().unwrap().get(id).cloned() else { return };
    cancel(&server.out, &live);
    let st = live.v2.clone().unwrap();
    // Prompts not yet in never will be.
    let pending: Vec<Queued> = std::mem::take(&mut *live.inbox.lock().unwrap());
    for q in pending {
        if let Some(w) = q.id.and_then(|i| st.waiters.lock().unwrap().remove(&i)) {
            let _ = w.send(Err((-32800, "the session was closed before the model took the prompt".into())));
        }
    }
    let mut agent = live.agent.lock().await;
    if let Some(m) = agent.manager() {
        for c in m.info().into_iter().filter(|c| c.state != "stopped") {
            let _ = m.stop(&c.id).await;
        }
    }
    drop(agent);
    server.sessions.lock().unwrap().remove(id);
}

async fn prompt(server: &Server, sid: &str, params: &Value) -> Reply {
    let live = live_session(server, sid)?;
    let st = live.v2.clone().unwrap();
    let blocks = params["prompt"].as_array().cloned().unwrap_or_default();
    if blocks.is_empty() {
        return Err((-32602, "prompt needs at least one content block".to_string()).into());
    }
    if let Some(b) = blocks.iter().find(|b| !matches!(b["type"].as_str(), Some("text" | "image" | "resource" | "resource_link"))) {
        return Err((-32602, format!("content of type {} is not supported", b["type"])).into());
    }
    let key = match &params["idempotencyKey"] {
        Value::Null => None,
        Value::String(k) if (1..=255).contains(&k.chars().count()) => Some(k.clone()),
        _ => return Err((-32602, "idempotencyKey must be 1 to 255 characters".to_string()).into()),
    };
    // A retry: the message it already is.
    let journal = Journal::new(&Session::open(&server.home, sid).map_err(|e| no_session(sid, &format!("{e:#}")))?.state_dir());
    let id = {
        let mut keys = st.keys.lock().unwrap();
        if let Some(k) = &key
            && let Some(existing) = keys.get(k).cloned().or_else(|| journal.message_for_key(k))
        {
            return Ok(json!({"messageId": existing}));
        }
        let id = new_id("u");
        if let Some(k) = &key {
            keys.insert(k.clone(), id.clone());
        }
        id
    };
    let (text, attached) = prompt_parts(&blocks);
    let person = !is_subagent() || params["_meta"]["prima/from"] == "person";
    let (tx, rx) = oneshot::channel();
    st.waiters.lock().unwrap().insert(id.clone(), tx);
    let (out, session) = (server.out.clone(), sid.to_string());
    match live.agent.clone().try_lock_owned() {
        Ok(guard) => {
            drop(guard);
            tokio::spawn(run_turns(out, session, live.clone(), Start::Prompt(Prompt { text, attached, person, id: id.clone(), key: key.clone() })));
        }
        Err(_) => {
            // Busy: the model takes it at its next step, and it is answered then.
            live.inbox.lock().unwrap().push(Queued { text, person, id: Some(id.clone()), key: key.clone(), attached });
            tokio::spawn(run_turns(out, session, live.clone(), Start::Queued));
        }
    }
    let inserted = rx.await;
    if let Some(k) = &key {
        st.keys.lock().unwrap().remove(k);
    }
    match inserted {
        Ok(Ok(())) => Ok(json!({"messageId": id})),
        Ok(Err(e)) => Err(e.into()),
        Err(_) => Err((-32800, "the prompt was withdrawn before the model took it".to_string()).into()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rfc3339_dates() {
        let t = |s: u64| rfc3339(std::time::UNIX_EPOCH + std::time::Duration::from_secs(s));
        assert_eq!(t(0), "1970-01-01T00:00:00Z");
        assert_eq!(t(951_782_400), "2000-02-29T00:00:00Z");
        assert_eq!(t(1_796_666_112), "2026-12-07T17:55:12Z");
    }
}
