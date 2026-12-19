//! Subagents that outlive the command that started them. Each is a `prima acp` process owned by this session: it
//! works in the background, can be given new instructions (at its next step while it works, or as a new turn when
//! it is idle), paused (its turn is stopped and it waits) and resumed, and reports to this session when a turn ends.
//! It runs outside the sandbox (it needs the API key and the network) and in its own: its commands go through its
//! own sandbox and gate, in this session's working directory or below.
//!
//! What protects the person is the same as for one `prima -p`: deny rules, the nesting limit, the folder rule, the
//! budget, an agent definition's narrowing, and the classifier's record, in which the parent's instructions are the
//! parent agent's, never the person's. Only this process may mark an instruction as the person's (one typed in the
//! interface); anything arriving from a command is the agent's. A report is model output, never the person's words.
//! Limits that tighten later (a pause, a switch to ask mode) reach a working subagent before its next command.
//!
//! A subagent that has not worked for a while (`[subagents] sleep_after_s`) falls asleep: its process ends, and
//! its conversation stays in its session. A message wakes it, in a new process that loads the session, so to the
//! model nothing has changed. Only awake ones count against [`MAX_AWAKE`]; when a new one needs room, the one
//! idle longest falls asleep early.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use serde_json::{Value, json};
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::sync::{Notify, mpsc, oneshot};

use crate::agent::{Event, EventFn, MAX_DEPTH};
use crate::config::Mode;
use crate::gate::{Approver, Counters};
use crate::ledger::{Entry, Ledger};

/// Most subagent processes one session keeps at once (working, or awake and waiting for more).
pub const MAX_AWAKE: usize = 16;

/// Which connection is which, so the end of an old process cannot be taken for the end of its successor's.
static CONN_SERIAL: AtomicU64 = AtomicU64::new(0);

/// What the session is now, for the limits its subagents get.
#[derive(Debug, Clone, PartialEq)]
pub struct ParentState {
    pub mode: Mode,
    pub paused: bool,
    pub counters: Counters,
    /// What is left of `max_cost_usd`, if there is one.
    pub budget_left: Option<f64>,
    /// Whether a person can be asked (the terminal, an editor, the web page), so subagents' approvals go to them.
    pub person: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub enum State {
    Starting,
    Working,
    Idle,
    Paused,
    Failed(String),
    Stopped,
}

impl State {
    pub fn word(&self) -> &str {
        match self {
            State::Starting => "starting",
            State::Working => "working",
            State::Idle => "idle",
            State::Paused => "paused",
            State::Failed(_) => "failed",
            State::Stopped => "stopped",
        }
    }
}

/// A subagent as the interface shows it.
#[derive(Debug, Clone, PartialEq, serde::Serialize, Default)]
pub struct Info {
    pub id: String,
    pub agent: Option<String>,
    pub task: String,
    pub state: String,
    pub activity: String,
    pub cost_usd: f64,
    /// Its session (none until its process opened one), and where it works.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub session: Option<String>,
    #[serde(skip)]
    pub cwd: PathBuf,
}

struct Conn {
    serial: u64,
    tx: mpsc::UnboundedSender<String>,
    pending: Arc<Mutex<HashMap<u64, oneshot::Sender<Value>>>>,
    next: AtomicU64,
    process: Mutex<StopOnDrop>,
}

impl Conn {
    async fn request(&self, method: &str, params: Value) -> anyhow::Result<Value> {
        let id = self.next.fetch_add(1, Ordering::SeqCst) + 1;
        let (tx, rx) = oneshot::channel();
        self.pending.lock().unwrap().insert(id, tx);
        self.tx.send(json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params}).to_string())?;
        let v = rx.await.map_err(|_| anyhow::anyhow!("the subagent's process ended"))?;
        if let Some(e) = v.get("error") {
            anyhow::bail!("{}", e["message"].as_str().unwrap_or("error"));
        }
        Ok(v["result"].clone())
    }

    /// Interrupt its process now (and kill it if it lingers), whoever else still holds this connection.
    fn terminate(&self) {
        let p = self.process.lock().unwrap().0.take();
        drop(StopOnDrop(p));
    }

    fn notify(&self, method: &str, params: Value) {
        let _ = self.tx.send(json!({"jsonrpc": "2.0", "method": method, "params": params}).to_string());
    }
}

struct Child {
    id: String,
    agent: Option<crate::skills::AgentDef>,
    task: String,
    cwd: PathBuf,
    /// Most it may spend, from the budget when it started.
    cap: Option<f64>,
    session: Mutex<Option<String>>,
    state: Mutex<State>,
    activity: Mutex<String>,
    /// What it has spent in all, and the text of its current turn's last message.
    cost: Mutex<f64>,
    reply: Mutex<String>,
    pausing: Mutex<bool>,
    conn: tokio::sync::Mutex<Option<Arc<Conn>>>,
    /// No process: it was put to sleep, stopped, failed, or is from an earlier run. Its session is on disk.
    asleep: AtomicBool,
    /// Turns begun, so that a sleep timer set when one turn ended knows whether another has begun since.
    turns: AtomicU64,
    /// When its last turn ended (or it was made), for choosing which one sleeps first.
    since: Mutex<Instant>,
    /// While a woken process replays its conversation: those updates are history, not news.
    replaying: AtomicBool,
}

impl Child {
    #[allow(clippy::too_many_arguments)]
    fn new(id: String, agent: Option<crate::skills::AgentDef>, task: String, cwd: PathBuf, cap: Option<f64>, session: Option<String>, state: State, activity: &str, asleep: bool) -> Self {
        Self {
            id,
            agent,
            task,
            cwd,
            cap,
            session: Mutex::new(session),
            state: Mutex::new(state),
            activity: Mutex::new(activity.into()),
            cost: Mutex::new(0.0),
            reply: Mutex::new(String::new()),
            pausing: Mutex::new(false),
            conn: Default::default(),
            asleep: AtomicBool::new(asleep),
            turns: AtomicU64::new(0),
            replaying: AtomicBool::new(false),
            since: Mutex::new(Instant::now()),
        }
    }

    fn waiting(&self) -> bool {
        matches!(*self.state.lock().unwrap(), State::Idle | State::Paused)
    }
}

/// A record in the session's state, so a subagent can be woken after prima restarts.
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
struct Record {
    id: String,
    agent: Option<String>,
    task: String,
    cwd: PathBuf,
    session: String,
}

pub struct Manager {
    exe: PathBuf,
    workdir: PathBuf,
    home: PathBuf,
    state_dir: PathBuf,
    session_id: String,
    depth: u32,
    provider: String,
    model: String,
    deny: Vec<String>,
    ledger: Ledger,
    events: EventFn,
    approver: Arc<dyn Approver>,
    parent: Mutex<ParentState>,
    children: Mutex<Vec<Arc<Child>>>,
    next: Mutex<u32>,
    /// Reports for the parent's model, delivered at its next step.
    pub reports: Arc<Mutex<Vec<String>>>,
    /// Woken whenever a subagent's state changes.
    changed: Notify,
    /// Spent by subagents and classifier blocks they met, not yet on the parent's meter and counters.
    unbilled: Mutex<(f64, u32)>,
    /// Subagents a `prima -p` started during the current command.
    started_by_print: Mutex<Vec<String>>,
    /// How long an idle or paused subagent keeps its process; `None`: until the session ends.
    sleep_after: Option<Duration>,
}

#[allow(clippy::too_many_arguments)]
impl Manager {
    pub fn new(
        exe: PathBuf,
        workdir: PathBuf,
        home: PathBuf,
        state_dir: PathBuf,
        session_id: String,
        depth: u32,
        provider: String,
        model: String,
        deny: Vec<String>,
        ledger: Ledger,
        events: EventFn,
        approver: Arc<dyn Approver>,
        parent: ParentState,
        sleep_after: Option<Duration>,
    ) -> Arc<Self> {
        let m = Arc::new(Self {
            exe,
            workdir,
            home,
            state_dir,
            session_id,
            depth,
            provider,
            model,
            deny,
            ledger,
            events,
            approver,
            parent: Mutex::new(parent),
            children: Default::default(),
            next: Mutex::new(0),
            reports: Default::default(),
            changed: Notify::new(),
            unbilled: Default::default(),
            started_by_print: Default::default(),
            sleep_after,
        });
        // Subagents of an earlier run of this session, to be woken by id.
        for r in m.records() {
            let n: u32 = r.id.trim_start_matches('a').parse().unwrap_or(0);
            // One lock: the guard of a right-hand `lock()` would live to the end of the statement.
            let mut next = m.next.lock().unwrap();
            *next = (*next).max(n);
            drop(next);
            let agent = r.agent.and_then(|a| crate::skills::agent(&m.home, &a));
            let c = Child::new(r.id, agent, r.task, r.cwd, None, Some(r.session), State::Idle, "from an earlier run; a message wakes it", true);
            m.children.lock().unwrap().push(Arc::new(c));
        }
        m
    }

    fn records_path(&self) -> PathBuf {
        self.state_dir.join("subagents.json")
    }

    fn records(&self) -> Vec<Record> {
        std::fs::read(self.records_path()).ok().and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default()
    }

    fn save_records(&self) {
        let recs: Vec<Record> = self
            .children
            .lock()
            .unwrap()
            .iter()
            .filter_map(|c| {
                Some(Record {
                    id: c.id.clone(),
                    agent: c.agent.as_ref().map(|a| a.name.clone()),
                    task: c.task.clone(),
                    cwd: c.cwd.clone(),
                    session: c.session.lock().unwrap().clone()?,
                })
            })
            .collect();
        if let Ok(b) = serde_json::to_vec_pretty(&recs) {
            let _ = std::fs::write(self.records_path(), b);
        }
    }

    pub fn info(&self) -> Vec<Info> {
        self.children
            .lock()
            .unwrap()
            .iter()
            .map(|c| Info {
                id: c.id.clone(),
                agent: c.agent.as_ref().map(|a| a.name.clone()),
                task: c.task.lines().next().unwrap_or_default().chars().take(100).collect(),
                state: match &*c.state.lock().unwrap() {
                    State::Failed(why) => format!("failed: {why}"),
                    State::Idle if c.asleep.load(Ordering::SeqCst) => "asleep".into(),
                    s => s.word().to_string(),
                },
                activity: c.activity.lock().unwrap().clone(),
                cost_usd: *c.cost.lock().unwrap(),
                session: c.session.lock().unwrap().clone(),
                cwd: c.cwd.clone(),
            })
            .collect()
    }

    fn changed(&self) {
        (self.events)(Event::Subagents(self.info()));
        self.changed.notify_waiters();
    }

    /// How many are working (or starting).
    pub fn working(&self) -> usize {
        self.children.lock().unwrap().iter().filter(|c| matches!(*c.state.lock().unwrap(), State::Working | State::Starting)).count()
    }

    /// A command begins: none of its `prima -p` subagents yet.
    pub fn begin_command(&self) {
        self.started_by_print.lock().unwrap().clear();
    }

    /// A command ended: those of its `prima -p` subagents still working (they outlived it).
    pub fn end_command(&self) -> Vec<String> {
        let ids = std::mem::take(&mut *self.started_by_print.lock().unwrap());
        let children = self.children.lock().unwrap();
        ids.into_iter()
            .filter(|id| children.iter().any(|c| &c.id == id && matches!(*c.state.lock().unwrap(), State::Working | State::Starting)))
            .collect()
    }

    /// Spent and blocks since the last call, for the parent's meter and counters.
    pub fn take_unbilled(&self) -> (f64, u32) {
        std::mem::take(&mut *self.unbilled.lock().unwrap())
    }

    /// The parent changed: tighter limits reach working subagents before their next command.
    pub fn update_parent(self: &Arc<Self>, p: ParentState) {
        let before = std::mem::replace(&mut *self.parent.lock().unwrap(), p.clone());
        if before.mode != p.mode || before.paused != p.paused || before.person != p.person {
            let me = self.clone();
            tokio::spawn(async move {
                let children: Vec<Arc<Child>> = me.children.lock().unwrap().clone();
                for c in children {
                    let (Some(conn), Some(sid)) = (c.conn.lock().await.clone(), c.session.lock().unwrap().clone()) else { continue };
                    conn.notify("_prima/limits", me.limits(&c, &sid));
                }
            });
        }
    }

    /// The mode and refusal a subagent works under now.
    fn mode_and_refusal(&self, c: &Child) -> (Mode, Option<String>) {
        let p = self.parent.lock().unwrap().clone();
        let narrow = c.agent.as_ref().is_some_and(|d| !d.escalate);
        let mode = if narrow && p.mode == Mode::Yolo { Mode::Auto } else { p.mode };
        let refuse = if let Some(d) = c.agent.as_ref().filter(|d| !d.escalate) {
            Some(format!("the agent definition `{}` keeps this agent in the sandbox; report back what needs running outside it", d.name))
        } else if !p.person && p.mode == Mode::Ask {
            Some("the parent session is in ask mode and nobody can be asked; report back what needs running outside the sandbox".into())
        } else if !p.person && p.paused && p.mode == Mode::Auto {
            Some("auto mode is paused in the parent session; report back what needs running outside the sandbox".into())
        } else {
            None
        };
        (mode, refuse)
    }

    fn limits(&self, c: &Child, session: &str) -> Value {
        let (mode, refuse) = self.mode_and_refusal(c);
        let p = self.parent.lock().unwrap().clone();
        json!({"sessionId": session, "mode": mode.to_string(), "refuse": refuse, "paused": p.paused,
               "person": p.person, "counters": p.counters})
    }

    fn find(&self, id: &str) -> Option<Arc<Child>> {
        self.children.lock().unwrap().iter().find(|c| c.id == id).cloned()
    }

    /// A deny rule against this request, in each of the forms a rule may have been written for.
    fn denied(&self, labels: &[String]) -> Option<String> {
        self.deny.iter().find(|p| labels.iter().any(|l| crate::gate::wildcard(p, l))).cloned()
    }

    /// Start a subagent on *task*; it works in the background. Returns its id.
    pub async fn start(self: &Arc<Self>, task: &str, agent: Option<&str>, cwd: Option<&Path>) -> Result<String, String> {
        if task.trim().is_empty() {
            return Err("a subagent needs a task".into());
        }
        if self.depth >= MAX_DEPTH {
            return Err(format!("subagents nest at most {MAX_DEPTH} deep; do this task here"));
        }
        let cwd = match cwd.unwrap_or(&self.workdir).canonicalize() {
            Ok(c) if c.starts_with(&self.workdir) => c,
            _ => return Err(format!("a subagent works in {} or below it", self.workdir.display())),
        };
        let def = match agent.filter(|n| !n.is_empty()) {
            None => None,
            Some(name) => Some(crate::skills::agent(&self.home, name).ok_or_else(|| {
                let known: Vec<String> = crate::skills::agents(&self.home).into_iter().map(|a| a.name).collect();
                format!("there is no agent `{name}`; defined: {}", if known.is_empty() { "none".into() } else { known.join(", ") })
            })?),
        };
        let quoted = serde_json::to_string(&task.chars().take(2000).collect::<String>()).unwrap_or_default();
        let agent_arg = def.as_ref().map(|d| format!("--agent {} ", d.name)).unwrap_or_default();
        let label = format!("prima {agent_arg}-p {quoted}");
        // A rule written for subagents in general (`prima -p *`) holds for named ones and for `prima agent start`.
        let labels = [label.clone(), format!("prima -p {quoted}"), format!("prima agent start {quoted}")];
        if let Some(p) = self.denied(&labels) {
            let _ = self.ledger.append(Entry::Command { command: label, escalate: false, decision: "refused".into(), reason: Some(format!("deny rule `{p}`")) });
            return Err(format!("blocked by the deny rule `{p}`"));
        }
        self.make_room(None).await?;
        // What is left of the budget, less what the working subagents may still spend.
        let reserved: f64 = self
            .children
            .lock()
            .unwrap()
            .iter()
            .filter(|c| matches!(*c.state.lock().unwrap(), State::Working | State::Starting))
            .filter_map(|c| c.cap.map(|cap| (cap - *c.cost.lock().unwrap()).max(0.0)))
            .sum();
        // Half of what is not reserved yet, so that the next one started while this works has room too.
        let left = self.parent.lock().unwrap().budget_left.map(|b| (b - reserved).max(0.0) / 2.0);
        let cap = match (left, def.as_ref().and_then(|d| d.max_cost_usd)) {
            (Some(b), Some(m)) => Some(b.min(m)),
            (b, m) => b.or(m),
        };
        if cap.is_some_and(|b| b <= 0.0) {
            return Err("the budget for a subagent is spent (max_cost_usd of the session or the agent definition)".into());
        }
        let _ = self.ledger.append(Entry::Command { command: label, escalate: false, decision: "subagent".into(), reason: None });
        let id = {
            let mut n = self.next.lock().unwrap();
            *n += 1;
            format!("a{n}")
        };
        let child = Arc::new(Child::new(id.clone(), def, task.to_string(), cwd, cap, None, State::Starting, "starting", false));
        self.children.lock().unwrap().push(child.clone());
        self.changed();
        self.prompt(child, task.to_string(), false);
        Ok(id)
    }

    /// The process for *c*: running already, or started (and its session created, or loaded when it has one).
    async fn connect(self: &Arc<Self>, c: &Arc<Child>) -> anyhow::Result<(Arc<Conn>, String)> {
        let mut slot = c.conn.lock().await;
        if let (Some(conn), Some(sid)) = (slot.clone(), c.session.lock().unwrap().clone()) {
            return Ok((conn, sid));
        }
        if c.asleep.load(Ordering::SeqCst) {
            self.make_room(Some(c)).await.map_err(anyhow::Error::msg)?;
            c.asleep.store(false, Ordering::SeqCst);
        }
        let (mode, refuse) = self.mode_and_refusal(c);
        let p = self.parent.lock().unwrap().clone();
        let (provider, model) = match c.agent.as_ref().map(|d| (d.provider.clone(), d.model.clone())) {
            Some((pr, Some(m))) => (pr, Some(m)),
            Some((Some(pr), None)) => (Some(pr), None),
            _ => (Some(self.provider.clone()), Some(self.model.clone())),
        };
        let mut cmd = tokio::process::Command::new(&self.exe);
        cmd.arg("acp").arg("--mode").arg(mode.to_string());
        if let Some(m) = &model {
            cmd.arg("--model").arg(m);
        }
        if let Some(pr) = &provider {
            cmd.arg("--provider").arg(pr);
        }
        if let Some(cap) = c.cap {
            cmd.arg("--max-cost").arg(format!("{cap:.4}"));
        }
        let depth = if c.agent.as_ref().is_some_and(|d| !d.subagents) { MAX_DEPTH } else { self.depth + 1 };
        cmd.current_dir(&c.cwd)
            .env("PRIMA_DEPTH", depth.to_string())
            .env("PRIMA_PARENT_LEDGER", self.ledger.path())
            .env("PRIMA_PARENT_SESSION", &self.session_id)
            .env("PRIMA_PARENT_COUNTERS", serde_json::to_string(&p.counters).unwrap_or_default())
            .env_remove("PRIMA_BROKER")
            .env_remove("PRIMA_SANDBOXED")
            .env_remove("PRIMA_SESSION")
            .env_remove("PRIMA_SUBAGENT_NO_ESCALATE")
            .env_remove("PRIMA_AGENT")
            .env_remove("PRIMA_SUBAGENT_PERSON")
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::null())
            .kill_on_drop(true);
        if let Some(r) = &refuse {
            cmd.env("PRIMA_SUBAGENT_NO_ESCALATE", r);
        }
        if let Some(d) = &c.agent {
            cmd.env("PRIMA_AGENT", &d.name);
        }
        if p.person {
            cmd.env("PRIMA_SUBAGENT_PERSON", "1");
        }
        let mut process = cmd.spawn()?;
        let mut stdin = process.stdin.take().unwrap();
        let stdout = process.stdout.take().unwrap();
        let (tx, mut rx) = mpsc::unbounded_channel::<String>();
        tokio::spawn(async move {
            while let Some(line) = rx.recv().await {
                if stdin.write_all(format!("{line}\n").as_bytes()).await.is_err() || stdin.flush().await.is_err() {
                    break;
                }
            }
        });
        let serial = CONN_SERIAL.fetch_add(1, Ordering::SeqCst);
        let conn = Arc::new(Conn { serial, tx, pending: Default::default(), next: AtomicU64::new(0), process: Mutex::new(StopOnDrop(Some(process))) });
        // Read what it says: answers, updates, and permission requests.
        let (me, child, reader_conn) = (self.clone(), c.clone(), Arc::downgrade(&conn));
        let pending = conn.pending.clone();
        tokio::spawn(async move {
            let mut lines = BufReader::new(stdout).lines();
            while let Ok(Some(line)) = lines.next_line().await {
                let Ok(v) = serde_json::from_str::<Value>(&line) else { continue };
                match v["method"].as_str() {
                    None => {
                        if let Some(tx) = v["id"].as_u64().and_then(|id| pending.lock().unwrap().remove(&id)) {
                            let _ = tx.send(v);
                        }
                    }
                    Some("session/update") => me.on_update(&child, &v["params"]["update"]),
                    Some("session/request_permission") => {
                        let (me, child, conn) = (me.clone(), child.clone(), reader_conn.clone());
                        tokio::spawn(async move {
                            let allowed = me.ask_person(&child, &v["params"]).await;
                            if let Some(conn) = conn.upgrade() {
                                let outcome = if allowed { json!({"outcome": "selected", "optionId": "allow"}) } else { json!({"outcome": "cancelled"}) };
                                let _ = conn.tx.send(json!({"jsonrpc": "2.0", "id": v["id"], "result": {"outcome": outcome}}).to_string());
                            }
                        });
                    }
                    _ => {}
                }
            }
            // Its process is gone: whatever waited for an answer gets none.
            pending.lock().unwrap().clear();
            // Unless it was let go of on purpose (stopped, put to sleep) and maybe replaced since.
            let mut slot = child.conn.lock().await;
            if slot.as_ref().is_some_and(|c| c.serial == serial) {
                slot.take();
                child.asleep.store(true, Ordering::SeqCst);
                let mut s = child.state.lock().unwrap();
                if matches!(*s, State::Working | State::Starting) {
                    *s = State::Failed("its process ended".into());
                }
            }
            drop(slot);
            me.changed();
        });
        conn.request("initialize", json!({"protocolVersion": 1, "clientCapabilities": {}, "clientInfo": {"name": "prima", "version": env!("CARGO_PKG_VERSION")}}))
            .await?;
        let existing = c.session.lock().unwrap().clone();
        let sid = match existing {
            Some(sid) => {
                c.replaying.store(true, Ordering::SeqCst);
                let loaded = conn.request("session/load", json!({"sessionId": sid, "cwd": c.cwd, "mcpServers": []})).await;
                c.replaying.store(false, Ordering::SeqCst);
                loaded?;
                // The load replays its conversation; that is not this turn's reply.
                c.reply.lock().unwrap().clear();
                sid
            }
            None => {
                let r = conn.request("session/new", json!({"cwd": c.cwd, "mcpServers": []})).await?;
                let sid = r["sessionId"].as_str().unwrap_or_default().to_string();
                *c.session.lock().unwrap() = Some(sid.clone());
                self.save_records();
                sid
            }
        };
        *slot = Some(conn.clone());
        Ok((conn, sid))
    }

    fn on_update(&self, c: &Child, u: &Value) {
        if !c.replaying.load(Ordering::SeqCst)
            && let Some(session) = c.session.lock().unwrap().clone()
        {
            (self.events)(Event::Child { session, update: u.clone() });
        }
        let mut changed = false;
        match u["sessionUpdate"].as_str() {
            Some("agent_message_chunk") => {
                c.reply.lock().unwrap().push_str(u["content"]["text"].as_str().unwrap_or_default());
            }
            Some("tool_call") => {
                // A command: what it said before belongs to an earlier step.
                c.reply.lock().unwrap().clear();
                *c.activity.lock().unwrap() = format!("$ {}", u["title"].as_str().unwrap_or_default());
                changed = true;
            }
            _ => {}
        }
        if changed {
            self.changed();
        }
    }

    /// A subagent's request to run something outside the sandbox: the person decides when there is one.
    async fn ask_person(&self, c: &Child, params: &Value) -> bool {
        if !self.parent.lock().unwrap().person {
            return false;
        }
        let input = &params["toolCall"]["rawInput"];
        let command = input["command"].as_str().unwrap_or_default();
        let why = format!("subagent {}{}: {}", c.id, c.agent.as_ref().map(|a| format!(" ({})", a.name)).unwrap_or_default(), input["why"].as_str().unwrap_or_default());
        let session = c.session.lock().unwrap().clone().unwrap_or_default();
        let tool = params["toolCall"]["toolCallId"].as_str().unwrap_or_default();
        self.approver.approve_child(&session, tool, command, &why).await == Some(true)
    }

    /// Run a turn of *c* on *text* in the background; it reports when the turn ends.
    fn prompt(self: &Arc<Self>, c: Arc<Child>, text: String, from_person: bool) {
        let me = self.clone();
        tokio::spawn(async move {
            c.turns.fetch_add(1, Ordering::SeqCst);
            *c.state.lock().unwrap() = State::Working;
            *c.activity.lock().unwrap() = "thinking".into();
            c.reply.lock().unwrap().clear();
            me.changed();
            let result = async {
                let (conn, sid) = me.connect(&c).await?;
                // What it was given, for an interface that shows the subagent's own conversation, under the id the
                // subagent's journal keeps it by.
                let message_id = crate::journal::new_id("u");
                (me.events)(Event::Child { session: sid.clone(), update: json!({"sessionUpdate": "_prima/task", "text": text, "fromPerson": from_person, "messageId": message_id}) });
                conn.notify("_prima/limits", me.limits(&c, &sid));
                conn.request(
                    "session/prompt",
                    json!({"sessionId": sid, "prompt": [{"type": "text", "text": text}],
                           "_meta": {"prima/from": if from_person { "person" } else { "agent" }, "prima/messageId": message_id}}),
                )
                .await
            }
            .await;
            let paused = std::mem::take(&mut *c.pausing.lock().unwrap());
            let report = match result {
                Ok(r) => {
                    let total = r["_meta"]["prima/costUsd"].as_f64().unwrap_or(0.0);
                    let delta = (total - *c.cost.lock().unwrap()).max(0.0);
                    *c.cost.lock().unwrap() = total;
                    let blocks = r["_meta"]["prima/blocks"].as_u64().unwrap_or(0) as u32;
                    {
                        let mut u = me.unbilled.lock().unwrap();
                        u.0 += delta;
                        u.1 += blocks;
                    }
                    let stop = r["stopReason"].as_str().unwrap_or("end_turn").to_string();
                    let reply = r["_meta"]["prima/reply"].as_str().map(String::from).unwrap_or_else(|| c.reply.lock().unwrap().clone());
                    *c.state.lock().unwrap() = if paused || stop == "cancelled" { State::Paused } else { State::Idle };
                    *c.activity.lock().unwrap() = if paused { "paused".into() } else { first_line(&reply) };
                    *c.reply.lock().unwrap() = reply.clone();
                    let how = if paused { "was paused".to_string() } else if stop == "end_turn" { "finished".to_string() } else { format!("stopped ({stop})") };
                    format!(
                        "[harness] Subagent {}{} {how} (${total:.2} so far). Its reply:\n{}\n(`{} agent send {} 'MESSAGE'` gives it more to do; `{} agent stop {}` ends it.)",
                        c.id,
                        c.agent.as_ref().map(|a| format!(" ({})", a.name)).unwrap_or_default(),
                        if reply.trim().is_empty() { "(nothing)" } else { reply.trim() },
                        crate::mcp::own_command(),
                        c.id,
                        crate::mcp::own_command(),
                        c.id,
                    )
                }
                // Stopped on purpose: nothing to report.
                Err(_) if *c.state.lock().unwrap() == State::Stopped => {
                    me.changed();
                    return;
                }
                Err(e) => {
                    let why = format!("{e:#}");
                    *c.state.lock().unwrap() = State::Failed(why.chars().take(200).collect());
                    // Its process (if any) goes; a message starts a new one on its session.
                    if let Some(conn) = c.conn.lock().await.take() {
                        conn.terminate();
                    }
                    c.asleep.store(true, Ordering::SeqCst);
                    format!("[harness] Subagent {} failed: {why}", c.id)
                }
            };
            *c.since.lock().unwrap() = Instant::now();
            me.reports.lock().unwrap().push(report);
            (me.events)(Event::Reported(c.id.clone()));
            me.changed();
            me.sleep_later(c);
        });
    }

    /// Put *c* to sleep once it has waited `sleep_after`, unless a new turn has begun by then.
    fn sleep_later(self: &Arc<Self>, c: Arc<Child>) {
        let Some(after) = self.sleep_after else { return };
        let (me, turn) = (self.clone(), c.turns.load(Ordering::SeqCst));
        tokio::spawn(async move {
            tokio::time::sleep(after).await;
            if c.turns.load(Ordering::SeqCst) == turn {
                me.put_to_sleep(&c).await;
            }
        });
    }

    /// End *c*'s process if it is waiting (idle or paused); its conversation stays in its session.
    async fn put_to_sleep(&self, c: &Child) -> bool {
        let mut slot = c.conn.lock().await;
        // Checked with the connection held: a turn that begins takes it first, or finds it gone and loads anew.
        if !c.waiting() {
            return false;
        }
        if let Some(conn) = slot.take() {
            conn.terminate();
        }
        c.asleep.store(true, Ordering::SeqCst);
        drop(slot);
        self.changed();
        true
    }

    /// Room for one more process (besides *waking*'s): when [`MAX_AWAKE`] are awake, the one waiting longest
    /// falls asleep; when all of them work, there is none.
    async fn make_room(&self, waking: Option<&Child>) -> Result<(), String> {
        loop {
            let mut awake: Vec<Arc<Child>> = self
                .children
                .lock()
                .unwrap()
                .iter()
                .filter(|c| !c.asleep.load(Ordering::SeqCst) && !waking.is_some_and(|w| std::ptr::eq(w, c.as_ref())))
                .cloned()
                .collect();
            if awake.len() < MAX_AWAKE {
                return Ok(());
            }
            awake.retain(|c| c.waiting());
            awake.sort_by_key(|c| *c.since.lock().unwrap());
            let Some(oldest) = awake.first() else {
                return Err(format!("{MAX_AWAKE} subagents are working; wait for one (`prima agent wait`) or stop one"));
            };
            if !self.put_to_sleep(oldest).await {
                // It began a turn meanwhile; look again.
                tokio::task::yield_now().await;
            }
        }
    }

    /// More to do for *id*: given at its next step while it works, else a new turn (waking it, after a restart
    /// too). *from_person* only from the interface, never from a command.
    pub async fn send(self: &Arc<Self>, id: &str, text: &str, from_person: bool) -> Result<String, String> {
        let c = self.find(id).ok_or_else(|| format!("no subagent {id}"))?;
        if text.trim().is_empty() {
            return Err("say what it should do".into());
        }
        if !from_person {
            let quoted = serde_json::to_string(&text.chars().take(2000).collect::<String>()).unwrap_or_default();
            let label = format!("prima agent send {id} {quoted}");
            if let Some(p) = self.denied(&[label.clone(), format!("prima -p {quoted}")]) {
                let _ = self.ledger.append(Entry::Command { command: label, escalate: false, decision: "refused".into(), reason: Some(format!("deny rule `{p}`")) });
                return Err(format!("blocked by the deny rule `{p}`"));
            }
            let _ = self.ledger.append(Entry::Command { command: label, escalate: false, decision: "subagent".into(), reason: None });
        }
        let state = c.state.lock().unwrap().clone();
        match state {
            State::Working | State::Starting => {
                let conn = c.conn.lock().await.clone();
                let sid = c.session.lock().unwrap().clone();
                match (conn, sid) {
                    (Some(conn), Some(sid)) => {
                        conn.notify("_prima/queue", json!({"sessionId": sid, "text": text, "from": if from_person { "person" } else { "agent" }}));
                        Ok(format!("{id} gets it at its next step"))
                    }
                    _ => Err(format!("{id} is still starting; send it again in a moment")),
                }
            }
            _ => {
                self.prompt(c, text.to_string(), from_person);
                Ok(format!("{id} is working on it"))
            }
        }
    }

    /// Stop *id*'s turn; it waits, keeping its conversation, until it is resumed or sent something.
    pub async fn pause(&self, id: &str) -> Result<String, String> {
        let c = self.find(id).ok_or_else(|| format!("no subagent {id}"))?;
        if !matches!(*c.state.lock().unwrap(), State::Working | State::Starting) {
            return Err(format!("{id} is not working"));
        }
        *c.pausing.lock().unwrap() = true;
        let conn = c.conn.lock().await.clone();
        if let (Some(conn), Some(sid)) = (conn, c.session.lock().unwrap().clone()) {
            conn.notify("session/cancel", json!({"sessionId": sid}));
        }
        Ok(format!("{id} is pausing"))
    }

    /// End *id*: its process stops (and with it any command it runs). Its session stays on disk.
    pub async fn stop(&self, id: &str) -> Result<String, String> {
        let c = self.find(id).ok_or_else(|| format!("no subagent {id}"))?;
        // Stopped first, so its process ending is not taken for a failure.
        *c.state.lock().unwrap() = State::Stopped;
        if let Some(conn) = c.conn.lock().await.take() {
            conn.terminate();
        }
        c.asleep.store(true, Ordering::SeqCst);
        *c.activity.lock().unwrap() = "stopped".into();
        self.changed();
        Ok(format!("{id} stopped"))
    }

    /// Wait until none of *ids* (all, when empty) is working, or the time is up; their states and replies.
    pub async fn wait(&self, ids: &[String], timeout: Duration) -> Vec<Value> {
        let deadline = tokio::time::Instant::now() + timeout;
        loop {
            let notified = self.changed.notified();
            let busy = self
                .children
                .lock()
                .unwrap()
                .iter()
                .filter(|c| ids.is_empty() || ids.contains(&c.id))
                .any(|c| matches!(*c.state.lock().unwrap(), State::Working | State::Starting));
            if !busy || tokio::time::timeout_at(deadline, notified).await.is_err() {
                break;
            }
        }
        self.children
            .lock()
            .unwrap()
            .iter()
            .filter(|c| ids.is_empty() || ids.contains(&c.id))
            .map(|c| json!({"id": c.id, "status": c.state.lock().unwrap().word(), "reply": c.reply.lock().unwrap().clone(), "cost_usd": *c.cost.lock().unwrap()}))
            .collect()
    }

    /// Until some subagent's state changes, or the time is up.
    pub async fn changed_within(&self, timeout: Duration) {
        let _ = tokio::time::timeout(timeout, self.changed.notified()).await;
    }
}

fn first_line(s: &str) -> String {
    let l: String = s.trim().lines().next().unwrap_or_default().chars().take(100).collect();
    if l.is_empty() { "done".into() } else { l }
}

#[async_trait::async_trait]
impl crate::broker::Broker for Arc<Manager> {
    async fn handle(&self, req: Value) -> Value {
        let no = |status: &str, why: String| json!({"status": status, "reply": why});
        let done = |reply: String| json!({"status": "done", "reply": reply});
        let cwd = req["cwd"].as_str().map(PathBuf::from);
        let agent = req["agent"].as_str().filter(|a| !a.is_empty());
        match req["op"].as_str() {
            Some("agent") => {
                let id = req["id"].as_str().unwrap_or_default();
                let text = req["text"].as_str().unwrap_or_default();
                let mut extra = json!({});
                let r = match req["action"].as_str() {
                    Some("start") => self.start(text, agent, cwd.as_deref()).await.map(|id| {
                        if req["via"] == "print" {
                            self.started_by_print.lock().unwrap().push(id.clone());
                        }
                        extra = json!({"id": id});
                        format!("started {id}; it works in the background and reports when it is done (`prima agent wait {id}` to wait for it)")
                    }),
                    Some("send") => self.send(id, text, false).await,
                    Some("resume") => self.send(id, if text.is_empty() { "Continue where you left off." } else { text }, false).await,
                    Some("pause") => self.pause(id).await,
                    Some("stop") => self.stop(id).await,
                    Some("list") => Ok(self
                        .info()
                        .iter()
                        .map(|i| format!("{} {} [{}] ${:.2} {} — {}", i.id, i.agent.as_deref().unwrap_or("-"), i.state, i.cost_usd, i.task, i.activity))
                        .collect::<Vec<_>>()
                        .join("\n")),
                    Some("wait") => {
                        let ids: Vec<String> = req["ids"].as_array().map(|a| a.iter().filter_map(|x| x.as_str().map(String::from)).collect()).unwrap_or_default();
                        let secs = req["timeout_s"].as_u64().unwrap_or(24 * 3600);
                        let results = self.wait(&ids, Duration::from_secs(secs)).await;
                        for r in &results {
                            let id = r["id"].as_str().unwrap_or_default();
                            // A reply the command prints needs no second delivery as a report.
                            if r["status"] != "working" && r["status"] != "starting" {
                                self.reports.lock().unwrap().retain(|t| !t.starts_with(&format!("[harness] Subagent {id} ")));
                            }
                        }
                        extra = json!({"results": results});
                        Ok(results
                            .iter()
                            .map(|r| format!("=== {} ({}) ===\n{}", r["id"].as_str().unwrap_or_default(), r["status"].as_str().unwrap_or_default(), r["reply"].as_str().unwrap_or_default()))
                            .collect::<Vec<_>>()
                            .join("\n\n"))
                    }
                    other => Err(format!("unknown action {other:?}: start, send, pause, resume, stop, list, wait")),
                };
                match r {
                    Ok(s) => {
                        let mut v = done(s);
                        if let (Some(o), Some(e)) = (v.as_object_mut(), extra.as_object()) {
                            o.extend(e.clone());
                        }
                        v
                    }
                    Err(e) => no("error", e),
                }
            }
            other => no("error", format!("prima does not know the request {other:?}")),
        }
    }
}

/// A subagent's process when its manager lets go of it: interrupted like a person would (SIGINT, which stops its
/// turn and its command), then killed if it has not gone within five seconds.
struct StopOnDrop(Option<tokio::process::Child>);

impl Drop for StopOnDrop {
    fn drop(&mut self) {
        let Some(mut child) = self.0.take() else { return };
        if let Some(pid) = child.id() {
            // SAFETY: a signal to a child we spawned and still hold, so its pid cannot have been reused.
            unsafe { libc::kill(pid as i32, libc::SIGINT) };
        }
        if let Ok(rt) = tokio::runtime::Handle::try_current() {
            rt.spawn(async move {
                if tokio::time::timeout(Duration::from_secs(5), child.wait()).await.is_err() {
                    let _ = child.kill().await;
                }
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A session reopened with subagents from an earlier run: making its manager must not hang (it once took the
    /// same lock twice in one statement).
    #[test]
    fn a_manager_takes_up_an_earlier_runs_subagents() {
        let d = tempfile::tempdir().unwrap();
        let state = d.path().join("state");
        std::fs::create_dir_all(&state).unwrap();
        std::fs::write(
            state.join("subagents.json"),
            serde_json::to_vec(&json!([{"id": "a3", "agent": null, "task": "count", "cwd": d.path(), "session": "s-child"}])).unwrap(),
        )
        .unwrap();
        let (tx, rx) = std::sync::mpsc::channel();
        let dir = d.path().to_path_buf();
        std::thread::spawn(move || {
            let parent = ParentState { mode: Mode::Auto, paused: false, counters: Default::default(), budget_left: None, person: false };
            let m = Manager::new(
                dir.join("prima"), dir.clone(), dir.clone(), dir.join("state"), "s".into(), 0, "anthropic".into(), "m".into(),
                vec![], crate::ledger::Ledger::new(dir.join("l.jsonl")), Arc::new(|_| {}), Arc::new(crate::gate::Nobody), parent, None,
            );
            let _ = tx.send(m.info());
        });
        let info = rx.recv_timeout(Duration::from_secs(5)).expect("Manager::new returned");
        assert_eq!((info[0].id.as_str(), info[0].state.as_str(), info[0].session.as_deref()), ("a3", "asleep", Some("s-child")));
    }
}
