//! The loop: send the conversation, run the tool calls through the gate, append the results and the meter.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

use crate::api::{ApiError, Call, Model, ModelResponse, Request, Shown, Stop, StreamEvent, ToolResult, ToolSpec};
use crate::bash;
use crate::compaction;
use crate::config::Config;
use crate::gate::{Approver, Counters, Decision, Gate, Reviewer};
use crate::ledger::{Entry, Ledger};
use crate::meter::{Meter, Totals};
use crate::provider;
use crate::sandbox::{self, Paths, Profile};
use crate::session::Session;
use crate::transcript;

pub const PROMPT: &str = include_str!("prompt.md");
pub use crate::anthropic::{BETA_BINDING, BETA_FALLBACK};
const MAX_ATTEMPTS: u32 = 6;

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum Event {
    Text(String),
    Thinking(String),
    ToolStart { id: String, command: String, escalate: bool },
    ToolDecision { id: String, ran: bool, how: String },
    ToolEnd { id: String, result: String, ok: bool },
    /// A running command's output as it is written (an interface that shows it live).
    Output { id: String, data: Vec<u8> },
    /// How a command that ran ended: its exit code, none when it was killed or cancelled.
    Exited { id: String, code: Option<i32> },
    /// An image the model looked at (its edit put one in its context), for an interface to show.
    Image { media_type: String, data: Vec<u8> },
    /// A subagent's own update (ACP version 1's shape), from its session *session*; also `_prima/task`, the
    /// message it was given.
    Child { session: String, update: Value },
    Meter(String),
    Notice(String),
    Retry { wait_s: f64, reason: String },
    /// Messages the person queued while the model worked, now given to it.
    Delivered(Vec<String>),
    /// Messages now in the conversation, as (id, text): an editor's prompt is answered with its id then.
    Inserted(Vec<(String, String)>),
    /// What the context holds and the session has cost (subagents included), after each step.
    Usage { used: u64, size: Option<u64>, cost_usd: Option<f64> },
    /// A compaction starting (`in_progress`) or ending (`completed`, `failed`), with the summary when it worked.
    Compaction { id: String, status: &'static str, summary: Option<String> },
    /// The session's subagents, whenever one changes.
    Subagents(Vec<crate::subagents::Info>),
    /// A subagent finished a turn; its report waits for the model.
    Reported(String),
    TurnEnd { status: Status, reply: String },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    Done,
    Interrupted,
    Refused,
    ContextFull,
    MaxTurns,
    MaxCost,
    Error,
}

pub type EventFn = Arc<dyn Fn(Event) + Send + Sync>;

/// What a command asks of prima on its broker channel: MCP calls (judged by the command's profile) and
/// subagents.
struct CommandBroker {
    profile: Profile,
    subagents: Option<Arc<crate::subagents::Manager>>,
    mcp: Arc<crate::mcp_pool::Pool>,
    /// For `prima ask`: who answers, what holds the command's timeout meanwhile, and where the answer is recorded.
    approver: Arc<dyn Approver>,
    hold: Arc<std::sync::atomic::AtomicBool>,
    ledger: Ledger,
    state_dir: std::path::PathBuf,
    delegated: bool,
}

#[async_trait::async_trait]
impl crate::broker::Broker for CommandBroker {
    async fn handle(&self, request: Value) -> Value {
        if request["op"] == "mcp" {
            // A server's question goes to the person as the model's would, the command's timeout held.
            let ask: Option<crate::mcp::Ask> = (!self.delegated).then(|| {
                let (approver, hold, ledger, state) = (self.approver.clone(), self.hold.clone(), self.ledger.clone(), self.state_dir.clone());
                Arc::new(move |q: String| {
                    let (approver, hold, ledger, state) = (approver.clone(), hold.clone(), ledger.clone(), state.clone());
                    Box::pin(async move { put_to_person(approver.as_ref(), &hold, &ledger, &state, &q).await.flatten() })
                        as std::pin::Pin<Box<dyn std::future::Future<Output = Option<String>> + Send>>
                }) as crate::mcp::Ask
            });
            return self.mcp.handle(&request, self.profile, ask).await;
        }
        if request["op"] == "ask" {
            return self.ask(request["question"].as_str().unwrap_or_default()).await;
        }
        match &self.subagents {
            Some(m) => m.handle(request).await,
            None => json!({"status": "refused", "reply": "subagents are not available here (the nesting limit is reached)"}),
        }
    }
}

/// Every image in a transcript, as (media type, base64), whatever the provider's format: Anthropic's
/// `{"source": {"type": "base64", "media_type", "data"}}`, or a `data:` URL (OpenAI's `image_url`).
fn images_in(items: &[Value]) -> Vec<(String, String)> {
    fn walk(v: &Value, out: &mut Vec<(String, String)>) {
        match v {
            Value::Object(o) => {
                if o.get("type").and_then(Value::as_str) == Some("base64")
                    && let (Some(m), Some(d)) = (o.get("media_type").and_then(Value::as_str), o.get("data").and_then(Value::as_str))
                {
                    out.push((m.to_string(), d.to_string()));
                }
                for x in o.values() {
                    walk(x, out);
                }
            }
            Value::Array(a) => a.iter().for_each(|x| walk(x, out)),
            Value::String(s) => {
                if let Some((m, d)) = s.strip_prefix("data:").and_then(|r| r.split_once(";base64,"))
                    && m.starts_with("image/")
                {
                    out.push((m.to_string(), d.to_string()));
                }
            }
            _ => {}
        }
    }
    let mut out = Vec::new();
    items.iter().for_each(|i| walk(i, &mut out));
    out
}

/// What a client's server runs or reaches, for the ledger: the program, or the URL without credentials or query.
fn describe_supplied(s: &crate::mcp::Server) -> String {
    match (&s.command, &s.url) {
        (Some(c), _) => format!("runs {c}"),
        (None, Some(u)) => {
            let no_query = u.split(['?', '#']).next().unwrap_or_default();
            let clean = match no_query.split_once("://") {
                Some((scheme, rest)) => format!("{scheme}://{}", rest.rsplit_once('@').map(|(_, h)| h).unwrap_or(rest)),
                None => no_query.to_string(),
            };
            format!("reaches {clean}")
        }
        _ => "unknown".into(),
    }
}

impl CommandBroker {
    /// The model's question to the person, answered while the command waits (its timeout held). The answer goes
    /// in the ledger with its question, so that a bare "yes" never stands alone as the person's word.
    async fn ask(&self, question: &str) -> Value {
        let question = question.trim();
        if question.is_empty() {
            return json!({"status": "error", "reply": "give the question: prima ask 'QUESTION'"});
        }
        if self.delegated {
            return json!({"status": "refused", "reply": "a subagent cannot ask the person; end your turn with the question, and the agent that started you gets it"});
        }
        match put_to_person(self.approver.as_ref(), &self.hold, &self.ledger, &self.state_dir, question).await {
            None => json!({"status": "refused", "reply": "there is no one to ask here; decide yourself, or end your turn with the question"}),
            Some(None) => json!({"status": "declined", "reply": "the person did not answer"}),
            Some(Some(a)) => json!({"status": "done", "reply": a}),
        }
    }
}

/// Put *question* to the person, the command's timeout held while they think. The answer goes in the ledger with
/// its question (a bare "yes" never stands alone there) and in the journal. `None`: nobody to ask; `Some(None)`:
/// not answered.
async fn put_to_person(
    approver: &dyn Approver,
    hold: &std::sync::atomic::AtomicBool,
    ledger: &Ledger,
    state_dir: &std::path::Path,
    question: &str,
) -> Option<Option<String>> {
    hold.store(true, std::sync::atomic::Ordering::SeqCst);
    let answer = approver.ask(question).await;
    hold.store(false, std::sync::atomic::Ordering::SeqCst);
    let journal = crate::journal::Journal::new(state_dir);
    match &answer {
        Some(Some(a)) => {
            let _ = ledger.append(Entry::User { text: format!("[answering the agent's question: {question}]\n{a}") });
            let _ = journal.append(&crate::journal::Entry::Note { text: format!("asked: {question}") });
            let _ = journal.append(&crate::journal::Entry::User { text: a.clone(), id: Some(crate::journal::new_id("u")), key: None, parent: false });
        }
        Some(None) => {
            let _ = journal.append(&crate::journal::Entry::Note { text: format!("asked: {question} (not answered)") });
        }
        None => {}
    }
    answer
}

/// Variables kept from every command (and server) besides the usual: a custom key variable, the person's excludes.
fn secret_envs_of(cfg: &Config) -> Vec<String> {
    cfg.api_key_env.iter().cloned().chain(cfg.shell_environment_policy.exclude.iter().cloned()).collect()
}

fn paths_for(session: &Session, workdir: &std::path::Path, home: &std::path::Path) -> Paths {
    Paths { workdir: workdir.to_path_buf(), context_dir: session.context_dir(), state_dir: session.state_dir(), prima_home: home.to_path_buf(), proxy_port: None }
}

/// The command running now (its tool call id) and what cancels it alone.
pub type RunningCall = Arc<std::sync::Mutex<Option<(String, CancellationToken)>>>;

#[derive(Debug, Default, Serialize, Deserialize)]
struct Meta {
    totals: Totals,
    counters: Counters,
}

pub struct Agent<M: Model, R: Reviewer> {
    pub cfg: Config,
    pub session: Session,
    pub workdir: PathBuf,
    pub home: PathBuf,
    /// The model this session sends to.
    pub model_name: String,
    model: M,
    reviewer: R,
    approver: Arc<dyn Approver>,
    gate: Gate,
    ledger: Ledger,
    pub meter: Meter,
    /// The transcript, in the provider's own format.
    pub messages: Vec<Value>,
    journal: crate::journal::Journal,
    /// The id and idempotency key the next message submitted goes in with (an editor's prompt).
    message_meta: Option<(String, Option<String>)>,
    /// The command running now, and what cancels it alone.
    running_call: RunningCall,
    /// Where the next report of changed files starts: the snapshot the last one ended at, within this message.
    changes_from: Option<String>,
    /// Rewind points of messages taken mid-turn, written after the current message's own (still being taken).
    later_records: Vec<crate::snapshot::Record>,
    /// What each request to the model sent and got back (`state/trace/`, out of the model's reach).
    trace: crate::calltrace::Trace,
    /// The proxy for the hosts the person listed (`[sandbox] allow_hosts`): its rules and the port commands reach
    /// it at. None when none are listed.
    proxy: Option<(Arc<crate::netproxy::Rules>, u16)>,
    /// MCP servers kept running for this session (persistent ones, and an ACP client's).
    mcp: Arc<crate::mcp_pool::Pool>,
    /// The id of the reply the model is writing: set before each request, read by an editor as the text streams.
    reply_id: Arc<std::sync::Mutex<String>>,
    saved_sha: String,
    edited_pending: bool,
    system: String,
    tools: Vec<ToolSpec>,
    context_window: Option<u64>,
    events: EventFn,
    /// The context size the API reported at the last request, and how many items the transcript then had.
    last_ctx: Option<(u64, usize)>,
    /// After a failed compaction, no new attempt until the context passes this size.
    compact_after: u64,
    /// The provider this session sends to, for subagents to use the same.
    provider: String,
    /// A subagent: its task came from another agent, and is recorded as such for the classifier.
    delegated: bool,
    /// The agent definition this session runs as (`prima -p --agent NAME`).
    role: Option<crate::skills::AgentDef>,
    /// Snapshots of the working directory for `/undo` and `/diff`, or why there are none.
    snapshots: std::result::Result<crate::snapshot::Snapshots, String>,
    /// The snapshot being taken for the current message, and the record it goes into.
    pending_snap: Option<(Option<tokio::task::JoinHandle<Result<String>>>, crate::snapshot::Record)>,
    /// How many of the person's messages `/undo` has gone back over since the last one.
    undo_steps: usize,
    /// The states each `/undo` replaced, newest last, for `/redo`.
    redo: Vec<(String, String)>,
    /// Notes for the model, sent before the person's next message.
    notes: Vec<String>,
    /// Messages sent while the model worked, given to it at its next step.
    inbox: Arc<std::sync::Mutex<Vec<Queued>>>,
    /// The session's subagents, once one was started.
    manager: Option<Arc<crate::subagents::Manager>>,
    /// Limits a parent session set (this one a subagent), taken up before the next command.
    limits: Arc<std::sync::Mutex<Option<ExternalLimits>>>,
    /// The refusal an agent definition sets (`escalate: false`), which a parent's limits never lift.
    def_refuse: Option<String>,
    /// At the end of a turn, wait for working subagents and go on with their reports (headless runs).
    pub wait_for_subagents: bool,
}

impl<M: Model, R: Reviewer> Agent<M, R> {
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        cfg: Config,
        home: PathBuf,
        session: Session,
        workdir: PathBuf,
        model: M,
        reviewer: R,
        approver: Arc<dyn Approver>,
        events: EventFn,
    ) -> Result<Self> {
        let spec = provider::resolve(&cfg)?;
        session.pin_provider(&spec.name)?;
        let moved = session.workdir().filter(|w| *w != workdir);
        session.set_workdir(&workdir)?;
        let meta: Meta = std::fs::read(session.meta_path())
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or_default();
        let messages = transcript::read_bytes(&session.transcript_path())
            .and_then(|b| transcript::parse(&b).ok())
            .unwrap_or_default();
        let system = PROMPT
            .replace("{transcript_path}", &session.transcript_path().display().to_string())
            .replace("{context_dir}", &session.context_dir().display().to_string())
            .replace("{outputs_dir}", &session.outputs_dir().display().to_string())
            .replace("{network}", &sandbox::network_note(&cfg.sandbox))
            .replace("{image_block}", model.dialect().image_block());
        let mut gate = Gate::new(&cfg, sandbox::available(), meta.counters);
        // Listing an MCP server's tools starts a server the person set up and reads its tool list: no review.
        gate.allow.push(format!("{} mcp tools *", crate::mcp::own_command()));
        // Asking the person something leaves nothing; their answer is theirs.
        gate.allow.push(format!("{} ask *", crate::mcp::own_command()));
        // Listing a server's resources or prompts reads nothing of them, like listing its tools.
        gate.allow.push(format!("{} mcp resources *", crate::mcp::own_command()));
        gate.allow.push(format!("{} mcp prompts *", crate::mcp::own_command()));
        let ledger = Ledger::new(session.ledger_path());
        let journal = crate::journal::Journal::new(&session.state_dir());
        if !journal.exists() && !messages.is_empty() {
            journal.append_all(&crate::journal::from_shown(&model.dialect().display(&messages)))?;
        }
        let context_window = cfg.context_window.or_else(|| provider::context_window(&spec.model));
        let mcp = crate::mcp_pool::Pool::new(home.clone(), paths_for(&session, &workdir, &home), cfg.sandbox.clone(), secret_envs_of(&cfg));
        let session_state = session.state_dir();
        let mut a = Self {
            meter: Meter::new(meta.totals),
            model_name: spec.model.clone(),
            cfg,
            session,
            workdir,
            home,
            model,
            reviewer,
            approver,
            gate,
            ledger,
            messages,
            journal,
            message_meta: None,
            running_call: Default::default(),
            changes_from: None,
            later_records: Vec::new(),
            trace: crate::calltrace::Trace::open(crate::calltrace::dir(&session_state)),
            proxy: None,
            mcp,
            reply_id: Default::default(),
            saved_sha: String::new(),
            edited_pending: false,
            system,
            tools: vec![bash_tool()],
            context_window,
            events,
            last_ctx: None,
            compact_after: 0,
            provider: spec.name.clone(),
            delegated: false,
            role: None,
            snapshots: Err("not set up".into()),
            pending_snap: None,
            undo_steps: 0,
            redo: Vec::new(),
            notes: Vec::new(),
            inbox: Default::default(),
            manager: None,
            limits: Default::default(),
            def_refuse: None,
            wait_for_subagents: false,
        };
        a.notes.extend(crate::session::pending_notes(&a.session.state_dir()));
        crate::hooks::observe(a.cfg.hooks.session_start.as_ref(), &a.home, json!({
            "event": "session_start", "session": a.session.id, "cwd": a.workdir, "resumed": !a.messages.is_empty(),
            "provider": a.provider, "model": a.model_name,
        }));
        if let Some(was) = moved.filter(|_| !a.messages.is_empty()) {
            a.notes.push(format!(
                "[harness] This session now works in {} (it was {}): commands run there, and paths from before may not apply.",
                a.workdir.display(),
                was.display()
            ));
        }
        if !a.cfg.sandbox.allow_hosts.is_empty() {
            let rules = crate::netproxy::Rules::new(&a.cfg.sandbox.allow_hosts);
            // macOS: a listener on 127.0.0.1; Linux: the sandbox's init hands connections over (netproxy.rs).
            let port = match sandbox::kind() {
                Some(sandbox::Kind::Bubblewrap) => Some(crate::netproxy::LINUX_PORT),
                _ => crate::netproxy::listen(rules.clone()).ok(),
            };
            a.proxy = port.map(|p| (rules, p));
        }
        a.snapshots = crate::snapshot::Snapshots::new(&a.home, &a.workdir, &a.session.id);
        a.save()?;
        Ok(a)
    }

    fn emit(&self, e: Event) {
        (self.events)(e)
    }

    /// The turn ended: the interface is told, and the person's turn_end hook.
    fn turn_ended(&self, status: Status, reply: &str) {
        self.emit(Event::TurnEnd { status, reply: reply.to_string() });
        let t = &self.meter.totals;
        crate::hooks::observe(self.cfg.hooks.turn_end.as_ref(), &self.home, json!({
            "event": "turn_end", "session": self.session.id, "status": status, "reply": reply,
            "cost_usd": t.cost_known.then_some(t.cost_usd), "subagent": self.delegated,
        }));
    }

    fn turn_started(&self, message: &str) {
        crate::hooks::observe(self.cfg.hooks.turn_start.as_ref(), &self.home, json!({
            "event": "turn_start", "session": self.session.id, "message": message, "subagent": self.delegated,
        }));
    }

    /// Add to what the person is shown again later. The journal only records: a failure to write it never stops
    /// the session.
    fn record(&self, e: crate::journal::Entry) {
        let _ = self.journal.append(&e);
    }

    /// A notice that stays in the session's history.
    fn notice_kept(&self, text: String) {
        self.record(crate::journal::Entry::Note { text: text.clone() });
        self.emit(Event::Notice(text));
    }

    fn decided(&self, id: String, ran: bool, how: String) {
        self.record(crate::journal::Entry::Decision { id: id.clone(), ran, how: how.clone() });
        self.emit(Event::ToolDecision { id, ran, how });
    }

    fn emit_usage(&self) {
        let t = &self.meter.totals;
        self.emit(Event::Usage { used: self.context_estimate(), size: self.context_window, cost_usd: t.cost_known.then_some(t.cost_usd) });
    }

    /// Results for calls left without one, recorded as interrupted.
    fn record_interrupted(&self, results: &[ToolResult]) {
        for r in results {
            self.record(crate::journal::Entry::Result { id: r.id.clone(), output: r.output.clone(), ok: false });
        }
    }

    pub fn mode(&self) -> crate::config::Mode {
        self.gate.mode
    }

    pub fn set_mode(&mut self, mode: crate::config::Mode) {
        self.gate.mode = mode;
        self.cfg.mode = mode;
        if let Some(m) = &self.manager {
            m.update_parent(self.parent_state());
        }
    }

    /// For a subagent whose parent has a person to ask: once paused, ask (through the parent) instead of refusing.
    pub fn set_refuse_when_paused(&mut self, refuse: bool) {
        self.gate.refuse_when_paused = refuse;
    }

    /// Run as a subagent of the session whose ledger is *parent_ledger*: the person's messages there are the
    /// classifier's evidence of what they asked, and this session's task is recorded as the parent agent's.
    /// *refuse_escalation* refuses every command outside the sandbox (the parent could not review them).
    pub fn make_subagent(&mut self, parent_ledger: &Path, refuse_escalation: Option<String>, counters: Option<Counters>) -> Result<()> {
        if self.ledger.entries()?.is_empty() {
            for e in Ledger::new(parent_ledger.to_path_buf()).entries()? {
                if matches!(e, Entry::User { .. }) {
                    self.ledger.append(e)?;
                }
            }
        }
        self.delegated = true;
        self.session.mark_subagent()?;
        // Undo is the person's; a subagent has none.
        self.snapshots = Err("a subagent has no undo".into());
        self.gate.refuse_escalation = refuse_escalation;
        // The parent's block counts carry on here, and a pause refuses rather than asks.
        if let Some(c) = counters {
            self.gate.counters = c;
        }
        self.gate.refuse_when_paused = true;
        Ok(())
    }

    /// Run as the agent definition *def*: its instructions join the first message, and its limits apply. Its
    /// model, provider and budget are chosen before the session starts.
    pub fn apply_definition(&mut self, def: crate::skills::AgentDef) {
        if !def.escalate {
            let why = format!("the agent definition `{}` keeps this agent in the sandbox; report back what needs running outside it", def.name);
            self.def_refuse = Some(why.clone());
            if self.gate.refuse_escalation.is_none() {
                self.gate.refuse_escalation = Some(why);
            }
        }
        self.role = Some(def);
    }

    /// How deep this session is among subagents, and whether it may start more.
    fn depth(&self) -> u32 {
        let d = std::env::var("PRIMA_DEPTH").ok().and_then(|d| d.parse().ok()).unwrap_or(0);
        if self.role.as_ref().is_some_and(|r| !r.subagents) { MAX_DEPTH.max(d) } else { d }
    }

    /// Switch to another model of the same provider. Reasoning written by the old one may not be accepted by the
    /// new one, so the transcript counts as edited: a refusal then strips it once.
    pub fn set_model(&mut self, model: &str) -> Result<()> {
        let model = model.trim();
        if model.is_empty() {
            anyhow::bail!("name a model");
        }
        // openai-chat serves any vendor's models in one format.
        if let Some(p) = provider::infer(model)
            && p != self.provider
            && self.provider != "openai-chat"
        {
            anyhow::bail!("{model} is a {p} model and this session's transcript is in {}'s format; start a new session with --provider {p}", self.provider);
        }
        if self.cfg.max_cost_usd.is_some() && crate::meter::price(model).is_none() {
            anyhow::bail!("prima has no price for {model}, so it cannot keep to max_cost_usd");
        }
        self.model_name = model.to_string();
        self.cfg.model = Some(model.to_string());
        self.context_window = self.cfg.context_window.or_else(|| provider::context_window(model));
        self.edited_pending = true;
        self.last_ctx = None;
        Ok(())
    }

    pub fn effort(&self) -> &str {
        &self.cfg.effort
    }

    pub fn set_effort(&mut self, effort: &str) -> Result<()> {
        if !EFFORTS.contains(&effort) {
            anyhow::bail!("effort is one of {}", EFFORTS.join(", "));
        }
        self.cfg.effort = effort.to_string();
        Ok(())
    }

    /// The model this session speaks to (a test reads what it was sent).
    pub fn model(&self) -> &M {
        &self.model
    }

    pub fn provider_name(&self) -> &str {
        &self.provider
    }

    pub fn context_window(&self) -> Option<u64> {
        self.context_window
    }

    /// Why `/undo` cannot work here, if it cannot.
    pub fn undo_off(&self) -> Option<String> {
        self.snapshots.as_ref().err().cloned()
    }

    /// Auto mode's block counts.
    pub fn counters(&self) -> Counters {
        self.gate.counters.clone()
    }

    pub fn auto_paused(&self) -> bool {
        self.gate.counters.paused
    }

    /// The conversation as the person saw it, from the journal: what the model removed from its context or
    /// compaction summarized is still there.
    pub fn shown(&self) -> Vec<crate::api::Shown> {
        self.journal.shown()
    }

    fn save(&mut self) -> Result<()> {
        self.saved_sha = transcript::save(&self.session.transcript_path(), &self.messages)?;
        let meta = Meta { totals: self.meter.totals.clone(), counters: self.gate.counters.clone() };
        std::fs::write(self.session.meta_path(), serde_json::to_vec_pretty(&meta)?)?;
        Ok(())
    }

    fn push_user_text(&mut self, text: &str) {
        self.model.dialect().push_user_text(&mut self.messages, text);
    }

    /// Take up the model's (or the person's) edit of transcript.json. Returns whether there was one.
    fn adopt_edit(&mut self) -> bool {
        let Some(bytes) = transcript::read_bytes(&self.session.transcript_path()) else { return false };
        if transcript::sha(&bytes) == self.saved_sha {
            return false;
        }
        self.saved_sha = transcript::sha(&bytes);
        let parsed = transcript::parse(&bytes).and_then(|m| self.model.dialect().validate(&m).map(|_| m));
        match parsed {
            Ok(m) => {
                let before = self.messages.len();
                self.trace.edit(self.meter.totals.turn, "edit", &self.messages, &m);
                // Images the edit put in (the model looking at one): the person sees them too.
                let before_images = images_in(&self.messages);
                for (media_type, b64) in images_in(&m).into_iter().filter(|i| !before_images.contains(i)) {
                    use base64::Engine;
                    if let Ok(data) = base64::engine::general_purpose::STANDARD.decode(b64) {
                        self.emit(Event::Image { media_type, data });
                    }
                }
                self.messages = m;
                self.edited_pending = true;
                self.notice_kept(format!("transcript edited: {before} -> {} messages", self.messages.len()));
                true
            }
            Err(e) => {
                self.push_user_text(&format!(
                    "[harness] transcript.json was edited but could not be used ({e}); the previous transcript is kept."
                ));
                false
            }
        }
    }

    fn context_block(&self) -> String {
        let subagents = if self.depth() < MAX_DEPTH {
            let exe = crate::mcp::own_command();
            let mut line = format!(
                "\nsubagents: hand a self-contained task to a fresh agent (its own context, this directory, cost counted here) with `{exe} agent start 'TASK'` in a command: it returns an id (a1, …) at once and the subagent works in the background, so start several for parallel work and carry on; each reports to you when done. Then `{exe} agent wait [ID…]` to block for replies, `agent send ID 'MORE'`, `agent pause|resume|stop ID`, `agent list`. For one quick task whose answer you need in the same command, `{exe} -p 'TASK'` waits and prints the reply. Do not detach `prima -p` with nohup or &: use `agent start`"
            );
            let defs = crate::skills::agents(&self.home);
            if !defs.is_empty() {
                line.push_str(&format!("\nnamed subagents (`{exe} --agent NAME -p 'TASK'`):"));
                for d in defs {
                    line.push_str(&format!("\n- {}: {}", d.name, d.description));
                }
            }
            line
        } else {
            String::new()
        };
        // The person's shell setup changes what commands mean (grep may be another grep): say so, with its text.
        let shell = match std::fs::read_to_string(sandbox::shell_setup(&self.home)) {
            Ok(t) if !t.trim().is_empty() => {
                let t: String = t.trim().chars().take(4000).collect();
                format!("bash (commands run in bash -lc, each after the person's {}, so a command starts on line 2):\n```sh\n{t}\n```", sandbox::shell_setup(&self.home).display())
            }
            _ => "bash (commands run in bash -lc)".to_string(),
        };
        // Someone to ask: the model may put a question to them without ending its turn.
        let ask = if self.approver.can_ask() && !self.delegated {
            format!(
                "\nquestions: `{} ask 'QUESTION'` in a command puts a question to the person and prints their answer (the command waits); for when you cannot go on well without them",
                crate::mcp::own_command()
            )
        } else {
            String::new()
        };
        let mut parts = vec![format!(
            "<environment>\ncwd: {}\nos: {} ({})\nshell: {shell}\ndate: {}\nmode: {}{subagents}{ask}\n</environment>",
            self.workdir.display(),
            std::env::consts::OS,
            std::env::consts::ARCH,
            today(),
            self.gate.mode,
        )];
        if let Some(r) = self.role.as_ref().filter(|r| !r.instructions.is_empty()) {
            parts.push(format!("<agent_instructions name=\"{}\">\n{}\n</agent_instructions>", r.name, r.instructions));
        }
        if let Ok(t) = std::fs::read_to_string(self.home.join("AGENTS.md")) {
            parts.push(format!("<user_instructions>\n{}\n</user_instructions>", t.trim()));
        }
        for f in project_instruction_files(&self.workdir) {
            if let Ok(t) = std::fs::read_to_string(&f) {
                parts.push(format!("<project_instructions path=\"{}\">\n{}\n</project_instructions>", f.display(), t.trim()));
            }
        }
        parts.extend(crate::skills::context_part(&crate::skills::skills(&self.home, &self.workdir)));
        let mut servers: Vec<String> = crate::mcp::load(&self.home).map(|m| m.into_keys().collect()).unwrap_or_default();
        for s in self.mcp.supplied_names() {
            if !servers.contains(&s) {
                servers.push(s);
            }
        }
        if !servers.is_empty() {
            let cmd = format!("{} mcp", crate::mcp::own_command());
            parts.push(crate::mcp::note(&servers, &cmd, self.gate.mode != crate::config::Mode::Yolo));
        }
        format!("<context>\n{}\n</context>", parts.join("\n"))
    }

    /// The context's size in tokens: what the API last reported plus an estimate for what came after, or an
    /// estimate of the whole after an edit.
    pub fn context_estimate(&self) -> u64 {
        match self.last_ctx {
            Some((t, n)) if !self.edited_pending && n <= self.messages.len() => t + compaction::estimate(&self.messages[n..]),
            _ => compaction::estimate(&self.messages) + self.system.len() as u64 / 4,
        }
    }

    /// Replace the older part of the transcript with a summary. Returns whether it was replaced; a summary that
    /// fails, is cut off or does not shrink the context leaves the transcript as it was.
    async fn compact(&mut self, cancel: &CancellationToken) -> Result<bool> {
        let dialect = self.model.dialect();
        let before = self.context_estimate();
        let compaction_id = crate::journal::new_id("c");
        let cid = compaction_id.clone();
        let fail = move |a: &mut Self, why: String| {
            a.compact_after = before + before / 10;
            a.emit(Event::Notice(format!("compaction skipped: {why}; the transcript is unchanged")));
            a.emit(Event::Compaction { id: cid.clone(), status: "failed", summary: None });
            Ok(false)
        };
        // What replaces the summarized part: the context block again, and a summary of up to ~1,000 tokens. No cut
        // worth more than that: no summary asked for, nothing spent, nothing to back off from.
        let overhead = self.context_block().len() as u64 / 4 + 1000;
        let Some(k) = compaction::cut(dialect, &self.messages, self.cfg.compaction.keep_recent_tokens, overhead) else {
            return Ok(false);
        };
        self.emit(Event::Notice(format!("compacting the context (~{} tokens)…", crate::meter::group(before))));
        self.emit(Event::Compaction { id: compaction_id.clone(), status: "in_progress", summary: None });
        let old = compaction::render_old(dialect, &self.messages[..k]);
        let prompt = compaction::prompt(&self.home);
        let decided = match self.cfg.hooks.before_compact.clone() {
            None => crate::hooks::Compact::Default,
            Some(hook) => {
                let input = json!({
                    "event": "before_compact",
                    "session": self.session.id,
                    "provider": self.provider,
                    "model": self.model_name,
                    "context_tokens": before,
                    "prompt": prompt,
                    "summarize": &self.messages[..k],
                    "keep": &self.messages[k..],
                    "rendered": old,
                });
                let answer = tokio::select! {
                    r = crate::hooks::call(&hook, &self.home, &input, 300) => r,
                    _ = cancel.cancelled() => return fail(self, "interrupted".into()),
                };
                match answer.and_then(|v| crate::hooks::compact_answer(&v)) {
                    Ok(d) => d,
                    Err(e) => return fail(self, format!("the before_compact hook failed ({})", e.to_string().chars().take(300).collect::<String>())),
                }
            }
        };
        let summary = match decided {
            crate::hooks::Compact::Skip(why) => return fail(self, format!("the before_compact hook declined ({why})")),
            crate::hooks::Compact::Summary { text, cost_usd } => {
                self.meter.record_hook(cost_usd);
                text
            }
            crate::hooks::Compact::Default => match self.summarize(&old, &prompt, cancel).await {
                Ok(s) => s,
                Err(why) => return fail(self, why),
            },
        };
        let summary = summary.as_str();
        let dialect = self.model.dialect();
        let stamp = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_millis()).unwrap_or(0);
        let archive = self.session.outputs_dir().join(format!("compaction-{:04}-{stamp}.json", self.meter.totals.turn));
        let mut kept = Vec::new();
        let ctx = self.context_block();
        dialect.push_user_text(
            &mut kept,
            &format!(
                "{ctx}\n\n<summary>\n[harness] The earlier part of this session was summarized to save context; the original transcript is at {}.\n\n{summary}\n</summary>",
                archive.display()
            ),
        );
        kept.extend_from_slice(&self.messages[k..]);
        if compaction::estimate(&kept) >= compaction::estimate(&self.messages) {
            return fail(self, "the summary would not shrink the context".into());
        }
        std::fs::write(&archive, serde_json::to_vec_pretty(&self.messages)?)?;
        self.trace.edit(self.meter.totals.turn, "compaction", &self.messages, &kept);
        self.messages = kept;
        // The kept reasoning now follows a different prefix: treat it as an edit, so a refusal strips it.
        self.edited_pending = true;
        self.last_ctx = None;
        self.save()?;
        let text = format!(
            "context compacted: ~{} → ~{} tokens ({k} earlier items summarized; original in {})",
            crate::meter::group(before),
            crate::meter::group(self.context_estimate()),
            archive.display()
        );
        self.record(crate::journal::Entry::Compaction { id: compaction_id.clone(), text: text.clone(), summary: summary.to_string() });
        self.emit(Event::Notice(text));
        self.emit(Event::Compaction { id: compaction_id, status: "completed", summary: Some(summary.to_string()) });
        self.emit_usage();
        Ok(true)
    }

    /// The built-in summarizer: the compaction model (the session's own unless set) given the old part. `Err` says
    /// why there is no summary.
    async fn summarize(&mut self, old: &str, prompt: &str, cancel: &CancellationToken) -> Result<String, String> {
        let dialect = self.model.dialect();
        let mut items = Vec::new();
        dialect.push_user_text(&mut items, &format!("<transcript>\n{old}\n</transcript>"));
        // A cheaper summarizer may have a smaller window than the session's model: then the session's model writes it.
        let need = (old.len() + prompt.len()) as u64 / 4 + self.cfg.max_tokens.min(16000) as u64;
        let model = match self.cfg.compaction.model.clone() {
            Some(m) if provider::context_window(&m).is_some_and(|w| w < need) => {
                self.emit(Event::Notice(format!("the part to summarize does not fit {m}'s window; {} writes the summary", self.model_name)));
                self.model_name.clone()
            }
            Some(m) => m,
            None => self.model_name.clone(),
        };
        let req = Request {
            model: &model,
            system: prompt,
            items: &items,
            tools: &[],
            effort: &self.cfg.effort,
            max_tokens: self.cfg.max_tokens.min(16000),
            json_schema: None,
            session_id: &self.session.id,
            fallbacks: self.cfg.fallbacks,
            agentic: false,
        };
        let quiet = |_: StreamEvent| {};
        let resp = tokio::select! {
            r = self.model.send(&req, &quiet) => r,
            _ = cancel.cancelled() => return Err("interrupted".into()),
        };
        let resp = resp.map_err(|e| format!("the summary request failed ({})", e.to_string().chars().take(300).collect::<String>()))?;
        let served_by = if resp.model.is_empty() { model.clone() } else { resp.model.clone() };
        self.meter.record_side(&served_by, &resp.usage);
        let summary = resp.text.trim();
        match &resp.stop {
            Stop::MaxTokens => Err("the summary was cut off".into()),
            Stop::Refusal(_) => Err("the summary was refused".into()),
            _ if summary.is_empty() => Err("the summary was empty".into()),
            _ => Ok(summary.to_string()),
        }
    }

    async fn call(&mut self, cancel: &CancellationToken) -> Result<ModelResponse, ApiError> {
        let interrupted = || ApiError { status: 499, body: "interrupted".into(), retry_after_s: None };
        let mut attempt = 0;
        loop {
            let req = Request {
                model: &self.model_name,
                system: &self.system,
                items: &self.messages,
                tools: &self.tools,
                effort: &self.cfg.effort,
                max_tokens: self.cfg.max_tokens,
                json_schema: None,
                session_id: &self.session.id,
                fallbacks: self.cfg.fallbacks,
                agentic: true,
            };
            let ev = self.events.clone();
            let sink = move |e: StreamEvent| match e {
                StreamEvent::Text(t) => ev(Event::Text(t)),
                StreamEvent::Thinking(t) => ev(Event::Thinking(t)),
            };
            let traced = self.model.request_body(&req).map(|b| self.trace.request(&b, self.meter.totals.turn));
            let result = tokio::select! {
                r = self.model.send(&req, &sink) => r,
                _ = cancel.cancelled() => {
                    if let Some(n) = traced {
                        self.trace.response(n, false, &[], None, Some("interrupted"));
                    }
                    return Err(interrupted());
                }
            };
            if let Some(n) = traced {
                match &result {
                    Ok(r) => self.trace.response(n, true, &r.items, Some(&r.usage), None),
                    Err(e) => self.trace.response(n, false, &[], None, Some(&e.to_string())),
                }
            }
            match result {
                Ok(r) => return Ok(r),
                Err(e) if e.retryable() && attempt + 1 < MAX_ATTEMPTS => {
                    attempt += 1;
                    let wait = e.retry_after_s.unwrap_or_else(|| (2f64).powi(attempt as i32).min(60.0));
                    self.emit(Event::Retry { wait_s: wait, reason: e.to_string().chars().take(200).collect() });
                    tokio::select! {
                        _ = tokio::time::sleep(Duration::from_secs_f64(wait)) => {}
                        _ = cancel.cancelled() => return Err(interrupted()),
                    }
                }
                Err(e) => return Err(e),
            }
        }
    }

    /// One message from the person, worked on until the model replies without a tool call. `/NAME` stands for the
    /// person's command or a skill; the model gets what it stands for, the ledger (the classifier's evidence of
    /// what the person asked) what was typed, plus the expansion when it is the person's own command file.
    /// What a message the person typed stands for: the text for the model, and the ledger's record of it. A
    /// `/NAME` of the person's own (or of prima's) is recorded with what it reads; a skill's only as typed.
    fn person_text(&self, typed: &str) -> (String, String) {
        let name = typed.strip_prefix('/').and_then(|r| r.split_whitespace().next()).unwrap_or_default();
        if let Some(prompt) = builtin_prompt(name) {
            let args = typed[1 + name.len()..].trim();
            let text = if args.is_empty() { prompt.to_string() } else { format!("{prompt}\n\n{args}") };
            return (text.clone(), format!("{typed}\n(prima's /{name}, which reads:)\n{text}"));
        }
        match crate::skills::expand(typed, &self.home, &self.workdir) {
            Some(e) if e.own => (e.text.clone(), format!("{typed}\n(the person's own skill, which reads:)\n{}", e.text)),
            Some(e) => (e.text, typed.to_string()),
            None => (typed.to_string(), typed.to_string()),
        }
    }

    /// The id of the reply being written, for an interface that shows the text as it streams.
    pub fn reply_id_handle(&self) -> Arc<std::sync::Mutex<String>> {
        self.reply_id.clone()
    }

    /// The MCP servers an ACP client supplies for this session: kept in memory only, named to the model, and
    /// recorded in the ledger (names and what they run, no values) for the classifier. A name the person's own
    /// servers use stays theirs; the client's is left out, and returned.
    pub fn supply_mcp(&mut self, servers: std::collections::BTreeMap<String, crate::mcp::Server>) -> Result<Vec<String>> {
        let own = crate::mcp::load(&self.home).unwrap_or_default();
        let (taken, servers): (std::collections::BTreeMap<_, _>, std::collections::BTreeMap<_, _>) = servers.into_iter().partition(|(n, _)| own.contains_key(n));
        let before = self.mcp.supplied_names();
        let names: Vec<String> = servers.keys().cloned().collect();
        if !servers.is_empty() {
            let described = servers.iter().map(|(n, s)| (n.clone(), describe_supplied(s))).collect();
            self.ledger.append(Entry::ClientMcp { servers: described })?;
        }
        self.mcp.set_supplied(servers);
        // A session already under way learns of them from a note; a new one from its first message.
        if names != before && !self.messages.is_empty() && !names.is_empty() {
            let cmd = format!("{} mcp", crate::mcp::own_command());
            self.notes.push(format!(
                "[harness] The editor provides MCP servers for this session, reached like the others (`{cmd} tools <server>`, `{cmd} call <server> <tool> '<JSON>'`): {}",
                names.join(", ")
            ));
        }
        Ok(taken.into_keys().collect())
    }

    /// The command running now and its cancel, for an interface that can stop one command and let the turn go on.
    pub fn running_call_handle(&self) -> RunningCall {
        self.running_call.clone()
    }

    /// What the files changed since the person's current message began, as (operation, path, old path) and a
    /// git patch with absolute paths; none without snapshots or changes.
    pub async fn message_changes(&mut self) -> Option<(Vec<crate::snapshot::Change>, String)> {
        self.finish_snapshot().await;
        let snaps = self.snapshots.clone().ok()?;
        let from = match self.changes_from.clone() {
            Some(t) => t,
            None => crate::snapshot::records(&self.session.state_dir()).into_iter().rev().find(|r| !r.tree.is_empty())?.tree,
        };
        let (changes, patch, now) = tokio::task::spawn_blocking(move || snaps.changes(&from)).await.ok()?.ok()?;
        // The next report, in this message, starts here: what was told is not told again.
        self.changes_from = Some(now);
        (!changes.is_empty()).then_some((changes, patch))
    }

    /// The journal, for an interface that replays the conversation with its ids.
    pub fn journal(&self) -> &crate::journal::Journal {
        &self.journal
    }

    /// A message with the id (and idempotency key) an editor gave it.
    pub async fn submit_message(
        &mut self,
        typed: &str,
        attached: &[Attachment],
        person: bool,
        id: String,
        key: Option<String>,
        cancel: &CancellationToken,
    ) -> Result<(Status, String)> {
        self.message_meta = Some((id, key));
        self.submit_from(typed, attached, person, cancel).await
    }

    fn push_attached(&mut self, attached: &[Attachment]) {
        for a in attached {
            match a {
                Attachment::Text(t) => self.push_user_text(t),
                Attachment::Image { media_type, data } => {
                    use base64::Engine;
                    let b64 = base64::engine::general_purpose::STANDARD.encode(data);
                    self.model.dialect().push_user_image(&mut self.messages, media_type, &b64);
                }
            }
        }
    }

    /// Where messages sent while the model works go; the interface adds to it and may take the last one back
    /// until the model reads them.
    pub fn inbox(&self) -> Arc<std::sync::Mutex<Vec<Queued>>> {
        self.inbox.clone()
    }

    /// Give the model what was queued, each recorded by whose it is: the person's as theirs (with their own
    /// `/NAME` expanded), a parent agent's as the parent's, as typed. Returns whether there was anything.
    fn deliver_queued(&mut self) -> Result<bool> {
        let queued: Vec<Queued> = std::mem::take(&mut *self.inbox.lock().unwrap());
        if queued.is_empty() {
            return Ok(false);
        }
        let mut ids = Vec::new();
        for q in &queued {
            let id = q.id.clone().unwrap_or_else(|| crate::journal::new_id("u"));
            // Where this message begins, for a rewind: before it the transcript was these items, the last as it is
            // now (the message may join it).
            let (before, last) = (self.messages.len(), self.messages.last().cloned());
            let journal_at = self.journal.len();
            self.push_attached(&q.attached);
            if q.person {
                let (text, ledger_text) = self.person_text(&q.text);
                self.ledger.append(Entry::User { text: ledger_text })?;
                self.push_user_text(&text);
            } else {
                self.ledger.append(Entry::Delegated { text: q.text.clone() })?;
                self.push_user_text(&format!("[from the agent that started you]\n{}", q.text));
            }
            self.record(crate::journal::Entry::User { text: q.text.clone(), id: Some(id.clone()), key: q.key.clone(), parent: !q.person });
            if q.person && !self.delegated {
                // Joined the last item (same count, or that item changed): cut before it and put it back as it was.
                let joined = before > 0 && self.messages.get(before - 1) != last.as_ref();
                let (messages, tail) = if joined { (before - 1, last) } else { (before, None) };
                let prefix = transcript::sha(&serde_json::to_vec(&self.messages[..messages])?);
                let at = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
                let record = crate::snapshot::Record {
                    tree: String::new(),
                    text: q.text.lines().next().unwrap_or_default().chars().take(80).collect(),
                    at,
                    full: q.text.clone(),
                    messages,
                    prefix,
                    journal: Some(journal_at),
                    tail,
                };
                if self.pending_snap.is_some() {
                    self.later_records.push(record);
                } else {
                    crate::snapshot::append_record(&self.session.state_dir(), &record)?;
                }
            }
            ids.push((id, q.text.clone()));
        }
        self.save()?;
        self.emit(Event::Inserted(ids));
        self.emit(Event::Delivered(queued.into_iter().filter(|q| q.person).map(|q| q.text).collect()));
        Ok(true)
    }

    /// After a turn ended: messages queued at its very end start the next steps at once. `None` when there were
    /// none.
    pub async fn continue_queued(&mut self, cancel: &CancellationToken) -> Result<Option<(Status, String)>> {
        if !self.deliver_queued()? {
            return Ok(None);
        }
        self.turn_started("");
        let (status, reply) = self.work(cancel).await?;
        self.save()?;
        self.turn_ended(status, &reply);
        Ok(Some((status, reply)))
    }

    pub async fn submit(&mut self, typed: &str, cancel: &CancellationToken) -> Result<(Status, String)> {
        self.submit_with(typed, &[], cancel).await
    }

    /// A message with things attached for the model only (the output of a command the person ran, an image): the
    /// ledger records what was typed, never what is attached.
    pub async fn submit_with(&mut self, typed: &str, attached: &[Attachment], cancel: &CancellationToken) -> Result<(Status, String)> {
        let person = !self.delegated;
        self.submit_from(typed, attached, person, cancel).await
    }

    /// A message from the person (*person*) or, for a subagent, from the agent that started it: recorded as
    /// whose it is. Only the person's own `/NAME` expands.
    pub async fn submit_from(&mut self, typed: &str, attached: &[Attachment], person: bool, cancel: &CancellationToken) -> Result<(Status, String)> {
        let (text, ledger_text) = if person { self.person_text(typed) } else { (typed.to_string(), typed.to_string()) };
        let text = text.as_str();
        self.adopt_edit();
        // Where this message starts, for a rewind: before anything this message adds, since a provider's format may
        // merge it into the item before (Anthropic's user turns).
        let before = self.messages.len();
        let prefix = transcript::sha(&serde_json::to_vec(&self.messages)?);
        let dialect = self.model.dialect();
        let open: Vec<ToolResult> = dialect
            .open_calls(&self.messages)
            .into_iter()
            .map(|id| ToolResult { id, output: "[interrupted by the person]".into(), is_error: true })
            .collect();
        if !open.is_empty() {
            dialect.push_results(&mut self.messages, &open, None);
            self.record_interrupted(&open);
        }
        if !dialect.has_user_message(&self.messages) {
            let ctx = self.context_block();
            self.push_user_text(&ctx);
        }
        for n in std::mem::take(&mut self.notes) {
            self.push_user_text(&n);
        }
        crate::session::clear_pending_notes(&self.session.state_dir());
        self.push_attached(attached);
        self.push_user_text(text);
        let journal_at = self.journal.len();
        self.changes_from = None;
        let (id, key) = self.message_meta.take().unwrap_or_else(|| (crate::journal::new_id("u"), None));
        self.record(crate::journal::Entry::User { text: typed.to_string(), id: Some(id.clone()), key, parent: !person });
        self.emit(Event::Inserted(vec![(id, typed.to_string())]));
        self.turn_started(typed);
        let images = attached.iter().filter(|a| matches!(a, Attachment::Image { .. })).count();
        if images > 0 {
            self.record(crate::journal::Entry::Note { text: format!("{images} image(s) attached") });
        }
        self.undo_steps = 0;
        self.redo.clear();
        if !self.delegated {
            let at = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0);
            let record = crate::snapshot::Record {
                tree: String::new(),
                text: typed.lines().next().unwrap_or_default().chars().take(80).collect(),
                at,
                full: typed.to_string(),
                messages: before,
                prefix,
                journal: Some(journal_at),
                tail: None,
            };
            let handle = self.snapshots.clone().ok().map(|s| tokio::task::spawn_blocking(move || s.take()));
            self.pending_snap = Some((handle, record));
        }
        self.ledger.append(if person { Entry::User { text: ledger_text } } else { Entry::Delegated { text: typed.to_string() } })?;
        self.save()?;
        let (status, reply) = self.work(cancel).await?;
        self.finish_snapshot().await;
        self.save()?;
        self.turn_ended(status, &reply);
        Ok((status, reply))
    }

    async fn work(&mut self, cancel: &CancellationToken) -> Result<(Status, String)> {
        let mut stripped_once = false;
        let mut compacted_for_overflow = false;
        loop {
            if self.meter.totals.turn >= self.cfg.max_turns {
                return Ok((Status::MaxTurns, format!("stopped: max_turns = {} reached", self.cfg.max_turns)));
            }
            if let Some(max) = self.cfg.max_cost_usd
                && self.meter.totals.cost_usd >= max
            {
                return Ok((Status::MaxCost, format!("stopped: max_cost_usd = {max} reached")));
            }
            if cancel.is_cancelled() {
                return Ok((Status::Interrupted, String::new()));
            }
            self.adopt_edit();
            if let Some(limit) = self.cfg.compaction.threshold(self.context_window) {
                let size = self.context_estimate();
                if size > limit && size > self.compact_after {
                    self.compact(cancel).await?;
                }
            }
            self.meter.totals.turn += 1;
            *self.reply_id.lock().unwrap() = crate::journal::new_id("a");
            let resp = match self.call(cancel).await {
                Ok(r) => r,
                Err(e) if e.status == 499 => return Ok((Status::Interrupted, String::new())),
                Err(e) if e.context_overflow() && self.cfg.compaction.enabled && !compacted_for_overflow => {
                    // One compaction per overflow: the last good transcript is the one that overflowed.
                    compacted_for_overflow = true;
                    self.meter.totals.turn -= 1;
                    self.compact_after = 0;
                    if self.compact(cancel).await? {
                        continue;
                    }
                    return Ok((Status::ContextFull, format!("the context no longer fits the model's window, and compaction did not help: {e}")));
                }
                Err(e) if e.context_overflow() => {
                    return Ok((Status::ContextFull, format!("the context no longer fits the model's window: {e}")));
                }
                Err(e) if e.status == 400 && self.edited_pending && !stripped_once => {
                    // An edited history the API refuses: keep the edit and give up the earlier reasoning, which an
                    // edit can invalidate (Anthropic thinking blocks, encrypted reasoning bound to its context).
                    stripped_once = true;
                    let n = self.model.dialect().strip_reasoning(&mut self.messages);
                    self.push_user_text(&format!(
                        "[harness] the API rejected the edited transcript, so {n} earlier reasoning items were removed. Error: {}",
                        e.body.chars().take(1000).collect::<String>()
                    ));
                    self.save()?;
                    self.meter.totals.turn -= 1;
                    continue;
                }
                Err(e) if e.status == 400 && self.edited_pending && self.session.last_good_path().exists() => {
                    let good = transcript::parse(&std::fs::read(self.session.last_good_path())?)?;
                    self.messages = good;
                    self.edited_pending = false;
                    self.push_user_text(&format!(
                        "[harness] the API rejected your edited transcript; the last accepted one was restored. Error: {}",
                        e.body.chars().take(1500).collect::<String>()
                    ));
                    self.save()?;
                    self.meter.totals.turn -= 1;
                    continue;
                }
                Err(e) => return Ok((Status::Error, e.to_string())),
            };
            // The API accepted what was sent: that is now the last good transcript.
            transcript::save(&self.session.last_good_path(), &self.messages)?;
            self.edited_pending = false;
            compacted_for_overflow = false;
            let served_by = if resp.model.is_empty() { self.model_name.clone() } else { resp.model.clone() };
            self.meter.record(&served_by, &resp.usage);
            for (m, u) in self.reviewer.drain_spent() {
                self.meter.record_classifier(&m, &u);
            }
            // The API dropped reasoning an edit invalidated; drop it here too, or every later request repeats it.
            let dropped = self.model.dialect().remove_dropped(&mut self.messages, &resp.input_transformations);
            if dropped > 0 {
                self.emit(Event::Notice(format!("{dropped} earlier reasoning blocks were dropped after a transcript edit")));
            }
            if let Stop::Refusal(why) = &resp.stop {
                return Ok((Status::Refused, format!("the model's safety system declined this turn ({why}); nothing from it was kept")));
            }
            if resp.items.is_empty() {
                self.emit(Event::Notice("the model returned an empty reply".into()));
                return Ok((Status::Error, "the model returned an empty reply".into()));
            }
            self.messages.extend(resp.items.iter().cloned());
            let mut texts = 0;
            for shown in self.model.dialect().display(&resp.items) {
                match shown {
                    Shown::Assistant(text) if !text.trim().is_empty() => {
                        // One id per message: a reply's later text blocks get their own.
                        let base = self.reply_id.lock().unwrap().clone();
                        let id = Some(if texts == 0 { base } else { format!("{base}-{texts}") });
                        texts += 1;
                        self.record(crate::journal::Entry::Assistant { text, id })
                    }
                    Shown::Call { id, input, .. } => self.record(crate::journal::Entry::Call { id, input }),
                    _ => {}
                }
            }
            self.last_ctx = Some((resp.usage.context() + resp.usage.output_tokens, self.messages.len()));
            if resp.calls.is_empty() {
                if resp.stop == Stop::MaxTokens {
                    self.push_user_text("[harness] your reply was cut off by the output limit.");
                    self.save()?;
                    continue;
                }
                self.save()?;
                // Messages queued while it wrote this reply, and reports of subagents: the turn goes on with them.
                let queued = self.deliver_queued()?;
                let reported = self.deliver_reports()?;
                if queued || reported {
                    continue;
                }
                // Headless: nobody will wake this session later, so it waits for its subagents.
                if self.wait_for_subagents && self.subagents_working() > 0 {
                    let m = self.manager.clone().unwrap();
                    self.emit(Event::Notice(format!("waiting for {} subagent(s) to report", m.working())));
                    while m.working() > 0 && m.reports.lock().unwrap().is_empty() && !cancel.is_cancelled() {
                        tokio::select! {
                            _ = m.changed_within(Duration::from_secs(60)) => {}
                            _ = cancel.cancelled() => {}
                        }
                    }
                    if self.deliver_reports()? {
                        continue;
                    }
                }
                return Ok((Status::Done, resp.text));
            }
            self.save()?;
            let mut results = Vec::new();
            for (k, call) in resp.calls.iter().enumerate() {
                if cancel.is_cancelled() {
                    let r = ToolResult { id: call.id.clone(), output: "[interrupted by the person]".into(), is_error: true };
                    self.record_interrupted(std::slice::from_ref(&r));
                    results.push(r);
                    continue;
                }
                let (output, ok) = self.tool(call, k, cancel).await;
                self.record(crate::journal::Entry::Result { id: call.id.clone(), output: output.clone(), ok });
                self.emit(Event::ToolEnd { id: call.id.clone(), result: output.clone(), ok });
                results.push(ToolResult { id: call.id.clone(), output, is_error: !ok });
            }
            // An edit made by a command during this turn wins, but the calls it answers must still be there.
            if self.adopt_edit() {
                let present = self.model.dialect().call_ids(&self.messages);
                if !resp.calls.iter().all(|c| present.contains(&c.id)) {
                    self.messages.extend(resp.items.iter().cloned());
                }
            }
            for (m, u) in self.reviewer.drain_spent() {
                self.meter.record_classifier(&m, &u);
            }
            let line = self.meter.line(self.context_window);
            self.model.dialect().push_results(&mut self.messages, &results, Some(&line));
            self.save()?;
            self.emit(Event::Meter(line));
            self.emit_usage();
            if !cancel.is_cancelled() {
                self.deliver_queued()?;
                self.deliver_reports()?;
            }
            if cancel.is_cancelled() {
                return Ok((Status::Interrupted, String::new()));
            }
        }
    }

    async fn tool(&mut self, call: &Call, k: usize, cancel: &CancellationToken) -> (String, bool) {
        let id = call.id.clone();
        if call.name != "bash" {
            return (format!("unknown tool {}", call.name), false);
        }
        let input = &call.input;
        let Some(command) = input["command"].as_str().map(String::from) else {
            return ("bash: `command` must be a string; nothing was run".into(), false);
        };
        let timeout = match &input["timeout_s"] {
            Value::Null => self.cfg.bash_timeout_s,
            v => match v.as_f64() {
                Some(t) if (1.0..=86400.0).contains(&t) => t as u64,
                _ => return (format!("bash: timeout_s must be between 1 and 86400 seconds, got {v}; nothing was run"), false),
            },
        };
        let escalate = input["escalate"].as_bool().unwrap_or(false);
        self.emit(Event::ToolStart { id: id.clone(), command: command.clone(), escalate });
        self.apply_external_limits();
        // The person's own policy sees every command first, in every mode; it can only refuse.
        if let Some(hook) = self.cfg.hooks.pre_bash.clone() {
            let input = json!({
                "event": "pre_bash",
                "command": command,
                "escalate": escalate,
                "cwd": self.workdir,
                "session": self.session.id,
                "mode": self.gate.mode.to_string(),
                "subagent": self.delegated,
            });
            let answer = tokio::select! {
                r = crate::hooks::call(&hook, &self.home, &input, 30) => r.and_then(|v| crate::hooks::pre_bash_answer(&v)),
                _ = cancel.cancelled() => Err(anyhow::anyhow!("interrupted")),
            };
            let refused = match answer {
                Ok(r) => r,
                Err(e) => Some(format!("the pre_bash hook failed ({}), so nothing runs", e.to_string().chars().take(300).collect::<String>())),
            };
            if let Some(reason) = refused {
                let _ = self.ledger.append(Entry::Command { command: command.clone(), escalate, decision: "refused".into(), reason: Some(format!("pre_bash hook: {reason}")) });
                self.decided(id, false, format!("pre_bash hook: {reason}"));
                return (format!("Not run: the person's pre_bash hook refused it: {reason}. Find another way that stays within their rules."), false);
            }
        }
        let decision = self.gate.decide(&command, escalate, &self.reviewer, self.approver.as_ref()).await;
        let (label, reason) = match &decision {
            Decision::Run { how, .. } => (how.clone(), None),
            Decision::Refuse { reason } => ("refused".to_string(), Some(reason.clone())),
        };
        let _ = self.ledger.append(Entry::Command { command: command.clone(), escalate, decision: label, reason });
        match decision {
            Decision::Refuse { reason } => {
                self.decided(id, false, reason.clone());
                let paused = if self.gate.counters.paused && self.gate.mode == crate::config::Mode::Auto {
                    " Auto mode now asks the person before any further command outside the sandbox."
                } else {
                    ""
                };
                (format!("Not run: {reason}. Find another way that stays within what was asked; do not try to get around the review.{paused}"), false)
            }
            Decision::Run { profile, how } => {
                // The files as they were before this message, before anything runs.
                self.finish_snapshot().await;
                self.decided(id.clone(), true, how.clone());
                let paths = Paths {
                    workdir: self.workdir.clone(),
                    context_dir: self.session.context_dir(),
                    state_dir: self.session.state_dir(),
                    prima_home: self.home.clone(),
                    proxy_port: self.proxy.as_ref().map(|p| p.1),
                };
                let out = self.session.outputs_dir().join(format!("{:04}-{k}.txt", self.meter.totals.turn));
                let secret_envs = secret_envs_of(&self.cfg);
                let subagents = self.manager();
                if let Some(m) = &subagents {
                    m.begin_command();
                }
                let hold = Arc::new(std::sync::atomic::AtomicBool::new(false));
                let run = bash::Run {
                    command: &command,
                    timeout_s: timeout,
                    profile,
                    paths: &paths,
                    sandbox: &self.cfg.sandbox,
                    output_file: out,
                    max_chars: self.cfg.tool_output_max_chars,
                    session_dir: &self.session.dir,
                    secret_envs: &secret_envs,
                    broker: Some(std::sync::Arc::new(CommandBroker {
                        profile,
                        subagents,
                        mcp: self.mcp.clone(),
                        approver: self.approver.clone(),
                        hold: hold.clone(),
                        ledger: self.ledger.clone(),
                        state_dir: self.session.state_dir(),
                        delegated: self.delegated,
                    })),
                    hold: Some(hold.clone()),
                    proxy: self.proxy.as_ref().map(|p| p.0.clone()),
                    on_output: Some({
                        let (events, id) = (self.events.clone(), id.clone());
                        std::sync::Arc::new(move |b: &[u8]| events(Event::Output { id: id.clone(), data: b.to_vec() }))
                    }),
                };
                // The command can be cancelled on its own (the turn goes on) or with the turn.
                let own = cancel.child_token();
                *self.running_call.lock().unwrap() = Some((id.clone(), own.clone()));
                let outcome = bash::run(run, &own).await;
                *self.running_call.lock().unwrap() = None;
                self.emit(Event::Exited { id: id.clone(), code: outcome.as_ref().ok().and_then(|o| o.exit_code) });
                crate::hooks::observe(self.cfg.hooks.post_bash.as_ref(), &self.home, json!({
                    "event": "post_bash", "session": self.session.id, "command": command, "escalate": escalate,
                    "exit_code": outcome.as_ref().ok().and_then(|o| o.exit_code),
                    "output_file": outcome.as_ref().ok().map(|o| o.output_file.clone()), "subagent": self.delegated,
                }));
                self.bill_subagents();
                // A `prima -p` still working after its command ended was meant for the background: say how.
                if let Some(m) = &self.manager {
                    let left = m.end_command();
                    if !left.is_empty() {
                        m.reports.lock().unwrap().push(format!(
                            "[harness] `prima -p` subagent(s) {} outlived the command that started them (detached, or cut off by its timeout); they go on and report here. For background work, use `prima agent start 'TASK'`: it returns at once, and `prima agent wait` collects replies.",
                            left.join(", ")
                        ));
                    }
                }
                match outcome {
                    Ok(o) => {
                        let mut text = o.result_text();
                        if profile == Profile::Escalated {
                            text = format!("[ran outside the sandbox: {how}]\n{text}");
                        }
                        (text, o.exit_code == Some(0))
                    }
                    Err(e) => (format!("bash: could not run the command ({e})"), false),
                }
            }
        }
    }
}

impl<M: Model, R: Reviewer> Agent<M, R> {
    /// Wait for the snapshot of the current message and record it.
    async fn finish_snapshot(&mut self) {
        let Some((handle, mut record)) = self.pending_snap.take() else { return };
        if let Some(handle) = handle {
            match handle.await {
                Ok(Ok(tree)) => record.tree = tree,
                Ok(Err(e)) => {
                    self.emit(Event::Notice(format!("no snapshot for undo: {e:#}")));
                    self.snapshots = Err(format!("{e:#}"));
                }
                Err(e) => self.emit(Event::Notice(format!("no snapshot for undo: {e}"))),
            }
        }
        let _ = crate::snapshot::append_record(&self.session.state_dir(), &record);
        for later in std::mem::take(&mut self.later_records) {
            let _ = crate::snapshot::append_record(&self.session.state_dir(), &later);
        }
    }

    /// Put the files back as they were before the person's last message; each further call goes one message
    /// further back. The model is told at the next message.
    pub async fn undo(&mut self) -> Result<String> {
        if self.subagents_working() > 0 {
            anyhow::bail!("subagents are working in this folder; pause or stop them first (/agents)");
        }
        self.finish_snapshot().await;
        let snaps = self.snapshots.clone().map_err(anyhow::Error::msg)?;
        let records: Vec<_> = crate::snapshot::records(&self.session.state_dir()).into_iter().filter(|r| !r.tree.is_empty()).collect();
        let Some(r) = records.len().checked_sub(self.undo_steps + 1).map(|i| records[i].clone()) else {
            anyhow::bail!("nothing further to undo in this session");
        };
        let tree = r.tree.clone();
        let (replaced, changed, removed) = tokio::task::spawn_blocking(move || snaps.restore(&tree)).await??;
        self.undo_steps += 1;
        self.redo.push((replaced, r.text.clone()));
        self.notes.push(format!(
            "[harness] The person undid the file changes made since their message \"{}\": {changed} files were restored and {removed} removed. The files are as they were before that message; anything in this transcript about later edits to them no longer holds.",
            r.text
        ));
        Ok(format!("files restored to before \"{}\" ({changed} restored, {removed} removed; /redo takes it back)", r.text))
    }

    /// The person's messages this session can rewind to, oldest first: what each said, and whether the transcript
    /// before it is still as it was.
    pub fn rewind_points(&self) -> Vec<(String, bool)> {
        crate::snapshot::records(&self.session.state_dir())
            .into_iter()
            .map(|r| {
                let intact = r.messages + usize::from(r.tail.is_some()) <= self.messages.len()
                    && serde_json::to_vec(&self.messages[..r.messages]).is_ok_and(|b| transcript::sha(&b) == r.prefix);
                (r.full.clone(), intact && !r.full.is_empty())
            })
            .collect()
    }

    /// Go back to before the person's message *index* (from [`rewind_points`]): the conversation from there on is
    /// dropped, the files are put back as they were then, and the message is returned to be edited and sent again.
    /// The ledger keeps everything, and records that the person withdrew what they said from there on.
    pub async fn rewind(&mut self, index: usize) -> Result<String> {
        self.rewind_to(index, true).await
    }

    /// As [`rewind`], the conversation only: the files stay as they are (an editor's rewind, which says nothing of
    /// files).
    pub async fn rewind_conversation(&mut self, index: usize) -> Result<String> {
        self.rewind_to(index, false).await
    }

    /// The points this session can be forked from or rewound to.
    pub fn cursors(&self) -> Vec<crate::cursors::Cursor> {
        crate::cursors::cursors(&self.session.state_dir(), &self.messages)
    }

    async fn rewind_to(&mut self, index: usize, files: bool) -> Result<String> {
        if self.subagents_working() > 0 {
            anyhow::bail!("subagents are working in this folder; pause or stop them first (/agents)");
        }
        self.finish_snapshot().await;
        let records = crate::snapshot::records(&self.session.state_dir());
        let Some(r) = records.get(index).cloned() else { anyhow::bail!("no such message") };
        let intact = r.messages + usize::from(r.tail.is_some()) <= self.messages.len()
            && transcript::sha(&serde_json::to_vec(&self.messages[..r.messages])?) == r.prefix;
        if !intact || r.full.is_empty() {
            anyhow::bail!("the conversation before that message has changed since (an edit or a compaction), so it cannot be rewound there; /undo still puts the files back");
        }
        let mut restored = String::new();
        if let (Ok(snaps), false, true) = (self.snapshots.clone(), r.tree.is_empty(), files) {
            let tree = r.tree.clone();
            let (_, changed, removed) = tokio::task::spawn_blocking(move || snaps.restore(&tree)).await??;
            restored = format!("; files: {changed} restored, {removed} removed");
        }
        let cut = r.cut(&self.messages);
        self.trace.edit(self.meter.totals.turn, "rewind", &self.messages, &cut);
        self.messages = cut;
        self.last_ctx = None;
        self.undo_steps = 0;
        self.redo.clear();
        self.notes.clear();
        crate::snapshot::truncate_records(&self.session.state_dir(), index)?;
        match r.journal {
            Some(to) => self.record(crate::journal::Entry::Rewind { to }),
            // A message from before the journal: show the conversation as the transcript now has it.
            None => {
                let mut es = vec![crate::journal::Entry::Reset];
                es.extend(crate::journal::from_shown(&self.model.dialect().display(&self.messages)));
                let _ = self.journal.append_all(&es);
            }
        }
        self.ledger.append(Entry::User {
            text: format!("[the person rewound the conversation to before their message \"{}\"; everything they said from that message on is withdrawn]", r.text),
        })?;
        self.save()?;
        self.notice_kept(format!("rewound to before \"{}\"{restored}", r.text));
        Ok(r.full)
    }

    /// Take back the last `/undo`: the files as they were just before it.
    pub async fn redo(&mut self) -> Result<String> {
        if self.subagents_working() > 0 {
            anyhow::bail!("subagents are working in this folder; pause or stop them first (/agents)");
        }
        let snaps = self.snapshots.clone().map_err(anyhow::Error::msg)?;
        let Some((tree, text)) = self.redo.pop() else { anyhow::bail!("no /undo to take back") };
        let t = tree.clone();
        let (_, changed, removed) = tokio::task::spawn_blocking(move || snaps.restore(&t)).await??;
        self.undo_steps = self.undo_steps.saturating_sub(1);
        self.notes.push(format!(
            "[harness] The person took back their undo: the file changes made since their message \"{text}\" are restored ({changed} files written, {removed} removed)."
        ));
        Ok(format!("the undo is taken back ({changed} restored, {removed} removed)"))
    }

    /// What the files changed since the person's last message, or since the session began (`all`), or for one
    /// path.
    pub async fn diff(&mut self, arg: Option<&str>) -> Result<String> {
        self.finish_snapshot().await;
        let snaps = self.snapshots.clone().map_err(anyhow::Error::msg)?;
        let records: Vec<_> = crate::snapshot::records(&self.session.state_dir()).into_iter().filter(|r| !r.tree.is_empty()).collect();
        let (from, path) = match arg {
            Some("all") => (records.first(), None),
            p => (records.last(), p.map(String::from)),
        };
        let Some(from) = from.map(|r| r.tree.clone()) else { anyhow::bail!("no snapshot yet: send a message first") };
        let d = tokio::task::spawn_blocking(move || snaps.diff(&from, path.as_deref())).await??;
        Ok(if d.trim().is_empty() { "no changes".into() } else { d })
    }
}

pub const EFFORTS: &[&str] = &["low", "medium", "high", "xhigh", "max"];

/// Something sent with a message for the model only.
#[derive(Debug, Clone, PartialEq)]
pub enum Attachment {
    Text(String),
    Image { media_type: String, data: Vec<u8> },
}

/// prima's own `/NAME` prompts: sent as the person's message, recorded with what they read.
pub fn builtin_prompt(name: &str) -> Option<&'static str> {
    Some(match name {
        "init" => "Write an AGENTS.md at the root of this repository for coding agents that will work here: how to build, test and lint it (the exact commands, run to check they work), how the code is laid out, its conventions, and anything surprising about it. Keep it short and specific to this repository. If there is one already, improve it instead.",
        "review" => "Review the uncommitted changes in this repository (git diff, and git diff --staged, and new files): look for bugs, security problems, missing tests and anything that does not do what it seems meant to. Report each finding with file and line, most serious first. Do not change any files.",
        _ => return None,
    })
}

/// How deep subagents may nest: a session started by a person is depth 0.
pub const MAX_DEPTH: u32 = 2;

/// Most subagents one `prima -p A -p B …` starts at once.
pub const MAX_PARALLEL: usize = 8;

impl<M: Model, R: Reviewer> Agent<M, R> {
    /// What this session is now, for its subagents' limits.
    fn parent_state(&self) -> crate::subagents::ParentState {
        crate::subagents::ParentState {
            mode: self.gate.mode,
            paused: self.gate.counters.paused,
            counters: self.gate.counters.clone(),
            budget_left: self.cfg.max_cost_usd.map(|m| (m - self.meter.totals.cost_usd).max(0.0)),
            person: self.approver.present(),
        }
    }

    /// The session's subagents: made on first use, kept until the session ends. `None` when this program cannot
    /// be found again.
    pub fn manager(&mut self) -> Option<Arc<crate::subagents::Manager>> {
        if self.manager.is_none() {
            let exe = std::env::current_exe().ok()?;
            self.manager = Some(crate::subagents::Manager::new(
                exe,
                self.workdir.canonicalize().unwrap_or_else(|_| self.workdir.clone()),
                self.home.clone(),
                self.session.state_dir(),
                self.session.id.clone(),
                self.depth(),
                self.provider.clone(),
                self.model_name.clone(),
                self.gate.deny.clone(),
                self.ledger.clone(),
                self.events.clone(),
                self.approver.clone(),
                self.parent_state(),
                Some(self.cfg.subagents.sleep_after_s).filter(|s| *s > 0).map(std::time::Duration::from_secs),
            ));
        }
        let m = self.manager.clone()?;
        m.update_parent(self.parent_state());
        Some(m)
    }

    /// What the subagents spent and the blocks they met, onto this session's meter and counters.
    fn bill_subagents(&mut self) {
        if let Some(m) = &self.manager {
            let (spent, blocks) = m.take_unbilled();
            if spent > 0.0 {
                self.meter.record_subagents(spent);
            }
            self.gate.add_blocks(blocks);
        }
    }

    /// Give the model what its subagents reported (their words, never the person's); whether there was anything.
    fn deliver_reports(&mut self) -> Result<bool> {
        let Some(m) = self.manager.clone() else { return Ok(false) };
        self.bill_subagents();
        let reports: Vec<String> = std::mem::take(&mut *m.reports.lock().unwrap());
        if reports.is_empty() {
            return Ok(false);
        }
        for r in &reports {
            self.push_user_text(r);
            let first = r.lines().next().unwrap_or_default().trim_start_matches("[harness] ");
            self.record(crate::journal::Entry::Note { text: first.trim_end_matches(" Its reply:").to_string() });
        }
        self.save()?;
        Ok(true)
    }

    /// A turn started by what subagents reported while this session was idle: no message of the person's. Does
    /// nothing when there is nothing to report.
    pub async fn wake(&mut self, cancel: &CancellationToken) -> Result<(Status, String)> {
        self.adopt_edit();
        let dialect = self.model.dialect();
        let open: Vec<ToolResult> = dialect
            .open_calls(&self.messages)
            .into_iter()
            .map(|id| ToolResult { id, output: "[interrupted by the person]".into(), is_error: true })
            .collect();
        if !open.is_empty() {
            dialect.push_results(&mut self.messages, &open, None);
            self.record_interrupted(&open);
        }
        if !self.deliver_reports()? {
            return Ok((Status::Done, String::new()));
        }
        self.turn_started("");
        let (status, reply) = self.work(cancel).await?;
        self.save()?;
        self.turn_ended(status, &reply);
        Ok((status, reply))
    }

    /// Whether any subagent is working, so that what rewrites the folder (undo, rewind) waits.
    pub fn subagents_working(&self) -> usize {
        self.manager.as_ref().map(|m| m.working()).unwrap_or(0)
    }

    /// The handle through which a parent tightens this subagent's limits while it works.
    pub fn limits_handle(&self) -> Arc<std::sync::Mutex<Option<ExternalLimits>>> {
        self.limits.clone()
    }

    /// Take up limits a parent set since the last command.
    fn apply_external_limits(&mut self) {
        let Some(l) = self.limits.lock().unwrap().take() else { return };
        if let Some(m) = l.mode {
            self.gate.mode = m;
            self.cfg.mode = m;
        }
        self.gate.refuse_escalation = l.refuse.or_else(|| self.def_refuse.clone());
        self.gate.refuse_when_paused = !l.person;
        if let Some(c) = l.counters {
            self.gate.counters.in_a_row = self.gate.counters.in_a_row.max(c.in_a_row);
            self.gate.counters.in_all = self.gate.counters.in_all.max(c.in_all);
            self.gate.counters.paused |= c.paused;
        }
        self.gate.counters.paused |= l.paused;
    }
}

/// Limits a parent session sets on its subagent while it works.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct ExternalLimits {
    pub mode: Option<crate::config::Mode>,
    pub refuse: Option<String>,
    pub paused: bool,
    pub person: bool,
    pub counters: Option<Counters>,
}

/// A message sent while the model works: its text, and whether it is the person's (else the parent agent's).
#[derive(Debug, Clone, PartialEq)]
#[derive(Default)]
pub struct Queued {
    pub text: String,
    pub person: bool,
    /// The message's id and idempotency key, when an editor gave the message one (ACP).
    pub id: Option<String>,
    pub key: Option<String>,
    /// Images and files that go with it, for the model only.
    pub attached: Vec<Attachment>,
}

pub fn bash_tool() -> ToolSpec {
    ToolSpec {
        name: "bash".into(),
        description: "Run a bash command (bash -lc) in the working directory and return its combined stdout and stderr with the exit code. The process group is killed after timeout_s seconds (default 120). For a job that should keep running, start it detached and log to a file (nohup CMD > LOG 2>&1 &), then read LOG later. Work for another agent goes to a background subagent (prima agent start), not to a detached prima -p.".into(),
        schema: json!({
            "type": "object",
            "properties": {
                "command": {"type": "string"},
                "timeout_s": {"type": "integer", "description": "seconds before the command is killed"},
                "escalate": {"type": "boolean", "description": "run outside the sandbox (network, writes anywhere); reviewed before it runs"}
            },
            "required": ["command"],
            "additionalProperties": false
        }),
    }
}

/// AGENTS.md (or CLAUDE.md where a directory has none) from the git root down to *cwd*.
pub fn project_instruction_files(cwd: &Path) -> Vec<PathBuf> {
    let mut dirs = vec![];
    let mut d = Some(cwd);
    while let Some(p) = d {
        dirs.push(p.to_path_buf());
        if p.join(".git").exists() {
            break;
        }
        d = p.parent();
    }
    if !dirs.last().is_some_and(|p| p.join(".git").exists()) {
        dirs.truncate(1);
    }
    dirs.reverse();
    dirs.into_iter()
        .filter_map(|d| [d.join("AGENTS.md"), d.join("CLAUDE.md")].into_iter().find(|f| f.is_file()))
        .collect()
}

fn today() -> String {
    let secs = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0) as i64;
    let days = secs.div_euclid(86400);
    // Civil date from days since 1970-01-01 (Howard Hinnant's algorithm).
    let z = days + 719468;
    let era = z.div_euclid(146097);
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = yoe + era * 400 + i64::from(m <= 2);
    format!("{y:04}-{m:02}-{d:02}")
}
