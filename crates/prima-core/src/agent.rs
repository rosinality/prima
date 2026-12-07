//! The loop: send the conversation, run the tool calls through the gate, append the results and the meter.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use tokio_util::sync::CancellationToken;

use crate::api::{ApiError, Call, Model, ModelResponse, Request, Stop, StreamEvent, ToolResult, ToolSpec};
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
    Meter(String),
    Notice(String),
    Retry { wait_s: f64, reason: String },
    /// Messages the person queued while the model worked, now given to it.
    Delivered(Vec<String>),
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
    /// Messages the person sent while the model worked, given to it at its next step.
    inbox: Arc<std::sync::Mutex<Vec<String>>>,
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
            .replace("{network}", sandbox::network_note(&cfg.sandbox))
            .replace("{image_block}", model.dialect().image_block());
        let mut gate = Gate::new(&cfg, sandbox::available(), meta.counters);
        // Listing an MCP server's tools starts a server the person set up and reads its tool list: no review.
        gate.allow.push(format!("{} mcp tools *", crate::mcp::own_command()));
        let ledger = Ledger::new(session.ledger_path());
        let context_window = cfg.context_window.or_else(|| provider::context_window(&spec.model));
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
        };
        a.snapshots = crate::snapshot::Snapshots::new(&a.home, &a.workdir, &a.session.id);
        a.save()?;
        Ok(a)
    }

    fn emit(&self, e: Event) {
        (self.events)(e)
    }

    pub fn mode(&self) -> crate::config::Mode {
        self.gate.mode
    }

    pub fn set_mode(&mut self, mode: crate::config::Mode) {
        self.gate.mode = mode;
        self.cfg.mode = mode;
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
        if !def.escalate && self.gate.refuse_escalation.is_none() {
            self.gate.refuse_escalation = Some(format!(
                "the agent definition `{}` keeps this agent in the sandbox; report back what needs running outside it",
                def.name
            ));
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

    pub fn shown(&self) -> Vec<crate::api::Shown> {
        self.model.dialect().display(&self.messages)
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
                self.messages = m;
                self.edited_pending = true;
                self.emit(Event::Notice(format!("transcript edited: {before} -> {} messages", self.messages.len())));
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
                "\nsubagents: `{exe} -p 'TASK'` in a command hands a self-contained task to a fresh agent in this directory and prints its final reply; it has its own context, and its cost counts toward this session. `{exe} -p 'A' -p 'B'` runs several at once (up to {MAX_PARALLEL}) and prints each reply under its own heading"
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
        let mut parts = vec![format!(
            "<environment>\ncwd: {}\nos: {} ({})\nshell: bash (commands run in bash -lc)\ndate: {}\nmode: {}{subagents}\n</environment>",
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
        let servers: Vec<String> = crate::mcp::load(&self.home).map(|m| m.into_keys().collect()).unwrap_or_default();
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
        let fail = |a: &mut Self, why: String| {
            a.compact_after = before + before / 10;
            a.emit(Event::Notice(format!("compaction skipped: {why}; the transcript is unchanged")));
            Ok(false)
        };
        // What replaces the summarized part: the context block again, and a summary of up to ~1,000 tokens. No cut
        // worth more than that: no summary asked for, nothing spent, nothing to back off from.
        let overhead = self.context_block().len() as u64 / 4 + 1000;
        let Some(k) = compaction::cut(dialect, &self.messages, self.cfg.compaction.keep_recent_tokens, overhead) else {
            return Ok(false);
        };
        self.emit(Event::Notice(format!("compacting the context (~{} tokens)…", crate::meter::group(before))));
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
        self.messages = kept;
        // The kept reasoning now follows a different prefix: treat it as an edit, so a refusal strips it.
        self.edited_pending = true;
        self.last_ctx = None;
        self.save()?;
        self.emit(Event::Notice(format!(
            "context compacted: ~{} → ~{} tokens ({k} earlier items summarized; original in {})",
            crate::meter::group(before),
            crate::meter::group(self.context_estimate()),
            archive.display()
        )));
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
            let result = tokio::select! {
                r = self.model.send(&req, &sink) => r,
                _ = cancel.cancelled() => return Err(interrupted()),
            };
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

    /// Where messages sent while the model works go; the interface adds to it and may take the last one back
    /// until the model reads them.
    pub fn inbox(&self) -> Arc<std::sync::Mutex<Vec<String>>> {
        self.inbox.clone()
    }

    /// Give the model what the person queued, recorded as theirs; returns whether there was anything.
    fn deliver_queued(&mut self) -> Result<bool> {
        let queued: Vec<String> = std::mem::take(&mut *self.inbox.lock().unwrap());
        if queued.is_empty() {
            return Ok(false);
        }
        for typed in &queued {
            let (text, ledger_text) = self.person_text(typed);
            self.ledger.append(Entry::User { text: ledger_text })?;
            self.push_user_text(&text);
        }
        self.save()?;
        self.emit(Event::Delivered(queued));
        Ok(true)
    }

    pub async fn submit(&mut self, typed: &str, cancel: &CancellationToken) -> Result<(Status, String)> {
        self.submit_with(typed, &[], cancel).await
    }

    /// A message with things attached for the model only (the output of a command the person ran, an image): the
    /// ledger records what was typed, never what is attached.
    pub async fn submit_with(&mut self, typed: &str, attached: &[Attachment], cancel: &CancellationToken) -> Result<(Status, String)> {
        let (text, ledger_text) = self.person_text(typed);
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
        }
        if !dialect.has_user_message(&self.messages) {
            let ctx = self.context_block();
            self.push_user_text(&ctx);
        }
        for n in std::mem::take(&mut self.notes) {
            self.push_user_text(&n);
        }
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
        self.push_user_text(text);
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
            };
            let handle = self.snapshots.clone().ok().map(|s| tokio::task::spawn_blocking(move || s.take()));
            self.pending_snap = Some((handle, record));
        }
        self.ledger.append(if self.delegated { Entry::Delegated { text: typed.to_string() } } else { Entry::User { text: ledger_text } })?;
        self.save()?;
        let (status, reply) = self.work(cancel).await?;
        self.finish_snapshot().await;
        self.save()?;
        self.emit(Event::TurnEnd { status, reply: reply.clone() });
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
            self.last_ctx = Some((resp.usage.context() + resp.usage.output_tokens, self.messages.len()));
            if resp.calls.is_empty() {
                if resp.stop == Stop::MaxTokens {
                    self.push_user_text("[harness] your reply was cut off by the output limit.");
                    self.save()?;
                    continue;
                }
                self.save()?;
                // Messages queued while it wrote this reply: the turn goes on with them.
                if !self.delegated && self.deliver_queued()? {
                    continue;
                }
                return Ok((Status::Done, resp.text));
            }
            self.save()?;
            let mut results = Vec::new();
            for (k, call) in resp.calls.iter().enumerate() {
                if cancel.is_cancelled() {
                    results.push(ToolResult { id: call.id.clone(), output: "[interrupted by the person]".into(), is_error: true });
                    continue;
                }
                let (output, ok) = self.tool(call, k, cancel).await;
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
            if !cancel.is_cancelled() {
                self.deliver_queued()?;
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
                self.emit(Event::ToolDecision { id, ran: false, how: format!("pre_bash hook: {reason}") });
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
                self.emit(Event::ToolDecision { id, ran: false, how: reason.clone() });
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
                self.emit(Event::ToolDecision { id, ran: true, how: how.clone() });
                let paths = Paths {
                    workdir: self.workdir.clone(),
                    context_dir: self.session.context_dir(),
                    state_dir: self.session.state_dir(),
                    prima_home: self.home.clone(),
                };
                let out = self.session.outputs_dir().join(format!("{:04}-{k}.txt", self.meter.totals.turn));
                let secret_envs: Vec<String> =
                    self.cfg.api_key_env.iter().cloned().chain(self.cfg.shell_environment_policy.exclude.iter().cloned()).collect();
                let subagents = self.subagents();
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
                    broker: subagents.as_ref().map(|s| s as &dyn crate::broker::Broker),
                };
                let outcome = bash::run(run, cancel).await;
                if let Some(s) = &subagents {
                    let spent = *s.spent.lock().unwrap();
                    if spent > 0.0 {
                        self.meter.record_subagents(spent);
                    }
                    self.gate.add_blocks(*s.blocks.lock().unwrap());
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
    }

    /// Put the files back as they were before the person's last message; each further call goes one message
    /// further back. The model is told at the next message.
    pub async fn undo(&mut self) -> Result<String> {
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
                let intact = r.messages <= self.messages.len()
                    && serde_json::to_vec(&self.messages[..r.messages]).is_ok_and(|b| transcript::sha(&b) == r.prefix);
                (r.full.clone(), intact && !r.full.is_empty())
            })
            .collect()
    }

    /// Go back to before the person's message *index* (from [`rewind_points`]): the conversation from there on is
    /// dropped, the files are put back as they were then, and the message is returned to be edited and sent again.
    /// The ledger keeps everything, and records that the person withdrew what they said from there on.
    pub async fn rewind(&mut self, index: usize) -> Result<String> {
        self.finish_snapshot().await;
        let records = crate::snapshot::records(&self.session.state_dir());
        let Some(r) = records.get(index).cloned() else { anyhow::bail!("no such message") };
        let intact = r.messages <= self.messages.len()
            && transcript::sha(&serde_json::to_vec(&self.messages[..r.messages])?) == r.prefix;
        if !intact || r.full.is_empty() {
            anyhow::bail!("the conversation before that message has changed since (an edit or a compaction), so it cannot be rewound there; /undo still puts the files back");
        }
        let mut restored = String::new();
        if let (Ok(snaps), false) = (self.snapshots.clone(), r.tree.is_empty()) {
            let tree = r.tree.clone();
            let (_, changed, removed) = tokio::task::spawn_blocking(move || snaps.restore(&tree)).await??;
            restored = format!("; files: {changed} restored, {removed} removed");
        }
        self.messages.truncate(r.messages);
        self.last_ctx = None;
        self.undo_steps = 0;
        self.redo.clear();
        self.notes.clear();
        crate::snapshot::truncate_records(&self.session.state_dir(), index)?;
        self.ledger.append(Entry::User {
            text: format!("[the person rewound the conversation to before their message \"{}\"; everything they said from that message on is withdrawn]", r.text),
        })?;
        self.save()?;
        self.emit(Event::Notice(format!("rewound to before \"{}\"{restored}", r.text)));
        Ok(r.full)
    }

    /// Take back the last `/undo`: the files as they were just before it.
    pub async fn redo(&mut self) -> Result<String> {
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

impl<M: Model, R: Reviewer> Agent<M, R> {
    /// What answers a command's `prima -p` while it runs: `None` when this program cannot be found again.
    fn subagents(&self) -> Option<Subagents> {
        let exe = std::env::current_exe().ok()?;
        let mode = self.gate.mode;
        let (child_mode, refuse) = match mode {
            crate::config::Mode::Yolo => ("yolo", None),
            crate::config::Mode::Ask => ("auto", Some("the parent session is in ask mode and a subagent has nobody to ask; report back what needs running outside the sandbox".to_string())),
            crate::config::Mode::Auto if self.gate.counters.paused => ("auto", Some("auto mode is paused in the parent session; report back what needs running outside the sandbox".to_string())),
            crate::config::Mode::Auto => ("auto", self.gate.refuse_escalation.clone()),
        };
        Some(Subagents {
            exe,
            workdir: self.workdir.canonicalize().unwrap_or_else(|_| self.workdir.clone()),
            mode: child_mode,
            refuse_escalation: refuse,
            depth: self.depth(),
            home: self.home.clone(),
            provider: self.provider.clone(),
            model: self.model_name.clone(),
            budget: self.cfg.max_cost_usd.map(|m| (m - self.meter.totals.cost_usd).max(0.0)),
            deny: self.gate.deny.clone(),
            counters: self.gate.counters.clone(),
            ledger: self.ledger.clone(),
            events: self.events.clone(),
            spent: Default::default(),
            blocks: Default::default(),
        })
    }
}

/// Starts a subagent for a command that runs `prima -p TASK`: a separate prima, outside the sandbox (it needs the
/// API key and the network), in the same mode with the same rules, in this session's working directory or below.
/// Its own commands go through its own sandbox and gate. What it spends is added to this session's meter.
pub struct Subagents {
    exe: PathBuf,
    workdir: PathBuf,
    mode: &'static str,
    refuse_escalation: Option<String>,
    depth: u32,
    home: PathBuf,
    provider: String,
    model: String,
    budget: Option<f64>,
    deny: Vec<String>,
    counters: Counters,
    ledger: Ledger,
    events: EventFn,
    pub spent: std::sync::Mutex<f64>,
    /// Classifier blocks the subagents met, for this session's counters.
    pub blocks: std::sync::Mutex<u32>,
}

/// Most subagents one `prima -p A -p B …` starts at once.
pub const MAX_PARALLEL: usize = 8;

#[async_trait::async_trait]
impl crate::broker::Broker for Subagents {
    async fn handle(&self, req: Value) -> Value {
        match req["op"].as_str() {
            Some("subagent") => self.one(&req, 1).await,
            // Several at once: each is its own request, judged and labelled as if alone, with an equal share of
            // what is left of the budget.
            Some("subagents") => {
                let tasks: Vec<&str> = req["tasks"].as_array().map(|t| t.iter().filter_map(Value::as_str).collect()).unwrap_or_default();
                if tasks.is_empty() || tasks.len() > MAX_PARALLEL {
                    return json!({"status": "error", "reply": format!("give 1 to {MAX_PARALLEL} tasks")});
                }
                let reqs: Vec<Value> = tasks.iter().map(|t| json!({"task": t, "cwd": req["cwd"], "agent": req["agent"]})).collect();
                let results = futures_util::future::join_all(reqs.iter().map(|r| self.one(r, reqs.len()))).await;
                let all_done = results.iter().all(|r| r["status"] == "done");
                json!({"status": if all_done { "done" } else { "partial" }, "reply": "", "results": results})
            }
            _ => json!({"status": "error", "reply": format!("prima does not know the request {}", req["op"])}),
        }
    }
}

impl Subagents {
    /// One subagent, given *share* of what is left of the budget (`1/share`).
    async fn one(&self, req: &Value, share: usize) -> Value {
        let no = |status: &str, why: String| json!({"status": status, "reply": why});
        let Some(task) = req["task"].as_str().filter(|t| !t.trim().is_empty()) else {
            return no("error", "a subagent needs a task".into());
        };
        if self.depth >= MAX_DEPTH {
            return no("refused", format!("subagents nest at most {MAX_DEPTH} deep; do this task here"));
        }
        // A subagent's sandbox lets it write its working directory, so it may not start above this one.
        let cwd = match req["cwd"].as_str().map(PathBuf::from).unwrap_or_else(|| self.workdir.clone()).canonicalize() {
            Ok(c) if c.starts_with(&self.workdir) => c,
            _ => return no("refused", format!("a subagent works in {} or below it", self.workdir.display())),
        };
        // A named agent: the person's definition, which may only narrow what the subagent gets.
        let def = match req["agent"].as_str().filter(|n| !n.is_empty()) {
            None => None,
            Some(name) => match crate::skills::agent(&self.home, name) {
                Some(d) => Some(d),
                None => {
                    let known: Vec<String> = crate::skills::agents(&self.home).into_iter().map(|a| a.name).collect();
                    return no("error", format!("there is no agent `{name}`; defined: {}", if known.is_empty() { "none".into() } else { known.join(", ") }));
                }
            },
        };
        let agent_arg = def.as_ref().map(|d| format!("--agent {} ", d.name)).unwrap_or_default();
        let quoted = serde_json::to_string(&task.chars().take(2000).collect::<String>()).unwrap_or_default();
        let label = format!("prima {agent_arg}-p {quoted}");
        // A rule written for subagents in general (`prima -p *`) holds for named ones too.
        let plain = format!("prima -p {quoted}");
        if let Some(p) = self.deny.iter().find(|p| crate::gate::wildcard(p, &label) || crate::gate::wildcard(p, &plain)) {
            let _ = self.ledger.append(Entry::Command { command: label, escalate: false, decision: "refused".into(), reason: Some(format!("deny rule `{p}`")) });
            return no("refused", format!("blocked by the deny rule `{p}`"));
        }
        // What is left of the budget after the subagents this command already started.
        let budget = self.budget.map(|b| (b - *self.spent.lock().unwrap()).max(0.0) / share as f64);
        let budget = match (budget, def.as_ref().and_then(|d| d.max_cost_usd)) {
            (Some(b), Some(m)) => Some(b.min(m)),
            (b, m) => b.or(m),
        };
        if budget.is_some_and(|b| b <= 0.0) {
            return no("refused", "the budget for a subagent is spent (max_cost_usd of the session or the agent definition)".into());
        }
        // Blocks so far in this command count too, so a second subagent starts where the first left off.
        let mut counters = self.counters.clone();
        let earlier = *self.blocks.lock().unwrap();
        counters.in_a_row += earlier;
        counters.in_all += earlier;
        let _ = self.ledger.append(Entry::Command { command: label, escalate: false, decision: "subagent".into(), reason: None });
        let first: String = task.lines().next().unwrap_or_default().chars().take(100).collect();
        (self.events)(Event::Notice(format!("subagent started: {first}")));

        let mut cmd = tokio::process::Command::new(&self.exe);
        // A definition's model brings its own provider, or lets the model name choose one.
        // Another provider without a model: that provider's default.
        let (provider, model) = match def.as_ref().map(|d| (d.provider.clone(), d.model.clone())) {
            Some((p, Some(m))) => (p, Some(m)),
            Some((Some(p), None)) => (Some(p), None),
            _ => (Some(self.provider.clone()), Some(self.model.clone())),
        };
        // `escalate: false` means the sandbox, even under a yolo parent: auto mode, with every escalation refused.
        let mode = if def.as_ref().is_some_and(|d| !d.escalate) && self.mode == "yolo" { "auto" } else { self.mode };
        cmd.args(["-p", task, "--json", "--mode", mode]);
        if let Some(m) = &model {
            cmd.arg("--model").arg(m);
        }
        if let Some(p) = &provider {
            cmd.arg("--provider").arg(p);
        }
        if let Some(d) = &def {
            cmd.arg("--agent").arg(&d.name);
        }
        let depth = if def.as_ref().is_some_and(|d| !d.subagents) { MAX_DEPTH } else { self.depth + 1 };
        cmd.current_dir(&cwd)
            .env("PRIMA_DEPTH", depth.to_string())
            .env("PRIMA_PARENT_LEDGER", self.ledger.path())
            .env_remove("PRIMA_BROKER")
            .env_remove("PRIMA_SANDBOXED")
            .env_remove("PRIMA_SESSION")
            .env_remove("PRIMA_SUBAGENT_NO_ESCALATE")
            .env_remove("PRIMA_PARENT_COUNTERS")
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped());
        if let Some(b) = budget {
            cmd.arg("--max-cost").arg(format!("{b:.4}"));
        }
        cmd.env("PRIMA_PARENT_COUNTERS", serde_json::to_string(&counters).unwrap_or_default());
        let refuse = self.refuse_escalation.clone().or_else(|| {
            def.as_ref().filter(|d| !d.escalate).map(|d| format!("the agent definition `{}` keeps this agent in the sandbox; report back what needs running outside it", d.name))
        });
        if let Some(r) = &refuse {
            cmd.env("PRIMA_SUBAGENT_NO_ESCALATE", r);
        }
        let mut guard = match cmd.spawn() {
            Ok(c) => StopOnDrop(Some(c)),
            Err(e) => return no("error", format!("could not start a subagent ({e})")),
        };
        let child = guard.0.as_mut().unwrap();
        let stdout = child.stdout.take().unwrap();
        let mut stderr = child.stderr.take().unwrap();
        let err_tail = tokio::spawn(async move {
            let mut s = String::new();
            let _ = tokio::io::AsyncReadExt::read_to_string(&mut stderr, &mut s).await;
            s
        });
        let mut lines = tokio::io::AsyncBufReadExt::lines(tokio::io::BufReader::new(stdout));
        let mut result: Option<Value> = None;
        while let Ok(Some(line)) = lines.next_line().await {
            let Ok(v) = serde_json::from_str::<Value>(&line) else { continue };
            match v["type"].as_str() {
                Some("tool_start") => {
                    let c: String = v["command"].as_str().unwrap_or_default().lines().next().unwrap_or_default().chars().take(120).collect();
                    (self.events)(Event::Notice(format!("  subagent $ {c}")));
                }
                Some("result") => result = Some(v),
                _ => {}
            }
        }
        if let Some(mut c) = guard.0.take() {
            let _ = c.wait().await;
        }
        let Some(r) = result else {
            let tail: String = err_tail.await.unwrap_or_default().chars().rev().take(1500).collect::<Vec<_>>().into_iter().rev().collect();
            return no("error", format!("the subagent ended without a result: {}", tail.trim()));
        };
        let cost = r["cost_usd"].as_f64().unwrap_or(0.0);
        *self.spent.lock().unwrap() += cost;
        *self.blocks.lock().unwrap() += r["blocks"].as_u64().unwrap_or(0) as u32;
        let status = r["status"].as_str().unwrap_or("error").to_string();
        (self.events)(Event::Notice(format!("subagent finished ({status}, ${cost:.2}): {first}")));
        json!({"status": status, "reply": r["reply"], "cost_usd": cost, "session": r["session"]})
    }
}

/// A subagent left running when its command ends (timeout, interrupt) is interrupted like a person would: SIGINT,
/// which makes it stop its own command, then a kill if it has not gone within five seconds. A plain kill would
/// leave its command, which runs in a process group of its own, behind.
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

pub fn bash_tool() -> ToolSpec {
    ToolSpec {
        name: "bash".into(),
        description: "Run a bash command (bash -lc) in the working directory and return its combined stdout and stderr with the exit code. The process group is killed after timeout_s seconds (default 120). For a job that should keep running, start it detached and log to a file (nohup CMD > LOG 2>&1 &), then read LOG later.".into(),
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
