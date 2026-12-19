mod acp;
mod acp2;
mod headless;
mod web;
mod mcp_cli;
mod settings;
mod tui;

use std::io::{IsTerminal, Read};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::{Context, Result, bail};
use clap::{Parser, Subcommand};
use prima_core::agent::{Agent, EventFn};
use prima_core::api::Model;
use prima_core::provider::{self, Spec};
use prima_core::classifier::Classifier;
use prima_core::config::{self, Config, Mode};
use prima_core::gate::Approver;
use prima_core::ledger::Ledger;
use prima_core::session::Session;

pub type RealAgent = Agent<Box<dyn Model>, Classifier<Box<dyn Model>>>;

#[derive(Parser)]
#[command(name = "prima", version, about = "An agent harness that leaves the decisions to the model, inside a sandbox")]
struct Cli {
    /// Work on one task without the interface; the reply goes to stdout (`-` reads the task from stdin). Inside a
    /// command prima runs, `-p A -p B` starts subagents in parallel.
    #[arg(short = 'p', long = "print", value_name = "TASK", action = clap::ArgAction::Append)]
    print: Vec<String>,
    /// With -p: one JSON event per line on stdout.
    #[arg(long, requires = "print")]
    json: bool,
    /// With -p: run as the agent defined in $PRIMA_HOME/agents/NAME.md (`prima --agent NAME -p TASK`).
    #[arg(long, requires = "print", value_name = "NAME")]
    agent: Option<String>,
    /// Continue the most recent session in this directory.
    #[arg(short = 'c', long = "continue")]
    cont: bool,
    /// Continue a given session.
    #[arg(long, value_name = "ID")]
    resume: Option<String>,
    /// With -c or --resume: go on in a copy of that session, which stays as it was.
    #[arg(long)]
    fork: bool,
    /// auto (default): sandbox + classifier review; ask: sandbox + ask you; yolo: no sandbox, no review.
    #[arg(long, value_enum, global = true)]
    mode: Option<ModeArg>,
    /// anthropic, openai, gemini or openai-chat (default: from --model, else the settings, else anthropic).
    #[arg(long, global = true)]
    provider: Option<String>,
    #[arg(long, global = true)]
    model: Option<String>,
    /// Stop before the next request once this many USD have been spent in the session (prima's own estimate).
    #[arg(long, value_name = "USD", global = true)]
    max_cost: Option<f64>,
    #[command(subcommand)]
    command: Option<Command>,
}

#[derive(Clone, Copy, clap::ValueEnum)]
enum ModeArg {
    Auto,
    Ask,
    Yolo,
}

#[derive(Subcommand)]
enum AgentCommand {
    /// Start a subagent on TASK; it works in the background and reports when it is done. Prints its id.
    Start {
        task: String,
        /// Run as the agent defined in $PRIMA_HOME/agents/NAME.md.
        #[arg(long, value_name = "NAME")]
        agent: Option<String>,
    },
    /// Give a subagent more to do: at its next step if it is working, else as a new turn (waking it).
    Send { id: String, text: String },
    /// Stop a subagent's turn; it waits, keeping its conversation.
    Pause { id: String },
    /// Let a paused subagent go on (with TEXT as its next instruction, if given).
    Resume { id: String, text: Option<String> },
    /// End a subagent and any command it runs.
    Stop { id: String },
    /// The subagents of this session, with what each is doing.
    List,
    /// Wait until the given subagents (all, if none) are not working, and print their replies.
    Wait {
        ids: Vec<String>,
        #[arg(long, value_name = "SECONDS")]
        timeout: Option<u64>,
    },
}

#[derive(Subcommand)]
enum Command {
    /// Save an API key (read from stdin) to $PRIMA_HOME/auth.json.
    Login {
        /// anthropic (default), openai, gemini or openai-chat
        #[arg(default_value = "anthropic")]
        provider: String,
    },
    /// Show where settings and sessions are, and the settings in effect.
    Config,
    /// The skills (yours and the repository's) and named agents a session in this directory can use.
    Skills,
    /// Speak the Agent Client Protocol on stdin/stdout, for editors (Zed and others) to run prima as their agent.
    Acp,
    /// Subagents that work in the background (from a command prima runs): start, send, pause, resume, stop, list,
    /// wait.
    Agent {
        #[command(subcommand)]
        action: AgentCommand,
    },
    /// prima in a browser, served on 127.0.0.1 with a private address.
    Web {
        /// The port (default: any free one).
        #[arg(long, default_value_t = 0)]
        port: u16,
        /// Open the page in the default browser.
        #[arg(long)]
        open: bool,
    },
    /// MCP servers: list them, add, remove; `tools` and `call` reach one from a command.
    Mcp {
        #[command(subcommand)]
        action: Option<mcp_cli::McpCommand>,
    },
    /// What each request to the model sent and got back: a session's (this folder's latest unless named) requests,
    /// one exactly (`--request N`), or a check that every one rebuilds as sent (`--verify`).
    Trace {
        id: Option<String>,
        #[arg(long)]
        request: Option<u64>,
        /// Write the request there instead of printing it.
        #[arg(short, long)]
        output: Option<PathBuf>,
        #[arg(long)]
        verify: bool,
    },
    /// From a command prima runs: put a question to the person and print their answer (the command waits for it).
    Ask {
        /// The question.
        question: Vec<String>,
    },
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    if args.get(1).map(String::as_str) == Some(prima_core::sandbox::INIT_ARG) {
        prima_core::sandbox::init_main(&args[2..]);
    }
    if let Ok(exe) = std::env::current_exe() {
        prima_core::sandbox::set_init(exe);
    }
    let mut cli = Cli::parse();
    let home = config::home();
    // `-p -`: the task is read from stdin, once, before anything else may want it.
    if cli.print.iter().filter(|t| *t == "-").count() > 1 {
        bail!("only one task can come from stdin");
    }
    if let Some(t) = cli.print.iter_mut().find(|t| *t == "-") {
        let mut s = String::new();
        std::io::stdin().read_to_string(&mut s)?;
        *t = s;
    }
    // `prima -p` inside a command prima runs: the command has no key and (in the sandbox) no network, so the prima
    // running it starts the subagent and passes back its reply.
    if !cli.print.is_empty()
        && cli.command.is_none()
        && !cli.cont
        && cli.resume.is_none()
    {
        let cwd = std::env::current_dir()?;
        if std::env::var_os("PRIMA_BROKER").is_some() {
            return subagent_client(&cli.print, cli.agent.as_deref(), &cwd);
        }
    }
    if cli.print.len() > 1 {
        bail!("several -p tasks run in parallel only inside a command prima runs (as subagents)");
    }
    match cli.command {
        Some(Command::Login { provider }) => return login(&home, &provider),
        Some(Command::Trace { id, request, output, verify }) => {
            let session = match id {
                Some(id) => Session::open(&home, &id)?,
                None => Session::latest_for(&home, &std::env::current_dir()?)?.context("no session in this folder yet (name one: prima trace ID)")?,
            };
            let r = prima_core::calltrace::Reader::open(&prima_core::calltrace::dir(&session.state_dir()));
            if r.requests.is_empty() {
                bail!("{} has no call trace (sessions keep one from this version on)", session.id);
            }
            if let Some(n) = request {
                let body = r.body(n).with_context(|| format!("no request {n}; this session has 1 to {}", r.requests.len()))?;
                let text = serde_json::to_string_pretty(&body)? + "\n";
                match output {
                    Some(p) => {
                        std::fs::write(&p, text)?;
                        println!("request {n} written to {}{}", p.display(), if r.check(n) { "" } else { " (it does NOT match what was sent)" });
                    }
                    None => print!("{text}"),
                }
                return Ok(());
            }
            if verify {
                let bad: Vec<String> = r.requests.iter().filter_map(|q| q["n"].as_u64()).filter(|n| !r.check(*n)).map(|n| n.to_string()).collect();
                println!("{} of {} requests rebuild exactly as sent{}", r.requests.len() - bad.len(), r.requests.len(),
                    if bad.is_empty() { String::new() } else { format!("; these do not: {}", bad.join(", ")) });
                if !bad.is_empty() {
                    std::process::exit(1);
                }
                return Ok(());
            }
            println!("{} · {} requests · {} context edits", session.id, r.requests.len(), r.edits.len());
            println!("{}", r.summary());
            println!("prima trace {} --request N prints one exactly as sent; --verify checks them all", session.id);
            return Ok(());
        }
        Some(Command::Ask { question }) => {
            let question = question.join(" ");
            let Some(answer) = prima_core::broker::request(&serde_json::json!({"op": "ask", "question": question})) else {
                bail!("`prima ask` works inside a command a prima session runs");
            };
            let a = answer.context("asking prima")?;
            let reply = a["reply"].as_str().unwrap_or_default();
            if a["status"] == "done" {
                println!("{reply}");
                return Ok(());
            }
            eprintln!("prima ask: {reply}");
            std::process::exit(1);
        }
        Some(Command::Agent { action }) => {
            let cwd = std::env::current_dir()?;
            let mut req = serde_json::json!({"op": "agent", "cwd": cwd});
            match action {
                AgentCommand::Start { task, agent } => {
                    req["action"] = "start".into();
                    req["text"] = task.into();
                    req["agent"] = serde_json::json!(agent);
                }
                AgentCommand::Send { id, text } => {
                    req["action"] = "send".into();
                    req["id"] = id.into();
                    req["text"] = text.into();
                }
                AgentCommand::Pause { id } => {
                    req["action"] = "pause".into();
                    req["id"] = id.into();
                }
                AgentCommand::Resume { id, text } => {
                    req["action"] = "resume".into();
                    req["id"] = id.into();
                    req["text"] = text.unwrap_or_default().into();
                }
                AgentCommand::Stop { id } => {
                    req["action"] = "stop".into();
                    req["id"] = id.into();
                }
                AgentCommand::List => req["action"] = "list".into(),
                AgentCommand::Wait { ids, timeout } => {
                    req["action"] = "wait".into();
                    req["ids"] = serde_json::json!(ids);
                    req["timeout_s"] = serde_json::json!(timeout);
                }
            }
            let Some(answer) = prima_core::broker::request(&req) else {
                bail!("`prima agent` works inside a command a prima session runs");
            };
            let a = answer.context("asking prima")?;
            let reply = a["reply"].as_str().unwrap_or_default();
            if a["status"] == "done" {
                println!("{reply}");
                return Ok(());
            }
            eprintln!("prima agent: {reply}");
            std::process::exit(1);
        }
        Some(Command::Web { port, open }) => {
            let mode = cli.mode.map(|m| match m {
                ModeArg::Auto => Mode::Auto,
                ModeArg::Ask => Mode::Ask,
                ModeArg::Yolo => Mode::Yolo,
            });
            let cfg = acp::settings(&home, mode, cli.max_cost)?;
            let rt = tokio::runtime::Runtime::new()?;
            return rt.block_on(web::run(cfg, cli.provider, cli.model, home, port, open));
        }
        Some(Command::Acp) => {
            let mode = cli.mode.map(|m| match m {
                ModeArg::Auto => Mode::Auto,
                ModeArg::Ask => Mode::Ask,
                ModeArg::Yolo => Mode::Yolo,
            });
            let cfg = acp::settings(&home, mode, cli.max_cost)?;
            let rt = tokio::runtime::Runtime::new()?;
            return rt.block_on(acp::run(cfg, cli.provider, cli.model, home));
        }
        Some(Command::Mcp { action }) => {
            if let Err(e) = mcp_cli::run(&home, action) {
                eprintln!("prima mcp: {e:#}");
                std::process::exit(1);
            }
            return Ok(());
        }
        Some(Command::Skills) => {
            let cwd = std::env::current_dir()?;
            let skills = prima_core::skills::skills(&home, &cwd);
            let agents = prima_core::skills::agents(&home);
            if skills.is_empty() && agents.is_empty() {
                println!("none. A skill is a directory with a SKILL.md, in {} (yours) or .agents/skills/ or .prima/skills/ of", home.join("skills").display());
                println!("the repository; Markdown files in {} are your skills too; an agent is a file in {}.", home.join("commands").display(), home.join("agents").display());
            }
            for s in skills {
                let whose = if s.own { "yours" } else { "repository's" };
                let mut flags = vec![whose];
                if !s.model_invocation {
                    flags.push("only by /name");
                }
                if !s.user_invocable {
                    flags.push("not in the / list");
                }
                println!("skill /{:20} {} ({})\n        {}", s.name, s.description, flags.join(", "), s.path.display());
            }
            for a in agents {
                println!("agent   {:21} {}\n        {}", a.name, a.description, a.path.display());
            }
            return Ok(());
        }
        Some(Command::Config) => {
            let cfg = Config::load(&home)?;
            println!("settings: {}", Config::path(&home).display());
            println!("sessions: {}", Session::sessions_dir(&home).display());
            let sandbox = match prima_core::sandbox::kind() {
                Some(prima_core::sandbox::Kind::Seatbelt) => "seatbelt (sandbox-exec)",
                Some(prima_core::sandbox::Kind::Bubblewrap) => "bubblewrap (bwrap)",
                None => "none (only --mode yolo runs)",
            };
            println!("sandbox:  {sandbox}");
            match provider::resolve(&cfg) {
                Ok(s) => println!("provider: {} · model {} · classifier {} · {}", s.name, s.model, s.classifier_model, s.api_base),
                Err(e) => println!("provider: {e}"),
            }
            println!("\n{}", toml::to_string_pretty(&cfg).unwrap_or_default());
            return Ok(());
        }
        None => {}
    }
    let mut cfg = Config::load(&home)?;
    if let Some(m) = cli.mode {
        cfg.mode = match m {
            ModeArg::Auto => Mode::Auto,
            ModeArg::Ask => Mode::Ask,
            ModeArg::Yolo => Mode::Yolo,
        };
    }
    if let Some(c) = cli.max_cost {
        cfg.max_cost_usd = Some(c);
    }
    let def = match &cli.agent {
        None => None,
        Some(name) => Some(prima_core::skills::agent(&home, name).with_context(|| {
            format!("there is no agent `{name}`: define it in {}", home.join("agents").join(format!("{name}.md")).display())
        })?),
    };
    // `escalate: false` keeps the agent in the sandbox, even when asked for yolo.
    if def.as_ref().is_some_and(|d| !d.escalate) && cfg.mode == Mode::Yolo {
        eprintln!("prima: the agent `{}` stays in the sandbox (escalate: false), so it runs in auto mode", def.as_ref().unwrap().name);
        cfg.mode = Mode::Auto;
    }
    // A definition's budget only lowers the one given; its model is used unless one was given.
    if let Some(m) = def.as_ref().and_then(|d| d.max_cost_usd) {
        cfg.max_cost_usd = Some(cfg.max_cost_usd.map_or(m, |c| c.min(m)));
    }
    if cli.model.is_none()
        && let Some(d) = &def
    {
        cli.model = d.model.clone();
        if cli.provider.is_none() {
            cli.provider = d.provider.clone();
        }
    }
    if cfg.mode != Mode::Yolo && !prima_core::sandbox::available() {
        bail!(
            "no sandbox is available on this system (prima uses Seatbelt on macOS and bubblewrap on Linux, which needs \
             unprivileged user namespaces); install bwrap, or run with --mode yolo to go without one"
        );
    }
    let cwd = std::env::current_dir()?.canonicalize()?;
    let session = if let Some(id) = &cli.resume {
        Session::open(&home, id)?
    } else if cli.cont {
        Session::latest_for(&home, &cwd)?.context("no earlier session in this directory")?
    } else {
        if cli.fork {
            bail!("--fork goes with -c or --resume ID");
        }
        Session::create(&home)?
    };
    let session = if cli.fork { session.fork(&home)? } else { session };
    let base = cfg.clone();
    let (cfg, spec, key) = prepare(cfg, cli.provider.as_deref(), cli.model.as_deref(), &home, &session)?;
    let rt = tokio::runtime::Runtime::new()?;
    rt.block_on(async move {
        if let Some(task) = cli.print.into_iter().next() {
            headless::run(cfg, spec, home, session, cwd, key, task, cli.json, def).await
        } else {
            if !std::io::stdout().is_terminal() {
                bail!("the interface needs a terminal; use -p for a headless run");
            }
            tui::run(base, cfg, spec, home, session, cwd, key).await
        }
    })
}

/// The settings, provider and key a session runs with: a continued session stays with the provider its transcript
/// was written for, unless told otherwise; a cost cap needs prices for the models that spend.
pub fn prepare(cfg: Config, provider_arg: Option<&str>, model: Option<&str>, home: &std::path::Path, session: &Session) -> Result<(Config, Spec, String)> {
    let cfg = provider::choose(cfg, provider_arg, model, session.provider().as_deref());
    let spec = provider::resolve(&cfg)?;
    if cfg.max_cost_usd.is_some() && prima_core::meter::price(&spec.model).is_none() {
        bail!("prima has no price for {}, so it cannot keep to max_cost_usd; drop the cap or use a model it knows", spec.model);
    }
    if let Some(m) = cfg.compaction.model.as_deref().filter(|_| cfg.max_cost_usd.is_some() && cfg.compaction.enabled)
        && prima_core::meter::price(m).is_none()
    {
        bail!("prima has no price for the compaction model {m}, so it cannot keep to max_cost_usd; drop the cap or use a model it knows");
    }
    let Some(key) = config::api_key(home, &spec.name, &spec.key_env) else {
        bail!("no API key for {}: set {} or run `prima login {}`", spec.name, spec.key_env, spec.name);
    };
    Ok((cfg, spec, key))
}

#[allow(clippy::too_many_arguments)]
pub fn build_agent(
    cfg: Config,
    spec: &Spec,
    home: PathBuf,
    session: Session,
    cwd: PathBuf,
    key: &str,
    approver: Arc<dyn Approver>,
    events: EventFn,
) -> Result<RealAgent> {
    let classifier = Classifier {
        model: provider::build(spec, key),
        model_name: spec.classifier_model.clone(),
        effort: cfg.classifier_effort.clone(),
        rules: cfg.auto_mode.clone(),
        user_instructions: std::fs::read_to_string(home.join("AGENTS.md")).ok(),
        ledger: Ledger::new(session.ledger_path()),
        timeout: Duration::from_secs(90),
        spent: Mutex::new(vec![]),
        fallbacks: cfg.fallbacks,
    };
    let model = provider::build(spec, key);
    Agent::new(cfg, home, session, cwd, model, classifier, approver, events)
}

/// `prima -p TASK …` inside a command prima runs: start each task as a subagent, then wait for them in short
/// requests (so that several `prima -p`, detached ones too, run at once), and print the replies.
fn subagent_client(tasks: &[String], agent: Option<&str>, cwd: &std::path::Path) -> Result<()> {
    let ask = |req: serde_json::Value| -> Result<serde_json::Value> {
        match prima_core::broker::request(&req) {
            None => bail!("this command has no channel to prima"),
            Some(Ok(v)) => Ok(v),
            Some(Err(e)) => bail!(
                "prima stopped answering ({e}): the command that started this ended, and nothing it left running holds the channel. \
                 For a subagent that outlives its command, use `prima agent start 'TASK'`; it reports when it is done"
            ),
        }
    };
    let mut ids: Vec<Option<String>> = Vec::new();
    let mut refused: Vec<Option<String>> = Vec::new();
    for t in tasks {
        let a = ask(serde_json::json!({"op": "agent", "action": "start", "via": "print", "text": t, "agent": agent, "cwd": cwd}))?;
        match a["id"].as_str() {
            Some(id) => {
                ids.push(Some(id.to_string()));
                refused.push(None);
            }
            None => {
                ids.push(None);
                refused.push(Some(a["reply"].as_str().unwrap_or("refused").to_string()));
            }
        }
    }
    let live: Vec<String> = ids.iter().flatten().cloned().collect();
    let results = loop {
        if live.is_empty() {
            break vec![];
        }
        let a = ask(serde_json::json!({"op": "agent", "action": "wait", "ids": live, "timeout_s": 2}))?;
        let results = a["results"].as_array().cloned().unwrap_or_default();
        if !results.iter().any(|r| r["status"] == "working" || r["status"] == "starting") {
            break results;
        }
    };
    let outcome = |i: usize| -> (String, String) {
        match (&ids[i], &refused[i]) {
            (_, Some(why)) => ("refused".into(), why.clone()),
            (Some(id), None) => {
                let r = results.iter().find(|r| r["id"] == id.as_str()).cloned().unwrap_or_default();
                let status = match r["status"].as_str() {
                    Some("idle") => "done".to_string(),
                    Some(s) => s.to_string(),
                    None => "error".into(),
                };
                (status, r["reply"].as_str().unwrap_or_default().to_string())
            }
            (None, None) => ("error".into(), String::new()),
        }
    };
    if tasks.len() == 1 {
        let (status, reply) = outcome(0);
        if status == "done" {
            println!("{reply}");
            return Ok(());
        }
        eprintln!("subagent {status}: {reply}");
        std::process::exit(1);
    }
    let mut all = true;
    for i in 0..tasks.len() {
        let (status, reply) = outcome(i);
        all &= status == "done";
        println!("=== subagent {} of {} ({status}) ===", i + 1, tasks.len());
        println!("{reply}\n");
    }
    std::process::exit(if all { 0 } else { 1 });
}

fn login(home: &std::path::Path, provider: &str) -> Result<()> {
    let where_ = match provider {
        "anthropic" => "console.anthropic.com",
        "openai" => "platform.openai.com",
        "gemini" => "aistudio.google.com",
        "openai-chat" => "your service",
        other => bail!("unknown provider {other:?}: anthropic, openai, gemini or openai-chat"),
    };
    if std::io::stdin().is_terminal() {
        eprintln!("Paste a {provider} API key (from {where_}) and press Enter:");
    }
    let mut key = String::new();
    std::io::stdin().read_line(&mut key)?;
    let key = key.trim();
    if key.is_empty() {
        bail!("no key given");
    }
    config::save_api_key(home, provider, key)?;
    eprintln!("saved to {} (mode 0600; commands cannot read it)", home.join("auth.json").display());
    Ok(())
}
