//! `prima -p TASK`: activity on stderr (or JSON events on stdout with --json), the final reply on stdout.

use std::io::Write;
use std::path::PathBuf;
use std::sync::Arc;

use anyhow::Result;
use prima_core::agent::{Event, Status};
use prima_core::config::Config;
use prima_core::provider::Spec;
use prima_core::gate::Nobody;
use prima_core::session::Session;
use tokio_util::sync::CancellationToken;

pub fn describe(e: &Event) -> Option<String> {
    Some(match e {
        Event::ToolStart { command, escalate, .. } => {
            format!("$ {}{}", if *escalate { "[escalate] " } else { "" }, first_line(command))
        }
        Event::ToolDecision { ran: false, how, .. } => format!("  refused: {how}"),
        Event::ToolDecision { ran: true, how, .. } if how != "sandboxed" => format!("  {how}"),
        Event::ToolEnd { result, .. } => format!("  {}", result.lines().last().unwrap_or_default()),
        Event::Meter(m) => m.trim_start_matches("[harness] ").to_string(),
        Event::Notice(n) => format!("note: {n}"),
        Event::Retry { wait_s, reason } => format!("retrying in {wait_s:.0}s: {reason}"),
        _ => return None,
    })
}

fn first_line(s: &str) -> String {
    let mut l = s.lines().next().unwrap_or_default().to_string();
    if s.lines().count() > 1 {
        l.push_str(" …");
    }
    l
}

#[allow(clippy::too_many_arguments)]
pub async fn run(
    cfg: Config,
    spec: Spec,
    home: PathBuf,
    session: Session,
    cwd: PathBuf,
    key: String,
    task: String,
    json: bool,
    def: Option<prima_core::skills::AgentDef>,
) -> Result<()> {
    let id = session.id.clone();
    let events: prima_core::agent::EventFn = Arc::new(move |e: Event| {
        if json {
            let mut out = std::io::stdout().lock();
            let _ = writeln!(out, "{}", serde_json::to_string(&e).unwrap_or_default());
        } else if let Some(line) = describe(&e) {
            eprintln!("{line}");
        }
    });
    let mut agent = crate::build_agent(cfg, &spec, home, session, cwd, &key, Arc::new(Nobody), events)?;
    // Started by another prima for a command's `prima -p`: a subagent.
    if let Some(parent) = std::env::var_os("PRIMA_PARENT_LEDGER") {
        let refuse = std::env::var("PRIMA_SUBAGENT_NO_ESCALATE").ok().filter(|r| !r.is_empty());
        let counters = std::env::var("PRIMA_PARENT_COUNTERS").ok().and_then(|c| serde_json::from_str(&c).ok());
        agent.make_subagent(std::path::Path::new(&parent), refuse, counters)?;
    }
    if let Some(d) = def {
        agent.apply_definition(d);
    }
    // Nobody will wake this run later: a turn waits for its subagents and goes on with their reports.
    agent.wait_for_subagents = true;
    let blocks_before = agent.counters().in_all;
    if !json {
        eprintln!("session {id} · {} · {} · mode {}", spec.name, agent.model_name, agent.mode());
    }
    let cancel = CancellationToken::new();
    let c2 = cancel.clone();
    tokio::spawn(async move {
        if tokio::signal::ctrl_c().await.is_ok() {
            c2.cancel();
        }
    });
    let (status, reply) = agent.submit(&task, &cancel).await?;
    if json {
        let t = &agent.meter.totals;
        let result = serde_json::json!({
            "type": "result", "status": status, "reply": reply, "session": id, "model": agent.model_name,
            "cost_usd": t.cost_usd, "cost_known": t.cost_known,
            "blocks": agent.counters().in_all.saturating_sub(blocks_before),
            "usage": {"input_tokens": t.input_tokens, "cached_tokens": t.cached_tokens, "output_tokens": t.output_tokens},
        });
        println!("{result}");
    } else {
        println!("{reply}");
    }
    match status {
        Status::Done => Ok(()),
        Status::Interrupted => std::process::exit(130),
        other => {
            eprintln!("stopped: {other:?}");
            std::process::exit(1)
        }
    }
}
