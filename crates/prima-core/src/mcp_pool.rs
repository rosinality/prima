//! MCP servers kept running for a session: a server marked `persistent` (and every server an ACP client supplies)
//! is started once and spoken to by later calls, so what it holds between calls (an open browser, a database
//! connection, a login) lasts. The connections live here, in prima's own process, and a command reaches them
//! through its broker channel (broker.rs): never by a socket a sandboxed command could open by itself.
//!
//! The sandbox still decides, as it does for a server started per call: a command inside the sandbox reaches a
//! server that runs inside it too (no network, no secrets), and only a command that ran outside it after review
//! (`escalate: true`) reaches one that runs as the person. Each is kept apart by the profile it was started under,
//! so a reviewed command's server is never handed to an unreviewed one. A `url` server is reached only from
//! outside the sandbox, as the network would be.
//!
//! A server idle for five minutes is stopped, and so is every server when the session ends. A server whose call
//! was cut short (the command was killed in the middle) is started afresh, and the next call says so.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use anyhow::{Result, anyhow, bail};
use serde_json::{Value, json};

use crate::config::SandboxConfig;
use crate::mcp::{self, Client, Launch, Server};
use crate::sandbox::{Paths, Profile};

pub const IDLE: Duration = Duration::from_secs(300);

/// Which side of the sandbox a server runs on.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Side {
    Contained,
    Person,
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
struct Key {
    name: String,
    /// The spec, as JSON: a changed spec is another server.
    spec: String,
    side: Side,
}

struct Live {
    client: Option<Client>,
    last: Instant,
    /// Set while a call is under way: still set when the next comes, the call was cut short, and the
    /// connection may be half-written.
    busy: bool,
}

impl Drop for Live {
    fn drop(&mut self) {
        // The server and whatever it started.
        if let Some(pid) = self.client.as_ref().and_then(Client::pid) {
            // SAFETY: killpg on a process group we created (process_group(0) at spawn).
            unsafe { libc::killpg(pid as i32, libc::SIGKILL) };
        }
    }
}

pub struct Pool {
    home: PathBuf,
    paths: Paths,
    sandbox: SandboxConfig,
    secret_envs: Vec<String>,
    servers: Mutex<HashMap<Key, Arc<tokio::sync::Mutex<Live>>>>,
    /// Servers started before, to say when one had to be started again.
    started: Mutex<HashSet<Key>>,
    /// Servers the ACP client supplied for this session: kept in memory only (their specs may hold secrets).
    supplied: Mutex<BTreeMap<String, Server>>,
    /// How the command calling now puts a server's question to the person (servers outlive commands).
    asker: Arc<Mutex<Option<mcp::Ask>>>,
}

impl Pool {
    pub fn new(home: PathBuf, paths: Paths, sandbox: SandboxConfig, secret_envs: Vec<String>) -> Arc<Self> {
        let pool = Arc::new(Self {
            home,
            paths,
            sandbox,
            secret_envs,
            servers: Default::default(),
            started: Default::default(),
            supplied: Default::default(),
            asker: Default::default(),
        });
        // Stop idle servers; ends with the pool.
        let weak = Arc::downgrade(&pool);
        if let Ok(rt) = tokio::runtime::Handle::try_current() {
            rt.spawn(async move {
                loop {
                    tokio::time::sleep(Duration::from_secs(30)).await;
                    let Some(pool) = weak.upgrade() else { return };
                    pool.stop_idle(IDLE);
                }
            });
        }
        pool
    }

    /// The client's servers for this session, replacing any earlier set (and the copies of them running).
    pub fn set_supplied(&self, servers: BTreeMap<String, Server>) {
        let servers: BTreeMap<String, Server> = servers.into_iter().map(|(k, s)| (k, Server { supplied: true, persistent: true, ..s })).collect();
        let old = std::mem::replace(&mut *self.supplied.lock().unwrap(), servers);
        self.servers.lock().unwrap().retain(|k, _| !old.contains_key(&k.name));
    }

    pub fn supplied_names(&self) -> Vec<String> {
        self.supplied.lock().unwrap().keys().cloned().collect()
    }

    fn stop_idle(&self, idle: Duration) {
        let mut servers = self.servers.lock().unwrap();
        servers.retain(|_, live| match live.try_lock() {
            Ok(l) => l.last.elapsed() < idle,
            Err(_) => true,
        });
    }

    /// Which server *name* is and whether this pool serves it: a client's, or the person's own marked persistent.
    /// `None` when the command should start it itself (the person's own, per call).
    fn resolve(&self, name: &str) -> Result<Option<Server>> {
        if let Some(s) = self.supplied.lock().unwrap().get(name) {
            return Ok(Some(s.clone()));
        }
        let own = mcp::load(&self.home)?;
        match own.get(name) {
            Some(s) if s.persistent => Ok(Some(s.clone())),
            Some(_) => Ok(None),
            None => {
                let mut known: Vec<String> = own.keys().cloned().collect();
                known.extend(self.supplied_names());
                if known.is_empty() {
                    bail!("no MCP server named {name}; none are set up (prima mcp add)")
                }
                bail!("no MCP server named {name}; there are: {}", known.join(", "))
            }
        }
    }

    /// How a stdio server starts on *side*: inside the sandbox through the same wrapper as a command, with the
    /// sandbox's environment (no secrets), in the server's own directory, never the command's.
    fn launch(&self, spec: &Server, side: Side) -> Result<Option<Launch>> {
        let command = spec.command.as_deref().ok_or_else(|| anyhow!("the server has neither a command nor a url"))?;
        if side == Side::Person {
            if !spec.supplied {
                // The person's own, as they set it up: started as a per-call server is.
                return Ok(None);
            }
            // A client's runs as the person, with what a command outside the sandbox gets (no prima keys), and
            // its own values as given.
            let mut env = crate::bash::child_env(Profile::Escalated, &self.secret_envs);
            for (k, v) in &spec.env {
                env.retain(|(n, _)| n != k);
                env.push((k.clone(), v.clone()));
            }
            let mut argv = vec![command.to_string()];
            argv.extend(spec.args.iter().cloned());
            let cwd = mcp::start_dir(spec, &self.home);
            let _ = std::fs::create_dir_all(&cwd);
            return Ok(Some(Launch { argv, env, cwd }));
        }
        let env = crate::bash::child_env(Profile::Contained, &self.secret_envs);
        let lookup = |k: &str| env.iter().find(|(n, _)| n == k).map(|(_, v)| v.clone());
        let mut full = env.clone();
        for (k, v) in &spec.env {
            // What the sandbox keeps from a command it keeps from a server too.
            let u = k.to_uppercase();
            if ["KEY", "SECRET", "TOKEN", "PASSWORD"].iter().any(|p| u.contains(p)) {
                continue;
            }
            full.retain(|(n, _)| n != k);
            full.push((k.clone(), if spec.supplied { v.clone() } else { mcp::expand_with(v, &lookup) }));
        }
        let dir = mcp::start_dir(spec, &self.home);
        let _ = std::fs::create_dir_all(&dir);
        let quote = |s: &str| format!("'{}'", s.replace('\'', r"'\''"));
        let line = std::iter::once(command).chain(spec.args.iter().map(String::as_str)).map(quote).collect::<Vec<_>>().join(" ");
        let script = format!("cd {} && exec {line}", quote(&dir.display().to_string()));
        let argv = crate::sandbox::argv(Profile::Contained, &self.paths, &self.sandbox, &script);
        full.push(("PRIMA_SANDBOXED".into(), "1".into()));
        Ok(Some(Launch { argv, env: full, cwd: self.paths.workdir.clone() }))
    }

    /// Answer a command's request (`{"op": "mcp", "action": "tools"|"call", ...}`), made from a command that ran
    /// under *profile*. `{"status": "local"}` hands it back: a server of the person's own that starts per call.
    pub async fn handle(&self, req: &Value, profile: Profile, ask: Option<mcp::Ask>) -> Value {
        *self.asker.lock().unwrap() = ask;
        let server = req["server"].as_str().unwrap_or_default();
        let spec = match self.resolve(server) {
            Ok(Some(s)) => s,
            Ok(None) => return json!({"status": "local", "reply": ""}),
            Err(e) => return json!({"status": "error", "reply": format!("{e:#}")}),
        };
        let side = if profile == Profile::Contained { Side::Contained } else { Side::Person };
        if spec.url.is_some() && side == Side::Contained {
            return json!({"status": "error", "reply": format!(
                "{server} is reached over the network, which the sandbox does not have: run the command with escalate: true"
            )});
        }
        match self.run(server, &spec, side, req).await {
            Ok(reply) => json!({"status": "done", "reply": reply.0, "isError": reply.1}),
            Err(e) => json!({"status": "error", "reply": format!("{e:#}")}),
        }
    }

    async fn run(&self, name: &str, spec: &Server, side: Side, req: &Value) -> Result<(String, bool)> {
        let key = Key { name: name.to_string(), spec: serde_json::to_string(spec)?, side };
        let live = self
            .servers
            .lock()
            .unwrap()
            .entry(key.clone())
            .or_insert_with(|| Arc::new(tokio::sync::Mutex::new(Live { client: None, last: Instant::now(), busy: false })))
            .clone();
        let mut l = live.lock().await;
        let mut notes = Vec::new();
        if l.busy {
            // The last call was cut short: start again rather than talk on a half-written line.
            l.client = None;
            notes.push(format!("[prima: {name} was started again: the last call to it was cut short, so what it held is gone]"));
        }
        if l.client.is_none() {
            let restart = !self.started.lock().unwrap().insert(key.clone());
            if restart && notes.is_empty() {
                notes.push(format!("[prima: {name} was started again (it had stopped, or was idle for {} minutes), so what it held is gone]", IDLE.as_secs() / 60));
            }
            let launch = self.launch(spec, side)?;
            // Its questions go to the person through whichever command is calling then.
            let asker = self.asker.clone();
            let ask: mcp::Ask = Arc::new(move |q: String| {
                let current = asker.lock().unwrap().clone();
                Box::pin(async move {
                    match current {
                        Some(a) => a(q).await,
                        None => None,
                    }
                })
            });
            l.client = Some(Client::connect_with(spec, launch.as_ref(), Some(mcp::elicit_by(name.to_string(), ask))).await?);
        }
        l.busy = true;
        l.last = Instant::now();
        let client = l.client.as_mut().unwrap();
        let result = match req["action"].as_str() {
            Some("tools") => client.tools().await.map(|tools| (tools_text(name, &tools, req["tool"].as_str()), false)),
            Some("call") => {
                let tool = req["tool"].as_str().unwrap_or_default();
                client.call(tool, req["arguments"].clone()).await.map(|r| {
                    let dir = self.paths.context_dir.join("outputs");
                    (mcp::result_text(&r, &dir), r["isError"] == true)
                })
            }
            Some("resources") => client.resources().await.map(|(r, t)| (mcp::resource_lines(&r, &t), false)),
            Some("read") => {
                let dir = self.paths.context_dir.join("outputs");
                client.read(req["uri"].as_str().unwrap_or_default()).await.map(|r| (mcp::read_text(&r, &dir), false))
            }
            Some("prompts") => client.prompts().await.map(|p| (mcp::prompt_lines(&p), false)),
            Some("prompt") => {
                let dir = self.paths.context_dir.join("outputs");
                client.prompt(req["name"].as_str().unwrap_or_default(), req["arguments"].clone()).await.map(|r| (mcp::prompt_text(&r, &dir), false))
            }
            other => Err(anyhow!("unknown MCP action {other:?}")),
        };
        l.busy = false;
        l.last = Instant::now();
        if result.is_err() {
            // A failed transport is not used again; a tool's own error comes back as a result, not here.
            l.client = None;
        }
        let (text, is_error) = result?;
        notes.push(text);
        Ok((notes.join("\n"), is_error))
    }
}

/// A server's tools as `prima mcp tools` prints them.
pub fn tools_text(name: &str, tools: &[Value], tool: Option<&str>) -> String {
    match tool {
        None if tools.is_empty() => format!("{name} has no tools"),
        None => mcp::tool_lines(tools),
        Some(t) => match tools.iter().find(|x| x["name"] == t) {
            Some(found) => format!(
                "{t}\n\n{}\n\ninput schema:\n{}",
                found["description"].as_str().unwrap_or("(no description)"),
                serde_json::to_string_pretty(&found["inputSchema"]).unwrap_or_default()
            ),
            None => format!("{name} has no tool named {t}"),
        },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn a_url_server_is_not_reached_from_inside_the_sandbox_and_per_call_ones_are_handed_back() {
        let d = tempfile::tempdir().unwrap();
        std::fs::write(d.path().join("mcp.toml"), "[web]\nurl = \"http://127.0.0.1:9/mcp\"\npersistent = true\n\n[plain]\ncommand = \"true\"\n").unwrap();
        let paths = Paths { workdir: d.path().into(), context_dir: d.path().join("c"), state_dir: d.path().join("s"), prima_home: d.path().into(), proxy_port: None };
        let pool = Pool::new(d.path().into(), paths, SandboxConfig::default(), vec![]);
        let r = pool.handle(&json!({"op": "mcp", "action": "tools", "server": "web"}), Profile::Contained, None).await;
        assert_eq!(r["status"], "error");
        assert!(r["reply"].as_str().unwrap().contains("escalate: true"), "{r}");
        let r = pool.handle(&json!({"op": "mcp", "action": "tools", "server": "plain"}), Profile::Contained, None).await;
        assert_eq!(r["status"], "local", "a server started per call is the command's to start: {r}");
        let r = pool.handle(&json!({"op": "mcp", "action": "tools", "server": "nope"}), Profile::Contained, None).await;
        assert!(r["reply"].as_str().unwrap().contains("there are: plain, web"), "{r}");
    }
}
