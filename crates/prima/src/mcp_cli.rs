//! `prima mcp`: set up MCP servers, and reach them from a command (`tools`, `call`).

use std::collections::BTreeMap;
use std::io::Read;
use std::path::{Path, PathBuf};

use anyhow::{Context, Result, anyhow, bail};
use clap::Subcommand;
use prima_core::mcp::{self, Client, Server};
use serde_json::Value;

#[derive(Subcommand)]
pub enum McpCommand {
    /// Add a server: `prima mcp add NAME -- COMMAND ARGS...`, or `prima mcp add NAME --url URL`.
    Add {
        name: String,
        /// The server's URL (streamable HTTP), instead of a command.
        #[arg(long)]
        url: Option<String>,
        /// An HTTP header, NAME=VALUE; `${VAR}` is read from the environment at each call.
        #[arg(long = "header", value_name = "NAME=VALUE")]
        headers: Vec<String>,
        /// An environment variable for the server process, NAME=VALUE; `${VAR}` is read at each call.
        #[arg(long = "env", value_name = "NAME=VALUE")]
        env: Vec<String>,
        /// Keep it running between calls in a prima session (prima holds it), instead of starting it for each call.
        #[arg(long)]
        persistent: bool,
        /// The command that starts the server, after `--`.
        #[arg(last = true)]
        command: Vec<String>,
    },
    /// Remove a server.
    Remove { name: String },
    /// A server's tools, one line each; with TOOL, that tool's description and input schema.
    Tools { server: String, tool: Option<String> },
    /// Call a tool with JSON arguments (`-` reads them from stdin).
    Call { server: String, tool: String, arguments: Option<String> },
    /// A server's resources (and resource templates), one line each.
    Resources { server: String },
    /// Read a resource by its URI: text is printed, anything else saved to a file and named.
    Read { server: String, uri: String },
    /// A server's prompts, one line each with their arguments (`*` required).
    Prompts { server: String },
    /// Get a prompt's messages, with its arguments as a JSON object of strings.
    Prompt { server: String, name: String, arguments: Option<String> },
}

/// A server's questions, from a command prima runs: put to the person through prima (`prima ask`).
fn ask_through_prima(server: &str) -> mcp::Elicit {
    let ask: mcp::Ask = std::sync::Arc::new(|q: String| {
        Box::pin(async move {
            let req = serde_json::json!({"op": "ask", "question": q});
            let a = tokio::task::spawn_blocking(move || prima_core::broker::request(&req)).await.ok()??.ok()?;
            (a["status"] == "done").then(|| a["reply"].as_str().unwrap_or_default().to_string())
        })
    });
    mcp::elicit_by(server.to_string(), ask)
}

/// Run *f* on a server of the person's own, started for this call (its questions go through prima when there is one).
fn per_call<T>(home: &Path, name: &str, f: impl AsyncFnOnce(&mut Client) -> Result<T>) -> Result<T> {
    let spec = server(home, name)?;
    tokio::runtime::Runtime::new()?.block_on(async {
        let elicit = std::env::var_os("PRIMA_BROKER").map(|_| ask_through_prima(name));
        let mut c = Client::connect_with(&spec, None, elicit).await?;
        let r = f(&mut c).await;
        c.close().await;
        r
    })
}

fn pairs(items: &[String], what: &str) -> Result<BTreeMap<String, String>> {
    items
        .iter()
        .map(|kv| kv.split_once('=').map(|(k, v)| (k.trim().to_string(), v.to_string())).ok_or_else(|| anyhow!("{what} `{kv}` is not NAME=VALUE")))
        .collect()
}

/// Where a tool's images and audio are saved: the session's outputs when run by prima, else a temporary directory.
fn save_dir() -> PathBuf {
    match std::env::var_os("PRIMA_SESSION") {
        Some(s) => Path::new(&s).join("context/outputs"),
        None => std::env::temp_dir().join("prima-mcp"),
    }
}

fn server(home: &Path, name: &str) -> Result<Server> {
    let all = mcp::load(home)?;
    all.get(name).cloned().ok_or_else(|| {
        let known: Vec<&str> = all.keys().map(String::as_str).collect();
        if known.is_empty() {
            anyhow!("no MCP server named {name}; none are set up (prima mcp add)")
        } else {
            anyhow!("no MCP server named {name}; there are: {}", known.join(", "))
        }
    })
}

pub fn run(home: &Path, action: Option<McpCommand>) -> Result<()> {
    let result = match action {
        None => list(home),
        Some(McpCommand::Add { name, url, headers, env, persistent, command }) => add(home, name, url, headers, env, persistent, command),
        Some(McpCommand::Remove { name }) => {
            let mut all = mcp::load(home)?;
            if all.remove(&name).is_none() {
                bail!("no MCP server named {name}");
            }
            mcp::save(home, &all)?;
            println!("removed {name}");
            Ok(())
        }
        Some(McpCommand::Resources { server: name }) => {
            if let Some(done) = through_prima(serde_json::json!({"op": "mcp", "action": "resources", "server": name}))? {
                return done;
            }
            per_call(home, &name, async |c| c.resources().await).map(|(r, t)| println!("{}", mcp::resource_lines(&r, &t)))
        }
        Some(McpCommand::Read { server: name, uri }) => {
            if let Some(done) = through_prima(serde_json::json!({"op": "mcp", "action": "read", "server": name, "uri": uri}))? {
                return done;
            }
            per_call(home, &name, async |c| c.read(&uri).await).map(|r| println!("{}", mcp::read_text(&r, &save_dir())))
        }
        Some(McpCommand::Prompts { server: name }) => {
            if let Some(done) = through_prima(serde_json::json!({"op": "mcp", "action": "prompts", "server": name}))? {
                return done;
            }
            per_call(home, &name, async |c| c.prompts().await).map(|p| println!("{}", mcp::prompt_lines(&p)))
        }
        Some(McpCommand::Prompt { server: name, name: prompt, arguments }) => {
            let args: Value = serde_json::from_str(arguments.as_deref().unwrap_or("{}")).context("the arguments are not JSON")?;
            if !args.as_object().is_some_and(|o| o.values().all(Value::is_string)) {
                bail!("a prompt's arguments are a JSON object of strings");
            }
            if let Some(done) = through_prima(serde_json::json!({"op": "mcp", "action": "prompt", "server": name, "name": prompt, "arguments": args}))? {
                return done;
            }
            per_call(home, &name, async |c| c.prompt(&prompt, args).await).map(|r| println!("{}", mcp::prompt_text(&r, &save_dir())))
        }
        Some(McpCommand::Tools { server: name, tool }) => {
            if let Some(done) = through_prima(serde_json::json!({"op": "mcp", "action": "tools", "server": name, "tool": tool}))? {
                return done;
            }
            let spec = server(home, &name)?;
            tokio::runtime::Runtime::new()?.block_on(async {
                let mut c = Client::connect(&spec).await?;
                let tools = c.tools().await;
                c.close().await;
                let tools = tools?;
                match tool {
                    None if tools.is_empty() => println!("{name} has no tools"),
                    None => println!("{}", mcp::tool_lines(&tools)),
                    Some(t) => {
                        let found = tools.iter().find(|x| x["name"] == t.as_str()).ok_or_else(|| anyhow!("{name} has no tool named {t}"))?;
                        println!("{t}\n\n{}\n", found["description"].as_str().unwrap_or("(no description)"));
                        println!("input schema:\n{}", serde_json::to_string_pretty(&found["inputSchema"]).unwrap_or_default());
                    }
                }
                Ok(())
            })
        }
        Some(McpCommand::Call { server: name, tool, arguments }) => {
            let raw = match arguments.as_deref() {
                Some("-") => {
                    let mut s = String::new();
                    std::io::stdin().read_to_string(&mut s)?;
                    s
                }
                Some(a) => a.to_string(),
                None => "{}".into(),
            };
            let args: Value = serde_json::from_str(&raw).context("the arguments are not JSON")?;
            if !args.is_object() {
                bail!("the arguments must be a JSON object");
            }
            if let Some(done) = through_prima(serde_json::json!({"op": "mcp", "action": "call", "server": name, "tool": tool, "arguments": args}))? {
                return done;
            }
            let spec = server(home, &name)?;
            tokio::runtime::Runtime::new()?.block_on(async {
                let elicit = std::env::var_os("PRIMA_BROKER").map(|_| ask_through_prima(&name));
                let mut c = Client::connect_with(&spec, None, elicit).await?;
                let r = c.call(&tool, args).await;
                c.close().await;
                let r = r?;
                let text = mcp::result_text(&r, &save_dir());
                println!("{text}");
                if r["isError"] == true {
                    bail!("the tool reported an error");
                }
                Ok(())
            })
        }
    };
    // Inside the sandbox, the usual reason a server fails is that it has no network and no secrets there.
    result.map_err(|e| {
        if std::env::var_os("PRIMA_SANDBOXED").is_some() {
            anyhow!("{e:#}\n(this ran inside prima's sandbox, with no network and no secrets; a server that needs either needs escalate: true)")
        } else {
            e
        }
    })
}

/// Inside a command a prima session runs: ask prima, which holds persistent servers and a client's. `None` when it
/// hands the call back (a server of the person's own that starts per call) or there is no prima to ask.
fn through_prima(req: Value) -> Result<Option<Result<()>>> {
    let Some(answer) = prima_core::broker::request(&req) else { return Ok(None) };
    let a = answer.context("asking prima")?;
    let reply = a["reply"].as_str().unwrap_or_default();
    Ok(match a["status"].as_str() {
        Some("local") => None,
        Some("done") => {
            println!("{reply}");
            Some(if a["isError"] == true { Err(anyhow!("the tool reported an error")) } else { Ok(()) })
        }
        _ => Some(Err(anyhow!("{reply}"))),
    })
}

fn list(home: &Path) -> Result<()> {
    let all = mcp::load(home)?;
    if all.is_empty() {
        println!("no MCP servers. Add one:");
        println!("  prima mcp add files -- npx -y @modelcontextprotocol/server-filesystem ~/notes");
        println!("  prima mcp add docs --url https://example.com/mcp --header 'Authorization=Bearer ${{DOCS_TOKEN}}'");
    }
    for (name, s) in &all {
        println!("{name:16} {}", s.describe());
    }
    println!("({})", mcp::path(home).display());
    Ok(())
}

fn add(home: &Path, name: String, url: Option<String>, headers: Vec<String>, env: Vec<String>, persistent: bool, command: Vec<String>) -> Result<()> {
    if name.is_empty() || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_') {
        bail!("a server's name is letters, digits, - and _");
    }
    let spec = match (url, command.split_first()) {
        (Some(_), Some(_)) => bail!("give a --url or a command after --, not both"),
        (None, None) => bail!("give the command that starts the server after --, or a --url"),
        (Some(u), None) => Server { url: Some(u), headers: pairs(&headers, "header")?, ..Default::default() },
        (None, Some((cmd, args))) => {
            if !headers.is_empty() {
                bail!("--header is for a --url server");
            }
            Server { command: Some(cmd.clone()), args: args.to_vec(), env: pairs(&env, "env")?, ..Default::default() }
        }
    };
    let spec = Server { persistent, ..spec };
    let mut all = mcp::load(home)?;
    let replaced = all.insert(name.clone(), spec).is_some();
    mcp::save(home, &all)?;
    println!("{} {name}; `prima mcp tools {name}` checks that it answers", if replaced { "replaced" } else { "added" });
    Ok(())
}
