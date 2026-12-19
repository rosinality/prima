// Drive `prima acp` with the official ACP SDK's experimental v2 client, against a local stand-in for the
// Messages API: a check that prima's version 2 is what a real client expects, not only what prima's own tests
// and the schema say. Usage, from a directory with `npm install @agentclientprotocol/sdk@2.15.0`:
//   node acp2-sdk-interop.mjs /path/to/prima /path/to/scratch-dir   (the directory is deleted and recreated)
import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import { spawn } from "node:child_process";
import { Readable, Writable } from "node:stream";
import { ClientApp, ndJsonStream } from "@agentclientprotocol/sdk/experimental/v2";

const [exe, root] = process.argv.slice(2);
const home = path.join(root, "home"), work = path.join(root, "work");
fs.rmSync(root, { recursive: true, force: true });
fs.mkdirSync(home, { recursive: true });
fs.mkdirSync(work, { recursive: true });

function sse(blocks, stop) {
  let s = "";
  const ev = (v) => (s += `event: ${v.type}\ndata: ${JSON.stringify(v)}\n\n`);
  ev({ type: "message_start", message: { id: "m", model: "claude-opus-5-5", usage: { input_tokens: 50, cache_read_input_tokens: 0, output_tokens: 1 }, input_transformations: [] } });
  blocks.forEach((b, i) => {
    if (b.type === "text") {
      ev({ type: "content_block_start", index: i, content_block: { type: "text", text: "" } });
      ev({ type: "content_block_delta", index: i, delta: { type: "text_delta", text: b.text } });
    } else {
      ev({ type: "content_block_start", index: i, content_block: { type: "tool_use", id: b.id, name: "bash", input: {} } });
      ev({ type: "content_block_delta", index: i, delta: { type: "input_json_delta", partial_json: JSON.stringify(b.input) } });
    }
    ev({ type: "content_block_stop", index: i });
  });
  ev({ type: "message_delta", delta: { stop_reason: stop }, usage: { output_tokens: 30 } });
  ev({ type: "message_stop" });
  return s;
}

const server = http.createServer((req, res) => {
  let body = "";
  req.on("data", (c) => (body += c));
  req.on("end", () => {
    const msgs = JSON.parse(body).messages;
    const last = JSON.stringify(msgs[msgs.length - 1]);
    let out;
    if (last.includes("tool_result")) out = sse([{ type: "text", text: "done" }], "end_turn");
    else if (last.includes("outside please")) out = sse([{ type: "tool_use", id: "e1", input: { command: "echo out > ../outside.txt", escalate: true } }], "tool_use");
    else out = sse([{ type: "text", text: "Writing it." }, { type: "tool_use", id: "c1", input: { command: "for i in 1 2; do echo line$i; sleep 0.3; done; echo hi > a.txt" } }], "tool_use");
    res.writeHead(200, { "content-type": "text/event-stream" });
    res.end(out);
  });
});
await new Promise((r) => server.listen(0, "127.0.0.1", r));
fs.writeFileSync(path.join(home, "config.toml"), `api_base = "http://127.0.0.1:${server.address().port}"\n`);

const child = spawn(exe, ["acp", "--mode", "ask"], { env: { ...process.env, PRIMA_HOME: home, ANTHROPIC_API_KEY: "sk-test" }, stdio: ["pipe", "pipe", "inherit"] });
const stream = ndJsonStream(Writable.toWeb(child.stdin), Readable.toWeb(child.stdout));

const updates = [];
let idleWaiters = [];
const app = new ClientApp()
  .onNotification("session/update", ({ params: p }) => {
    updates.push(p);
    if (p.update.sessionUpdate === "state_update" && p.update.state === "idle") {
      idleWaiters.forEach((w) => w(p.update));
      idleWaiters = [];
    }
  })
  .onRequest("session/request_permission", ({ params: p }) => {
    updates.push({ permission: p });
    return { outcome: { outcome: "selected", optionId: "allow" } };
  });
const idle = () => new Promise((r, j) => {
  idleWaiters.push(r);
  setTimeout(() => j(new Error("no idle within 15s; got: " + JSON.stringify(updates.map((u) => u.update ? [u.update.sessionUpdate, u.update.state ?? u.update.status ?? ""] : "perm")))), 15000);
});
const check = (cond, what) => {
  if (!cond) throw new Error("FAILED: " + what);
  console.log("ok   " + what);
};

try {
  await app.connectWith(stream, async (ctx) => {
    const init = await ctx.request("initialize", { protocolVersion: 2, info: { name: "sdk-interop", version: "1" }, capabilities: {} });
    check(init.protocolVersion === 2, "initialize negotiates version 2");
    check(init.capabilities?.session?.mcp?.stdio !== undefined, "MCP servers from the client are advertised");
    const s = await ctx.request("session/new", { cwd: work, mcpServers: [{ type: "stdio", name: "noop", command: "/usr/bin/true", args: [], env: [] }] });
    check(s.configOptions?.some((o) => o.configId === "mode" && o.currentValue === "ask"), "session/new carries config options");
    const sid = s.sessionId;

    let done = idle();
    const p = await ctx.request("session/prompt", { sessionId: sid, prompt: [{ type: "text", text: "write a.txt" }], idempotencyKey: "k1" });
    check(typeof p.messageId === "string", "session/prompt answers with a messageId");
    const end = await done;
    check(end.stopReason === "end_turn", "the turn ends idle with end_turn");
    check(fs.readFileSync(path.join(work, "a.txt"), "utf8") === "hi\n", "the command ran in the sandbox");
    check(updates.some((u) => u.update?.sessionUpdate === "terminal_output_chunk"), "terminal output chunks arrived");
    check(updates.some((u) => u.update?.sessionUpdate === "tool_call_update" && u.update.kind === "edit"), "the turn's diff arrived");
    const again = await ctx.request("session/prompt", { sessionId: sid, prompt: [{ type: "text", text: "write a.txt" }], idempotencyKey: "k1" });
    check(again.messageId === p.messageId, "a retried idempotencyKey returns the same messageId");

    done = idle();
    await ctx.request("session/prompt", { sessionId: sid, prompt: [{ type: "text", text: "outside please" }] });
    await done;
    check(updates.some((u) => u.permission?.subject?.type === "command"), "the permission request has a command subject");
    check(fs.existsSync(path.join(root, "outside.txt")), "the approved command ran outside the sandbox");

    const cfg = await ctx.request("session/set_config_option", { sessionId: sid, configId: "mode", type: "id", value: "auto" });
    check(cfg.configOptions.some((o) => o.configId === "mode" && o.currentValue === "auto"), "set_config_option changes the mode");
    const list = await ctx.request("session/list", {});
    check(list.sessions.some((x) => x.sessionId === sid), "session/list lists it");
    const t = await ctx.request("session/set_title", { sessionId: sid, title: "interop" });
    check(t.title === "interop", "set_title");

    const before = updates.length;
    const r = await ctx.request("session/resume", { sessionId: sid, cwd: work, replayFrom: { type: "start" } });
    const replayed = updates.slice(before).map((u) => u.update?.sessionUpdate);
    check(replayed.filter((k) => k === "replay_complete").length === 1, "resume replays with one replay_complete");
    check(updates.slice(before).some((u) => u.update?.sessionUpdate === "user_message" && u.update.messageId === p.messageId), "the replayed message keeps its messageId");
    check(Array.isArray(r.configOptions), "resume answers with config options");
    await ctx.request("session/close", { sessionId: sid });
    check(true, "session/close");
  });
  console.log(`ALL PASSED (${updates.length} updates the SDK accepted)`);
} catch (e) {
  console.error(e);
  process.exitCode = 1;
} finally {
  child.kill();
  server.close();
}
