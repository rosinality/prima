//! Anthropic Messages API over raw HTTP with server-sent events (there is no official Rust SDK). The transcript is
//! the `messages` array.

use async_trait::async_trait;
use serde_json::{Map, Value, json};

use crate::api::{
    ApiError, Call, Dialect, EventSink, Model, ModelResponse, Request, Shown, Stop, StreamEvent, ToolResult, Usage,
    http,
};

pub const API_VERSION: &str = "2026-10-21";
pub const BETA_BINDING: &str = "thinking-binding-controls-2026-08-01";
pub const BETA_FALLBACK: &str = "server-side-fallback-2026-07-01";

pub struct Anthropic {
    client: reqwest::Client,
    base: String,
    key: String,
}

impl Anthropic {
    pub fn new(base: &str, key: &str) -> Self {
        Self { client: reqwest::Client::new(), base: base.trim_end_matches('/').to_string(), key: key.to_string() }
    }
}

/// The request body and beta headers for *req*.
/// The body as sent: streamed.
fn wire(req: &Request<'_>) -> (Value, Vec<&'static str>) {
    let (mut body, betas) = body(req);
    body["stream"] = Value::Bool(true);
    (body, betas)
}

pub fn body(req: &Request<'_>) -> (Value, Vec<&'static str>) {
    let mut body = json!({
        "model": req.model,
        "max_tokens": req.max_tokens,
        "system": [{"type": "text", "text": req.system}],
        "messages": req.items,
        "output_config": {"effort": req.effort},
    });
    let mut betas = vec![];
    if !req.tools.is_empty() {
        body["tools"] = req
            .tools
            .iter()
            .map(|t| json!({"name": t.name, "description": t.description, "input_schema": t.schema}))
            .collect();
    }
    if req.agentic {
        // An edited transcript invalidates later thinking blocks; drop them instead of failing the request.
        body["thinking"] = json!({"type": "adaptive", "display": "summarized",
                                  "block_binding": {"prefix_mismatch_behavior": "drop_block"}});
        body["cache_control"] = json!({"type": "ephemeral"});
        betas.push(BETA_BINDING);
    }
    if let Some(schema) = req.json_schema {
        body["output_config"]["format"] = json!({"type": "json_schema", "schema": schema});
    }
    if req.fallbacks {
        body["fallbacks"] = json!("default");
        betas.push(BETA_FALLBACK);
    }
    (body, betas)
}

#[async_trait]
impl Model for Anthropic {
    fn dialect(&self) -> &dyn Dialect {
        &AnthropicDialect
    }

    fn request_body(&self, req: &Request<'_>) -> Option<Value> {
        Some(wire(req).0)
    }

    async fn send(&self, req: &Request<'_>, on_event: EventSink<'_>) -> Result<ModelResponse, ApiError> {
        let (body, betas) = wire(req);
        let mut r = self
            .client
            .post(format!("{}/v1/messages", self.base))
            .header("x-api-key", &self.key)
            .header("anthropic-version", API_VERSION)
            .json(&body);
        if !betas.is_empty() {
            r = r.header("anthropic-beta", betas.join(","));
        }
        let resp = r.send().await.map_err(|e| ApiError::connection(e.to_string()))?;
        if resp.status().as_u16() != 200 {
            return Err(http::error_from(resp).await);
        }
        let mut asm = Assembler::default();
        http::read_sse(resp, |d| asm.feed(d, on_event)).await?;
        asm.finish()
    }
}

/// Builds the reply's content blocks from stream events.
#[derive(Default)]
pub struct Assembler {
    model: String,
    usage: Usage,
    stop_reason: Option<String>,
    stop_details: Option<Value>,
    transformations: Vec<Value>,
    blocks: Vec<Option<Value>>,
    tool_json: Map<String, Value>,
    done: bool,
}

impl Assembler {
    pub fn feed(&mut self, data: &str, on_event: EventSink<'_>) -> Result<(), ApiError> {
        let Ok(v) = serde_json::from_str::<Value>(data) else { return Ok(()) };
        match v["type"].as_str().unwrap_or("") {
            "message_start" => {
                let m = &v["message"];
                self.model = m["model"].as_str().unwrap_or_default().to_string();
                self.usage = Usage::from_json(&m["usage"]);
                if let Some(t) = m.get("input_transformations").and_then(Value::as_array) {
                    self.transformations = t.clone();
                }
            }
            "content_block_start" => {
                let i = v["index"].as_u64().unwrap_or(0) as usize;
                if self.blocks.len() <= i {
                    self.blocks.resize(i + 1, None);
                }
                let block = v["content_block"].clone();
                if block["type"] == "tool_use" {
                    self.tool_json.insert(i.to_string(), Value::String(String::new()));
                }
                self.blocks[i] = Some(block);
            }
            "content_block_delta" => {
                let i = v["index"].as_u64().unwrap_or(0) as usize;
                let d = &v["delta"];
                let Some(Some(block)) = self.blocks.get_mut(i) else { return Ok(()) };
                match d["type"].as_str().unwrap_or("") {
                    "text_delta" => {
                        let t = d["text"].as_str().unwrap_or_default();
                        append(block, "text", t);
                        on_event(StreamEvent::Text(t.to_string()));
                    }
                    "thinking_delta" => {
                        let t = d["thinking"].as_str().unwrap_or_default();
                        append(block, "thinking", t);
                        on_event(StreamEvent::Thinking(t.to_string()));
                    }
                    "signature_delta" => append(block, "signature", d["signature"].as_str().unwrap_or_default()),
                    "input_json_delta" => {
                        if let Some(Value::String(s)) = self.tool_json.get_mut(&i.to_string()) {
                            s.push_str(d["partial_json"].as_str().unwrap_or_default());
                        }
                    }
                    _ => {}
                }
            }
            "content_block_stop" => {
                let i = v["index"].as_u64().unwrap_or(0) as usize;
                if let (Some(Some(block)), Some(Value::String(json))) =
                    (self.blocks.get_mut(i), self.tool_json.remove(&i.to_string()))
                {
                    // An unparseable input is kept as a string so the loop can tell the model, not crash.
                    block["input"] = crate::api::parse_arguments(&json);
                }
            }
            "message_delta" => {
                if let Some(r) = v["delta"]["stop_reason"].as_str() {
                    self.stop_reason = Some(r.to_string());
                }
                if let Some(d) = v["delta"].get("stop_details").filter(|d| !d.is_null()) {
                    self.stop_details = Some(d.clone());
                }
                self.usage.merge(&v["usage"]);
                if let Some(t) = v.get("input_transformations").and_then(Value::as_array) {
                    self.transformations = t.clone();
                }
            }
            "message_stop" => self.done = true,
            "error" => {
                let kind = v["error"]["type"].as_str().unwrap_or("error");
                let status = if kind == "overloaded_error" { 529 } else { 500 };
                return Err(ApiError { status, body: v["error"].to_string(), retry_after_s: None });
            }
            _ => {}
        }
        Ok(())
    }

    pub fn finish(self) -> Result<ModelResponse, ApiError> {
        if !self.done {
            return Err(ApiError::connection("stream ended before message_stop"));
        }
        let content = self.blocks.into_iter().flatten().collect();
        let mut r = response(content, self.stop_reason.as_deref(), self.stop_details.as_ref(), self.usage);
        r.model = self.model;
        r.input_transformations = self.transformations;
        Ok(r)
    }
}

/// A response from the content blocks of one reply.
pub fn response(content: Vec<Value>, stop_reason: Option<&str>, stop_details: Option<&Value>, usage: Usage) -> ModelResponse {
    let text = content.iter().filter(|b| b["type"] == "text").filter_map(|b| b["text"].as_str()).collect::<String>();
    let calls = content
        .iter()
        .filter(|b| b["type"] == "tool_use")
        .map(|b| Call {
            id: b["id"].as_str().unwrap_or_default().into(),
            name: b["name"].as_str().unwrap_or_default().into(),
            input: b["input"].clone(),
        })
        .collect::<Vec<_>>();
    let stop = match stop_reason {
        Some("refusal") => Stop::Refusal(
            stop_details.and_then(|d| d["category"].as_str()).unwrap_or("unspecified").to_string(),
        ),
        Some("max_tokens") => Stop::MaxTokens,
        _ if !calls.is_empty() => Stop::ToolUse,
        _ => Stop::EndTurn,
    };
    let items = if content.is_empty() || matches!(stop, Stop::Refusal(_)) {
        vec![]
    } else {
        vec![json!({"role": "assistant", "content": content})]
    };
    ModelResponse { model: String::new(), items, text, calls, stop, usage, input_transformations: vec![] }
}

fn append(block: &mut Value, key: &str, s: &str) {
    match block.get_mut(key) {
        Some(Value::String(t)) => t.push_str(s),
        _ => block[key] = Value::String(s.to_string()),
    }
}

pub struct AnthropicDialect;

fn blocks(m: &Value) -> impl Iterator<Item = &Value> {
    m.get("content").and_then(Value::as_array).into_iter().flatten()
}

fn is_thinking(b: &Value) -> bool {
    matches!(b["type"].as_str(), Some("thinking" | "redacted_thinking"))
}

impl AnthropicDialect {
    /// Append blocks to the last user message, or start one.
    fn push_user_blocks(items: &mut Vec<Value>, new: Vec<Value>) {
        match items.last_mut() {
            Some(m) if m["role"] == "user" => {
                if let Some(s) = m["content"].as_str().map(String::from) {
                    m["content"] = json!([{"type": "text", "text": s}]);
                }
                if let Some(a) = m["content"].as_array_mut() {
                    a.extend(new);
                }
            }
            _ => items.push(json!({"role": "user", "content": new})),
        }
    }
}

impl Dialect for AnthropicDialect {
    fn is_model_item(&self, item: &Value) -> bool {
        item["role"] == "assistant"
    }

    fn name(&self) -> &'static str {
        "anthropic"
    }

    fn image_block(&self) -> &'static str {
        r#"{"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "..."}} in a user message"#
    }

    fn push_user_image(&self, items: &mut Vec<Value>, media_type: &str, base64: &str) {
        Self::push_user_blocks(items, vec![json!({"type": "image", "source": {"type": "base64", "media_type": media_type, "data": base64}})]);
    }

    fn push_user_text(&self, items: &mut Vec<Value>, text: &str) {
        Self::push_user_blocks(items, vec![json!({"type": "text", "text": text})]);
    }

    fn push_results(&self, items: &mut Vec<Value>, results: &[ToolResult], note: Option<&str>) {
        let mut blocks: Vec<Value> = results
            .iter()
            .map(|r| {
                let mut b = json!({"type": "tool_result", "tool_use_id": r.id, "content": r.output});
                if r.is_error {
                    b["is_error"] = json!(true);
                }
                b
            })
            .collect();
        // The meter goes after the results in the same message: append-only, so later thinking stays valid.
        if let Some(n) = note {
            blocks.push(json!({"type": "text", "text": n}));
        }
        Self::push_user_blocks(items, blocks);
    }

    fn call_ids(&self, items: &[Value]) -> Vec<String> {
        items
            .iter()
            .filter(|m| m["role"] == "assistant")
            .flat_map(blocks)
            .filter(|b| b["type"] == "tool_use")
            .filter_map(|b| b["id"].as_str().map(String::from))
            .collect()
    }

    fn open_calls(&self, items: &[Value]) -> Vec<String> {
        let answered: Vec<&str> =
            items.iter().flat_map(blocks).filter(|b| b["type"] == "tool_result").filter_map(|b| b["tool_use_id"].as_str()).collect();
        self.call_ids(items).into_iter().filter(|id| !answered.contains(&id.as_str())).collect()
    }

    fn strip_reasoning(&self, items: &mut Vec<Value>) -> usize {
        let mut n = 0;
        for m in items.iter_mut() {
            if let Some(Value::Array(bs)) = m.get_mut("content") {
                let before = bs.len();
                bs.retain(|b| !is_thinking(b));
                n += before - bs.len();
                if bs.is_empty() {
                    bs.push(json!({"type": "text", "text": "(reasoning removed)"}));
                }
            }
        }
        n
    }

    /// Paths like `messages.5.content.0`, relative to the messages that were sent.
    fn remove_dropped(&self, items: &mut [Value], transformations: &[Value]) -> usize {
        let mut at: Vec<(usize, usize)> = transformations
            .iter()
            .filter(|t| t["type"] == "thinking_dropped")
            .filter_map(|t| {
                let p: Vec<&str> = t["path"].as_str()?.split('.').collect();
                match p.as_slice() {
                    ["messages", m, "content", b] => Some((m.parse().ok()?, b.parse().ok()?)),
                    _ => None,
                }
            })
            .collect();
        at.sort_unstable();
        let mut n = 0;
        for (m, b) in at.into_iter().rev() {
            let Some(Value::Array(bs)) = items.get_mut(m).and_then(|m| m.get_mut("content")) else { continue };
            if bs.get(b).is_some_and(is_thinking) {
                bs.remove(b);
                n += 1;
                if bs.is_empty() {
                    bs.push(json!({"type": "text", "text": "(reasoning removed)"}));
                }
            }
        }
        n
    }

    fn validate(&self, items: &[Value]) -> anyhow::Result<()> {
        for (i, m) in items.iter().enumerate() {
            if !matches!(m["role"].as_str(), Some("user" | "assistant" | "system")) {
                anyhow::bail!("messages[{i}] needs a role of user, assistant or system");
            }
            if m.get("content").is_none() {
                anyhow::bail!("messages[{i}] has no content");
            }
        }
        Ok(())
    }

    fn display(&self, items: &[Value]) -> Vec<Shown> {
        let mut out = vec![];
        for m in items {
            if let Some(s) = m["content"].as_str() {
                if m["role"] == "user" {
                    out.push(Shown::User(s.to_string()));
                }
                continue;
            }
            for b in blocks(m) {
                match (m["role"].as_str(), b["type"].as_str()) {
                    (Some("user"), Some("text")) => out.push(Shown::User(b["text"].as_str().unwrap_or_default().into())),
                    (Some("assistant"), Some("text")) => {
                        out.push(Shown::Assistant(b["text"].as_str().unwrap_or_default().into()))
                    }
                    (Some("assistant"), Some("tool_use")) => out.push(Shown::call(b["id"].as_str().unwrap_or_default(), b["input"].clone())),
                    _ => {}
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::http::{data_of, take_event};

    const STREAM: &str = concat!(
        "event: message_start\n",
        "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"model\":\"claude-opus-5-5\",",
        "\"usage\":{\"input_tokens\":10,\"cache_read_input_tokens\":90,\"output_tokens\":1},",
        "\"input_transformations\":[]}}\n\n",
        "event: content_block_start\n",
        "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}}\n\n",
        "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"Look\"}}\n\n",
        "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"signature_delta\",\"signature\":\"sig\"}}\n\n",
        "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
        "event: ping\ndata: {\"type\":\"ping\"}\n\n",
        "data: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
        "data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hi \"}}\n\n",
        "data: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"text_delta\",\"text\":\"there\"}}\n\n",
        "data: {\"type\":\"content_block_stop\",\"index\":1}\n\n",
        "data: {\"type\":\"content_block_start\",\"index\":2,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_1\",",
        "\"name\":\"bash\",\"input\":{}}}\n\n",
        "data: {\"type\":\"content_block_delta\",\"index\":2,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"comm\"}}\n\n",
        "data: {\"type\":\"content_block_delta\",\"index\":2,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"and\\\":\\\"ls\\\"}\"}}\n\n",
        "data: {\"type\":\"content_block_stop\",\"index\":2}\n\n",
        "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"tool_use\"},\"usage\":{\"output_tokens\":42}}\n\n",
        "data: {\"type\":\"message_stop\"}\n\n",
    );

    #[test]
    fn assembles_blocks_from_a_split_stream() {
        let events = std::sync::Mutex::new(Vec::new());
        let sink = |e: StreamEvent| events.lock().unwrap().push(format!("{e:?}"));
        let mut asm = Assembler::default();
        let mut buf = Vec::new();
        for chunk in STREAM.as_bytes().chunks(7) {
            buf.extend_from_slice(chunk);
            while let Some(ev) = take_event(&mut buf) {
                asm.feed(&data_of(&ev), &sink).unwrap();
            }
        }
        let r = asm.finish().unwrap();
        assert_eq!(r.stop, Stop::ToolUse);
        assert_eq!(r.usage.output_tokens, 42);
        assert_eq!(r.usage.context(), 100);
        let content = r.items[0]["content"].as_array().unwrap();
        assert_eq!(content[0], json!({"type":"thinking","thinking":"Look","signature":"sig"}));
        assert_eq!(r.text, "Hi there");
        assert_eq!(r.calls, vec![Call { id: "toolu_1".into(), name: "bash".into(), input: json!({"command":"ls"}) }]);
        assert_eq!(events.lock().unwrap().len(), 3);
    }

    #[test]
    fn stream_error_and_truncation_are_errors() {
        let mut asm = Assembler::default();
        let e = asm.feed(r#"{"type":"error","error":{"type":"overloaded_error","message":"Overloaded"}}"#, &|_| {}).unwrap_err();
        assert_eq!(e.status, 529);
        assert!(e.retryable());
        assert!(Assembler::default().finish().is_err());
    }

    #[test]
    fn refusal_keeps_nothing() {
        let r = response(vec![json!({"type":"text","text":"partial"})], Some("refusal"), Some(&json!({"category":"cyber"})), Usage::default());
        assert_eq!(r.stop, Stop::Refusal("cyber".into()));
        assert!(r.items.is_empty());
    }

    #[test]
    fn dialect_results_open_calls_and_strip() {
        let d = AnthropicDialect;
        let mut items = vec![];
        d.push_user_text(&mut items, "go");
        items.push(json!({"role":"assistant","content":[{"type":"thinking","thinking":"x","signature":"s"},
            {"type":"tool_use","id":"a","name":"bash","input":{}},{"type":"tool_use","id":"b","name":"bash","input":{}}]}));
        d.push_results(&mut items, &[ToolResult { id: "a".into(), output: "ok".into(), is_error: false }], Some("[harness] meter"));
        assert_eq!(d.open_calls(&items), vec!["b".to_string()]);
        assert_eq!(items[2]["content"][1]["text"], "[harness] meter");
        assert_eq!(d.strip_reasoning(&mut items), 1);
        assert!(d.validate(&items).is_ok());
        assert!(d.validate(&[json!({"role":"tool","content":"x"})]).is_err());
    }

    #[test]
    fn removes_only_reported_thinking_blocks() {
        let mut m = vec![
            json!({"role":"user","content":"go"}),
            json!({"role":"assistant","content":[{"type":"thinking","thinking":"a","signature":"s"},{"type":"text","text":"x"}]}),
            json!({"role":"user","content":"more"}),
            json!({"role":"assistant","content":[{"type":"thinking","thinking":"b","signature":"s"},
                                                {"type":"thinking","thinking":"c","signature":"s"}]}),
        ];
        let t = vec![
            json!({"type":"thinking_dropped","path":"messages.3.content.0","reason":"prefix_binding_mismatch"}),
            json!({"type":"thinking_dropped","path":"messages.3.content.1","reason":"prefix_binding_mismatch"}),
            json!({"type":"thinking_dropped","path":"messages.1.content.1","reason":"x"}),
            json!({"type":"something_new","path":"messages.1.content.0"}),
        ];
        assert_eq!(AnthropicDialect.remove_dropped(&mut m, &t), 2);
        assert_eq!(m[1]["content"].as_array().unwrap().len(), 2);
        assert_eq!(m[3]["content"], json!([{"type":"text","text":"(reasoning removed)"}]));
    }

    #[test]
    fn body_has_agentic_fields_only_for_the_loop() {
        let tools = vec![crate::api::ToolSpec { name: "bash".into(), description: "d".into(), schema: json!({}) }];
        let schema = json!({"type":"object"});
        let mut req = Request {
            model: "claude-opus-5-5", system: "s", items: &[], tools: &tools, effort: "high", max_tokens: 100,
            json_schema: None, session_id: "x", fallbacks: true, agentic: true,
        };
        let (b, betas) = body(&req);
        assert_eq!(b["thinking"]["block_binding"]["prefix_mismatch_behavior"], "drop_block");
        assert_eq!(betas, vec![BETA_BINDING, BETA_FALLBACK]);
        req.agentic = false;
        req.tools = &[];
        req.json_schema = Some(&schema);
        let (b, _) = body(&req);
        assert!(b.get("thinking").is_none() && b.get("tools").is_none());
        assert_eq!(b["output_config"]["format"]["type"], "json_schema");
    }
}
