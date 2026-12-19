//! OpenAI-compatible Chat Completions: Google Gemini through its OpenAI endpoint, and OpenRouter, DeepSeek and
//! other compatible services. The transcript is the `messages` list without the system message.
//!
//! Gemini puts a thought signature on each tool call (`extra_content.google.thought_signature`) and needs it back
//! on the next request, so tool calls keep every field the service sent, and stripping reasoning leaves them.

use std::collections::BTreeMap;

use async_trait::async_trait;
use serde_json::{Map, Value, json};

use crate::api::{
    ApiError, Call, Dialect, EventSink, Model, ModelResponse, Request, Shown, Stop, StreamEvent, ToolResult, Usage,
    effort3, http, parse_arguments,
};

pub const GEMINI_BASE: &str = "https://generativelanguage.googleapis.com/v1beta/openai";
const REASONING_KEYS: [&str; 3] = ["reasoning_content", "reasoning", "reasoning_details"];
/// Services that want earlier `reasoning_content` back during tool-call turns (Freehand's list).
const SENDS_REASONING: [&str; 6] = ["deepseek.com", "moonshot.ai", "moonshot.cn", "z.ai", "bigmodel.cn", "openrouter.ai"];

pub struct Chat {
    client: reqwest::Client,
    base: String,
    key: String,
}

impl Chat {
    pub fn new(base: &str, key: &str) -> Self {
        Self { client: reqwest::Client::new(), base: base.trim_end_matches('/').to_string(), key: key.to_string() }
    }
}

fn host(base: &str) -> String {
    base.split("://").nth(1).unwrap_or(base).split('/').next().unwrap_or("").to_lowercase()
}

pub fn body(req: &Request<'_>, base: &str) -> Value {
    let h = host(base);
    let send_reasoning = SENDS_REASONING.iter().any(|s| h.ends_with(s));
    let mut messages = vec![json!({"role": "system", "content": req.system})];
    for m in req.items {
        let mut m = m.clone();
        if m["role"] == "assistant" {
            if !send_reasoning
                && let Some(o) = m.as_object_mut() {
                    for k in REASONING_KEYS {
                        o.remove(k);
                    }
                }
            let has_calls = m["tool_calls"].as_array().is_some_and(|c| !c.is_empty());
            if m["content"].is_null() || m.get("content").is_none() {
                if !has_calls {
                    continue; // a cut-off reply with nothing in it; most services reject it
                }
                m["content"] = json!("");
            }
        }
        messages.push(m);
    }
    let mut body = json!({"model": req.model, "messages": messages});
    if !req.tools.is_empty() {
        body["tools"] = req
            .tools
            .iter()
            .map(|t| json!({"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.schema}}))
            .collect();
    }
    let slug = req.model.rsplit('/').next().unwrap_or(req.model);
    if h.contains("generativelanguage.googleapis.com")
        || ["gemini-", "gpt-", "o3", "o4", "grok-4", "qwen3", "deepseek-v4"].iter().any(|p| slug.starts_with(p))
    {
        body["reasoning_effort"] = json!(gemini_effort(slug, req.effort).unwrap_or_else(|| effort3(req.effort)));
    }
    if let Some(schema) = req.json_schema {
        body["response_format"] =
            json!({"type": "json_schema", "json_schema": {"name": "verdict", "schema": schema, "strict": true}});
    }
    body
}

#[async_trait]
impl Model for Chat {
    fn dialect(&self) -> &dyn Dialect {
        &ChatDialect
    }

    fn request_body(&self, req: &Request<'_>) -> Option<Value> {
        let mut body = body(req, &self.base);
        body["stream"] = json!(true);
        body["stream_options"] = json!({"include_usage": true});
        Some(body)
    }

    async fn send(&self, req: &Request<'_>, on_event: EventSink<'_>) -> Result<ModelResponse, ApiError> {
        let body = self.request_body(req).unwrap();
        let resp = self
            .client
            .post(format!("{}/chat/completions", self.base))
            .bearer_auth(&self.key)
            .json(&body)
            .send()
            .await
            .map_err(|e| ApiError::connection(e.to_string()))?;
        if resp.status().as_u16() != 200 {
            return Err(http::error_from(resp).await);
        }
        let mut asm = Assembler::default();
        http::read_sse(resp, |d| asm.feed(d, on_event)).await?;
        asm.finish()
    }
}

#[derive(Default)]
pub struct Assembler {
    model: String,
    content: String,
    reasoning: String,
    calls: BTreeMap<u64, Value>,
    finish: Option<String>,
    refused: bool,
    usage: Value,
    done: bool,
}

/// Gemini 4 Neon and Hydrogen take `xhigh` (Carbon does not; `minimal` and `none` are refused by all of them).
fn gemini_effort(slug: &str, effort: &str) -> Option<&'static str> {
    let xhigh = ["gemini-4-neon", "gemini-4-hydrogen"].iter().any(|m| slug.starts_with(m));
    (xhigh && matches!(effort, "xhigh" | "max")).then_some("xhigh")
}

/// Merge streamed fields into a tool call, keeping vendor fields (Gemini's thought signature) whole.
fn merge(slot: &mut Map<String, Value>, delta: &Map<String, Value>) {
    for (k, v) in delta {
        match (k.as_str(), v) {
            ("index", _) | (_, Value::Null) => {}
            ("function", Value::Object(f)) => {
                let fun = slot.entry("function").or_insert_with(|| json!({"name": "", "arguments": ""}));
                for key in ["name", "arguments"] {
                    if let Some(s) = f.get(key).and_then(Value::as_str) {
                        let cur = fun[key].as_str().unwrap_or("").to_string();
                        fun[key] = json!(cur + s);
                    }
                }
            }
            (_, Value::Object(o)) if slot.get(k).is_some_and(Value::is_object) => {
                let cur = slot.get_mut(k).unwrap().as_object_mut().unwrap();
                for (kk, vv) in o {
                    cur.insert(kk.clone(), vv.clone());
                }
            }
            _ => {
                slot.insert(k.clone(), v.clone());
            }
        }
    }
}

impl Assembler {
    pub fn feed(&mut self, data: &str, on_event: EventSink<'_>) -> Result<(), ApiError> {
        if data.trim() == "[DONE]" {
            self.done = true;
            return Ok(());
        }
        let Ok(v) = serde_json::from_str::<Value>(data) else { return Ok(()) };
        // Some services (Gemini's endpoint among them) send errors as a JSON list or object in the stream.
        let v = match v {
            Value::Array(mut a) if !a.is_empty() => a.remove(0),
            v => v,
        };
        if let Some(err) = v.get("error").filter(|e| !e.is_null()) {
            let status = err["code"].as_u64().map(|c| c as u16).filter(|c| *c >= 400).unwrap_or(500);
            return Err(ApiError { status, body: json!({"error": err}).to_string(), retry_after_s: None });
        }
        if let Some(m) = v["model"].as_str() {
            self.model = m.to_string();
        }
        if v.get("usage").is_some_and(|u| u.is_object()) {
            self.usage = v["usage"].clone();
        }
        for choice in v["choices"].as_array().into_iter().flatten() {
            let d = &choice["delta"];
            if d.get("refusal").is_some_and(|r| !r.is_null()) {
                self.refused = true;
            }
            for k in ["reasoning_content", "reasoning"] {
                if let Some(t) = d[k].as_str() {
                    self.reasoning.push_str(t);
                    on_event(StreamEvent::Thinking(t.to_string()));
                }
            }
            if let Some(t) = d["content"].as_str() {
                self.content.push_str(t);
                on_event(StreamEvent::Text(t.to_string()));
            }
            for tc in d["tool_calls"].as_array().into_iter().flatten() {
                let i = tc["index"].as_u64().unwrap_or(self.calls.len() as u64);
                let slot = self.calls.entry(i).or_insert_with(|| json!({"type": "function"}));
                if let (Some(slot), Some(delta)) = (slot.as_object_mut(), tc.as_object()) {
                    merge(slot, delta);
                }
            }
            if let Some(f) = choice["finish_reason"].as_str() {
                self.finish = Some(f.to_string());
            }
        }
        Ok(())
    }

    pub fn finish(self) -> Result<ModelResponse, ApiError> {
        if !self.done && self.finish.is_none() {
            return Err(ApiError::connection("the stream ended before its final chunk"));
        }
        let mut calls_json: Vec<Value> = self.calls.into_values().collect();
        for (n, c) in calls_json.iter_mut().enumerate() {
            if c["id"].as_str().is_none_or(str::is_empty) {
                c["id"] = json!(format!("call_{n}"));
            }
        }
        let calls: Vec<Call> = calls_json
            .iter()
            .map(|c| Call {
                id: c["id"].as_str().unwrap_or_default().into(),
                name: c["function"]["name"].as_str().unwrap_or_default().into(),
                input: parse_arguments(c["function"]["arguments"].as_str().unwrap_or("")),
            })
            .collect();
        let mut msg = json!({"role": "assistant", "content": if self.content.is_empty() && !calls.is_empty() { Value::Null } else { json!(self.content) }});
        if !calls_json.is_empty() {
            msg["tool_calls"] = Value::Array(calls_json);
        }
        if !self.reasoning.is_empty() {
            msg["reasoning_content"] = json!(self.reasoning);
        }
        let stop = match self.finish.as_deref() {
            _ if self.refused => Stop::Refusal("refusal".into()),
            Some("content_filter") => Stop::Refusal("content_filter".into()),
            Some("length") => Stop::MaxTokens,
            _ if !calls.is_empty() => Stop::ToolUse,
            _ => Stop::EndTurn,
        };
        let u = &self.usage;
        let prompt = u["prompt_tokens"].as_u64().unwrap_or(0);
        let cached = u["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap_or(0);
        let usage = Usage {
            input_tokens: prompt.saturating_sub(cached),
            cache_read_input_tokens: cached,
            cache_creation_input_tokens: 0,
            output_tokens: u["completion_tokens"].as_u64().unwrap_or(0),
        };
        let refusal = matches!(stop, Stop::Refusal(_));
        let empty = self.content.is_empty() && calls.is_empty();
        Ok(ModelResponse {
            model: self.model,
            items: if refusal || empty { vec![] } else { vec![msg] },
            text: self.content,
            calls,
            stop,
            usage,
            input_transformations: vec![],
        })
    }
}

pub struct ChatDialect;

impl Dialect for ChatDialect {
    fn is_model_item(&self, item: &Value) -> bool {
        item["role"] == "assistant"
    }

    fn name(&self) -> &'static str {
        "chat"
    }

    fn image_block(&self) -> &'static str {
        r#"{"type": "image_url", "image_url": {"url": "data:image/png;base64,..."}} in the content list of a user message"#
    }

    fn push_user_image(&self, items: &mut Vec<Value>, media_type: &str, base64: &str) {
        items.push(json!({"role": "user", "content": [{"type": "image_url", "image_url": {"url": format!("data:{media_type};base64,{base64}")}}]}));
    }

    fn push_user_text(&self, items: &mut Vec<Value>, text: &str) {
        items.push(json!({"role": "user", "content": text}));
    }

    fn push_results(&self, items: &mut Vec<Value>, results: &[ToolResult], note: Option<&str>) {
        for r in results {
            items.push(json!({"role": "tool", "tool_call_id": r.id, "content": r.output}));
        }
        if let Some(n) = note {
            items.push(json!({"role": "user", "content": n}));
        }
    }

    fn call_ids(&self, items: &[Value]) -> Vec<String> {
        items
            .iter()
            .filter(|m| m["role"] == "assistant")
            .flat_map(|m| m["tool_calls"].as_array().into_iter().flatten())
            .filter_map(|c| c["id"].as_str().map(String::from))
            .collect()
    }

    fn open_calls(&self, items: &[Value]) -> Vec<String> {
        let answered: Vec<&str> = items.iter().filter(|m| m["role"] == "tool").filter_map(|m| m["tool_call_id"].as_str()).collect();
        self.call_ids(items).into_iter().filter(|id| !answered.contains(&id.as_str())).collect()
    }

    fn strip_reasoning(&self, items: &mut Vec<Value>) -> usize {
        let mut n = 0;
        for m in items.iter_mut() {
            if let Some(o) = m.as_object_mut() {
                for k in REASONING_KEYS {
                    n += usize::from(o.remove(k).is_some());
                }
            }
        }
        n
    }

    fn validate(&self, items: &[Value]) -> anyhow::Result<()> {
        for (i, m) in items.iter().enumerate() {
            if !matches!(m["role"].as_str(), Some("user" | "assistant" | "tool" | "system")) {
                anyhow::bail!("messages[{i}] needs a role of user, assistant, tool or system");
            }
        }
        Ok(())
    }

    fn display(&self, items: &[Value]) -> Vec<Shown> {
        let text = |c: &Value| match c {
            Value::String(s) => s.clone(),
            c => c.as_array().into_iter().flatten().filter_map(|p| p["text"].as_str()).collect::<Vec<_>>().join("\n"),
        };
        let mut out = vec![];
        for m in items {
            match m["role"].as_str() {
                Some("user") => out.push(Shown::User(text(&m["content"]))),
                Some("assistant") => {
                    let t = text(&m["content"]);
                    if !t.is_empty() {
                        out.push(Shown::Assistant(t));
                    }
                    for c in m["tool_calls"].as_array().into_iter().flatten() {
                        out.push(Shown::call(
                            c["id"].as_str().unwrap_or_default(),
                            parse_arguments(c["function"]["arguments"].as_str().unwrap_or("")),
                        ));
                    }
                }
                _ => {}
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::api::ToolSpec;

    #[test]
    fn assembles_tool_calls_and_keeps_thought_signatures() {
        let chunks = [
            json!({"model":"gemini-4-neon","choices":[{"index":0,"delta":{"role":"assistant","content":"Let me "}}]}),
            json!({"choices":[{"index":0,"delta":{"content":"look."}}]}),
            json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"id":"call_a","type":"function",
                "function":{"name":"bash","arguments":"{\"comm"}, "extra_content":{"google":{"thought_signature":"SIG"}}}]}}]}),
            json!({"choices":[{"index":0,"delta":{"tool_calls":[{"index":0,"function":{"arguments":"and\":\"ls\"}"}}]}}]}),
            json!({"choices":[{"index":0,"delta":{},"finish_reason":"tool_calls"}]}),
            json!({"choices":[],"usage":{"prompt_tokens":500,"completion_tokens":20,"prompt_tokens_details":{"cached_tokens":300}}}),
        ];
        let mut a = Assembler::default();
        for c in &chunks {
            a.feed(&c.to_string(), &|_| {}).unwrap();
        }
        a.feed("[DONE]", &|_| {}).unwrap();
        let r = a.finish().unwrap();
        assert_eq!(r.stop, Stop::ToolUse);
        assert_eq!(r.text, "Let me look.");
        assert_eq!(r.calls[0].input, json!({"command":"ls"}));
        assert_eq!(r.items[0]["tool_calls"][0]["extra_content"]["google"]["thought_signature"], "SIG");
        assert_eq!(r.usage.input_tokens, 200);
        assert_eq!(r.usage.cache_read_input_tokens, 300);
    }

    #[test]
    fn errors_in_the_stream() {
        let mut a = Assembler::default();
        let e = a.feed(r#"[{"error":{"code":429,"message":"Resource exhausted","status":"RESOURCE_EXHAUSTED"}}]"#, &|_| {}).unwrap_err();
        assert_eq!(e.status, 429);
        assert!(Assembler::default().finish().is_err());
    }

    #[test]
    fn body_strips_reasoning_but_not_signatures_for_gemini() {
        let items = vec![
            json!({"role":"user","content":"go"}),
            json!({"role":"assistant","content":null,"reasoning_content":"r",
                   "tool_calls":[{"id":"c","type":"function","function":{"name":"bash","arguments":"{}"},
                                  "extra_content":{"google":{"thought_signature":"SIG"}}}]}),
            json!({"role":"tool","tool_call_id":"c","content":"ok"}),
            json!({"role":"assistant","content":null}),
        ];
        let tools = vec![ToolSpec { name: "bash".into(), description: "d".into(), schema: json!({"type":"object"}) }];
        let req = Request { model: "gemini-4-neon", system: "sys", items: &items, tools: &tools, effort: "xhigh",
            max_tokens: 1, json_schema: None, session_id: "s", fallbacks: true, agentic: true };
        let b = body(&req, GEMINI_BASE);
        let m = b["messages"].as_array().unwrap();
        assert_eq!(m.len(), 4, "system + 3; the empty assistant reply is left out");
        assert!(m[2].get("reasoning_content").is_none());
        assert_eq!(m[2]["content"], "");
        assert_eq!(m[2]["tool_calls"][0]["extra_content"]["google"]["thought_signature"], "SIG");
        assert_eq!(b["reasoning_effort"], "xhigh", "Neon takes xhigh");
        assert!(b.get("fallbacks").is_none());
        for (model, effort, sent) in [("gemini-4-carbon", "xhigh", "high"), ("gemini-4-hydrogen", "max", "xhigh"), ("gemini-4-neon", "minimal", "low")] {
            let req = Request { model, effort, ..req };
            assert_eq!(body(&req, GEMINI_BASE)["reasoning_effort"], sent, "{model} {effort}");
        }
    }

    #[test]
    fn dialect_strip_keeps_signatures() {
        let mut items = vec![json!({"role":"assistant","reasoning_content":"r","tool_calls":[{"id":"c",
            "extra_content":{"google":{"thought_signature":"SIG"}}}]})];
        assert_eq!(ChatDialect.strip_reasoning(&mut items), 1);
        assert_eq!(items[0]["tool_calls"][0]["extra_content"]["google"]["thought_signature"], "SIG");
    }
}
