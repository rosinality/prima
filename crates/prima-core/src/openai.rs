//! OpenAI Responses API (GPT). The transcript is the `input` item list: messages, `reasoning` items with their
//! encrypted content, `function_call` and `function_call_output` items. Requests use `store: false`, so encrypted
//! reasoning is what carries the model's reasoning from turn to turn.

use async_trait::async_trait;
use serde_json::{Value, json};

use crate::api::{
    ApiError, Call, Dialect, EventSink, Model, ModelResponse, Request, Shown, Stop, StreamEvent, ToolResult, Usage,
    effort3, http, parse_arguments,
};

pub struct OpenAi {
    client: reqwest::Client,
    base: String,
    key: String,
}

impl OpenAi {
    pub fn new(base: &str, key: &str) -> Self {
        Self { client: reqwest::Client::new(), base: base.trim_end_matches('/').to_string(), key: key.to_string() }
    }
}

/// Item types whose IDs are not sent back: with store=false nothing refers to them, and a pooled upstream can
/// reject an ID minted on another connection (Freehand's observation).
const UNSENT_ID: [&str; 3] = ["message", "reasoning", "function_call"];

pub fn body(req: &Request<'_>) -> Value {
    let input: Vec<Value> = req
        .items
        .iter()
        // Reasoning verifies only by its encrypted content; one without it would fail every later request.
        .filter(|it| !(it["type"] == "reasoning" && it.get("encrypted_content").is_none_or(Value::is_null)))
        .map(|it| {
            let mut it = it.clone();
            if UNSENT_ID.contains(&it["type"].as_str().unwrap_or(""))
                && let Some(o) = it.as_object_mut() {
                    o.remove("id");
                }
            it
        })
        .collect();
    let mut body = json!({
        "model": req.model,
        "instructions": req.system,
        "input": input,
        "reasoning": {"effort": effort3(req.effort)},
        "store": false,
        "include": ["reasoning.encrypted_content"],
        "prompt_cache_key": req.session_id,
        "max_output_tokens": req.max_tokens,
    });
    if !req.tools.is_empty() {
        body["tools"] = req
            .tools
            .iter()
            .map(|t| json!({"type": "function", "name": t.name, "description": t.description, "parameters": t.schema}))
            .collect();
        body["parallel_tool_calls"] = json!(true);
    }
    if let Some(schema) = req.json_schema {
        body["text"] = json!({"format": {"type": "json_schema", "name": "verdict", "schema": schema, "strict": true}});
    }
    body
}

#[async_trait]
impl Model for OpenAi {
    fn dialect(&self) -> &dyn Dialect {
        &ResponsesDialect
    }

    fn request_body(&self, req: &Request<'_>) -> Option<Value> {
        let mut body = body(req);
        body["stream"] = json!(true);
        Some(body)
    }

    async fn send(&self, req: &Request<'_>, on_event: EventSink<'_>) -> Result<ModelResponse, ApiError> {
        let body = self.request_body(req).unwrap();
        let resp = self
            .client
            .post(format!("{}/responses", self.base))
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
    items: Vec<(u64, Value)>,
    last: Option<Value>,
}

impl Assembler {
    pub fn feed(&mut self, data: &str, on_event: EventSink<'_>) -> Result<(), ApiError> {
        if data.trim() == "[DONE]" {
            return Ok(());
        }
        let Ok(v) = serde_json::from_str::<Value>(data) else { return Ok(()) };
        match v["type"].as_str().unwrap_or("") {
            "response.output_text.delta" => on_event(StreamEvent::Text(v["delta"].as_str().unwrap_or_default().into())),
            "response.reasoning_summary_text.delta" => {
                on_event(StreamEvent::Thinking(v["delta"].as_str().unwrap_or_default().into()))
            }
            "response.output_item.done" => {
                let i = v["output_index"].as_u64().unwrap_or(self.items.len() as u64);
                self.items.push((i, v["item"].clone()));
            }
            "response.completed" | "response.incomplete" => self.last = Some(v["response"].clone()),
            "response.failed" => {
                let err = &v["response"]["error"];
                return Err(ApiError { status: status_for(err), body: json!({"error": err}).to_string(), retry_after_s: None });
            }
            "error" => {
                let err = if v["error"].is_object() { v["error"].clone() } else { v.clone() };
                return Err(ApiError { status: status_for(&err), body: json!({"error": err}).to_string(), retry_after_s: None });
            }
            _ => {}
        }
        Ok(())
    }

    pub fn finish(mut self) -> Result<ModelResponse, ApiError> {
        let Some(mut done) = self.last.take() else {
            return Err(ApiError::connection("the stream ended before response.completed"));
        };
        if !self.items.is_empty() {
            self.items.sort_by_key(|(i, _)| *i);
            done["output"] = Value::Array(self.items.into_iter().map(|(_, it)| it).collect());
        }
        Ok(response(&done))
    }
}

/// Errors inside a stream carry a code, not a status; give the loop one it can act on.
fn status_for(err: &Value) -> u16 {
    let code = err["code"].as_str().or(err["type"].as_str()).unwrap_or("");
    match code {
        "rate_limit_exceeded" => 429,
        "server_error" | "internal_error" => 500,
        "server_is_overloaded" | "overloaded" => 529,
        "context_length_exceeded" => 400,
        _ => 400,
    }
}

/// A response object (`response.completed`'s, or a non-streamed reply) as the loop needs it.
pub fn response(r: &Value) -> ModelResponse {
    let output = r["output"].as_array().cloned().unwrap_or_default();
    let mut items = vec![];
    let mut text = String::new();
    let mut calls = vec![];
    let mut refused = None;
    for it in output {
        match it["type"].as_str().unwrap_or("") {
            "reasoning" => {
                if it.get("encrypted_content").is_some_and(|e| !e.is_null()) {
                    items.push(it);
                }
            }
            "message" => {
                for p in it["content"].as_array().into_iter().flatten() {
                    match p["type"].as_str() {
                        Some("output_text") => text.push_str(p["text"].as_str().unwrap_or_default()),
                        Some("refusal") => refused = Some("refusal".to_string()),
                        _ => {}
                    }
                }
                items.push(it);
            }
            "function_call" => {
                calls.push(Call {
                    id: it["call_id"].as_str().unwrap_or_default().into(),
                    name: it["name"].as_str().unwrap_or_default().into(),
                    input: parse_arguments(it["arguments"].as_str().unwrap_or("")),
                });
                items.push(it);
            }
            _ => items.push(it),
        }
    }
    let reason = r["incomplete_details"]["reason"].as_str();
    let stop = if let Some(c) = refused.or_else(|| (reason == Some("content_filter")).then(|| "content_filter".to_string())) {
        Stop::Refusal(c)
    } else if r["status"] == "incomplete" && reason == Some("max_output_tokens") {
        Stop::MaxTokens
    } else if !calls.is_empty() {
        Stop::ToolUse
    } else {
        Stop::EndTurn
    };
    if matches!(stop, Stop::Refusal(_)) {
        items.clear();
    }
    let u = &r["usage"];
    let input = u["input_tokens"].as_u64().unwrap_or(0);
    let cached = u["input_tokens_details"]["cached_tokens"].as_u64().unwrap_or(0);
    let usage = Usage {
        // OpenAI counts cached tokens inside input_tokens.
        input_tokens: input.saturating_sub(cached),
        cache_read_input_tokens: cached,
        cache_creation_input_tokens: 0,
        output_tokens: u["output_tokens"].as_u64().unwrap_or(0),
    };
    ModelResponse {
        model: r["model"].as_str().unwrap_or_default().into(),
        items,
        text,
        calls,
        stop,
        usage,
        input_transformations: vec![],
    }
}

pub struct ResponsesDialect;

impl Dialect for ResponsesDialect {
    fn is_model_item(&self, item: &Value) -> bool {
        matches!(item["type"].as_str(), Some("reasoning" | "function_call" | "custom_tool_call")) || item["role"] == "assistant"
    }

    fn name(&self) -> &'static str {
        "openai"
    }

    fn image_block(&self) -> &'static str {
        r#"{"type": "input_image", "image_url": "data:image/png;base64,..."} in the content of a user message item"#
    }

    fn push_user_image(&self, items: &mut Vec<Value>, media_type: &str, base64: &str) {
        items.push(json!({"type": "message", "role": "user", "content": [{"type": "input_image", "image_url": format!("data:{media_type};base64,{base64}")}]}));
    }

    fn push_user_text(&self, items: &mut Vec<Value>, text: &str) {
        items.push(json!({"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]}));
    }

    fn push_results(&self, items: &mut Vec<Value>, results: &[ToolResult], note: Option<&str>) {
        for r in results {
            items.push(json!({"type": "function_call_output", "call_id": r.id, "output": r.output}));
        }
        if let Some(n) = note {
            items.push(json!({"type": "message", "role": "developer", "content": [{"type": "input_text", "text": n}]}));
        }
    }

    fn call_ids(&self, items: &[Value]) -> Vec<String> {
        items.iter().filter(|i| i["type"] == "function_call").filter_map(|i| i["call_id"].as_str().map(String::from)).collect()
    }

    fn open_calls(&self, items: &[Value]) -> Vec<String> {
        let answered: Vec<&str> =
            items.iter().filter(|i| i["type"] == "function_call_output").filter_map(|i| i["call_id"].as_str()).collect();
        self.call_ids(items).into_iter().filter(|id| !answered.contains(&id.as_str())).collect()
    }

    fn strip_reasoning(&self, items: &mut Vec<Value>) -> usize {
        let before = items.len();
        items.retain(|it| it["type"] != "reasoning");
        before - items.len()
    }

    fn validate(&self, items: &[Value]) -> anyhow::Result<()> {
        for (i, it) in items.iter().enumerate() {
            if !it.is_object() || (it.get("type").is_none() && it.get("role").is_none()) {
                anyhow::bail!("items[{i}] needs a type (message, reasoning, function_call, function_call_output)");
            }
        }
        Ok(())
    }

    fn display(&self, items: &[Value]) -> Vec<Shown> {
        let mut out = vec![];
        for it in items {
            match (it["type"].as_str(), it["role"].as_str()) {
                (Some("message") | None, Some(role @ ("user" | "assistant"))) => {
                    let t: String = match &it["content"] {
                        Value::String(s) => s.clone(),
                        c => c
                            .as_array()
                            .into_iter()
                            .flatten()
                            .filter_map(|p| p["text"].as_str())
                            .collect::<Vec<_>>()
                            .join("\n"),
                    };
                    out.push(if role == "user" { Shown::User(t) } else { Shown::Assistant(t) });
                }
                (Some("function_call"), _) => out.push(Shown::call(
                    it["call_id"].as_str().unwrap_or_default(),
                    parse_arguments(it["arguments"].as_str().unwrap_or("")),
                )),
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
    fn assembles_a_streamed_response() {
        let events = [
            json!({"type":"response.created","response":{"id":"r"}}),
            json!({"type":"response.reasoning_summary_text.delta","delta":"thinking"}),
            json!({"type":"response.output_item.done","output_index":0,
                   "item":{"type":"reasoning","id":"rs_1","summary":[],"encrypted_content":"ENC"}}),
            json!({"type":"response.output_text.delta","delta":"Hi"}),
            json!({"type":"response.output_item.done","output_index":2,
                   "item":{"type":"function_call","id":"fc_1","call_id":"call_1","name":"bash","arguments":"{\"command\":\"ls\"}"}}),
            json!({"type":"response.output_item.done","output_index":1,
                   "item":{"type":"message","id":"m","role":"assistant","content":[{"type":"output_text","text":"Hi"}]}}),
            json!({"type":"response.completed","response":{"status":"completed","model":"gpt-6.2-astra",
                   "usage":{"input_tokens":1000,"input_tokens_details":{"cached_tokens":800},"output_tokens":50}}}),
        ];
        let seen = std::sync::Mutex::new(vec![]);
        let mut a = Assembler::default();
        for e in &events {
            a.feed(&e.to_string(), &|ev| seen.lock().unwrap().push(format!("{ev:?}"))).unwrap();
        }
        let r = a.finish().unwrap();
        assert_eq!(r.stop, Stop::ToolUse);
        assert_eq!(r.text, "Hi");
        assert_eq!(r.calls[0].input, json!({"command":"ls"}));
        assert_eq!(r.items.iter().map(|i| i["type"].as_str().unwrap()).collect::<Vec<_>>(), ["reasoning", "message", "function_call"]);
        assert_eq!(r.usage, Usage { input_tokens: 200, cache_read_input_tokens: 800, cache_creation_input_tokens: 0, output_tokens: 50 });
        assert_eq!(seen.lock().unwrap().len(), 2);
    }

    #[test]
    fn incomplete_and_failed() {
        let r = response(&json!({"status":"incomplete","incomplete_details":{"reason":"max_output_tokens"},"output":[]}));
        assert_eq!(r.stop, Stop::MaxTokens);
        let mut a = Assembler::default();
        let e = a.feed(&json!({"type":"response.failed","response":{"error":{"code":"rate_limit_exceeded","message":"slow"}}}).to_string(), &|_| {}).unwrap_err();
        assert_eq!(e.status, 429);
        assert!(Assembler::default().finish().is_err());
    }

    #[test]
    fn body_drops_ids_and_unverifiable_reasoning() {
        let items = vec![
            json!({"type":"message","role":"user","content":[{"type":"input_text","text":"go"}]}),
            json!({"type":"reasoning","id":"rs_1","summary":[],"encrypted_content":"ENC"}),
            json!({"type":"reasoning","id":"rs_2","summary":[]}),
            json!({"type":"function_call","id":"fc_1","call_id":"c1","name":"bash","arguments":"{}"}),
            json!({"type":"function_call_output","call_id":"c1","output":"ok"}),
        ];
        let tools = vec![ToolSpec { name: "bash".into(), description: "d".into(), schema: json!({"type":"object"}) }];
        let req = Request { model: "gpt-6.2-astra", system: "sys", items: &items, tools: &tools, effort: "max", max_tokens: 1000,
            json_schema: None, session_id: "s1", fallbacks: true, agentic: true };
        let b = body(&req);
        let input = b["input"].as_array().unwrap();
        assert_eq!(input.len(), 4);
        assert!(input.iter().all(|i| i.get("id").is_none()));
        assert_eq!(b["reasoning"]["effort"], "high");
        assert_eq!(b["store"], false);
        assert_eq!(b["tools"][0]["parameters"]["type"], "object");
        assert!(b.get("fallbacks").is_none(), "Anthropic-only fields stay out");
    }

    #[test]
    fn dialect_round_trip() {
        let d = ResponsesDialect;
        let mut items = vec![];
        d.push_user_text(&mut items, "go");
        items.push(json!({"type":"function_call","call_id":"c1","name":"bash","arguments":"{\"command\":\"ls\"}"}));
        items.push(json!({"type":"function_call","call_id":"c2","name":"bash","arguments":"{}"}));
        assert_eq!(d.open_calls(&items), vec!["c1", "c2"]);
        d.push_results(&mut items, &[ToolResult { id: "c1".into(), output: "a".into(), is_error: false }], Some("[harness] m"));
        assert_eq!(d.open_calls(&items), vec!["c2"]);
        assert_eq!(items.last().unwrap()["role"], "developer");
        assert!(d.has_user_message(&items));
        assert_eq!(d.display(&items)[1], Shown::call("c1", json!({"command":"ls"})));
    }
}
