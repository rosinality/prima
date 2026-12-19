//! A scripted model for tests. It speaks the Anthropic dialect: each call builds the real Anthropic request body,
//! hands it to the next step, and records it.

use std::sync::Mutex;

use async_trait::async_trait;
use serde_json::{Value, json};

use crate::anthropic::{self, AnthropicDialect};
use crate::api::{ApiError, Dialect, EventSink, Model, ModelResponse, Request, StreamEvent, Usage};

pub type Step = Box<dyn Fn(&Value) -> Result<ModelResponse, ApiError> + Send + Sync>;

#[derive(Default)]
pub struct Scripted {
    steps: Mutex<Vec<Step>>,
    pub requests: Mutex<Vec<(Value, Vec<String>)>>,
}

impl Scripted {
    pub fn new(steps: Vec<Step>) -> Self {
        Self { steps: Mutex::new(steps), requests: Mutex::new(vec![]) }
    }
    pub fn requests(&self) -> Vec<Value> {
        self.requests.lock().unwrap().iter().map(|(b, _)| b.clone()).collect()
    }
}

/// A reply with these content blocks; the stop reason comes from them unless *stop* says otherwise.
pub fn reply(content: Vec<Value>, stop: &str) -> ModelResponse {
    let usage = Usage { input_tokens: 100, output_tokens: 20, ..Default::default() };
    let mut r = anthropic::response(content, Some(stop), None, usage);
    r.model = "claude-opus-5-5".into();
    r
}

pub fn text(t: &str) -> Step {
    let t = t.to_string();
    Box::new(move |_| Ok(reply(vec![json!({"type": "text", "text": t})], "end_turn")))
}

pub fn bash(id: &str, input: Value) -> Step {
    let id = id.to_string();
    Box::new(move |_| {
        Ok(reply(
            vec![
                json!({"type": "thinking", "thinking": "plan", "signature": "sig"}),
                json!({"type": "tool_use", "id": id, "name": "bash", "input": input}),
            ],
            "tool_use",
        ))
    })
}

#[async_trait]
impl Model for Scripted {
    fn dialect(&self) -> &dyn Dialect {
        &AnthropicDialect
    }

    fn request_body(&self, req: &Request<'_>) -> Option<Value> {
        Some(anthropic::body(req).0)
    }

    async fn send(&self, req: &Request<'_>, on_event: EventSink<'_>) -> Result<ModelResponse, ApiError> {
        let (body, betas) = anthropic::body(req);
        self.requests.lock().unwrap().push((body.clone(), betas.iter().map(|s| s.to_string()).collect()));
        let step = {
            let mut s = self.steps.lock().unwrap();
            if s.is_empty() {
                return Err(ApiError { status: 500, body: "script exhausted".into(), retry_after_s: None });
            }
            s.remove(0)
        };
        let r = step(&body)?;
        if !r.text.is_empty() {
            on_event(StreamEvent::Text(r.text.clone()));
        }
        Ok(r)
    }
}
