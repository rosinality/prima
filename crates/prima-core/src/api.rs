//! What the harness needs from a model service. The transcript stays in each service's own message format (so the
//! model edits what the API actually sees, and opaque reasoning goes back byte for byte); a [`Dialect`] knows how
//! to read and extend that format, and a [`Model`] sends it.

use async_trait::async_trait;
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct Usage {
    /// Input tokens not read from a cache.
    pub input_tokens: u64,
    pub output_tokens: u64,
    pub cache_read_input_tokens: u64,
    pub cache_creation_input_tokens: u64,
}

impl Usage {
    /// Anthropic's shape: input_tokens already excludes cached tokens.
    pub fn from_json(v: &Value) -> Self {
        let n = |k: &str| v.get(k).and_then(Value::as_u64).unwrap_or(0);
        Self {
            input_tokens: n("input_tokens"),
            output_tokens: n("output_tokens"),
            cache_read_input_tokens: n("cache_read_input_tokens"),
            cache_creation_input_tokens: n("cache_creation_input_tokens"),
        }
    }

    /// Later usage fields replace earlier ones where present (message_delta carries cumulative counts).
    pub fn merge(&mut self, v: &Value) {
        let set = |k: &str, f: &mut u64| {
            if let Some(n) = v.get(k).and_then(Value::as_u64) {
                *f = n;
            }
        };
        set("input_tokens", &mut self.input_tokens);
        set("output_tokens", &mut self.output_tokens);
        set("cache_read_input_tokens", &mut self.cache_read_input_tokens);
        set("cache_creation_input_tokens", &mut self.cache_creation_input_tokens);
    }

    /// Tokens of context the request carried.
    pub fn context(&self) -> u64 {
        self.input_tokens + self.cache_read_input_tokens + self.cache_creation_input_tokens
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Stop {
    EndTurn,
    ToolUse,
    MaxTokens,
    /// The service's safety system declined; the category when it gave one.
    Refusal(String),
}

#[derive(Debug, Clone, PartialEq)]
pub struct Call {
    pub id: String,
    pub name: String,
    /// The parsed arguments; a string when they were not valid JSON.
    pub input: Value,
}

#[derive(Debug, Clone)]
pub struct ModelResponse {
    pub model: String,
    /// What to append to the transcript, in the service's own format.
    pub items: Vec<Value>,
    pub text: String,
    pub calls: Vec<Call>,
    pub stop: Stop,
    pub usage: Usage,
    /// Anthropic: thinking blocks the API dropped (after a transcript edit), as reported.
    pub input_transformations: Vec<Value>,
}

#[derive(Debug, Clone)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    pub schema: Value,
}

#[derive(Debug, Clone)]
pub struct Request<'a> {
    pub model: &'a str,
    pub system: &'a str,
    pub items: &'a [Value],
    pub tools: &'a [ToolSpec],
    /// low, medium, high, xhigh or max; each service maps it to what it accepts.
    pub effort: &'a str,
    pub max_tokens: u32,
    /// Answer with JSON matching this schema (the classifier).
    pub json_schema: Option<&'a Value>,
    /// Routes the session to one prompt cache where the service supports it.
    pub session_id: &'a str,
    /// Anthropic: server-side refusal fallbacks.
    pub fallbacks: bool,
    /// The main loop (reasoning shown, transcript edits tolerated), as opposed to a one-off call.
    pub agentic: bool,
}

#[derive(Debug, Clone)]
pub struct ToolResult {
    pub id: String,
    pub output: String,
    pub is_error: bool,
}

/// One line of an earlier conversation, for showing it again.
#[derive(Debug, Clone, PartialEq)]
pub enum Shown {
    User(String),
    Assistant(String),
    /// A command: whether it ran and how it was decided, and its output and whether it succeeded, when known.
    Call { id: String, input: Value, ran: Option<bool>, how: Option<String>, result: Option<(String, bool)> },
    /// Something the harness did to the conversation (an edit, a compaction, a subagent's report).
    Note(String),
}

impl Shown {
    /// A command as a transcript shows it: what ran, not how it went.
    pub fn call(id: &str, input: Value) -> Self {
        Shown::Call { id: id.into(), input, ran: None, how: None, result: None }
    }
}

/// How one service's transcript format is read and extended.
pub trait Dialect: Send + Sync {
    fn name(&self) -> &'static str;
    /// How the model adds an image to its transcript, for the prompt.
    fn image_block(&self) -> &'static str;
    fn push_user_text(&self, items: &mut Vec<Value>, text: &str);
    /// An image (base64) in the person's message.
    fn push_user_image(&self, items: &mut Vec<Value>, media_type: &str, base64: &str);
    /// Tool results, then the harness's meter line.
    fn push_results(&self, items: &mut Vec<Value>, results: &[ToolResult], note: Option<&str>);
    /// Every tool call in the transcript.
    fn call_ids(&self, items: &[Value]) -> Vec<String>;
    /// Tool calls without a result (a turn cut off by an interrupt).
    fn open_calls(&self, items: &[Value]) -> Vec<String>;
    /// Whether an item is the model's (its reply, reasoning or tool call), as opposed to the person's side (their
    /// messages, tool results, the harness's notes). Compaction cuts only where the model's turn begins.
    fn is_model_item(&self, item: &Value) -> bool;
    /// Remove the model's earlier reasoning. Returns how much was removed.
    fn strip_reasoning(&self, items: &mut Vec<Value>) -> usize;
    /// Anthropic: remove the thinking blocks a response reported as dropped.
    fn remove_dropped(&self, _items: &mut [Value], _transformations: &[Value]) -> usize {
        0
    }
    /// Check an edited transcript before it is sent.
    fn validate(&self, items: &[Value]) -> anyhow::Result<()>;
    fn display(&self, items: &[Value]) -> Vec<Shown>;
    fn has_user_message(&self, items: &[Value]) -> bool {
        self.display(items).iter().any(|s| matches!(s, Shown::User(_)))
    }
}

#[derive(Debug, Clone)]
pub enum StreamEvent {
    Text(String),
    Thinking(String),
}

#[derive(Debug, Clone)]
pub struct ApiError {
    pub status: u16,
    pub body: String,
    pub retry_after_s: Option<f64>,
}

impl ApiError {
    pub fn connection(msg: impl Into<String>) -> Self {
        Self { status: 0, body: msg.into(), retry_after_s: None }
    }

    pub fn retryable(&self) -> bool {
        matches!(self.status, 0 | 408 | 409 | 429 | 500..=599)
    }

    pub fn context_overflow(&self) -> bool {
        let b = self.body.to_lowercase();
        matches!(self.status, 400 | 413)
            && [
                "prompt is too long",
                "context window",
                "context_length_exceeded",
                "maximum context length",
                "too many tokens",
                "exceeds the maximum number of tokens",
                "input token count",
            ]
            .iter()
            .any(|p| b.contains(p))
    }
}

impl std::fmt::Display for ApiError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        if self.status == 0 {
            write!(f, "connection failed: {}", self.body)
        } else {
            write!(f, "HTTP {}: {}", self.status, self.body.chars().take(2000).collect::<String>())
        }
    }
}

impl std::error::Error for ApiError {}

pub type EventSink<'a> = &'a (dyn Fn(StreamEvent) + Send + Sync);

#[async_trait]
pub trait Model: Send + Sync {
    fn dialect(&self) -> &dyn Dialect;
    async fn send(&self, req: &Request<'_>, on_event: EventSink<'_>) -> Result<ModelResponse, ApiError>;
    /// The body `send` sends for *req*, exactly (for the call trace); none where there is no wire.
    fn request_body(&self, _req: &Request<'_>) -> Option<Value> {
        None
    }
}

/// Parse tool-call arguments given as a JSON string.
pub fn parse_arguments(raw: &str) -> Value {
    if raw.trim().is_empty() {
        return Value::Object(Default::default());
    }
    serde_json::from_str(raw).unwrap_or_else(|_| Value::String(raw.to_string()))
}

/// Map a shared effort name to the three levels most services accept.
pub fn effort3(effort: &str) -> &'static str {
    match effort {
        "low" | "minimal" => "low",
        "medium" => "medium",
        _ => "high",
    }
}

/// HTTP helpers shared by the clients.
pub mod http {
    use super::ApiError;

    pub async fn error_from(resp: reqwest::Response) -> ApiError {
        let status = resp.status().as_u16();
        let retry_after_s =
            resp.headers().get("retry-after").and_then(|v| v.to_str().ok()).and_then(|s| s.parse::<f64>().ok());
        let body = resp.text().await.unwrap_or_default();
        ApiError { status, body, retry_after_s }
    }

    /// Cut one server-sent event (up to a blank line) off the front of the buffer.
    pub fn take_event(buf: &mut Vec<u8>) -> Option<Vec<u8>> {
        let lf = buf.windows(2).position(|w| w == b"\n\n").map(|p| (p, 2));
        let crlf = buf.windows(4).position(|w| w == b"\r\n\r\n").map(|p| (p, 4));
        let (pos, len) = match (lf, crlf) {
            (Some(a), Some(b)) => if a.0 <= b.0 { a } else { b },
            (Some(a), None) => a,
            (None, Some(b)) => b,
            (None, None) => return None,
        };
        let event = buf[..pos].to_vec();
        buf.drain(..pos + len);
        Some(event)
    }

    /// The `data:` lines of one event, joined.
    pub fn data_of(raw: &[u8]) -> String {
        String::from_utf8_lossy(raw)
            .lines()
            .filter_map(|l| l.strip_prefix("data:"))
            .map(|d| d.strip_prefix(' ').unwrap_or(d))
            .collect::<Vec<_>>()
            .join("\n")
    }

    /// Read a streamed response, handing each event's data to *feed*.
    pub async fn read_sse(
        resp: reqwest::Response,
        mut feed: impl FnMut(&str) -> Result<(), ApiError>,
    ) -> Result<(), ApiError> {
        use futures_util::StreamExt;
        let mut buf: Vec<u8> = Vec::new();
        let mut stream = resp.bytes_stream();
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.map_err(|e| ApiError::connection(format!("stream: {e}")))?;
            buf.extend_from_slice(&chunk);
            while let Some(event) = take_event(&mut buf) {
                let d = data_of(&event);
                if !d.is_empty() {
                    feed(&d)?;
                }
            }
        }
        if !buf.is_empty() {
            let d = data_of(&buf);
            if !d.is_empty() {
                feed(&d)?;
            }
        }
        Ok(())
    }
}

/// A provider chosen at run time.
#[async_trait]
impl Model for Box<dyn Model> {
    fn dialect(&self) -> &dyn Dialect {
        (**self).dialect()
    }
    async fn send(&self, req: &Request<'_>, on_event: EventSink<'_>) -> Result<ModelResponse, ApiError> {
        (**self).send(req, on_event).await
    }
    fn request_body(&self, req: &Request<'_>) -> Option<Value> {
        (**self).request_body(req)
    }
}
