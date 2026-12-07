//! Optional compaction, off unless `[compaction] enabled = true`: when the context grows past a threshold, the older
//! part of the transcript is replaced by a summary the same model writes. The model still manages its own context
//! by editing the transcript; this is a backstop near the window's edge, as in Freehand.
//!
//! The cut falls where the model's turn begins after something on the person's side (a message or tool results),
//! so every tool call kept still has its result after it, in every provider's format. The original transcript is
//! archived before anything is replaced, and a summary that fails, is cut off or does not shrink the context
//! replaces nothing.

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::api::Dialect;

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct CompactionConfig {
    pub enabled: bool,
    /// Summarize when the context passes this many tokens; unset, the model's window minus `reserve_tokens`. The
    /// smaller of the two applies when both are known.
    pub threshold_tokens: Option<u64>,
    pub reserve_tokens: u64,
    /// Recent tokens kept as they are, rounded to a turn boundary.
    pub keep_recent_tokens: u64,
    /// The model that writes the summary, from the session's provider; unset, the session's own model.
    pub model: Option<String>,
}

impl Default for CompactionConfig {
    fn default() -> Self {
        Self { enabled: false, threshold_tokens: None, reserve_tokens: 16384, keep_recent_tokens: 20000, model: None }
    }
}

impl CompactionConfig {
    pub fn threshold(&self, window: Option<u64>) -> Option<u64> {
        if !self.enabled {
            return None;
        }
        let from_window = window.map(|w| w.saturating_sub(self.reserve_tokens));
        match (self.threshold_tokens, from_window) {
            (Some(t), Some(w)) => Some(t.min(w)),
            (t, w) => t.or(w),
        }
    }
}

pub const PROMPT: &str = "You summarize the earlier part of a coding agent's working session so the agent can carry \
on from the summary alone. The session so far is given as JSON in the agent's own transcript format; long tool \
outputs are cut. Write a summary with these headings:\n\
## Requests: what the person asked for, in their own words where they matter, including corrections and preferences\n\
## Done: what has been done, with the files created or changed (full paths) and the commands that matter\n\
## Findings: facts learned about the code, the environment and what failed, with exact names, numbers and errors\n\
## State: where the work stands now, and what is unfinished\n\
## Next: the next steps that were planned\n\
If the transcript opens with an earlier summary, fold it in. Keep exact identifiers, paths and values; leave out \
pleasantries and anything since superseded. Write only the summary.";

/// The summarizer's instructions: `$PRIMA_HOME/prompts/compaction.md` when the person has written one, else
/// [`PROMPT`]. Only the person's own: commands cannot write prima's home.
pub fn prompt(home: &std::path::Path) -> String {
    std::fs::read_to_string(home.join("prompts/compaction.md"))
        .ok()
        .filter(|t| !t.trim().is_empty())
        .unwrap_or_else(|| PROMPT.to_string())
}

/// A rough token count: four characters a token.
pub fn estimate(items: &[Value]) -> u64 {
    items.iter().map(|i| i.to_string().len() as u64 / 4).sum()
}

/// Where to cut: the index the kept part starts at. Kept turns start with the model's item right after one on the
/// person's side. The part summarized must be worth more than `overhead` (what replaces it: the context block and
/// the summary), or no summary is asked for at all; within that, at least `keep` recent tokens stay when they can,
/// fewer when keeping that many would leave too little to summarize.
pub fn cut(dialect: &dyn Dialect, items: &[Value], keep: u64, overhead: u64) -> Option<usize> {
    let starts: Vec<usize> =
        (1..items.len()).filter(|&k| dialect.is_model_item(&items[k]) && !dialect.is_model_item(&items[k - 1])).collect();
    let mut suffix = vec![0u64; items.len() + 1];
    for k in (0..items.len()).rev() {
        suffix[k] = suffix[k + 1] + items[k].to_string().len() as u64 / 4;
    }
    let worth = |k: usize| suffix[0] - suffix[k] > overhead;
    starts.iter().rev().find(|&&k| suffix[k] >= keep && worth(k)).or_else(|| starts.iter().find(|&&k| worth(k))).copied()
}

/// The part to summarize, as text for the summarizer: reasoning removed, long strings (tool output, images) cut.
pub fn render_old(dialect: &dyn Dialect, items: &[Value]) -> String {
    fn clip(v: &mut Value) {
        match v {
            Value::String(s) if s.chars().count() > 2000 => {
                let n = s.chars().count();
                *s = format!("{}…[{} more characters]", s.chars().take(2000).collect::<String>(), n - 2000);
            }
            Value::Array(a) => a.iter_mut().for_each(clip),
            Value::Object(o) => o.values_mut().for_each(clip),
            _ => {}
        }
    }
    let mut old = items.to_vec();
    dialect.strip_reasoning(&mut old);
    old.iter_mut().for_each(clip);
    serde_json::to_string_pretty(&old).unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::anthropic::AnthropicDialect;
    use crate::chat::ChatDialect;
    use crate::openai::ResponsesDialect;
    use serde_json::json;

    fn big(n: usize) -> String {
        "x".repeat(n)
    }

    #[test]
    fn threshold_takes_the_smaller_and_is_off_by_default() {
        let mut c = CompactionConfig::default();
        assert_eq!(c.threshold(Some(200_000)), None);
        c.enabled = true;
        assert_eq!(c.threshold(Some(200_000)), Some(200_000 - 16384));
        c.threshold_tokens = Some(100_000);
        assert_eq!(c.threshold(Some(200_000)), Some(100_000));
        assert_eq!(c.threshold(None), Some(100_000));
        c.threshold_tokens = None;
        assert_eq!(c.threshold(None), None);
    }

    #[test]
    fn anthropic_cuts_before_an_assistant_turn() {
        let items = vec![
            json!({"role": "user", "content": [{"type": "text", "text": "task"}]}),
            json!({"role": "assistant", "content": [{"type": "tool_use", "id": "1", "name": "bash", "input": {"command": big(4000)}}]}),
            json!({"role": "user", "content": [{"type": "tool_result", "tool_use_id": "1", "content": big(4000)}]}),
            json!({"role": "assistant", "content": [{"type": "tool_use", "id": "2", "name": "bash", "input": {"command": "ls"}}]}),
            json!({"role": "user", "content": [{"type": "tool_result", "tool_use_id": "2", "content": "a"}]}),
        ];
        let d = AnthropicDialect;
        assert_eq!(cut(&d, &items, 10, 0), Some(3));
        // Wanting to keep more than the last turn holds moves the cut back to an earlier turn.
        assert_eq!(cut(&d, &items, 1500, 0), Some(1));
        assert_eq!(cut(&d, &items[..1], 10, 0), None);
        // Unless that leaves too little to summarize: then fewer recent tokens are kept.
        assert_eq!(cut(&d, &items, 1500, 500), Some(3));
        // And when no cut is worth a summary, none is asked for.
        assert_eq!(cut(&d, &items, 10, 100_000), None);
    }

    #[test]
    fn responses_cut_keeps_reasoning_with_its_call() {
        let items = vec![
            json!({"type": "message", "role": "user", "content": [{"type": "input_text", "text": "task"}]}),
            json!({"type": "reasoning", "encrypted_content": "E"}),
            json!({"type": "function_call", "call_id": "1", "name": "bash", "arguments": "{}"}),
            json!({"type": "function_call_output", "call_id": "1", "output": big(4000)}),
            json!({"type": "message", "role": "developer", "content": [{"type": "input_text", "text": "[harness] turn 1"}]}),
            json!({"type": "reasoning", "encrypted_content": "F"}),
            json!({"type": "function_call", "call_id": "2", "name": "bash", "arguments": "{}"}),
            json!({"type": "function_call_output", "call_id": "2", "output": "ok"}),
        ];
        assert_eq!(cut(&ResponsesDialect, &items, 5, 0), Some(5));
    }

    #[test]
    fn chat_cut_is_before_an_assistant_message() {
        let items = vec![
            json!({"role": "user", "content": "task"}),
            json!({"role": "assistant", "content": null, "tool_calls": [{"id": "1", "type": "function", "function": {"name": "bash", "arguments": "{}"}}]}),
            json!({"role": "tool", "tool_call_id": "1", "content": big(4000)}),
            json!({"role": "assistant", "content": "done"}),
        ];
        assert_eq!(cut(&ChatDialect, &items, 1, 0), Some(3));
    }

    #[test]
    fn old_part_loses_reasoning_and_long_output() {
        let items = vec![
            json!({"role": "assistant", "content": [{"type": "thinking", "thinking": "secret plan", "signature": "s"},
                                                    {"type": "text", "text": "ok"}]}),
            json!({"role": "user", "content": [{"type": "tool_result", "tool_use_id": "1", "content": big(5000)}]}),
        ];
        let text = render_old(&AnthropicDialect, &items);
        assert!(!text.contains("secret plan"));
        assert!(text.contains("…[3000 more characters]"));
    }
}
