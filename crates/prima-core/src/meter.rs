//! The meter the model sees after every turn: context size, tokens, cost and time. It tells the model where it
//! stands, never what to do about it.

use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::api::Usage;

/// USD per million tokens: input, cache read, cache write, output; the second set applies to a whole request
/// whose input is above the threshold (OpenAI bills those at long-context rates). Anthropic list prices from the
/// Claude API docs (2026-11-03); OpenAI from Freehand's table (read 2026-10); Gemini from
/// aistudio.google.com/docs/pricing (read 2026-12-19, standard tier).
pub type Rates = [f64; 4];

#[allow(clippy::type_complexity)]
pub fn price(model: &str) -> Option<(Rates, Option<(u64, Rates)>)> {
    let m = model.rsplit('/').next().unwrap_or(model);
    let gpt = |a: [f64; 4], b: [f64; 4]| (a, Some((272_000, b)));
    let flat = |a: [f64; 4]| (a, None);
    Some(match m {
        _ if m.starts_with("claude-opus-5-5") => flat([4.0, 0.20, 5.0, 20.0]),
        _ if m.starts_with("claude-sonnet-5-5") => flat([2.0, 0.10, 2.5, 10.0]),
        _ if m.starts_with("claude-haiku-5-5") => (([0.10, 0.01, 0.125, 0.50]), Some((100_000, [0.50, 0.05, 0.625, 2.50]))),
        _ if m.starts_with("claude-fable-5-2") => flat([8.0, 0.20, 10.0, 40.0]),
        _ if m.starts_with("claude-opus-5") => flat([5.0, 0.50, 6.25, 25.0]),
        _ if m.starts_with("claude-sonnet-5") => flat([2.0, 0.20, 2.5, 10.0]),
        _ if m.starts_with("gpt-6.2-astra") => gpt([8.0, 0.40, 10.0, 40.0], [16.0, 0.80, 20.0, 60.0]),
        _ if m.starts_with("gpt-6.2-sol") || m.starts_with("gpt-6.1-sol") => gpt([2.0, 0.10, 2.5, 10.0], [4.0, 0.20, 5.0, 15.0]),
        _ if m.starts_with("gpt-6.1-terra") => gpt([1.0, 0.05, 1.25, 5.0], [2.0, 0.10, 2.5, 7.5]),
        _ if m.starts_with("gpt-6-astra") => gpt([10.0, 1.0, 12.5, 50.0], [20.0, 2.0, 25.0, 75.0]),
        _ if m.starts_with("gpt-6-sol") => gpt([2.0, 0.20, 2.5, 10.0], [4.0, 0.40, 5.0, 15.0]),
        _ if m.starts_with("gpt-6-luna") => gpt([0.10, 0.01, 0.125, 0.50], [0.20, 0.02, 0.25, 0.75]),
        _ if m.starts_with("gemini-4-neon") => flat([3.0, 0.15, 3.0, 15.0]),
        _ if m.starts_with("gemini-4-hydrogen") => flat([1.5, 0.075, 1.5, 7.5]),
        // Argon is retired: since 2026-12-15 its requests go to Carbon, at Carbon's price.
        _ if m.starts_with("gemini-4-carbon") || m.starts_with("gemini-4-argon") => flat([4.0, 0.20, 4.0, 20.0]),
        _ => return None,
    })
}

pub fn cost(model: &str, u: &Usage) -> Option<f64> {
    let (base, long) = price(model)?;
    let p = match long {
        Some((above, l)) if u.context() > above => l,
        _ => base,
    };
    Some(
        (u.input_tokens as f64 * p[0]
            + u.cache_read_input_tokens as f64 * p[1]
            + u.cache_creation_input_tokens as f64 * p[2]
            + u.output_tokens as f64 * p[3])
            / 1e6,
    )
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Totals {
    pub turn: u32,
    pub context_tokens: u64,
    pub input_tokens: u64,
    pub cached_tokens: u64,
    pub output_tokens: u64,
    pub cost_usd: f64,
    pub cost_known: bool,
    /// Spent by the auto-mode classifier, counted in cost_usd too.
    pub classifier_cost_usd: f64,
    /// Spent by subagents this session started, counted in cost_usd too.
    #[serde(default)]
    pub subagent_cost_usd: f64,
    pub elapsed_s: f64,
}

pub struct Meter {
    pub totals: Totals,
    started: Instant,
    base_elapsed: f64,
}

impl Meter {
    pub fn new(totals: Totals) -> Self {
        let base_elapsed = totals.elapsed_s;
        Self { totals: Totals { cost_known: true, ..totals }, started: Instant::now(), base_elapsed }
    }

    pub fn record(&mut self, model: &str, u: &Usage) {
        let t = &mut self.totals;
        t.context_tokens = u.context();
        t.input_tokens += u.context();
        t.cached_tokens += u.cache_read_input_tokens;
        t.output_tokens += u.output_tokens;
        match cost(model, u) {
            Some(c) => t.cost_usd += c,
            None => t.cost_known = false,
        }
    }

    /// A call made on the side (a compaction summary): its tokens and cost count, the context size stays.
    pub fn record_side(&mut self, model: &str, u: &Usage) {
        let context = self.totals.context_tokens;
        self.record(model, u);
        self.totals.context_tokens = context;
    }

    /// What a hook reported it spent (a summary it had written elsewhere).
    pub fn record_hook(&mut self, usd: f64) {
        self.totals.cost_usd += usd;
    }

    /// What subagents started from this session spent.
    pub fn record_subagents(&mut self, usd: f64) {
        self.totals.cost_usd += usd;
        self.totals.subagent_cost_usd += usd;
    }

    pub fn record_classifier(&mut self, model: &str, u: &Usage) {
        if let Some(c) = cost(model, u) {
            self.totals.cost_usd += c;
            self.totals.classifier_cost_usd += c;
        }
    }

    pub fn tick(&mut self) {
        self.totals.elapsed_s = self.base_elapsed + self.started.elapsed().as_secs_f64();
    }

    pub fn line(&mut self, window: Option<u64>) -> String {
        self.tick();
        let t = &self.totals;
        let window = window.map(|w| format!(" / {}", group(w))).unwrap_or_default();
        let cost = if t.cost_known { format!(" | ${:.2}", t.cost_usd) } else { String::new() };
        format!(
            "[harness] turn {} | context {}{} tokens | total in {} (cached {}) out {}{} | {:.1} min elapsed",
            t.turn,
            group(t.context_tokens),
            window,
            group(t.input_tokens),
            group(t.cached_tokens),
            group(t.output_tokens),
            cost,
            t.elapsed_s / 60.0
        )
    }
}

pub fn group(n: u64) -> String {
    let s = n.to_string();
    let mut out = String::new();
    for (i, c) in s.chars().enumerate() {
        if i > 0 && (s.len() - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(c);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn costs_and_line() {
        let u = Usage { input_tokens: 1000, output_tokens: 1000, cache_read_input_tokens: 1_000_000, cache_creation_input_tokens: 0 };
        let c = cost("claude-opus-5-5", &u).unwrap();
        assert!((c - (0.004 + 0.02 + 0.20)).abs() < 1e-9);
        let mut m = Meter::new(Totals::default());
        m.totals.turn = 3;
        m.record("claude-opus-5-5", &u);
        let line = m.line(Some(1_000_000));
        assert!(line.starts_with("[harness] turn 3 | context 1,001,000 / 1,000,000 tokens"), "{line}");
        assert_eq!(group(1234567), "1,234,567");
    }
}
