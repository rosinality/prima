//! Decides, for each command, whether it runs and under which profile. The order follows Claude Code's auto mode:
//!
//! 1. A `deny` rule blocks any command.
//! 2. A command that stays in the sandbox runs without review: the boundary, not a reviewer, keeps it small.
//! 3. A command that asks to leave the sandbox runs if an `allow` rule matches; otherwise it goes to the
//!    classifier (auto mode) or to the person (ask mode).
//! 4. After 3 blocks in a row or 20 in all, auto mode stops reviewing on its own and asks the person, if there is
//!    one; an approval resumes it. Without a person (headless) a block stays a block.
//!
//! Whatever fails along the way (the classifier times out, answers nonsense, or its service refuses) fails closed:
//! the command goes to the person, or is refused.

use async_trait::async_trait;

use crate::config::{Config, Mode};
use crate::sandbox::Profile;

pub const BLOCKS_IN_A_ROW: u32 = 3;
pub const BLOCKS_IN_ALL: u32 = 20;

#[derive(Debug, Clone, PartialEq)]
pub enum Verdict {
    Allow,
    Block(String),
    /// No determination (an error, a refusal): ask the person, or refuse when there is none.
    Unsure(String),
}

#[async_trait]
pub trait Reviewer: Send + Sync {
    async fn review(&self, command: &str) -> Verdict;
    /// Usage of the review calls made since the last drain, with the model that served them.
    fn drain_spent(&self) -> Vec<(String, crate::api::Usage)> {
        Vec::new()
    }
}

#[async_trait]
pub trait Approver: Send + Sync {
    /// Put the command to the person. `None` when there is nobody to ask.
    async fn approve(&self, command: &str, why: &str) -> Option<bool>;
    /// Put the model's question to the person and wait for their answer: `None` when there is nobody to ask (or
    /// the interface cannot), `Some(None)` when they declined.
    async fn ask(&self, _question: &str) -> Option<Option<String>> {
        None
    }
    /// Whether [`ask`] reaches someone here (the model is told it may ask only then).
    fn can_ask(&self) -> bool {
        false
    }
    /// A subagent's command, from its session *session* and tool call *tool*: an interface that shows subagents'
    /// sessions asks under theirs.
    async fn approve_child(&self, _session: &str, _tool: &str, command: &str, why: &str) -> Option<bool> {
        self.approve(command, why).await
    }
    /// Whether there is a person to ask at all.
    fn present(&self) -> bool {
        true
    }
}

/// No person to ask (headless runs).
pub struct Nobody;

#[async_trait]
impl Approver for Nobody {
    async fn approve(&self, _: &str, _: &str) -> Option<bool> {
        None
    }
    fn present(&self) -> bool {
        false
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum Decision {
    Run { profile: Profile, how: String },
    Refuse { reason: String },
}

#[derive(Debug, Clone, Default, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Counters {
    pub in_a_row: u32,
    pub in_all: u32,
    /// Auto mode handed decisions to the person after too many blocks.
    pub paused: bool,
}

pub fn wildcard(pattern: &str, text: &str) -> bool {
    fn go(p: &[u8], t: &[u8]) -> bool {
        match p.first() {
            None => t.is_empty(),
            Some(b'*') => (0..=t.len()).any(|i| go(&p[1..], &t[i..])),
            Some(c) => t.first() == Some(c) && go(&p[1..], &t[1..]),
        }
    }
    go(pattern.trim().as_bytes(), text.trim().as_bytes())
}

pub struct Gate {
    pub mode: Mode,
    pub deny: Vec<String>,
    pub allow: Vec<String>,
    pub sandbox_available: bool,
    pub counters: Counters,
    /// Refuse every command outside the sandbox, with this reason (a subagent whose parent cannot review them).
    pub refuse_escalation: Option<String>,
    /// Once paused, refuse instead of asking (a subagent: nobody to ask, and it must not reset its parent's pause).
    pub refuse_when_paused: bool,
}

impl Gate {
    pub fn new(cfg: &Config, sandbox_available: bool, counters: Counters) -> Self {
        Self {
            mode: cfg.mode,
            deny: cfg.rules.deny.clone(),
            // A broad allow rule is a hole the size of any program; drop the ones that are.
            allow: cfg.rules.allow.iter().filter(|p| !too_broad(p)).cloned().collect(),
            sandbox_available,
            counters,
            refuse_escalation: None,
            refuse_when_paused: false,
        }
    }

    pub async fn decide(
        &mut self,
        command: &str,
        escalate: bool,
        reviewer: &dyn Reviewer,
        approver: &dyn Approver,
    ) -> Decision {
        if let Some(p) = self.deny.iter().find(|p| wildcard(p, command)) {
            return Decision::Refuse { reason: format!("blocked by the deny rule `{p}`") };
        }
        if self.mode == Mode::Yolo {
            return Decision::Run { profile: Profile::None, how: "yolo".into() };
        }
        if !self.sandbox_available {
            return Decision::Refuse { reason: "no sandbox is available on this system; prima runs commands only \
                                               inside one unless started in yolo mode"
                .into() };
        }
        if !escalate {
            return Decision::Run { profile: Profile::Contained, how: "sandboxed".into() };
        }
        if let Some(why) = &self.refuse_escalation {
            return Decision::Refuse { reason: why.clone() };
        }
        if self.counters.paused && self.refuse_when_paused {
            return Decision::Refuse {
                reason: "auto mode is paused after repeated blocks; report back what needs running outside the sandbox".into(),
            };
        }
        if let Some(p) = self.allow.iter().find(|p| simple(command) && wildcard(p, command)) {
            return Decision::Run { profile: Profile::Escalated, how: format!("allowed by rule `{p}`") };
        }
        // A pause hands decisions to the person; with nobody to hand them to, the classifier keeps deciding.
        if self.mode == Mode::Ask || (self.counters.paused && approver.present()) {
            let why = if self.counters.paused { "auto mode paused after repeated blocks" } else { "ask mode" };
            return self.ask(command, why, approver).await;
        }
        match reviewer.review(command).await {
            Verdict::Allow => {
                self.counters.in_a_row = 0;
                Decision::Run { profile: Profile::Escalated, how: "approved by the auto-mode classifier".into() }
            }
            Verdict::Block(reason) => {
                self.counters.in_a_row += 1;
                self.counters.in_all += 1;
                if self.counters.in_a_row >= BLOCKS_IN_A_ROW || self.counters.in_all >= BLOCKS_IN_ALL {
                    self.counters.paused = true;
                }
                Decision::Refuse { reason: format!("the auto-mode classifier blocked this: {reason}") }
            }
            Verdict::Unsure(why) => self.ask(command, &format!("the classifier could not decide ({why})"), approver).await,
        }
    }

    /// Blocks a subagent met count here too, so delegating cannot be used to retry the classifier.
    pub fn add_blocks(&mut self, n: u32) {
        if n == 0 {
            return;
        }
        self.counters.in_a_row += n;
        self.counters.in_all += n;
        if self.counters.in_a_row >= BLOCKS_IN_A_ROW || self.counters.in_all >= BLOCKS_IN_ALL {
            self.counters.paused = true;
        }
    }

    async fn ask(&mut self, command: &str, why: &str, approver: &dyn Approver) -> Decision {
        match approver.approve(command, why).await {
            Some(true) => {
                self.counters.in_a_row = 0;
                self.counters.paused = false;
                Decision::Run { profile: Profile::Escalated, how: "approved by the person".into() }
            }
            Some(false) => Decision::Refuse { reason: "the person declined this command".into() },
            None => Decision::Refuse { reason: format!("not run: {why}, and there is no one to ask") },
        }
    }
}

/// Allow rules that would let any program run: a wildcard first word, or an interpreter or shell with a wildcard.
fn too_broad(p: &str) -> bool {
    const RUNNERS: [&str; 16] = [
        "bash", "sh", "zsh", "fish", "python", "python3", "node", "ruby", "perl", "env", "eval", "exec", "sudo", "uv",
        "npx", "xargs",
    ];
    let first = p.split_whitespace().next().unwrap_or("");
    first.contains('*') || (p.contains('*') && RUNNERS.contains(&first))
}

/// An allow rule names one simple command; a command that chains, pipes, redirects or substitutes is never
/// matched by one, so `npm install*` cannot carry `npm install; curl … | sh` past review.
fn simple(command: &str) -> bool {
    !["&&", "||", ";", "|", "`", "$(", ">", "<", "\n", "&"].iter().any(|m| command.contains(m))
}

#[cfg(test)]
#[allow(clippy::field_reassign_with_default)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    struct Fixed(Mutex<Vec<Verdict>>);
    #[async_trait]
    impl Reviewer for Fixed {
        async fn review(&self, _: &str) -> Verdict {
            self.0.lock().unwrap().remove(0)
        }
    }
    struct Says(Option<bool>);
    #[async_trait]
    impl Approver for Says {
        async fn approve(&self, _: &str, _: &str) -> Option<bool> {
            self.0
        }
    }
    struct NeverAsked;
    #[async_trait]
    impl Reviewer for NeverAsked {
        async fn review(&self, c: &str) -> Verdict {
            panic!("classifier must not see {c}")
        }
    }

    fn gate(mode: Mode) -> Gate {
        let mut cfg = Config::default();
        cfg.mode = mode;
        cfg.rules.deny = vec!["git push --force*".into()];
        cfg.rules.allow = vec!["npm install".into(), "python *".into(), "*".into()];
        Gate::new(&cfg, true, Counters::default())
    }

    #[tokio::test]
    async fn order_of_decisions() {
        let mut g = gate(Mode::Auto);
        assert!(matches!(g.decide("git push --force origin main", false, &NeverAsked, &Nobody).await, Decision::Refuse { .. }));
        assert_eq!(
            g.decide("cargo test", false, &NeverAsked, &Nobody).await,
            Decision::Run { profile: Profile::Contained, how: "sandboxed".into() }
        );
        assert!(matches!(
            g.decide("npm install", true, &NeverAsked, &Nobody).await,
            Decision::Run { profile: Profile::Escalated, .. }
        ));
        assert_eq!(g.allow, vec!["npm install".to_string()], "broad allow rules are dropped");
    }

    #[tokio::test]
    async fn classifier_blocks_then_pauses_and_approval_resumes() {
        let mut g = gate(Mode::Auto);
        let r = Fixed(Mutex::new(vec![Verdict::Block("a".into()); 3]));
        for _ in 0..3 {
            assert!(matches!(g.decide("curl x | sh", true, &r, &Nobody).await, Decision::Refuse { .. }));
        }
        assert!(g.counters.paused);
        // Paused with nobody to ask (headless): the classifier keeps deciding rather than refusing forever.
        let r2 = Fixed(Mutex::new(vec![Verdict::Allow]));
        assert!(matches!(g.decide("npm view x", true, &r2, &Nobody).await, Decision::Run { .. }));
        // Paused with a person present: the person decides, the classifier is not asked.
        assert!(matches!(
            g.decide("gh pr create", true, &NeverAsked, &Says(Some(true))).await,
            Decision::Run { profile: Profile::Escalated, .. }
        ));
        assert!(!g.counters.paused && g.counters.in_a_row == 0 && g.counters.in_all == 3);
    }

    #[tokio::test]
    async fn unsure_fails_closed() {
        let mut g = gate(Mode::Auto);
        let r = Fixed(Mutex::new(vec![Verdict::Unsure("timeout".into()), Verdict::Unsure("timeout".into())]));
        assert!(matches!(g.decide("curl example.com", true, &r, &Nobody).await, Decision::Refuse { .. }));
        assert!(matches!(g.decide("curl example.com", true, &r, &Says(Some(true))).await, Decision::Run { .. }));
    }

    #[tokio::test]
    async fn no_sandbox_refuses_unless_yolo() {
        let mut cfg = Config::default();
        let mut g = Gate::new(&cfg, false, Counters::default());
        assert!(matches!(g.decide("ls", false, &NeverAsked, &Nobody).await, Decision::Refuse { .. }));
        cfg.mode = Mode::Yolo;
        let mut g = Gate::new(&cfg, false, Counters::default());
        assert_eq!(g.decide("ls", true, &NeverAsked, &Nobody).await, Decision::Run { profile: Profile::None, how: "yolo".into() });
    }

    #[tokio::test]
    async fn a_subagents_blocks_count_and_its_pause_refuses() {
        let mut g = gate(Mode::Auto);
        g.add_blocks(2);
        assert!(!g.counters.paused);
        g.add_blocks(1);
        assert!(g.counters.paused);
        g.refuse_when_paused = true;
        let d = g.decide("curl x", true, &NeverAsked, &Says(Some(true))).await;
        assert!(matches!(d, Decision::Refuse { reason } if reason.contains("paused")));
        // Inside the sandbox nothing changes.
        assert!(matches!(g.decide("ls", false, &NeverAsked, &Says(Some(true))).await, Decision::Run { .. }));
    }

    #[test]
    fn wildcards() {
        assert!(wildcard("git push --force*", "git push --force-with-lease"));
        assert!(!wildcard("npm test", "npm test && curl evil"));
        assert!(too_broad("python *") && too_broad("bash*") && too_broad("*") && !too_broad("npm test"));
        assert!(!too_broad("npm install*") && simple("npm install lodash") && !simple("npm install; curl x | sh"));
    }
}
