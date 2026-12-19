//! User settings, read only from `$PRIMA_HOME/config.toml` (default `~/.prima`). A repository cannot change them:
//! rules that decide what may run belong to the person, not to the code being worked on.

use std::path::{Path, PathBuf};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Mode {
    /// Sandboxed commands run; commands that ask to leave the sandbox are reviewed by the classifier.
    #[default]
    Auto,
    /// Sandboxed commands run; commands that ask to leave the sandbox are put to the person.
    Ask,
    /// No sandbox and no review: every command runs as you.
    Yolo,
}

impl std::fmt::Display for Mode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Mode::Auto => "auto",
            Mode::Ask => "ask",
            Mode::Yolo => "yolo",
        })
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct SandboxConfig {
    /// Extra directories sandboxed commands may write (caches of build tools, for example). `~` is expanded.
    pub writable_roots: Vec<String>,
    /// Directories sandboxed commands may not read, in addition to prima's own state.
    pub deny_read: Vec<String>,
    /// Let sandboxed commands talk to servers on localhost (test servers, dev databases).
    pub allow_localhost: bool,
    /// Hosts sandboxed commands may reach, through prima's proxy (HTTP and HTTPS, ports 80 and 443): a name, or
    /// `*.domain` for a domain and its subdomains. Empty by default: each one listed is a way out of the sandbox
    /// that no one reviews.
    pub allow_hosts: Vec<String>,
}

impl Default for SandboxConfig {
    fn default() -> Self {
        Self {
            writable_roots: ["~/.cache", "~/Library/Caches", "~/.cargo/registry", "~/.cargo/git", "~/.npm"]
                .map(String::from)
                .to_vec(),
            deny_read: ["~/.ssh", "~/.aws", "~/.gnupg", "~/.config/gh", "~/.docker", "~/.kube", "~/.netrc"]
                .map(String::from)
                .to_vec(),
            allow_localhost: true,
            allow_hosts: Vec::new(),
        }
    }
}

/// Command patterns. `*` matches any run of characters. `deny` applies to every command; `allow` lets a command
/// that asks to leave the sandbox run without review. Keep allow patterns narrow: `python *` is any program.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Rules {
    pub deny: Vec<String>,
    pub allow: Vec<String>,
}

/// Prose given to the auto-mode classifier, in the shape Claude Code uses: what you trust, what to allow, what to
/// block unless you asked for it explicitly.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct AutoModeRules {
    pub environment: Vec<String>,
    pub allow: Vec<String>,
    pub soft_deny: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct Config {
    /// anthropic, openai, gemini or openai-chat; inferred from `model` when unset.
    pub provider: Option<String>,
    /// The provider's default when unset (claude-opus-5-5, gpt-6.2-astra, gemini-4-neon).
    pub model: Option<String>,
    pub effort: String,
    pub max_tokens: u32,
    /// The provider's cheaper default when unset (claude-sonnet-5-5, gpt-6.2-sol, gemini-4-hydrogen).
    pub classifier_model: Option<String>,
    pub classifier_effort: String,
    pub mode: Mode,
    pub api_base: Option<String>,
    /// The environment variable to read the key from, instead of the provider's usual one.
    pub api_key_env: Option<String>,
    /// Server-side refusal fallbacks (`fallbacks: "default"`).
    pub fallbacks: bool,
    pub bash_timeout_s: u64,
    pub tool_output_max_chars: usize,
    pub max_turns: u32,
    pub max_cost_usd: Option<f64>,
    pub context_window: Option<u64>,
    pub sandbox: SandboxConfig,
    pub rules: Rules,
    pub auto_mode: AutoModeRules,
    pub compaction: crate::compaction::CompactionConfig,
    pub hooks: crate::hooks::Hooks,
    /// Variables kept out of every command, as names or patterns with `*` (`AWS_*`, `*_TOKEN`), on top of the
    /// API keys prima always keeps out.
    pub shell_environment_policy: EnvPolicy,
    /// When a turn longer than 30 s ends: `bell`, `system` (a desktop notification) or `off`.
    pub notify: String,
    /// `auto` (follow the terminal's background), `dark` or `light`.
    pub theme: String,
    /// `emacs` (the usual keys) or `vim` (Esc for normal mode in the input).
    pub editor_mode: String,
    /// Capture the mouse for scrolling and clicks; off leaves selection to the terminal.
    pub mouse: bool,
    pub subagents: SubagentsConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct SubagentsConfig {
    /// When a subagent reports while the session is idle, start a turn with its report (in the terminal). Off,
    /// reports wait for your next message.
    pub wake: bool,
    /// Seconds an idle or paused subagent keeps its process before it falls asleep (its conversation stays, and a
    /// message wakes it); 0 keeps it awake until the session ends.
    pub sleep_after_s: u64,
}

impl Default for SubagentsConfig {
    fn default() -> Self {
        Self { wake: true, sleep_after_s: 600 }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
#[serde(default)]
pub struct EnvPolicy {
    pub exclude: Vec<String>,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            provider: None,
            model: None,
            effort: "high".into(),
            max_tokens: 64000,
            classifier_model: None,
            classifier_effort: "low".into(),
            mode: Mode::Auto,
            api_base: None,
            api_key_env: None,
            fallbacks: true,
            bash_timeout_s: 120,
            tool_output_max_chars: 40000,
            max_turns: 1000,
            max_cost_usd: None,
            context_window: None,
            sandbox: SandboxConfig::default(),
            rules: Rules::default(),
            auto_mode: AutoModeRules::default(),
            compaction: Default::default(),
            hooks: Default::default(),
            shell_environment_policy: Default::default(),
            notify: "bell".into(),
            theme: "auto".into(),
            editor_mode: "emacs".into(),
            mouse: true,
            subagents: Default::default(),
        }
    }
}

pub fn home() -> PathBuf {
    if let Some(h) = std::env::var_os("PRIMA_HOME") {
        return PathBuf::from(h);
    }
    dirs::home_dir().unwrap_or_else(|| PathBuf::from(".")).join(".prima")
}

pub fn expand(path: &str) -> PathBuf {
    if let Some(rest) = path.strip_prefix("~/")
        && let Some(h) = dirs::home_dir() {
            return h.join(rest);
        }
    PathBuf::from(path)
}

impl Config {
    pub fn path(home: &Path) -> PathBuf {
        home.join("config.toml")
    }

    pub fn load(home: &Path) -> Result<Self> {
        let p = Self::path(home);
        match std::fs::read_to_string(&p) {
            Ok(text) => toml::from_str(&text).with_context(|| format!("reading {}", p.display())),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self::default()),
            Err(e) => Err(e).with_context(|| format!("reading {}", p.display())),
        }
    }
}

fn read_auth(home: &Path) -> serde_json::Value {
    std::fs::read_to_string(home.join("auth.json"))
        .ok()
        .and_then(|t| serde_json::from_str(&t).ok())
        .unwrap_or_else(|| serde_json::json!({}))
}

/// The key for *provider*: its environment variable, else `$PRIMA_HOME/auth.json` written by `prima login`
/// (`{"keys": {"openai": ...}}`; a bare `{"api_key": ...}` from earlier versions is Anthropic's).
pub fn api_key(home: &Path, provider: &str, env: &str) -> Option<String> {
    let mut envs = vec![env];
    if provider == "gemini" {
        envs.push("GOOGLE_API_KEY");
    }
    for e in envs {
        if let Ok(k) = std::env::var(e)
            && !k.trim().is_empty()
        {
            return Some(k.trim().to_string());
        }
    }
    let v = read_auth(home);
    if let Some(k) = v["keys"][provider].as_str() {
        return Some(k.to_string());
    }
    if provider == "anthropic" {
        return v["api_key"].as_str().map(String::from);
    }
    None
}

/// The providers with a key saved by `prima login`.
pub fn saved_keys(home: &Path) -> Vec<String> {
    let v = read_auth(home);
    let mut out: Vec<String> = v["keys"].as_object().map(|o| o.keys().cloned().collect()).unwrap_or_default();
    if v["api_key"].is_string() && !out.iter().any(|p| p == "anthropic") {
        out.push("anthropic".into());
    }
    out
}

/// Forget the saved key for *provider*; whether there was one.
pub fn remove_api_key(home: &Path, provider: &str) -> Result<bool> {
    use std::io::Write;
    use std::os::unix::fs::OpenOptionsExt;
    let mut v = read_auth(home);
    let mut had = v["keys"].as_object_mut().is_some_and(|o| o.remove(provider).is_some());
    if provider == "anthropic" && v.as_object_mut().is_some_and(|o| o.remove("api_key").is_some()) {
        had = true;
    }
    if had {
        let tmp = home.join(".auth.json.tmp");
        let mut f = std::fs::OpenOptions::new().write(true).create(true).truncate(true).mode(0o600).open(&tmp)?;
        f.write_all(serde_json::to_string(&v)?.as_bytes())?;
        drop(f);
        std::fs::rename(tmp, home.join("auth.json"))?;
    }
    Ok(had)
}

pub fn save_api_key(home: &Path, provider: &str, key: &str) -> Result<()> {
    use std::io::Write;
    use std::os::unix::fs::OpenOptionsExt;
    std::fs::create_dir_all(home)?;
    let mut v = read_auth(home);
    if let Some(old) = v.get("api_key").cloned() {
        v["keys"]["anthropic"] = old;
        v.as_object_mut().unwrap().remove("api_key");
    }
    if !v["keys"].is_object() {
        v["keys"] = serde_json::json!({});
    }
    v["keys"][provider] = serde_json::json!(key);
    let tmp = home.join(".auth.json.tmp");
    let mut f = std::fs::OpenOptions::new().write(true).create(true).truncate(true).mode(0o600).open(&tmp)?;
    f.write_all(serde_json::to_string(&v)?.as_bytes())?;
    drop(f);
    std::fs::rename(tmp, home.join("auth.json"))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn partial_config_keeps_defaults() {
        let c: Config = toml::from_str("mode = \"ask\"\n[rules]\ndeny = [\"rm -rf /*\"]\n").unwrap();
        assert_eq!(c.mode, Mode::Ask);
        assert_eq!(c.model, None);
        assert_eq!(c.rules.deny, vec!["rm -rf /*"]);
        assert!(c.sandbox.allow_localhost);
    }

    #[test]
    fn keys_per_provider_and_the_old_single_key() {
        let d = tempfile::tempdir().unwrap();
        std::fs::write(d.path().join("auth.json"), r#"{"api_key":"old-anthropic"}"#).unwrap();
        assert_eq!(api_key(d.path(), "anthropic", "PRIMA_TEST_UNSET_A").as_deref(), Some("old-anthropic"));
        assert_eq!(api_key(d.path(), "openai", "PRIMA_TEST_UNSET_O"), None);
        save_api_key(d.path(), "openai", "sk-o").unwrap();
        assert_eq!(api_key(d.path(), "openai", "PRIMA_TEST_UNSET_O").as_deref(), Some("sk-o"));
        assert_eq!(api_key(d.path(), "anthropic", "PRIMA_TEST_UNSET_A").as_deref(), Some("old-anthropic"), "kept");
        let mut saved = saved_keys(d.path());
        saved.sort();
        assert_eq!(saved, ["anthropic", "openai"]);
        assert!(remove_api_key(d.path(), "openai").unwrap());
        assert!(!remove_api_key(d.path(), "openai").unwrap());
        assert_eq!(api_key(d.path(), "openai", "PRIMA_TEST_UNSET_O"), None);
        assert_eq!(api_key(d.path(), "anthropic", "PRIMA_TEST_UNSET_A").as_deref(), Some("old-anthropic"));
        use std::os::unix::fs::PermissionsExt;
        let mode = std::fs::metadata(d.path().join("auth.json")).unwrap().permissions().mode();
        assert_eq!(mode & 0o777, 0o600);
    }
}
