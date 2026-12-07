//! Which service a session talks to. A provider is named in settings or inferred from the model's name
//! (`claude-…` Anthropic, `gpt-…` OpenAI, `gemini-…` Google); each has a default model, a cheaper default for the
//! auto-mode classifier, an API address and the environment variable its key may come from.

use anyhow::{Result, bail};

use crate::anthropic::Anthropic;
use crate::api::Model;
use crate::chat::{Chat, GEMINI_BASE};
use crate::config::Config;
use crate::openai::OpenAi;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kind {
    Anthropic,
    OpenAi,
    Chat,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Spec {
    /// anthropic, openai, gemini or openai-chat; also the key's name in auth.json.
    pub name: String,
    pub kind: Kind,
    pub api_base: String,
    pub key_env: String,
    pub model: String,
    pub classifier_model: String,
}

/// Environment variables that hold model-service keys; none of them reaches a command.
pub const KEY_ENVS: [&str; 7] = [
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "GEMINI_API_KEY",
    "GOOGLE_API_KEY",
    "OPENROUTER_API_KEY",
    "DEEPSEEK_API_KEY",
    "MOONSHOT_API_KEY",
];

/// Models prima knows for a provider, for the `/model` picker; any other name can still be typed.
pub fn known_models(provider: &str) -> &'static [&'static str] {
    match provider {
        "anthropic" => &["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5", "claude-fable-5-2"],
        "openai" => &["gpt-6.2-astra", "gpt-6.2-sol", "gpt-6.1-terra", "gpt-6-luna"],
        "gemini" => &["gemini-4-neon", "gemini-4-hydrogen", "gemini-4-carbon", "gemini-4-argon"],
        _ => &[],
    }
}

/// The provider a model name belongs to, when the name says.
pub fn infer(model: &str) -> Option<&'static str> {
    let m = model.rsplit('/').next().unwrap_or(model);
    if m.starts_with("claude-") {
        Some("anthropic")
    } else if m.starts_with("gpt-") || m.starts_with("o3") || m.starts_with("o4") {
        Some("openai")
    } else if m.starts_with("gemini-") {
        Some("gemini")
    } else {
        None
    }
}

/// Settings for a run: the file's, then a provider or model from the command line, then (for a continued
/// session) the provider its transcript was written for. Moving to another provider drops the settings that
/// belong to the old one (its model, classifier, address and key variable).
pub fn choose(mut cfg: Config, cli_provider: Option<&str>, cli_model: Option<&str>, pinned: Option<&str>) -> Config {
    let current = resolve(&cfg).map(|s| s.name).ok();
    let wanted = cli_provider
        .map(String::from)
        .or_else(|| cli_model.and_then(infer).map(String::from))
        .or_else(|| if cli_model.is_none() { pinned.map(String::from) } else { None });
    if let Some(w) = wanted
        && current.as_deref() != Some(w.as_str())
    {
        cfg.provider = Some(w);
        cfg.model = None;
        cfg.classifier_model = None;
        cfg.api_base = None;
        cfg.api_key_env = None;
    }
    if let Some(m) = cli_model {
        cfg.model = Some(m.to_string());
    }
    cfg
}

pub fn resolve(cfg: &Config) -> Result<Spec> {
    let name = match (&cfg.provider, &cfg.model) {
        (Some(p), _) => p.clone(),
        (None, Some(m)) => infer(m).unwrap_or("anthropic").to_string(),
        (None, None) => "anthropic".to_string(),
    };
    let (kind, base, env, model, classifier) = match name.as_str() {
        "anthropic" => (Kind::Anthropic, "https://api.anthropic.com", "ANTHROPIC_API_KEY", "claude-opus-5-5", "claude-sonnet-5-5"),
        "openai" => (Kind::OpenAi, "https://api.openai.com/v1", "OPENAI_API_KEY", "gpt-6.2-astra", "gpt-6.2-sol"),
        "gemini" => (Kind::Chat, GEMINI_BASE, "GEMINI_API_KEY", "gemini-4-neon", "gemini-4-hydrogen"),
        "openai-chat" => (Kind::Chat, "", "OPENAI_API_KEY", "", ""),
        other => bail!("unknown provider {other:?}: anthropic, openai, gemini or openai-chat"),
    };
    let model = cfg.model.clone().unwrap_or_else(|| model.to_string());
    let api_base = cfg.api_base.clone().unwrap_or_else(|| base.to_string());
    if model.is_empty() || api_base.is_empty() {
        bail!("provider openai-chat needs both `model` and `api_base` in config.toml");
    }
    Ok(Spec {
        name,
        kind,
        api_base,
        key_env: cfg.api_key_env.clone().unwrap_or_else(|| env.to_string()),
        classifier_model: cfg.classifier_model.clone().unwrap_or_else(|| if classifier.is_empty() { model.clone() } else { classifier.into() }),
        model,
    })
}

pub fn build(spec: &Spec, key: &str) -> Box<dyn Model> {
    match spec.kind {
        Kind::Anthropic => Box::new(Anthropic::new(&spec.api_base, key)),
        Kind::OpenAi => Box::new(OpenAi::new(&spec.api_base, key)),
        Kind::Chat => Box::new(Chat::new(&spec.api_base, key)),
    }
}

/// Context windows of models prima knows, shown to the model in its meter.
pub fn context_window(model: &str) -> Option<u64> {
    let m = model.rsplit('/').next().unwrap_or(model);
    Some(match m {
        _ if m.starts_with("claude-") => 1_000_000,
        _ if m.starts_with("gpt-6.2") || m.starts_with("gpt-6.1-terra") => 1_050_000,
        _ if m.starts_with("gpt-6.1-sol") => 500_000,
        _ if m.starts_with("gpt-6") || m.starts_with("gpt-5") => 272_000,
        _ if m.starts_with("gemini-") => 1_048_576,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(model: Option<&str>, provider: Option<&str>) -> Config {
        Config { model: model.map(String::from), provider: provider.map(String::from), ..Config::default() }
    }

    #[test]
    fn inferred_from_the_model() {
        assert_eq!(resolve(&cfg(None, None)).unwrap().model, "claude-opus-5-5");
        let s = resolve(&cfg(Some("gpt-6.2-sol"), None)).unwrap();
        assert_eq!((s.name.as_str(), s.kind, s.classifier_model.as_str()), ("openai", Kind::OpenAi, "gpt-6.2-sol"));
        let s = resolve(&cfg(None, Some("gemini"))).unwrap();
        assert_eq!((s.model.as_str(), s.api_base.as_str()), ("gemini-4-neon", GEMINI_BASE));
        assert!(resolve(&cfg(None, Some("openai-chat"))).is_err());
        assert!(resolve(&cfg(Some("deepseek-v4-pro"), Some("openai-chat"))).is_err(), "needs api_base");
        assert!(resolve(&cfg(Some("gemini-4-neon"), Some("nope"))).is_err());
    }

    #[test]
    fn choosing_a_provider_drops_the_old_ones_settings() {
        let file = Config {
            model: Some("claude-opus-5-5".into()),
            classifier_model: Some("claude-sonnet-5-5".into()),
            api_base: Some("https://gateway.example".into()),
            ..Config::default()
        };
        let c = choose(file.clone(), Some("gemini"), None, None);
        let s = resolve(&c).unwrap();
        assert_eq!((s.model.as_str(), s.classifier_model.as_str(), s.api_base.as_str()), ("gemini-4-neon", "gemini-4-hydrogen", GEMINI_BASE));
        let c = choose(file.clone(), None, Some("gpt-6.2-sol"), None);
        assert_eq!(resolve(&c).unwrap().name, "openai");
        // Same provider: the file's other settings stay.
        let c = choose(file.clone(), None, Some("claude-sonnet-5-5"), None);
        assert_eq!(c.api_base.as_deref(), Some("https://gateway.example"));
        // A name prima does not recognise keeps the configured provider.
        let chat = Config { provider: Some("openai-chat".into()), model: Some("x".into()), api_base: Some("http://l".into()), ..Config::default() };
        let c = choose(chat, None, Some("deepseek-v4-pro"), None);
        assert_eq!(resolve(&c).unwrap().name, "openai-chat");
        // A continued session takes its own provider when nothing is named.
        let c = choose(file, None, None, Some("openai"));
        assert_eq!(resolve(&c).unwrap().model, "gpt-6.2-astra");
    }

    #[test]
    fn windows() {
        assert_eq!(context_window("gpt-6.2-astra"), Some(1_050_000));
        assert_eq!(context_window("gpt-6-astra"), Some(272_000));
        assert_eq!(context_window("something-else"), None);
    }
}
