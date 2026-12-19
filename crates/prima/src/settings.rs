//! `/settings` and `/set`: the settings worth changing from the interface, read with their defaults and written
//! into `~/.prima/config.toml` one at a time with toml_edit, so the file's comments and layout stay as they were.

use std::path::Path;

use anyhow::{Context, Result, bail};
use prima_core::config::Config;

#[derive(Debug, Clone, Copy)]
pub enum Kind {
    Bool,
    Choice(&'static [&'static str]),
    /// A number; empty unsets it.
    Number,
    /// Words separated by commas.
    List,
}

pub struct Setting {
    pub key: &'static str,
    pub kind: Kind,
    pub help: &'static str,
}

pub const SETTINGS: &[Setting] = &[
    Setting { key: "mode", kind: Kind::Choice(&["auto", "ask", "yolo"]), help: "how commands outside the sandbox are approved" },
    Setting { key: "effort", kind: Kind::Choice(&["low", "medium", "high", "xhigh", "max"]), help: "how hard the model thinks" },
    Setting { key: "max_cost_usd", kind: Kind::Number, help: "stop a session at this cost (empty: no limit)" },
    Setting { key: "notify", kind: Kind::Choice(&["bell", "system", "off"]), help: "when a turn longer than 30 s ends" },
    Setting { key: "theme", kind: Kind::Choice(&["auto", "dark", "light"]), help: "the shade behind your messages" },
    Setting { key: "editor_mode", kind: Kind::Choice(&["emacs", "vim"]), help: "the input's keys" },
    Setting { key: "mouse", kind: Kind::Bool, help: "capture the mouse for scrolling and clicks" },
    Setting { key: "compaction.enabled", kind: Kind::Bool, help: "summarize older history near the window's edge" },
    Setting { key: "subagents.wake", kind: Kind::Bool, help: "a subagent's report starts a turn when idle" },
    Setting { key: "subagents.sleep_after_s", kind: Kind::Number, help: "seconds before an idle subagent sleeps (0: never)" },
    Setting { key: "sandbox.allow_localhost", kind: Kind::Bool, help: "sandboxed commands may reach localhost (macOS)" },
    Setting { key: "sandbox.allow_hosts", kind: Kind::List, help: "hosts sandboxed commands may reach through the proxy" },
];

pub fn find(key: &str) -> Option<&'static Setting> {
    SETTINGS.iter().find(|s| s.key == key)
}

/// The value in effect, as text: the file's, else the default.
fn current(cfg: &Config, key: &str) -> String {
    match key {
        "mode" => cfg.mode.to_string(),
        "effort" => cfg.effort.clone(),
        "max_cost_usd" => cfg.max_cost_usd.map(|c| c.to_string()).unwrap_or_default(),
        "notify" => cfg.notify.clone(),
        "theme" => cfg.theme.clone(),
        "editor_mode" => cfg.editor_mode.clone(),
        "mouse" => cfg.mouse.to_string(),
        "compaction.enabled" => cfg.compaction.enabled.to_string(),
        "subagents.wake" => cfg.subagents.wake.to_string(),
        "subagents.sleep_after_s" => cfg.subagents.sleep_after_s.to_string(),
        "sandbox.allow_localhost" => cfg.sandbox.allow_localhost.to_string(),
        "sandbox.allow_hosts" => cfg.sandbox.allow_hosts.join(", "),
        _ => String::new(),
    }
}

/// Every setting with its value in effect.
pub fn all(home: &Path) -> Result<Vec<(&'static Setting, String)>> {
    let cfg = Config::load(home)?;
    Ok(SETTINGS.iter().map(|s| (s, current(&cfg, s.key))).collect())
}

/// Write *key* = *value* into the settings file, its comments and the rest kept; returns the value as written.
pub fn set(home: &Path, key: &str, value: &str) -> Result<String> {
    use toml_edit::{Array, DocumentMut, Item, value as v};
    let Some(s) = find(key) else {
        bail!("no setting {key}; /settings lists them")
    };
    let value = value.trim();
    let item: Option<Item> = match s.kind {
        Kind::Bool => match value {
            "true" | "on" | "yes" => Some(v(true)),
            "false" | "off" | "no" => Some(v(false)),
            _ => bail!("{key} is on or off"),
        },
        Kind::Choice(choices) => {
            if !choices.contains(&value) {
                bail!("{key} is one of: {}", choices.join(", "));
            }
            Some(v(value))
        }
        Kind::Number if value.is_empty() => None,
        Kind::Number => match (value.parse::<i64>(), value.parse::<f64>()) {
            (Ok(i), _) if i >= 0 => Some(v(i)),
            (_, Ok(f)) if f >= 0.0 => Some(v(f)),
            _ => bail!("{key} is a number"),
        },
        Kind::List => {
            let mut a = Array::new();
            for w in value.split(',').map(str::trim).filter(|w| !w.is_empty()) {
                a.push(w);
            }
            Some(v(a))
        }
    };
    let path = Config::path(home);
    let text = std::fs::read_to_string(&path).unwrap_or_default();
    let mut doc: DocumentMut = text.parse().with_context(|| format!("reading {}", path.display()))?;
    let (table, name) = match key.split_once('.') {
        Some((t, n)) => {
            if !doc.contains_key(t) {
                doc[t] = toml_edit::table();
            }
            (doc[t].as_table_mut().with_context(|| format!("{t} in {} is not a table", path.display()))?, n)
        }
        None => (doc.as_table_mut(), key),
    };
    match item {
        Some(i) => table[name] = i,
        None => {
            table.remove(name);
        }
    }
    let out = doc.to_string();
    // The file must still be read as settings before it replaces the old one.
    toml::from_str::<Config>(&out).with_context(|| format!("{key} = {value} would not be read back"))?;
    std::fs::create_dir_all(home)?;
    let tmp = path.with_extension("toml.tmp");
    std::fs::write(&tmp, &out)?;
    std::fs::rename(&tmp, &path)?;
    Ok(if value.is_empty() { "(unset)".into() } else { value.to_string() })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_setting_is_written_and_the_rest_of_the_file_kept() {
        let d = tempfile::tempdir().unwrap();
        let file = "# my settings\nmode = \"ask\"   # careful\n\n[sandbox]\n# caches\nwritable_roots = [\"~/.cache\"]\n";
        std::fs::write(d.path().join("config.toml"), file).unwrap();
        set(d.path(), "effort", "xhigh").unwrap();
        set(d.path(), "sandbox.allow_hosts", "crates.io, *.pypi.org").unwrap();
        set(d.path(), "subagents.sleep_after_s", "30").unwrap();
        set(d.path(), "mouse", "off").unwrap();
        let after = std::fs::read_to_string(d.path().join("config.toml")).unwrap();
        for kept in ["# my settings", "mode = \"ask\"   # careful", "# caches", "writable_roots = [\"~/.cache\"]"] {
            assert!(after.contains(kept), "{kept} in {after}");
        }
        let cfg = Config::load(d.path()).unwrap();
        assert_eq!((cfg.effort.as_str(), cfg.subagents.sleep_after_s, cfg.mouse), ("xhigh", 30, false));
        assert_eq!(cfg.sandbox.allow_hosts, ["crates.io", "*.pypi.org"]);
        assert!(set(d.path(), "theme", "purple").unwrap_err().to_string().contains("one of: auto, dark, light"));
        assert!(set(d.path(), "nope", "1").is_err());
        set(d.path(), "max_cost_usd", "2.5").unwrap();
        set(d.path(), "max_cost_usd", "").unwrap();
        assert_eq!(Config::load(d.path()).unwrap().max_cost_usd, None, "empty unsets");
        let shown: Vec<String> = all(d.path()).unwrap().into_iter().map(|(s, v)| format!("{}={v}", s.key)).collect();
        assert!(shown.contains(&"mode=ask".to_string()) && shown.contains(&"notify=bell".to_string()), "{shown:?}");
    }
}
