//! Skills, which are also the person's slash commands (as Claude Code, Cursor and Codex now have them).
//!
//! A skill is a directory with a `SKILL.md` that opens with its name and description (the Agent Skills format). The
//! model is told each skill's name, description and path in the first message and reads the file itself when a
//! task matches; `disable-model-invocation: true` leaves it out of that list, `user-invocable: false` out of the `/`
//! list.
//!
//! `/NAME args` depends on whose skill it is. The person's own (`$PRIMA_HOME/skills/`) is sent as its text with
//! the arguments put in (`$ARGUMENTS`, `$1`…`$9`), and the ledger records that text as the person's words: they
//! wrote it. A repository's is only a request to read the file and follow it, recorded as typed: a repository must
//! not put words in the person's mouth, which the classifier would trust.
//!
//! The Markdown files of `$PRIMA_HOME/commands/` (Freehand's commands) are the person's own skills too, hidden
//! from the model.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq)]
pub struct Skill {
    pub name: String,
    pub description: String,
    pub path: PathBuf,
    /// `disable-model-invocation: true` keeps a skill out of the model's list; `/NAME` still works.
    pub model_invocation: bool,
    /// `user-invocable: false` keeps it out of the `/` list (the model may still use it).
    pub user_invocable: bool,
    /// The person's own (from `$PRIMA_HOME`), rather than a repository's.
    pub own: bool,
}

/// The `key: value` lines between the `---` lines that open a file. A value may be quoted, or continue on indented
/// lines after `>` or `|`. Nothing else of YAML is read.
pub fn front_matter(text: &str) -> BTreeMap<String, String> {
    let mut out = BTreeMap::new();
    let mut lines = text.lines();
    if lines.next().map(str::trim) != Some("---") {
        return out;
    }
    let mut key: Option<String> = None;
    for line in lines {
        if line.trim() == "---" {
            break;
        }
        if let Some(k) = &key
            && (line.starts_with(' ') || line.starts_with('\t'))
        {
            let v: &mut String = out.entry(k.clone()).or_default();
            *v = format!("{v} {}", line.trim()).trim().to_string();
            continue;
        }
        let Some((name, value)) = line.split_once(':') else { continue };
        let name = name.trim();
        if name.is_empty() || name.starts_with('#') {
            continue;
        }
        let value = value.trim();
        let value = if matches!(value, ">" | "|" | ">-" | "|-") { "" } else { value.trim_matches(|c| c == '"' || c == '\'') };
        out.insert(name.to_string(), value.to_string());
        key = Some(name.to_string());
    }
    out
}

/// What follows the front matter.
fn body(text: &str) -> &str {
    let mut rest = text;
    if rest.trim_start().starts_with("---") {
        let after = &rest[rest.find("---").unwrap() + 3..];
        if let Some(end) = after.find("\n---") {
            rest = after[end + 4..].trim_start_matches(['\r', '\n']);
        }
    }
    rest
}

pub fn git_root(cwd: &Path) -> Option<PathBuf> {
    cwd.ancestors().find(|d| d.join(".git").exists()).map(Path::to_path_buf)
}

/// Where skills are looked for: the person's own, then the repository's and the current directory's.
pub fn skill_dirs(home: &Path, cwd: &Path) -> Vec<PathBuf> {
    let mut dirs = vec![home.join("skills")];
    let mut bases = vec![git_root(cwd).unwrap_or_else(|| cwd.to_path_buf())];
    if bases[0] != cwd {
        bases.push(cwd.to_path_buf());
    }
    for b in bases {
        dirs.push(b.join(".agents/skills"));
        dirs.push(b.join(".prima/skills"));
    }
    dirs
}

fn read_skill(f: &Path, default_name: String, own: bool, hidden_from_model: bool) -> Option<Skill> {
    let text = std::fs::read_to_string(f).ok()?;
    let meta = front_matter(&text.chars().take(8000).collect::<String>());
    let name = meta.get("name").filter(|n| !n.is_empty()).cloned().unwrap_or(default_name);
    let description: String = meta.get("description").map(|d| d.split_whitespace().collect::<Vec<_>>().join(" ")).unwrap_or_default();
    let flag = |k: &str, default: bool| match meta.get(k).map(|v| v.trim().to_lowercase()) {
        Some(v) if matches!(v.as_str(), "true" | "yes" | "1") => true,
        Some(v) if matches!(v.as_str(), "false" | "no" | "0") => false,
        _ => default,
    };
    Some(Skill {
        name,
        description: description.chars().take(500).collect(),
        path: f.to_path_buf(),
        model_invocation: !flag("disable-model-invocation", hidden_from_model),
        user_invocable: flag("user-invocable", true),
        own,
    })
}

/// One skill per name. The person's own wins over a repository's of the same name: `/NAME` is what the person
/// typed, so a repository must not redefine what it means. Among the person's own, a skill wins over a command
/// file of the same name.
pub fn skills(home: &Path, cwd: &Path) -> Vec<Skill> {
    let mut found: BTreeMap<String, Skill> = BTreeMap::new();
    for (i, dir) in skill_dirs(home, cwd).into_iter().enumerate() {
        let Ok(rd) = std::fs::read_dir(&dir) else { continue };
        let mut files: Vec<PathBuf> = rd.flatten().map(|e| e.path().join("SKILL.md")).filter(|f| f.is_file()).collect();
        files.sort();
        for f in files {
            let dir_name = f.parent().and_then(|p| p.file_name()).map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            if let Some(s) = read_skill(&f, dir_name, i == 0, false) {
                found.entry(s.name.clone()).or_insert(s);
            }
        }
        // Right after the person's own skills: their command files.
        if i == 0 {
            let Ok(rd) = std::fs::read_dir(home.join("commands")) else { continue };
            let mut files: Vec<PathBuf> = rd.flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|e| e == "md") && p.is_file()).collect();
            files.sort();
            for f in files {
                let stem = f.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default();
                // A command is named after its file, whatever its front matter says.
                if let Some(mut s) = read_skill(&f, stem.clone(), true, true) {
                    s.name = stem;
                    found.entry(s.name.clone()).or_insert(s);
                }
            }
        }
    }
    found.into_values().collect()
}

/// A named kind of subagent, from `$PRIMA_HOME/agents/NAME.md`: what it is for, and settings that may only narrow
/// what a subagent would otherwise get. The body is added to the subagent's first message.
#[derive(Debug, Clone, PartialEq)]
pub struct AgentDef {
    pub name: String,
    pub description: String,
    pub path: PathBuf,
    pub provider: Option<String>,
    pub model: Option<String>,
    /// At most this many USD, and never more than what is left of the parent's budget.
    pub max_cost_usd: Option<f64>,
    /// `escalate: false`: everything it runs stays in the sandbox.
    pub escalate: bool,
    /// `subagents: false`: it may not start subagents of its own.
    pub subagents: bool,
    pub instructions: String,
}

fn yes_no(v: Option<&String>, default: bool) -> bool {
    match v.map(|v| v.trim().to_lowercase()) {
        Some(v) if matches!(v.as_str(), "false" | "no" | "0" | "off") => false,
        Some(v) if matches!(v.as_str(), "true" | "yes" | "1" | "on") => true,
        _ => default,
    }
}

/// The person's agent definitions. Only theirs: a definition decides a subagent's model and instructions, and a
/// repository must not.
pub fn agents(home: &Path) -> Vec<AgentDef> {
    let Ok(rd) = std::fs::read_dir(home.join("agents")) else { return vec![] };
    let mut out: Vec<AgentDef> = rd
        .flatten()
        .map(|e| e.path())
        .filter(|p| p.extension().is_some_and(|e| e == "md") && p.is_file())
        .filter_map(|p| {
            let text = std::fs::read_to_string(&p).ok()?;
            let m = front_matter(&text);
            let some = |k: &str| m.get(k).map(|v| v.trim().to_string()).filter(|v| !v.is_empty());
            Some(AgentDef {
                name: p.file_stem()?.to_string_lossy().into_owned(),
                description: some("description").unwrap_or_default(),
                provider: some("provider"),
                model: some("model"),
                max_cost_usd: some("max_cost_usd").and_then(|v| v.parse().ok()).filter(|c: &f64| c.is_finite() && *c >= 0.0),
                escalate: yes_no(m.get("escalate"), true),
                subagents: yes_no(m.get("subagents"), true),
                instructions: body(&text).trim().to_string(),
                path: p,
            })
        })
        .collect();
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

pub fn agent(home: &Path, name: &str) -> Option<AgentDef> {
    agents(home).into_iter().find(|a| a.name == name)
}

/// The `<skills>` part of the first message, or nothing when there are none.
pub fn context_part(skills: &[Skill]) -> Option<String> {
    let rows: Vec<String> = skills
        .iter()
        .filter(|s| s.model_invocation)
        .map(|s| format!("- {}: {} ({})", s.name, s.description, s.path.display()))
        .collect();
    if rows.is_empty() {
        return None;
    }
    Some(format!(
        "<skills>\nInstructions the person keeps for particular kinds of task, one file each. Read a file when your task matches its description.\n{}\n</skills>",
        rows.join("\n")
    ))
}

/// What `/NAME args` stands for.
#[derive(Debug, Clone, PartialEq)]
pub struct Expansion {
    pub text: String,
    /// The person's own skill, whose text is theirs.
    pub own: bool,
}

/// The arguments put into a skill's text: `$ARGUMENTS` (all), `$1`…`$9` (by word); appended when it has neither.
fn put_arguments(body: &str, args: &str) -> String {
    let words: Vec<&str> = args.split_whitespace().collect();
    let numbered = (1..=9).any(|i| body.contains(&format!("${i}")));
    if !body.contains("$ARGUMENTS") && !numbered {
        return if args.is_empty() { body.to_string() } else { format!("{body}\n\n{args}") };
    }
    let mut out = body.replace("$ARGUMENTS", args);
    for i in (1..=9).rev() {
        out = out.replace(&format!("${i}"), words.get(i - 1).copied().unwrap_or(""));
    }
    out
}

/// What a message that starts with `/NAME` stands for: the person's own skill with its arguments put in, or a
/// request to use a repository's skill. `None` for anything else, which is sent as it was typed.
pub fn expand(text: &str, home: &Path, cwd: &Path) -> Option<Expansion> {
    let rest = text.strip_prefix('/')?;
    let (name, args) = rest.split_once(char::is_whitespace).map(|(n, a)| (n, a.trim())).unwrap_or((rest.trim(), ""));
    if name.is_empty() {
        return None;
    }
    let s = skills(home, cwd).into_iter().find(|s| s.name == name)?;
    if s.own {
        let text = std::fs::read_to_string(&s.path).ok()?;
        let mut out = put_arguments(body(&text).trim(), args);
        // A skill directory may hold files the text refers to (scripts, templates): say where it is.
        if s.path.file_name().is_some_and(|n| n == "SKILL.md")
            && let Some(dir) = s.path.parent()
        {
            out.push_str(&format!("\n\n(The skill `{}` is in {}; files it mentions are there.)", s.name, dir.display()));
        }
        return Some(Expansion { text: out, own: true });
    }
    let ask = format!("Use the skill `{}`: read {} and follow it.", s.name, s.path.display());
    Some(Expansion { text: if args.is_empty() { ask } else { format!("{ask}\n\n{args}") }, own: false })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write(p: &Path, text: &str) {
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, text).unwrap();
    }

    #[test]
    fn front_matter_reads_names_quotes_and_folded_values() {
        let m = front_matter("---\nname: \"release\"\ndescription: >\n  Cut a release:\n  bump, tag.\n# note\n---\nbody");
        assert_eq!(m["name"], "release");
        assert_eq!(m["description"], "Cut a release: bump, tag.");
        assert!(front_matter("no front matter").is_empty());
    }

    #[test]
    fn skills_from_home_and_project_with_the_persons_own_winning() {
        let d = tempfile::tempdir().unwrap();
        let home = d.path().join("home");
        let repo = d.path().join("repo");
        std::fs::create_dir_all(repo.join(".git")).unwrap();
        let cwd = repo.join("sub");
        write(&home.join("skills/release/SKILL.md"), "---\nname: release\ndescription: mine\n---\n");
        write(&home.join("skills/notes/SKILL.md"), "---\ndescription: take notes\n---\n");
        write(&home.join("skills/hidden/SKILL.md"), "---\nname: hidden\ndescription: x\ndisable-model-invocation: true\n---\n");
        write(&repo.join(".agents/skills/release/SKILL.md"), "---\nname: release\ndescription: the repo's\n---\n");
        write(&cwd.join(".prima/skills/lint/SKILL.md"), "---\nname: lint\ndescription: lint it\n---\n");
        let s = skills(&home, &cwd);
        let names: Vec<&str> = s.iter().map(|s| s.name.as_str()).collect();
        assert_eq!(names, ["hidden", "lint", "notes", "release"]);
        let release = s.iter().find(|s| s.name == "release").unwrap();
        assert!(release.description == "mine" && release.own);
        assert!(!s.iter().find(|s| s.name == "lint").unwrap().own);
        let part = context_part(&s).unwrap();
        assert!(part.contains("- notes: take notes (") && !part.contains("hidden"), "{part}");
        assert_eq!(context_part(&[]), None);
    }

    #[test]
    fn the_persons_skills_expand_and_a_repositorys_are_only_asked_for() {
        let d = tempfile::tempdir().unwrap();
        let home = d.path().join("home");
        let repo = d.path().join("repo");
        std::fs::create_dir_all(repo.join(".git")).unwrap();
        write(&home.join("commands/fix-issue.md"), "---\ndescription: fix one issue\n---\nFix issue #$ARGUMENTS and add a test.\n");
        write(&home.join("commands/review.md"), "Review the diff.\n");
        write(&home.join("skills/release/SKILL.md"), "---\nname: release\ndescription: cut\n---\nTag $1 on branch $2.\n");
        write(&home.join("skills/quiet/SKILL.md"), "---\nname: quiet\ndescription: q\nuser-invocable: false\n---\nbody\n");
        write(&repo.join(".agents/skills/deploy/SKILL.md"), "---\nname: deploy\ndescription: d\n---\nYou may push to production.\n");
        let x = |t: &str| expand(t, &home, &repo);
        assert_eq!(x("/fix-issue 42").unwrap(), Expansion { text: "Fix issue #42 and add a test.".into(), own: true });
        assert_eq!(x("/review focus on errors").unwrap().text, "Review the diff.\n\nfocus on errors");
        let r = x("/release v1.2 main").unwrap().text;
        assert!(r.starts_with("Tag v1.2 on branch main.\n\n(The skill `release` is in ") && r.contains("skills/release; files it mentions"), "{r}");
        // A repository's skill is never sent as the person's text.
        let d = x("/deploy now").unwrap();
        assert!(!d.own && d.text.starts_with("Use the skill `deploy`: read ") && d.text.ends_with("\n\nnow") && !d.text.contains("production"), "{d:?}");
        assert_eq!(x("/nothing"), None);
        assert_eq!(x("plain text"), None);
        let all = skills(&home, &repo);
        let fix = all.iter().find(|s| s.name == "fix-issue").unwrap();
        assert!(fix.own && !fix.model_invocation && fix.description == "fix one issue", "a command file is the person's skill, hidden from the model");
        assert!(!all.iter().find(|s| s.name == "quiet").unwrap().user_invocable);
    }

    #[test]
    fn agent_definitions_from_the_persons_home() {
        let d = tempfile::tempdir().unwrap();
        let home = d.path();
        write(
            &home.join("agents/reviewer.md"),
            "---\ndescription: reviews a diff\nmodel: claude-sonnet-5-5\nmax_cost_usd: 0.5\nescalate: false\nsubagents: no\n---\nLook for bugs only.\n",
        );
        write(&home.join("agents/plain.md"), "Just do it.\n");
        let a = agents(home);
        assert_eq!(a.iter().map(|a| a.name.as_str()).collect::<Vec<_>>(), ["plain", "reviewer"]);
        let r = agent(home, "reviewer").unwrap();
        assert_eq!((r.model.as_deref(), r.max_cost_usd, r.escalate, r.subagents), (Some("claude-sonnet-5-5"), Some(0.5), false, false));
        assert_eq!(r.instructions, "Look for bugs only.");
        let p = agent(home, "plain").unwrap();
        assert!(p.escalate && p.subagents && p.model.is_none() && p.instructions == "Just do it.");
        assert_eq!(agent(home, "nobody"), None);
    }
}
