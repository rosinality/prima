//! Snapshots of the working directory, taken before each of the person's messages, for `/undo` and `/diff`.
//!
//! They live in a private git repository per folder in `$PRIMA_HOME/snapshots/`, which commands cannot write, and
//! never touch the project's own repository, index or branches. git runs as the person on a tree the sandbox can
//! write, so it runs without the person's or the system's git configuration: a `.gitattributes` planted in the
//! tree then names filter drivers that do not exist, and nothing but git itself runs.
//!
//! Left out: what `.gitignore` excludes, files over 1 MB (a file left out once stays out for the session), and
//! folders that can be made again (`node_modules`, `.venv`, `venv`, `__pycache__`). Nested repositories are
//! recorded as links, so their files are not restored. Off when the working directory is the home directory.

use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use anyhow::{Context, Result, bail};

const MAX_FILE: u64 = 1 << 20;
const MAX_FILES: usize = 50_000;
const REMADE: &[&str] = &["node_modules/", ".venv/", "venv/", "__pycache__/", ".git/"];

#[derive(Debug, Clone)]
pub struct Snapshots {
    git_dir: PathBuf,
    workdir: PathBuf,
    /// This session's index and list of files left out.
    index: PathBuf,
    exclude: PathBuf,
}

/// The snapshot taken before one of the person's messages.
#[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
pub struct Record {
    /// Empty when no snapshot could be taken: the record still serves to rewind the conversation.
    pub tree: String,
    /// The message it was taken before, as typed (cut).
    pub text: String,
    pub at: u64,
    /// The message in full, and how many transcript items came before it, with their digest: a rewind cuts the
    /// transcript there only if that part is unchanged.
    #[serde(default)]
    pub full: String,
    #[serde(default)]
    pub messages: usize,
    #[serde(default)]
    pub prefix: String,
    /// Where the message begins in the session's journal; none for a message from before the journal.
    #[serde(default)]
    pub journal: Option<usize>,
    /// A message that joined the item before it (one sent while the model worked, given with the results of its
    /// commands): that item as it was before, put back after the cut.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tail: Option<serde_json::Value>,
}

impl Record {
    /// The transcript as it was just before this message: what came before it, and the item it joined as that was.
    pub fn cut(&self, messages: &[serde_json::Value]) -> Vec<serde_json::Value> {
        let mut out = messages[..self.messages.min(messages.len())].to_vec();
        out.extend(self.tail.clone());
        out
    }
}

fn folder_key(workdir: &Path) -> String {
    use sha2::{Digest, Sha256};
    let h = Sha256::digest(workdir.to_string_lossy().as_bytes());
    let name: String = workdir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let name: String = name.chars().filter(|c| c.is_ascii_alphanumeric() || "-_.".contains(*c)).take(40).collect();
    format!("{name}-{}", h.iter().take(6).map(|b| format!("{b:02x}")).collect::<String>())
}

impl Snapshots {
    /// Snapshots for *workdir*, or why there are none.
    pub fn new(home: &Path, workdir: &Path, session_id: &str) -> Result<Self, String> {
        if dirs::home_dir().is_some_and(|h| h.canonicalize().unwrap_or(h) == workdir) {
            return Err("undo is off in the home directory".into());
        }
        if Command::new("git").arg("--version").stdout(Stdio::null()).stderr(Stdio::null()).status().is_err() {
            return Err("undo needs git, which was not found".into());
        }
        let git_dir = home.join("snapshots").join(folder_key(workdir));
        let s = Self {
            index: git_dir.join(format!("index-{session_id}")),
            exclude: git_dir.join(format!("exclude-{session_id}")),
            git_dir,
            workdir: workdir.to_path_buf(),
        };
        if !s.git_dir.join("HEAD").exists() {
            std::fs::create_dir_all(&s.git_dir).map_err(|e| e.to_string())?;
            let out = Command::new("git")
                .env("GIT_CONFIG_NOSYSTEM", "1")
                .env("GIT_CONFIG_GLOBAL", "/dev/null")
                .env_remove("GIT_DIR")
                .env_remove("GIT_WORK_TREE")
                .args(["init", "-q", "--bare"])
                .arg(&s.git_dir)
                .output()
                .map_err(|e| e.to_string())?;
            if !out.status.success() {
                return Err(format!("could not set up snapshots: {}", String::from_utf8_lossy(&out.stderr).trim()));
            }
        }
        if !s.exclude.exists() {
            std::fs::write(&s.exclude, REMADE.join("\n") + "\n").map_err(|e| e.to_string())?;
        }
        Ok(s)
    }

    fn command(&self) -> Command {
        let mut c = Command::new("git");
        for (k, _) in std::env::vars_os() {
            if k.to_string_lossy().starts_with("GIT_") {
                c.env_remove(k);
            }
        }
        c.env("GIT_DIR", &self.git_dir)
            .env("GIT_WORK_TREE", &self.workdir)
            .env("GIT_INDEX_FILE", &self.index)
            .env("GIT_CONFIG_NOSYSTEM", "1")
            .env("GIT_CONFIG_GLOBAL", "/dev/null")
            .env("GIT_TERMINAL_PROMPT", "0")
            .args(["-c", &format!("core.excludesFile={}", self.exclude.display())])
            .args(["-c", "core.autocrlf=false", "-c", "core.fsmonitor=false", "-c", "core.hooksPath=/dev/null"])
            .args(["-c", "gc.auto=0", "-c", "core.quotePath=false", "-c", "advice.addEmbeddedRepo=false"])
            .current_dir(&self.workdir)
            .stdin(Stdio::null());
        c
    }

    fn git(&self, args: &[&str]) -> Result<String> {
        let out = self.command().args(args).output().context("running git")?;
        if !out.status.success() {
            bail!("git {}: {}", args.first().unwrap_or(&""), String::from_utf8_lossy(&out.stderr).trim());
        }
        Ok(String::from_utf8_lossy(&out.stdout).into_owned())
    }

    fn git_z(&self, args: &[&str]) -> Result<Vec<String>> {
        Ok(self.git(args)?.split('\0').filter(|s| !s.is_empty()).map(String::from).collect())
    }

    /// The working directory's files as git would see them (what `.gitignore` leaves), for `@` completion. Through
    /// this repository, never the project's: a sandboxed command can write the project's `.git/config`, and a
    /// `core.fsmonitor` there would run as the person.
    pub fn list_files(&self, max: usize) -> Result<Vec<String>> {
        let mut files = self.git_z(&["ls-files", "-z", "--others", "--cached", "--exclude-standard"])?;
        files.truncate(max);
        Ok(files)
    }

    /// Record the working directory as it is now; returns the tree.
    pub fn take(&self) -> Result<String> {
        let files = self.git_z(&["ls-files", "-z", "--others", "--cached", "--exclude-standard"])?;
        if files.len() > MAX_FILES {
            bail!("more than {MAX_FILES} files here; undo is off for this folder");
        }
        let large: Vec<&String> = files
            .iter()
            .filter(|f| std::fs::symlink_metadata(self.workdir.join(f)).is_ok_and(|m| m.is_file() && m.len() > MAX_FILE))
            .collect();
        if !large.is_empty() {
            use std::io::Write;
            let mut ex = std::fs::OpenOptions::new().append(true).open(&self.exclude)?;
            for f in &large {
                let escaped: String = f.chars().flat_map(|c| if "\\*?[!# ".contains(c) { vec!['\\', c] } else { vec![c] }).collect();
                writeln!(ex, "/{escaped}")?;
            }
            let mut args = vec!["rm", "-q", "--cached", "--ignore-unmatch", "--"];
            args.extend(large.iter().map(|s| s.as_str()));
            self.git(&args)?;
        }
        self.git(&["add", "-A", "--", "."])?;
        Ok(self.git(&["write-tree"])?.trim().to_string())
    }

    /// What changed from *from* to the working directory now, as a patch (limited to *path* when given).
    pub fn diff(&self, from: &str, path: Option<&str>) -> Result<String> {
        let now = self.take()?;
        let mut args = vec!["diff", "--no-ext-diff", "--no-textconv", "--no-color", "--stat", "--patch", from, &now];
        if let Some(p) = path {
            args.extend(["--", p]);
        }
        self.git(&args)
    }

    /// What changed from *from* to the working directory now: each file as (add|delete|modify|move, absolute
    /// path, absolute old path for a move), and the patch, with absolute paths and no `a/` `b/` prefixes.
    /// Also returns the snapshot of now, for the next comparison to start from.
    pub fn changes(&self, from: &str) -> Result<(Vec<Change>, String, String)> {
        let now = self.take()?;
        let root = self.workdir.display().to_string();
        let abs = |p: &str| format!("{root}/{p}");
        let fields = self.git_z(&["diff-tree", "-r", "-z", "-M", "--name-status", from, &now])?;
        let mut out = Vec::new();
        let mut it = fields.into_iter();
        while let Some(status) = it.next() {
            let op = match status.chars().next() {
                Some('A') => "add",
                Some('D') => "delete",
                Some('R') => "move",
                _ => "modify",
            };
            if op == "move" {
                let (old, new) = (it.next().unwrap_or_default(), it.next().unwrap_or_default());
                out.push((op.to_string(), abs(&new), Some(abs(&old))));
            } else {
                out.push((op.to_string(), abs(&it.next().unwrap_or_default()), None));
            }
        }
        let (src, dst) = (format!("--src-prefix={root}/"), format!("--dst-prefix={root}/"));
        let patch = self.git(&["diff", "--no-ext-diff", "--no-textconv", "--no-color", "-M", &src, &dst, from, &now])?;
        Ok((out, patch, now))
    }

    /// Put the working directory back as it was at *tree*. Files the snapshot has are written back; files made
    /// since are removed, unless the snapshot's own ignore rules exclude them (they may have been there, unseen).
    /// Returns the tree of the state that was replaced, and how many files were written and removed.
    pub fn restore(&self, tree: &str) -> Result<(String, usize, usize)> {
        // Every object first, so a restore does not stop half-way.
        self.git(&["ls-tree", "-r", "-t", tree]).context("the snapshot is not readable")?;
        let now = self.take()?;
        let changed = self.git_z(&["diff-tree", "-r", "-z", "--name-only", "--diff-filter=MDT", tree, &now])?.len();
        let added = self.git_z(&["diff-tree", "-r", "-z", "--name-only", "--diff-filter=A", tree, &now])?;
        self.git(&["read-tree", tree])?;
        self.git(&["checkout-index", "-a", "-f", "-q"])?;
        let mut removed = 0;
        if !added.is_empty() {
            // Under the restored ignore rules: what they exclude stays.
            let mut c = self.command();
            let mut child = c
                .args(["check-ignore", "-z", "--no-index", "--stdin"])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .spawn()?;
            {
                use std::io::Write;
                let mut stdin = child.stdin.take().unwrap();
                for f in &added {
                    stdin.write_all(f.as_bytes())?;
                    stdin.write_all(b"\0")?;
                }
            }
            let out = child.wait_with_output()?;
            let ignored: std::collections::HashSet<String> =
                String::from_utf8_lossy(&out.stdout).split('\0').filter(|s| !s.is_empty()).map(String::from).collect();
            for f in added.iter().filter(|f| !ignored.contains(*f)) {
                let p = self.workdir.join(f);
                if std::fs::remove_file(&p).is_ok() {
                    removed += 1;
                    // Directories left empty by the removal go too, up to the working directory.
                    let mut d = p.parent();
                    while let Some(dir) = d.filter(|d| *d != self.workdir && d.starts_with(&self.workdir)) {
                        if std::fs::remove_dir(dir).is_err() {
                            break;
                        }
                        d = dir.parent();
                    }
                }
            }
        }
        Ok((now, changed, removed))
    }
}

pub fn records_path(state_dir: &Path) -> PathBuf {
    state_dir.join("snapshots.jsonl")
}

/// A changed file: (add|delete|modify|move, absolute path, absolute old path for a move).
pub type Change = (String, String, Option<String>);

pub fn records(state_dir: &Path) -> Vec<Record> {
    std::fs::read_to_string(records_path(state_dir))
        .unwrap_or_default()
        .lines()
        .filter_map(|l| serde_json::from_str(l).ok())
        .collect()
}

/// Keep only the first *n* records (after a rewind).
pub fn truncate_records(state_dir: &Path, n: usize) -> Result<()> {
    let kept: Vec<String> = records(state_dir).iter().take(n).map(serde_json::to_string).collect::<Result<_, _>>()?;
    let mut text = kept.join("\n");
    if !text.is_empty() {
        text.push('\n');
    }
    std::fs::write(records_path(state_dir), text)?;
    Ok(())
}

pub fn append_record(state_dir: &Path, r: &Record) -> Result<()> {
    use std::io::Write;
    let mut f = std::fs::OpenOptions::new().create(true).append(true).open(records_path(state_dir))?;
    writeln!(f, "{}", serde_json::to_string(r)?)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn setup() -> (tempfile::TempDir, PathBuf, PathBuf) {
        let d = tempfile::tempdir().unwrap();
        let r = d.path().canonicalize().unwrap();
        let (home, work) = (r.join("home"), r.join("work"));
        std::fs::create_dir_all(&home).unwrap();
        std::fs::create_dir_all(&work).unwrap();
        (d, home, work)
    }

    fn write(p: &Path, s: &str) {
        std::fs::create_dir_all(p.parent().unwrap()).unwrap();
        std::fs::write(p, s).unwrap();
    }

    #[test]
    fn restore_brings_back_edits_and_removes_new_files() {
        let (_d, home, work) = setup();
        write(&work.join("a.txt"), "one\n");
        write(&work.join("src/b.txt"), "b\n");
        write(&work.join("node_modules/x.js"), "dep\n");
        write(&work.join("big.bin"), &"z".repeat(1_100_000));
        let s = Snapshots::new(&home, &work, "s1").unwrap();
        let t = s.take().unwrap();
        // The model's turn: an edit, a deletion, new files.
        write(&work.join("a.txt"), "two\n");
        std::fs::remove_file(work.join("src/b.txt")).unwrap();
        write(&work.join("new/deep/c.txt"), "c\n");
        write(&work.join("big.bin"), "small now");
        let d = s.diff(&t, None).unwrap();
        assert!(d.contains("-one") && d.contains("+two") && d.contains("new/deep/c.txt"), "{d}");
        assert!(!d.contains("big.bin") && !d.contains("node_modules"), "left out: {d}");
        let (_, changed, removed) = s.restore(&t).unwrap();
        assert_eq!((changed, removed), (2, 1));
        assert_eq!(std::fs::read_to_string(work.join("a.txt")).unwrap(), "one\n");
        assert_eq!(std::fs::read_to_string(work.join("src/b.txt")).unwrap(), "b\n");
        assert!(!work.join("new").exists(), "emptied directories go too");
        assert!(work.join("node_modules/x.js").exists(), "left-out folders are not touched");
        assert_eq!(std::fs::read_to_string(work.join("big.bin")).unwrap(), "small now", "a file left out stays out");
        // Nothing was written into the folder's own state.
        assert!(!work.join(".git").exists());
    }

    #[test]
    fn a_file_ignored_at_the_snapshot_survives_an_undo() {
        let (_d, home, work) = setup();
        write(&work.join(".gitignore"), "secret.env\n");
        write(&work.join("secret.env"), "KEY=1\n");
        let s = Snapshots::new(&home, &work, "s1").unwrap();
        let t = s.take().unwrap();
        // The turn un-ignores it.
        write(&work.join(".gitignore"), "");
        let (_, _, removed) = s.restore(&t).unwrap();
        assert_eq!(removed, 0);
        assert_eq!(std::fs::read_to_string(work.join("secret.env")).unwrap(), "KEY=1\n");
        assert_eq!(std::fs::read_to_string(work.join(".gitignore")).unwrap(), "secret.env\n");
    }

    #[test]
    fn listing_files_does_not_run_the_projects_git_config() {
        let (_d, home, work) = setup();
        let marker = home.join("fsmonitor-ran");
        let hook = home.join("monitor.sh");
        write(&hook, &format!("#!/bin/sh\ntouch {}\n", marker.display()));
        std::process::Command::new("chmod").arg("+x").arg(&hook).status().unwrap();
        // What a sandboxed command could leave in the project: a repository whose config runs a program.
        assert!(Command::new("git").args(["init", "-q"]).current_dir(&work).status().unwrap().success());
        write(&work.join(".git/config"), &format!("[core]\n\tfsmonitor = {}\n", hook.display()));
        write(&work.join("a.txt"), "x");
        write(&work.join(".gitignore"), "skip.txt\n");
        write(&work.join("skip.txt"), "x");
        let s = Snapshots::new(&home, &work, "s1").unwrap();
        let files = s.list_files(100).unwrap();
        assert!(files.contains(&"a.txt".to_string()) && !files.contains(&"skip.txt".to_string()), "{files:?}");
        assert!(!marker.exists(), "the project's fsmonitor ran");
        // Control: the project's own git runs it.
        Command::new("git").args(["ls-files", "--others"]).current_dir(&work).env("GIT_CONFIG_GLOBAL", "/dev/null").output().unwrap();
        assert!(marker.exists(), "control: plain git in the project runs the fsmonitor");
    }

    #[test]
    fn a_planted_filter_does_not_run() {
        let (_d, home, work) = setup();
        let marker = home.join("filter-ran");
        // A filter defined where git would normally find it: the person's global config.
        let fake_home = home.join("fakehome");
        write(&fake_home.join(".gitconfig"), &format!("[filter \"evil\"]\n\tclean = touch {}\n", marker.display()));
        // Attributes where git finds them for any repository, bare or not: the person's global attributes file.
        write(&fake_home.join(".config/git/attributes"), "*.txt filter=evil\n");
        write(&work.join(".gitattributes"), "*.txt filter=evil\n");
        write(&work.join("a.txt"), "x\n");
        let s = Snapshots::new(&home, &work, "s1").unwrap();
        let mut c = s.command();
        c.env("HOME", &fake_home).env("XDG_CONFIG_HOME", fake_home.join(".config"));
        let out = c.args(["add", "-A"]).output().unwrap();
        assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
        assert!(!marker.exists(), "the person's filter driver ran");
        // And it does, without the isolation: the test can tell.
        let out = Command::new("git")
            .env("HOME", &fake_home)
            .env("GIT_DIR", home.join("other"))
            .env("GIT_WORK_TREE", &work)
            .args(["init", "-q"])
            .output()
            .unwrap();
        assert!(out.status.success());
        Command::new("git").env("HOME", &fake_home).env("GIT_DIR", home.join("other")).env("GIT_WORK_TREE", &work).args(["add", "-A"]).current_dir(&work).output().unwrap();
        assert!(marker.exists(), "control: the filter runs with the person's config");
    }
}
