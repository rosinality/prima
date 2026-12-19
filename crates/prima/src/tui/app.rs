//! The interface's state, kept apart from the terminal so it can be tested and rendered to a test backend.

use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
use prima_core::agent::{Event, Status};
use prima_core::config::Mode;
use tokio::sync::oneshot;

#[derive(Debug, Clone, PartialEq)]
pub enum Item {
    User(String),
    Assistant(String),
    Thinking(String),
    Tool { id: String, command: String, escalate: bool, how: Option<String>, ran: Option<bool>, result: Option<String>, ok: bool },
    Notice(String),
    Error(String),
    /// A patch, coloured by line.
    Diff(String),
    /// What a turn changed in the files: each as (add|delete|modify|move, path), and the patch (shown on a click).
    Changes { files: Vec<(String, String)>, patch: String },
    /// An image (one you sent, or one the model looked at): drawn in the terminal when it takes kitty graphics,
    /// else named. `id` is its number for the terminal; `png` what is sent; the size in cells.
    Image { id: u32, label: String, png: std::sync::Arc<Vec<u8>>, cols: u16, rows: u16, pixels: (u32, u32) },
}

/// A subagent's conversation on view: its id, its session (none until its process opened one) and what it shows.
#[derive(Debug, Clone)]
pub struct Peek {
    pub id: String,
    pub session: Option<String>,
    pub items: Vec<Item>,
}

/// The end of a running command's output, as it is written: whole lines kept (the last few), the line being
/// written, and bytes of a character not yet complete. A carriage return starts the line again (progress bars).
#[derive(Debug, Default, Clone)]
pub struct LiveOut {
    pub lines: std::collections::VecDeque<String>,
    pub current: String,
    pending: Vec<u8>,
    cr: bool,
}

impl LiveOut {
    pub const KEEP: usize = 4;

    pub fn push(&mut self, data: &[u8]) {
        self.pending.extend_from_slice(data);
        // Decode what is whole; a character cut by the chunk's end waits for the rest.
        let valid = match std::str::from_utf8(&self.pending) {
            Ok(s) => s.len(),
            Err(e) if e.error_len().is_none() => e.valid_up_to(),
            Err(e) => e.valid_up_to() + e.error_len().unwrap_or(1),
        };
        let bytes: Vec<u8> = self.pending.drain(..valid).collect();
        let text = String::from_utf8_lossy(&bytes).into_owned();
        for c in strip_escapes(&text).chars() {
            match c {
                '\n' => {
                    self.cr = false;
                    self.lines.push_back(std::mem::take(&mut self.current));
                    while self.lines.len() > Self::KEEP {
                        self.lines.pop_front();
                    }
                }
                '\r' => self.cr = true,
                c => {
                    if self.cr {
                        self.current.clear();
                        self.cr = false;
                    }
                    if !c.is_control() || c == '\t' {
                        self.current.push(if c == '\t' { ' ' } else { c });
                    }
                }
            }
        }
    }

    /// The last few lines to show, the one being written last.
    pub fn tail(&self) -> Vec<String> {
        let mut out: Vec<String> = self.lines.iter().cloned().collect();
        if !self.current.is_empty() {
            out.push(self.current.clone());
        }
        let skip = out.len().saturating_sub(Self::KEEP);
        out.split_off(skip)
    }
}

/// Text without terminal escape sequences (colours, cursor moves).
pub fn strip_escapes(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut it = s.chars().peekable();
    while let Some(c) = it.next() {
        if c != '\x1b' {
            out.push(c);
            continue;
        }
        match it.peek() {
            // CSI: parameters, then a final byte in @..~.
            Some('[') => {
                it.next();
                for d in it.by_ref() {
                    if ('@'..='~').contains(&d) {
                        break;
                    }
                }
            }
            // OSC: up to BEL or ESC \.
            Some(']') => {
                it.next();
                while let Some(d) = it.next() {
                    if d == '\x07' || (d == '\x1b' && it.peek() == Some(&'\\')) {
                        if d == '\x1b' {
                            it.next();
                        }
                        break;
                    }
                }
            }
            _ => {
                it.next();
            }
        }
    }
    out
}

/// Work for the agent's side, asked for by a command.
#[derive(Debug, Clone, PartialEq)]
pub enum Op {
    Undo,
    Redo,
    Diff(Option<String>),
    /// A fresh session in this folder.
    New,
    Fork,
    Rename(String),
    /// Open the session picker, with every folder's sessions or this one's.
    Resume { all: bool },
    Open(String),
    Trash(String),
    Model(Option<String>),
    /// The `/model` picker.
    ModelList,
    Effort(Option<String>),
    Status,
    Export,
    Mcp(Option<String>),
    /// The picker of your messages to rewind to, and a rewind to before the Nth.
    RewindList,
    Rewind(usize),
    RenameSession { id: String, name: String },
    /// To a subagent: `send` (the person's instruction), `pause`, `resume` or `stop`.
    Agent { id: String, action: String, text: String },
    Login { provider: String, key: String },
    Logout(Option<String>),
    Theme(String),
    /// Open the settings list.
    Settings,
    /// Write one setting: its key and value.
    Set(String, String),
}

/// What the picker picks.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PickKind {
    Sessions,
    Models,
    Rewind,
    Agents,
    Settings,
}

/// Ctrl-F: what is looked for, whether it is still being typed, and which match (from the newest) is shown.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Find {
    pub query: String,
    pub typing: bool,
    pub current: usize,
    /// How many matches the last draw found.
    pub hits: usize,
}

/// What `$EDITOR` is opened on.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum EditTarget {
    /// The message being written.
    Input,
    /// The model's transcript.
    Transcript,
}

/// One session in the picker.
#[derive(Debug, Clone, PartialEq)]
pub struct PickRow {
    pub id: String,
    pub name: String,
    /// When it was last used, and the folder when the picker shows every folder.
    pub detail: String,
    /// A row that cannot be picked (a message the conversation can no longer be rewound to).
    pub enabled: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Picker {
    pub kind: PickKind,
    pub rows: Vec<PickRow>,
    pub selected: usize,
    pub all: bool,
    /// Ctrl-R in the sessions picker: the new name being typed.
    pub renaming: Option<String>,
}

impl Picker {
    pub fn new(kind: PickKind, rows: Vec<PickRow>) -> Self {
        Self { kind, rows, selected: 0, all: false, renaming: None }
    }
}

/// A slash command: its name, the arguments it takes (each one a completion) and a line of help.
pub struct Command {
    pub name: &'static str,
    pub args: &'static [&'static str],
    pub help: &'static str,
}

pub const COMMANDS: &[Command] = &[
    Command { name: "help", args: &[], help: "list commands and keys" },
    Command { name: "mode", args: &["auto", "ask", "yolo"], help: "show or switch how commands outside the sandbox are approved" },
    Command { name: "skills", args: &[], help: "the skills a session here can use (yours and the repository's), and named agents" },
    Command { name: "thinking", args: &[], help: "show or hide the model's reasoning (Ctrl-T)" },
    Command { name: "diff", args: &["all"], help: "what the files changed since your last message (all: the whole session; or a path)" },
    Command { name: "undo", args: &[], help: "put the files back as they were before your last message (again: one further)" },
    Command { name: "redo", args: &[], help: "take back the last /undo: the files as they were just before it" },
    Command { name: "resume", args: &[], help: "pick a session to go on with (Ctrl-A every folder's, Ctrl-D to the trash)" },
    Command { name: "new", args: &[], help: "start a fresh session in this folder (also /clear)" },
    Command { name: "fork", args: &[], help: "go on in a copy of this session; it stays as it was (also /branch)" },
    Command { name: "rename", args: &[], help: "name this session: /rename NAME" },
    Command { name: "model", args: &[], help: "show the model, or switch: /model NAME (same provider)" },
    Command { name: "effort", args: &["low", "medium", "high", "xhigh", "max"], help: "show or set how hard the model thinks" },
    Command { name: "status", args: &[], help: "model, context, cost, session, sandbox, MCP servers and skills (also /usage)" },
    Command { name: "copy", args: &["code"], help: "copy the last reply as Markdown (/copy N: the Nth from the end; code: its last code block)" },
    Command { name: "context", args: &[], help: "open the model's editable transcript in $EDITOR" },
    Command { name: "init", args: &[], help: "ask the model to write an AGENTS.md for this repository" },
    Command { name: "review", args: &[], help: "ask the model to review the uncommitted changes" },
    Command { name: "export", args: &[], help: "save this conversation as a web page" },
    Command { name: "mcp", args: &[], help: "your MCP servers; /mcp NAME lists one's tools" },
    Command { name: "agents", args: &[], help: "the subagents: pick one to write to (Ctrl-P pause or resume, Ctrl-K stop)" },
    Command { name: "agent", args: &[], help: "/agent ID MESSAGE gives a subagent more to do as your words; /agent ID pause|resume|stop" },
    Command { name: "rewind", args: &[], help: "go back to before one of your messages: conversation and files (also Esc Esc)" },
    Command { name: "theme", args: &["auto", "dark", "light"], help: "the shade behind your messages; set `theme` in config.toml to keep it" },
    Command { name: "settings", args: &[], help: "the settings in config.toml: pick one to change it (/set KEY VALUE)" },
    Command { name: "set", args: &[], help: "change a setting in config.toml, its comments kept: /set KEY VALUE" },
    Command { name: "vim", args: &[], help: "vim keys in the input, or the usual ones again (`editor_mode` in config.toml)" },
    Command { name: "mouse", args: &[], help: "leave selection and scrolling to the terminal, or take them back (`mouse` in config.toml)" },
    Command { name: "login", args: &["anthropic", "openai", "gemini", "openai-chat"], help: "save an API key, typed unseen" },
    Command { name: "logout", args: &["anthropic", "openai", "gemini", "openai-chat"], help: "remove a saved API key" },
    Command { name: "quit", args: &[], help: "leave prima (also /exit)" },
];

/// Other names of commands.
const ALIASES: &[&str] = &["exit", "clear", "branch", "usage"];

/// prima's commands that are messages to the model.
const PROMPTS: &[&str] = &["init", "review"];

pub const KEYS: &str = "keys: Enter sends (while the model works: queued for its next step; ↑ on an empty input takes it back) · \
Shift-Enter, Alt-Enter or Ctrl-J new line · ↑/↓ what you sent · Ctrl-R search it · Tab completes / commands and @ files · \
!cmd runs in your shell and shares the output (!!cmd keeps it to you) · Ctrl-G write in $EDITOR · Ctrl-V paste an image · \
click a command (or Ctrl-O for all) to show its output · Esc or Ctrl-C stops the turn · Esc Esc clears the input, or on an empty one rewinds · \
Ctrl-F find (Enter or n older, N newer) · Alt-↑/↓ (Ctrl-↑/↓) your previous or next message · Alt-P switch model · \
Ctrl-C clears, then quits · wheel, PageUp/PageDown, Shift-↑/↓ scroll · End to the bottom · Ctrl-L redraw · Ctrl-Z suspend · ? on an empty input: these keys";

/// One completion offered while a command is typed: what the input becomes, and how it is shown.
#[derive(Debug, Clone, PartialEq)]
pub struct Suggestion {
    pub text: String,
    pub label: String,
    pub help: String,
}

pub struct Approval {
    pub command: String,
    pub why: String,
    pub reply: oneshot::Sender<bool>,
}

/// The model's question to the person (`prima ask`): answered from the input (Enter), or declined (Esc).
pub struct Question {
    pub text: String,
    pub reply: oneshot::Sender<Option<String>>,
}

/// What a key press asks the outside world to do.
#[derive(Debug, PartialEq)]
pub enum Action {
    None,
    Submit(String),
    Interrupt,
    /// Ctrl-X: stop the command that is running; the turn goes on.
    CancelCommand,
    /// Show subagent *id*'s own conversation (from the agents list).
    Peek(String),
    /// Alt-←/→: the previous or next session in this folder.
    Cycle(i32),
    SetMode(Mode),
    Op(Op),
    /// Run a command in the person's own shell; share its output with the next message.
    Shell { command: String, share: bool },
    Editor(EditTarget),
    /// Ctrl-V: an image from the clipboard.
    PasteImage,
    Mouse(bool),
    Copy(String),
    Redraw,
    Suspend,
    Quit,
}

/// Lines rendered for one message, with the (width, text length) they were rendered for.
pub type Rendered = ((usize, usize), Vec<ratatui::text::Line<'static>>);

pub struct App {
    pub items: Vec<Item>,
    pub input: String,
    /// Cursor position in `input`, in chars.
    pub cursor: usize,
    pub busy: bool,
    pub meter: String,
    pub mode: Mode,
    pub model: String,
    pub session: String,
    pub approval: Option<Approval>,
    pub picker: Option<Picker>,
    /// Lines scrolled up from the bottom of the conversation; 0 follows new output.
    pub scroll: usize,
    /// The conversation's height in lines and the view's height at the last draw, so scrolling can be clamped and
    /// a scrolled-up view stays put while output arrives.
    pub drawn_lines: usize,
    pub view_height: usize,
    pub show_thinking: bool,
    pub spinner: usize,
    /// The highlighted completion, and whether Esc put the list away until the input changes.
    pub selected: usize,
    pub hide_suggestions: bool,
    /// The skills one can type as `/NAME`, with a line of help each.
    pub extra: Vec<(String, String)>,
    /// Tool calls whose output is shown; the rest show a one-line summary.
    pub expanded: std::collections::HashSet<usize>,
    /// A subagent's own conversation, shown read-only in place of this one (Esc closes it).
    pub peek: Option<Peek>,
    /// The model's question waiting for the person's answer.
    pub question: Option<Question>,
    /// The terminal draws kitty graphics, with cells this many pixels wide and high.
    pub graphics: Option<(u16, u16)>,
    next_image: u32,
    /// Where the conversation's images begin, as rendered: (line, item index).
    pub image_anchors: std::cell::RefCell<Vec<(usize, usize)>>,
    /// The images fully in view, as last drawn: (id, x, y, cols, rows).
    pub placements: Vec<(u32, u16, u16, u16, u16)>,
    /// Output of the commands running now, by tool call id.
    pub live: std::collections::HashMap<String, LiveOut>,
    /// What the context holds, and the model's window when known.
    pub usage: Option<(u64, Option<u64>)>,
    /// Where the conversation was drawn and which tool call each of its rows belongs to, for mouse clicks.
    pub body_top: u16,
    pub row_owner: Vec<Option<usize>>,
    /// The background of the person's own messages: a shade just off the terminal's.
    pub user_bg: ratatui::style::Color,
    /// Messages sent while the model works, shared with the agent until it reads them.
    pub queued: Arc<Mutex<Vec<prima_core::agent::Queued>>>,
    /// Approvals waiting behind the one shown (subagents ask too).
    pub approvals: std::collections::VecDeque<Approval>,
    /// The session's subagents, as last reported.
    pub subagents: Vec<prima_core::subagents::Info>,
    /// What was sent, oldest first; where ↑/↓ are in it, and what was being written before.
    pub sent: Vec<String>,
    pub hist: Option<usize>,
    pub draft: String,
    /// Ctrl-R: what is searched for, and the entry found last.
    pub search: Option<(String, usize)>,
    /// Files in the working directory, for `@` completion.
    pub files: Vec<String>,
    /// Long pastes, shown in the input as `[paste #N: L lines]`.
    pub pastes: Vec<String>,
    last_esc: Option<Instant>,
    pub turn_started: Option<Instant>,
    /// Output of `!` commands and pasted images, attached to the next message.
    pub shared: Vec<prima_core::agent::Attachment>,
    /// Pasted images, by the token that stands for each in the input.
    pub images: Vec<(String, prima_core::agent::Attachment)>,
    pub find: Option<Find>,
    /// Alt-↑/↓ asked for: -1 the previous message of yours, 1 the next; done at the next draw.
    pub jump: i8,
    /// Vim keys in the input, and whether it is in normal mode (with a `d` waiting for its motion).
    pub vim: bool,
    pub normal: bool,
    pending_d: bool,
    /// `/login`: the provider, and the key as it is typed (never shown, sent or recorded).
    pub secret: Option<(String, String)>,
    pub mouse: bool,
    /// `bell`, `system` or `off`, when a long turn ends.
    pub notify: String,
    pub agents: Vec<(String, String)>,
    pub shell_seq: usize,
    /// A `!` command is running: Esc and Ctrl-C stop it.
    pub shell_running: bool,
    /// Assistant messages already rendered from Markdown, by item index, with the width and text length they
    /// were rendered for.
    pub rendered: std::cell::RefCell<std::collections::HashMap<usize, Rendered>>,
}

impl App {
    pub fn new(model: &str, mode: Mode, session: &str) -> Self {
        Self {
            items: vec![],
            input: String::new(),
            cursor: 0,
            busy: false,
            meter: String::new(),
            mode,
            model: model.to_string(),
            session: session.to_string(),
            approval: None,
            picker: None,
            scroll: 0,
            drawn_lines: 0,
            view_height: 0,
            show_thinking: true,
            spinner: 0,
            selected: 0,
            hide_suggestions: false,
            extra: Vec::new(),
            rendered: Default::default(),
            expanded: Default::default(),
            live: Default::default(),
            usage: None,
            peek: None,
            question: None,
            graphics: None,
            next_image: 0,
            image_anchors: Default::default(),
            placements: Vec::new(),
            body_top: 0,
            row_owner: Vec::new(),
            user_bg: ratatui::style::Color::Indexed(236),
            queued: Default::default(),
            approvals: Default::default(),
            subagents: Vec::new(),
            sent: Vec::new(),
            hist: None,
            draft: String::new(),
            search: None,
            files: Vec::new(),
            pastes: Vec::new(),
            last_esc: None,
            turn_started: None,
            shared: Vec::new(),
            images: Vec::new(),
            find: None,
            jump: 0,
            vim: false,
            normal: false,
            pending_d: false,
            secret: None,
            mouse: true,
            notify: "bell".into(),
            agents: Vec::new(),
            shell_seq: 0,
            shell_running: false,
        }
    }

    /// Start over for another session: its conversation replaces this one's.
    pub fn reset(&mut self, model: &str, session: &str) {
        self.items.clear();
        self.rendered.borrow_mut().clear();
        self.expanded.clear();
        self.scroll = 0;
        self.model = model.to_string();
        self.session = session.to_string();
        self.meter.clear();
        self.picker = None;
    }

    pub fn apply(&mut self, e: Event) {
        match e {
            Event::Text(t) => match self.items.last_mut() {
                Some(Item::Assistant(s)) => s.push_str(&t),
                _ => self.items.push(Item::Assistant(t)),
            },
            Event::Thinking(t) => match self.items.last_mut() {
                Some(Item::Thinking(s)) => s.push_str(&t),
                _ => self.items.push(Item::Thinking(t)),
            },
            Event::ToolStart { id, command, escalate } => {
                self.items.push(Item::Tool { id, command, escalate, how: None, ran: None, result: None, ok: false })
            }
            Event::ToolDecision { id, ran: r, how: h } => {
                if let Some(Item::Tool { how, ran, .. }) = self.tool_mut(&id) {
                    *how = Some(h);
                    *ran = Some(r);
                }
            }
            Event::ToolEnd { id, result: res, ok: k } => {
                self.live.remove(&id);
                if let Some(Item::Tool { result, ok, .. }) = self.tool_mut(&id) {
                    *result = Some(res);
                    *ok = k;
                }
            }
            Event::Meter(m) => self.meter = m.trim_start_matches("[harness] ").to_string(),
            Event::Notice(n) => self.items.push(Item::Notice(n)),
            Event::Retry { wait_s, reason } => self.items.push(Item::Notice(format!("retrying in {wait_s:.0}s: {reason}"))),
            Event::Delivered(texts) => self.items.extend(texts.into_iter().map(Item::User)),
            Event::Subagents(list) => self.subagents = list,
            Event::Reported(id) => self.items.push(Item::Notice(format!("subagent {id} reported"))),
            Event::Output { id, data } => self.live.entry(id).or_default().push(&data),
            Event::Image { media_type, data } => {
                if let Some(item) = self.image_item("the model looked at this image", &media_type, &data) {
                    self.items.push(item);
                }
            }
            Event::Usage { used, size, .. } => self.usage = Some((used, size)),
            // The meter line and notices already say these.
            Event::Inserted(_) | Event::Compaction { .. } | Event::Exited { .. } | Event::Child { .. } => {}
            Event::TurnEnd { status, reply } => {
                self.busy = false;
                match status {
                    Status::Done => {}
                    Status::Interrupted => self.items.push(Item::Notice("interrupted".into())),
                    _ => self.items.push(Item::Error(reply)),
                }
            }
        }
    }

    fn tool_mut(&mut self, id: &str) -> Option<&mut Item> {
        self.items.iter_mut().rev().find(|i| matches!(i, Item::Tool { id: t, .. } if t == id))
    }

    fn byte_at(&self, chars: usize) -> usize {
        self.input.char_indices().nth(chars).map(|(i, _)| i).unwrap_or(self.input.len())
    }

    /// Completions for a slash command being typed on one line, with the cursor at its end.
    pub fn suggestions(&self) -> Vec<Suggestion> {
        if self.hide_suggestions || self.cursor != self.input.chars().count() {
            return vec![];
        }
        let start = self.input.rfind(char::is_whitespace).map(|i| i + 1).unwrap_or(0);
        if let Some(frag) = self.input[start..].strip_prefix('@') {
            return self.file_matches(frag)
                .into_iter()
                .map(|f| Suggestion { text: format!("{}@{f} ", &self.input[..start]), label: format!("@{f}"), help: String::new() })
                .collect();
        }
        if self.input.contains('\n') {
            return vec![];
        }
        let Some(typed) = self.input.strip_prefix('/') else { return vec![] };
        match typed.split_once(' ') {
            None => COMMANDS
                .iter()
                .filter(|c| c.name.starts_with(typed))
                .map(|c| Suggestion {
                    text: if c.args.is_empty() { format!("/{}", c.name) } else { format!("/{} ", c.name) },
                    label: if c.args.is_empty() { format!("/{}", c.name) } else { format!("/{} {}", c.name, c.args.join("|")) },
                    help: c.help.to_string(),
                })
                .chain(self.extra.iter().filter(|(n, _)| n.starts_with(typed)).map(|(n, h)| Suggestion {
                    text: format!("/{n}"),
                    label: format!("/{n}"),
                    help: h.clone(),
                }))
                .collect(),
            Some((name, arg)) if !arg.contains(' ') => COMMANDS
                .iter()
                .filter(|c| c.name == name)
                .flat_map(|c| c.args.iter().map(move |a| (c, a)))
                .filter(|(_, a)| a.starts_with(arg) && **a != arg)
                .map(|(c, a)| Suggestion { text: format!("/{name} {a}"), label: format!("/{name} {a}"), help: c.help.to_string() })
                .collect(),
            _ => vec![],
        }
    }

    /// Files whose path holds *frag*, those whose name starts with it first, then the shortest.
    fn file_matches(&self, frag: &str) -> Vec<String> {
        let f = frag.to_lowercase();
        let mut m: Vec<(u8, usize, &String)> = self
            .files
            .iter()
            .filter(|p| p.to_lowercase().contains(&f))
            .map(|p| {
                let name = p.rsplit('/').next().unwrap_or(p).to_lowercase();
                (if name.starts_with(&f) { 0 } else if p.to_lowercase().starts_with(&f) { 1 } else { 2 }, p.len(), p)
            })
            .collect();
        m.sort();
        m.into_iter().take(30).map(|(_, _, p)| p.clone()).collect()
    }

    fn set_input(&mut self, text: String) {
        self.cursor = text.chars().count();
        self.input = text;
    }

    /// Keys that work the completion list while it is shown; `None` lets the key through.
    fn complete(&mut self, k: &KeyEvent) -> Option<Action> {
        let list = self.suggestions();
        if list.is_empty() || !k.modifiers.difference(KeyModifiers::SHIFT).is_empty() {
            return None;
        }
        let pick = list[self.selected.min(list.len() - 1)].clone();
        match k.code {
            KeyCode::Up if k.modifiers.is_empty() => self.selected = (self.selected + list.len() - 1) % list.len(),
            KeyCode::Down if k.modifiers.is_empty() => self.selected = (self.selected + 1) % list.len(),
            KeyCode::Esc => self.hide_suggestions = true,
            KeyCode::Tab => {
                self.set_input(pick.text);
                self.selected = 0;
            }
            // Enter runs the highlighted command, or fills in one that still needs an argument.
            KeyCode::Enter if k.modifiers.is_empty() => {
                self.selected = 0;
                if pick.text.ends_with(' ') {
                    self.set_input(pick.text);
                } else {
                    self.set_input(pick.text);
                    return Some(self.enter());
                }
            }
            _ => return None,
        }
        Some(Action::None)
    }

    pub fn key(&mut self, k: KeyEvent) -> Action {
        let ctrl = k.modifiers.contains(KeyModifiers::CONTROL);
        // The model's question: the input is the answer. Enter sends it, Esc (or Ctrl-C) declines.
        if self.question.is_some() && self.approval.is_none() {
            let send = |me: &mut Self, answer: Option<String>| {
                let q = me.question.take().unwrap();
                match &answer {
                    Some(a) => me.items.push(Item::User(a.clone())),
                    None => me.items.push(Item::Notice("you did not answer".into())),
                }
                let _ = q.reply.send(answer);
            };
            match k.code {
                KeyCode::Enter if !k.modifiers.intersects(KeyModifiers::ALT | KeyModifiers::SHIFT) && !self.input.trim().is_empty() => {
                    let a = std::mem::take(&mut self.input).trim().to_string();
                    self.cursor = 0;
                    send(self, Some(a));
                    return Action::None;
                }
                KeyCode::Esc => {
                    send(self, None);
                    return Action::None;
                }
                KeyCode::Char('c') if ctrl => {
                    send(self, None);
                    return Action::None;
                }
                _ => {}
            }
        }
        // A subagent on view: Esc goes back to this conversation (an approval still comes first).
        if self.peek.is_some() && self.approval.is_none() && k.code == KeyCode::Esc {
            self.peek = None;
            self.scroll = 0;
            return Action::None;
        }
        if let Some(a) = self.approval.take() {
            match k.code {
                KeyCode::Char('y') | KeyCode::Char('Y') => {
                    let _ = a.reply.send(true);
                    self.items.push(Item::Notice("you approved the command".into()));
                }
                KeyCode::Char('n') | KeyCode::Char('N') | KeyCode::Esc => {
                    let _ = a.reply.send(false);
                    self.items.push(Item::Notice("you declined the command".into()));
                }
                KeyCode::Char('c') if ctrl => {
                    let _ = a.reply.send(false);
                    self.approval = self.approvals.pop_front();
                    return Action::Interrupt;
                }
                _ => {
                    self.approval = Some(a);
                    return Action::None;
                }
            }
            // The next one waiting, if any.
            self.approval = self.approvals.pop_front();
            return Action::None;
        }
        if self.secret.is_some() {
            return self.secret_key(k);
        }
        if self.picker.is_some() {
            return self.pick(k);
        }
        if self.find.is_some()
            && let Some(a) = self.find_key(&k)
        {
            return a;
        }
        if self.vim
            && let Some(a) = self.vim_key(&k)
        {
            return a;
        }
        if let Some(a) = self.complete(&k) {
            return a;
        }
        let before = self.input.clone();
        let browsing = matches!(k.code, KeyCode::Up | KeyCode::Down) || (k.code == KeyCode::Char('r') && k.modifiers.contains(KeyModifiers::CONTROL));
        let action = self.edit(k);
        if self.input != before {
            self.selected = 0;
            self.hide_suggestions = false;
            if !browsing {
                self.hist = None;
                self.search = None;
            }
        }
        action
    }

    /// Keys while a picker is open.
    fn pick(&mut self, k: KeyEvent) -> Action {
        let ctrl = k.modifiers.contains(KeyModifiers::CONTROL);
        let Some(p) = self.picker.as_mut() else { return Action::None };
        let n = p.rows.len();
        // Ctrl-R: a new name for the highlighted session, typed here.
        if let Some(name) = p.renaming.as_mut() {
            match k.code {
                KeyCode::Esc => p.renaming = None,
                KeyCode::Backspace => {
                    name.pop();
                }
                KeyCode::Char(c) if !ctrl => name.push(c),
                KeyCode::Enter if n > 0 => {
                    let name = p.renaming.take().unwrap_or_default();
                    if !name.trim().is_empty() {
                        return Action::Op(Op::RenameSession { id: p.rows[p.selected.min(n - 1)].id.clone(), name: name.trim().to_string() });
                    }
                }
                _ => {}
            }
            return Action::None;
        }
        let sessions = p.kind == PickKind::Sessions;
        match k.code {
            KeyCode::Esc => self.picker = None,
            KeyCode::Char('c') if ctrl => self.picker = None,
            KeyCode::Up if n > 0 => p.selected = (p.selected + n - 1) % n,
            KeyCode::Down if n > 0 => p.selected = (p.selected + 1) % n,
            KeyCode::Char('a') if ctrl && sessions => return Action::Op(Op::Resume { all: !p.all }),
            KeyCode::Char('d') if ctrl && sessions && n > 0 => return Action::Op(Op::Trash(p.rows[p.selected.min(n - 1)].id.clone())),
            KeyCode::Char('r') if ctrl && sessions && n > 0 => p.renaming = Some(String::new()),
            KeyCode::Char('p') if ctrl && p.kind == PickKind::Agents && n > 0 => {
                let row = &p.rows[p.selected.min(n - 1)];
                let action = if row.detail.starts_with("working") || row.detail.starts_with("starting") { "pause" } else { "resume" };
                let id = row.id.clone();
                self.picker = None;
                return Action::Op(Op::Agent { id, action: action.into(), text: String::new() });
            }
            KeyCode::Char('o') if ctrl && p.kind == PickKind::Agents && n > 0 => {
                let id = p.rows[p.selected.min(n - 1)].id.clone();
                self.picker = None;
                return Action::Peek(id);
            }
            KeyCode::Char('k') if ctrl && p.kind == PickKind::Agents && n > 0 => {
                let id = p.rows[p.selected.min(n - 1)].id.clone();
                self.picker = None;
                return Action::Op(Op::Agent { id, action: "stop".into(), text: String::new() });
            }
            KeyCode::Enter if n > 0 => {
                let row = p.rows[p.selected.min(n - 1)].clone();
                if !row.enabled {
                    self.items.push(Item::Error("the conversation before that message has changed since (an edit or a compaction); /undo still puts the files back".into()));
                    return Action::None;
                }
                let kind = p.kind;
                self.picker = None;
                return match kind {
                    PickKind::Agents => {
                        // Write to it: the input is ready for the message.
                        self.set_input(format!("/agent {} ", row.id));
                        Action::None
                    }
                    PickKind::Sessions => Action::Op(Op::Open(row.id)),
                    PickKind::Models => Action::Op(Op::Model(Some(row.id))),
                    PickKind::Rewind => Action::Op(Op::Rewind(row.id.parse().unwrap_or(0))),
                    PickKind::Settings => {
                        // Ready to change: the value as it is, after the key.
                        self.set_input(format!("/set {} {}", row.id, row.detail.split(" · ").next().unwrap_or_default()));
                        Action::None
                    }
                };
            }
            _ => {}
        }
        Action::None
    }

    /// Keys while `/login` takes a key: nothing of it is shown, kept in history, or sent to the model.
    fn secret_key(&mut self, k: KeyEvent) -> Action {
        let ctrl = k.modifiers.contains(KeyModifiers::CONTROL);
        let Some((_, key)) = self.secret.as_mut() else { return Action::None };
        match k.code {
            KeyCode::Esc => {
                self.secret = None;
                self.items.push(Item::Notice("no key saved".into()));
            }
            KeyCode::Char('c') if ctrl => self.secret = None,
            KeyCode::Backspace => {
                key.pop();
            }
            KeyCode::Char(c) if !ctrl => key.push(c),
            KeyCode::Enter => {
                let (provider, key) = self.secret.take().unwrap_or_default();
                if key.trim().is_empty() {
                    self.items.push(Item::Notice("no key saved".into()));
                    return Action::None;
                }
                return Action::Op(Op::Login { provider, key: key.trim().to_string() });
            }
            _ => {}
        }
        Action::None
    }

    /// A paste of the key: whole, into the hidden prompt.
    pub fn paste_secret(&mut self, text: &str) -> bool {
        match self.secret.as_mut() {
            Some((_, key)) => {
                key.push_str(text.trim());
                true
            }
            None => false,
        }
    }

    /// Keys while Ctrl-F is open; `None` lets the key through (scrolling keys).
    fn find_key(&mut self, k: &KeyEvent) -> Option<Action> {
        let ctrl = k.modifiers.contains(KeyModifiers::CONTROL);
        let f = self.find.as_mut()?;
        match k.code {
            KeyCode::Esc => self.find = None,
            KeyCode::Char('c') if ctrl => self.find = None,
            KeyCode::Char('f') if ctrl => f.typing = true,
            KeyCode::Enter if f.typing => {
                f.typing = false;
                f.current = 0;
            }
            KeyCode::Enter | KeyCode::Char('n') if !f.typing => f.current = (f.current + 1).min(f.hits.saturating_sub(1)),
            KeyCode::Char('N') if !f.typing => f.current = f.current.saturating_sub(1),
            KeyCode::Backspace => {
                f.typing = true;
                f.query.pop();
                f.current = 0;
            }
            KeyCode::Char(c) if f.typing && !ctrl => {
                f.query.push(c);
                f.current = 0;
            }
            KeyCode::PageUp | KeyCode::PageDown | KeyCode::Up | KeyCode::Down | KeyCode::End => return None,
            _ => {}
        }
        Some(Action::None)
    }

    /// Vim keys: Esc to normal mode, and the usual motions and edits there; `None` lets the key through.
    fn vim_key(&mut self, k: &KeyEvent) -> Option<Action> {
        if !k.modifiers.difference(KeyModifiers::SHIFT).is_empty() {
            return None;
        }
        if !self.normal {
            // Esc leaves insert mode when there is text; otherwise it stops the turn or opens the rewind as usual.
            if k.code == KeyCode::Esc && !self.input.is_empty() && !self.busy {
                self.normal = true;
                self.cursor = self.cursor.saturating_sub(1);
                return Some(Action::None);
            }
            return None;
        }
        let chars: Vec<char> = self.input.chars().collect();
        let len = chars.len();
        let word_fwd = |from: usize| {
            let mut i = from;
            while i < len && !chars[i].is_whitespace() {
                i += 1;
            }
            while i < len && chars[i].is_whitespace() {
                i += 1;
            }
            i.min(len.saturating_sub(1))
        };
        let word_back = |from: usize| {
            let mut i = from;
            while i > 0 && chars[i - 1].is_whitespace() {
                i -= 1;
            }
            while i > 0 && !chars[i - 1].is_whitespace() {
                i -= 1;
            }
            i
        };
        let d = std::mem::take(&mut self.pending_d);
        match k.code {
            KeyCode::Char('d') if d => {
                self.input.clear();
                self.cursor = 0;
            }
            KeyCode::Char('d') => self.pending_d = true,
            KeyCode::Char('w') if d => {
                let to = word_fwd(self.cursor).max(self.cursor);
                let to = if to + 1 == len { len } else { to };
                let (a, b) = (self.byte_at(self.cursor), self.byte_at(to));
                self.input.drain(a..b);
            }
            KeyCode::Char('i') => self.normal = false,
            KeyCode::Char('a') => {
                self.normal = false;
                self.cursor = (self.cursor + 1).min(len);
            }
            KeyCode::Char('A') => {
                self.normal = false;
                self.cursor = len;
            }
            KeyCode::Char('I') => {
                self.normal = false;
                self.cursor = 0;
            }
            KeyCode::Char('h') | KeyCode::Left => self.cursor = self.cursor.saturating_sub(1),
            KeyCode::Char('l') | KeyCode::Right => self.cursor = (self.cursor + 1).min(len.saturating_sub(1)),
            KeyCode::Char('0') | KeyCode::Char('^') => self.cursor = 0,
            KeyCode::Char('$') => self.cursor = len.saturating_sub(1),
            KeyCode::Char('w') => self.cursor = word_fwd(self.cursor),
            KeyCode::Char('b') => self.cursor = word_back(self.cursor),
            KeyCode::Char('x') if self.cursor < len => {
                let b = self.byte_at(self.cursor);
                self.input.remove(b);
                self.cursor = self.cursor.min(self.input.chars().count().saturating_sub(1));
            }
            KeyCode::Char('D') => {
                let b = self.byte_at(self.cursor);
                self.input.truncate(b);
                self.cursor = self.cursor.saturating_sub(1);
            }
            KeyCode::Char('k') => return Some(self.edit(KeyEvent::new(KeyCode::Up, KeyModifiers::NONE))),
            KeyCode::Char('j') => return Some(self.edit(KeyEvent::new(KeyCode::Down, KeyModifiers::NONE))),
            KeyCode::Enter => {
                self.normal = false;
                return None;
            }
            KeyCode::Esc => return None,
            _ => {}
        }
        Some(Action::None)
    }

    fn edit(&mut self, k: KeyEvent) -> Action {
        let ctrl = k.modifiers.contains(KeyModifiers::CONTROL);
        match k.code {
            KeyCode::Char('c') if ctrl => {
                if self.busy || self.shell_running {
                    return Action::Interrupt;
                }
                if !self.input.is_empty() {
                    self.input.clear();
                    self.cursor = 0;
                    return Action::None;
                }
                Action::Quit
            }
            KeyCode::Char('d') if ctrl && !self.busy && self.input.is_empty() => Action::Quit,
            KeyCode::Left if k.modifiers.contains(KeyModifiers::ALT) && !self.busy => Action::Cycle(-1),
            KeyCode::Right if k.modifiers.contains(KeyModifiers::ALT) && !self.busy => Action::Cycle(1),
            KeyCode::Char('x') if ctrl && self.busy && self.command_running() => Action::CancelCommand,
            KeyCode::Esc if self.busy || self.shell_running => Action::Interrupt,
            KeyCode::Esc => {
                // Twice in a row clears what is being written (↑ brings it back), or on an empty input offers to
                // rewind to before one of your messages.
                if self.last_esc.is_some_and(|t| t.elapsed() < Duration::from_millis(800)) {
                    self.last_esc = None;
                    if self.input.is_empty() {
                        return Action::Op(Op::RewindList);
                    }
                    self.sent.push(std::mem::take(&mut self.input));
                    self.cursor = 0;
                } else {
                    self.last_esc = Some(Instant::now());
                }
                Action::None
            }
            KeyCode::Char('f') if ctrl => {
                self.find = Some(Find { typing: true, ..Default::default() });
                Action::None
            }
            KeyCode::Char('v') if ctrl => Action::PasteImage,
            KeyCode::Char('p') if k.modifiers.contains(KeyModifiers::ALT) => Action::Op(Op::ModelList),
            KeyCode::Up if k.modifiers.intersects(KeyModifiers::ALT | KeyModifiers::CONTROL) => {
                self.jump = -1;
                Action::None
            }
            KeyCode::Down if k.modifiers.intersects(KeyModifiers::ALT | KeyModifiers::CONTROL) => {
                self.jump = 1;
                Action::None
            }
            KeyCode::Char('g') if ctrl => Action::Editor(EditTarget::Input),
            KeyCode::Char('l') if ctrl => Action::Redraw,
            KeyCode::Char('z') if ctrl => Action::Suspend,
            KeyCode::Char('r') if ctrl => {
                self.search_history();
                Action::None
            }
            KeyCode::Char('?') if self.input.is_empty() => {
                self.items.push(Item::Notice(KEYS.into()));
                Action::None
            }
            KeyCode::Up if k.modifiers.is_empty() && self.busy && self.input.is_empty() && !self.queued.lock().unwrap().is_empty() => {
                // Take back the last queued message before the model reads it.
                let taken = self.queued.lock().unwrap().pop();
                if let Some(t) = taken {
                    self.set_input(t.text);
                    self.items.push(Item::Notice("taken back before the model read it".into()));
                }
                Action::None
            }
            KeyCode::Up if k.modifiers.is_empty() && !self.input.contains('\n') && (self.input.is_empty() || self.hist.is_some()) => {
                let at = self.hist.unwrap_or(self.sent.len());
                if at > 0 {
                    if self.hist.is_none() {
                        self.draft = self.input.clone();
                    }
                    self.hist = Some(at - 1);
                    self.set_input(self.sent[at - 1].clone());
                }
                Action::None
            }
            KeyCode::Down if k.modifiers.is_empty() && self.hist.is_some() => {
                let at = self.hist.unwrap() + 1;
                if at < self.sent.len() {
                    self.hist = Some(at);
                    self.set_input(self.sent[at].clone());
                } else {
                    self.hist = None;
                    let draft = std::mem::take(&mut self.draft);
                    self.set_input(draft);
                }
                Action::None
            }
            KeyCode::End if !ctrl => {
                self.scroll = 0;
                self.cursor = self.input.chars().count();
                Action::None
            }
            KeyCode::Char('t') if ctrl => {
                self.show_thinking = !self.show_thinking;
                Action::None
            }
            KeyCode::Char('j') if ctrl => self.insert('\n'),
            KeyCode::Char('o') if ctrl => {
                self.toggle_all();
                Action::None
            }
            KeyCode::Enter if k.modifiers.intersects(KeyModifiers::ALT | KeyModifiers::SHIFT) => self.insert('\n'),
            KeyCode::Enter => self.enter(),
            KeyCode::Char('a') if ctrl => {
                self.cursor = 0;
                Action::None
            }
            KeyCode::Char('e') if ctrl => {
                self.cursor = self.input.chars().count();
                Action::None
            }
            KeyCode::Char('u') if ctrl => {
                let b = self.byte_at(self.cursor);
                self.input.drain(..b);
                self.cursor = 0;
                Action::None
            }
            KeyCode::Char(c) if !ctrl => self.insert(c),
            KeyCode::Backspace if self.cursor > 0 => {
                self.cursor -= 1;
                let b = self.byte_at(self.cursor);
                self.input.remove(b);
                Action::None
            }
            KeyCode::Left => {
                self.cursor = self.cursor.saturating_sub(1);
                Action::None
            }
            KeyCode::Right => {
                self.cursor = (self.cursor + 1).min(self.input.chars().count());
                Action::None
            }
            KeyCode::PageUp => self.scroll_by(self.page() as isize),
            KeyCode::PageDown => self.scroll_by(-(self.page() as isize)),
            KeyCode::Up if k.modifiers.contains(KeyModifiers::SHIFT) => self.scroll_by(1),
            KeyCode::Down if k.modifiers.contains(KeyModifiers::SHIFT) => self.scroll_by(-1),
            KeyCode::End if ctrl => {
                self.scroll = 0;
                Action::None
            }
            _ => Action::None,
        }
    }

    /// A click on the conversation at screen row *row*: shows or hides the output of the command there.
    pub fn click(&mut self, row: u16) {
        let Some(Some(i)) = row.checked_sub(self.body_top).and_then(|r| self.row_owner.get(r as usize)) else { return };
        if !self.expanded.remove(i) {
            self.expanded.insert(*i);
        }
    }

    /// Whether one of the model's commands is running now.
    pub fn command_running(&self) -> bool {
        self.items.iter().rev().take(20).any(|i| matches!(i, Item::Tool { id, ran: Some(true), result: None, .. } if !id.starts_with("shell-")))
    }

    /// Show every command's output, or hide them all if all are shown.
    pub fn toggle_all(&mut self) {
        let tools: Vec<usize> =
            self.items.iter().enumerate().filter(|(_, i)| matches!(i, Item::Tool { .. })).map(|(k, _)| k).collect();
        if tools.iter().all(|k| self.expanded.contains(k)) {
            self.expanded.clear();
        } else {
            self.expanded.extend(tools);
        }
    }

    fn page(&self) -> usize {
        self.view_height.saturating_sub(2).max(1)
    }

    /// Scroll the conversation up (positive) or down by *lines*, no further than its top.
    pub fn scroll_by(&mut self, lines: isize) -> Action {
        let max = self.drawn_lines.saturating_sub(self.view_height);
        self.scroll = self.scroll.saturating_add_signed(lines).min(max);
        Action::None
    }

    /// Text pasted at the cursor; a long paste is kept aside and shown as one token.
    pub fn paste(&mut self, text: &str) {
        if self.paste_secret(text) {
            return;
        }
        // A dragged-in image file arrives as its path: attach the image.
        if let Some(path) = image_path(text) {
            match std::fs::read(&path) {
                Ok(data) => {
                    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
                    self.attach_image(&name, media_type(&path), data);
                    return;
                }
                Err(e) => self.items.push(Item::Error(format!("could not read {}: {e}", path.display()))),
            }
        }
        let text = text.replace("\r\n", "\n").replace('\r', "\n");
        let lines = text.lines().count();
        let piece = if lines > 5 || text.chars().count() > 1000 {
            self.pastes.push(text);
            format!("[paste #{}: {lines} lines]", self.pastes.len())
        } else {
            text
        };
        let b = self.byte_at(self.cursor);
        self.input.insert_str(b, &piece);
        self.cursor += piece.chars().count();
        self.hide_suggestions = false;
    }

    /// An image for the next message, shown in the input as a token.
    /// An image as an item: decoded, sized to at most 60 columns and 18 rows, sent as PNG. None when it cannot be
    /// decoded.
    pub fn image_item(&mut self, label: &str, media_type: &str, data: &[u8]) -> Option<Item> {
        let img = image::load_from_memory(data).ok()?;
        let (w, h) = (img.width().max(1), img.height().max(1));
        let (cw, ch) = self.graphics.unwrap_or((8, 16));
        let (cw, ch) = (cw.max(1) as f64, ch.max(1) as f64);
        let mut cols = ((w as f64 / cw).ceil() as u16).clamp(1, 60);
        let mut rows = ((h as f64 * (cols as f64 * cw / w as f64) / ch).ceil() as u16).max(1);
        if rows > 18 {
            rows = 18;
            cols = ((w as f64 * (rows as f64 * ch / h as f64) / cw).ceil() as u16).clamp(1, 60);
        }
        let png = if media_type == "image/png" {
            data.to_vec()
        } else {
            let mut out = std::io::Cursor::new(Vec::new());
            img.write_to(&mut out, image::ImageFormat::Png).ok()?;
            out.into_inner()
        };
        self.next_image += 1;
        Some(Item::Image { id: 1000 + self.next_image, label: label.to_string(), png: std::sync::Arc::new(png), cols, rows, pixels: (w, h) })
    }

    pub fn attach_image(&mut self, name: &str, media_type: &str, data: Vec<u8>) {
        if data.len() > 5 << 20 {
            self.items.push(Item::Error(format!("{name} is over 5 MB; models take images up to about that size")));
            return;
        }
        let token = format!("[image #{}: {name}]", self.images.len() + 1);
        let b = self.byte_at(self.cursor);
        self.input.insert_str(b, &token);
        self.cursor += token.chars().count();
        self.images.push((token, prima_core::agent::Attachment::Image { media_type: media_type.to_string(), data }));
    }

    /// The message with each paste token replaced by what was pasted.
    fn expand_pastes(&self, text: &str) -> String {
        let mut out = text.to_string();
        for (i, p) in self.pastes.iter().enumerate() {
            let token = format!("[paste #{}: {} lines]", i + 1, p.lines().count());
            out = out.replace(&token, p);
        }
        out
    }

    /// Ctrl-R: the next older sent message holding what was typed when the search began.
    fn search_history(&mut self) {
        let (needle, from) = match &self.search {
            Some((n, at)) => (n.clone(), *at),
            None => (self.input.clone(), self.sent.len()),
        };
        if let Some(i) = (0..from).rev().find(|&i| self.sent[i].contains(&needle)) {
            self.set_input(self.sent[i].clone());
            self.search = Some((needle, i));
        } else {
            self.items.push(Item::Notice(format!("nothing older sent with {needle:?}")));
        }
    }

    fn insert(&mut self, c: char) -> Action {
        let b = self.byte_at(self.cursor);
        self.input.insert(b, c);
        self.cursor += 1;
        Action::None
    }

    fn enter(&mut self) -> Action {
        let text = self.input.trim().to_string();
        if text.is_empty() {
            return Action::None;
        }
        if let Some(cmd) = text.strip_prefix('!') {
            let (command, share) = match cmd.strip_prefix('!') {
                Some(c) => (c.trim().to_string(), false),
                None => (cmd.trim().to_string(), true),
            };
            self.input.clear();
            self.cursor = 0;
            if command.is_empty() {
                return Action::None;
            }
            self.sent.push(text.clone());
            return Action::Shell { command, share };
        }
        let first = text.strip_prefix('/').and_then(|c| c.split_whitespace().next());
        let extra = first.is_some_and(|n| {
            PROMPTS.contains(&n) || (!COMMANDS.iter().any(|c| c.name == n) && self.extra.iter().any(|(e, _)| e == n))
        });
        // A path (`/usr/local/bin is missing`) is a message, not a command.
        let path = first.is_some_and(|n| n.contains('/'));
        if let Some(name) = first.filter(|_| !extra && !path)
            && !COMMANDS.iter().any(|c| c.name == name)
            && !ALIASES.contains(&name)
        {
            // Not sent, and left in the input to correct.
            let near = self.closest(name).map(|c| format!("; did you mean /{c}?")).unwrap_or_default();
            self.items.push(Item::Error(format!("unknown command /{name}, not sent{near} (/help lists them)")));
            return Action::None;
        }
        if let Some(cmd) = text.strip_prefix('/').filter(|_| !extra && !path) {
            let action = self.command(cmd);
            self.input.clear();
            self.cursor = 0;
            return action;
        }
        let text = self.expand_pastes(&text);
        // A queued message is text only; what is attached waits for one sent when the model is idle.
        if self.busy && (!self.shared.is_empty() || self.images.iter().any(|(t, _)| text.contains(t))) {
            self.items.push(Item::Notice("a message with images or shared output goes when the model is idle; send it after this turn (or Esc to stop it)".into()));
            return Action::None;
        }
        // Images whose token is still in the message go with it.
        for (token, image) in std::mem::take(&mut self.images) {
            if text.contains(&token) {
                self.shared.push(image);
            }
        }
        self.input.clear();
        self.cursor = 0;
        self.pastes.clear();
        self.sent.push(text.clone());
        if self.busy {
            // Given to the model at its next step.
            self.queued.lock().unwrap().push(prima_core::agent::Queued { text, person: true, ..Default::default() });
            return Action::None;
        }
        self.scroll = 0;
        self.busy = true;
        self.turn_started = Some(Instant::now());
        self.items.push(Item::User(text.clone()));
        // The images that go with it, shown under it.
        let images: Vec<(String, Vec<u8>)> = self
            .shared
            .iter()
            .filter_map(|a| match a {
                prima_core::agent::Attachment::Image { media_type, data } => Some((media_type.clone(), data.clone())),
                _ => None,
            })
            .collect();
        for (n, (media_type, data)) in images.into_iter().enumerate() {
            if let Some(item) = self.image_item(&format!("image #{}", n + 1), &media_type, &data) {
                self.items.push(item);
            }
        }
        Action::Submit(text)
    }
}

impl App {
    pub fn subagents_working(&self) -> usize {
        self.subagents.iter().filter(|a| a.state == "working" || a.state == "starting").count()
    }

    /// The known command nearest to a mistyped one, if it is near.
    fn closest(&self, name: &str) -> Option<String> {
        fn dist(a: &str, b: &str) -> usize {
            let b: Vec<char> = b.chars().collect();
            let mut row: Vec<usize> = (0..=b.len()).collect();
            for (i, ca) in a.chars().enumerate() {
                let mut prev = row[0];
                row[0] = i + 1;
                for j in 0..b.len() {
                    let cur = row[j + 1];
                    row[j + 1] = (prev + usize::from(ca != b[j])).min(row[j] + 1).min(cur + 1);
                    prev = cur;
                }
            }
            row[b.len()]
        }
        COMMANDS
            .iter()
            .map(|c| c.name.to_string())
            .chain(self.extra.iter().map(|(n, _)| n.clone()))
            .map(|n| (dist(name, &n), n))
            .filter(|(d, n)| *d <= 2.max(n.len() / 3))
            .min()
            .map(|(_, n)| n)
    }

    /// The text `/copy` takes: the last reply, the Nth from the end, or the last code block of the last reply.
    fn reply_to_copy(&self, arg: Option<&str>) -> Option<String> {
        let replies: Vec<&String> = self.items.iter().rev().filter_map(|i| if let Item::Assistant(t) = i { Some(t) } else { None }).collect();
        match arg {
            Some("code") => {
                let t = replies.first()?;
                let parts: Vec<&str> = t.split("```").collect();
                // Odd pieces are inside fences; the last of them, without its language line.
                let block = parts.iter().enumerate().filter(|(i, _)| i % 2 == 1).map(|(_, p)| *p).next_back()?;
                Some(block.split_once('\n').map(|(_, b)| b).unwrap_or(block).to_string())
            }
            Some(n) => replies.get(n.parse::<usize>().ok()?.checked_sub(1)?).map(|t| t.to_string()),
            None => replies.first().map(|t| t.to_string()),
        }
    }

    fn command(&mut self, cmd: &str) -> Action {
        let mut words = cmd.split_whitespace();
        match (words.next(), words.next()) {
            (Some("quit" | "exit"), _) => Action::Quit,
            (Some("help"), _) => {
                let width = COMMANDS.iter().map(|c| c.name.len() + c.args.join("|").len() + 2).max().unwrap_or(0);
                let mut text = String::from("commands:");
                for c in COMMANDS {
                    let usage = if c.args.is_empty() { format!("/{}", c.name) } else { format!("/{} {}", c.name, c.args.join("|")) };
                    text.push_str(&format!("\n  {usage:width$}  {}", c.help));
                }
                text.push('\n');
                text.push_str(KEYS);
                self.items.push(Item::Notice(text));
                Action::None
            }
            (Some("skills"), _) => {
                let text = if self.extra.is_empty() {
                    "no skills: add yours as ~/.prima/skills/NAME/SKILL.md (or a Markdown file in ~/.prima/commands/), a \
                     repository's in .agents/skills/"
                        .to_string()
                } else {
                    let w = self.extra.iter().map(|(n, _)| n.len() + 1).max().unwrap_or(0);
                    let rows: Vec<String> = self.extra.iter().map(|(n, h)| format!("  {:w$}  {h}", format!("/{n}"))).collect();
                    format!("skills (/NAME sends yours as your message, asks the model to read a repository's):\n{}", rows.join("\n"))
                };
                let text = if self.agents.is_empty() {
                    text
                } else {
                    let rows: Vec<String> = self.agents.iter().map(|(n, h)| format!("  {n}  {h}")).collect();
                    format!("{text}\nnamed agents (the model starts one with `prima --agent NAME -p TASK`):\n{}", rows.join("\n"))
                };
                self.items.push(Item::Notice(text));
                Action::None
            }
            (Some(name @ ("new" | "clear" | "fork" | "branch" | "resume" | "rename")), arg) => {
                if self.busy {
                    self.items.push(Item::Error(format!("/{name} waits for the turn to end (Ctrl-C interrupts it)")));
                    return Action::None;
                }
                if name != "rename" && self.subagents_working() > 0 {
                    self.items.push(Item::Error(format!("/{name} would end this session's subagents while they work; pause or stop them first (/agents)")));
                    return Action::None;
                }
                match name {
                    "new" | "clear" => Action::Op(Op::New),
                    "fork" | "branch" => Action::Op(Op::Fork),
                    "resume" => Action::Op(Op::Resume { all: false }),
                    _ => {
                        let title = cmd.split_once(' ').map(|(_, t)| t.trim()).unwrap_or_default();
                        if arg.is_none() || title.is_empty() {
                            self.items.push(Item::Error("/rename NAME".into()));
                            return Action::None;
                        }
                        Action::Op(Op::Rename(title.to_string()))
                    }
                }
            }
            (Some("agents"), _) => {
                if self.subagents.is_empty() {
                    self.items.push(Item::Notice("no subagents in this session; the model starts them with `prima agent start`".into()));
                    return Action::None;
                }
                let rows = self
                    .subagents
                    .iter()
                    .map(|a| PickRow {
                        id: a.id.clone(),
                        name: format!("{} {}{}", a.id, a.agent.as_deref().map(|n| format!("({n}) ")).unwrap_or_default(), a.task),
                        detail: format!("{} · ${:.2} · {}", a.state, a.cost_usd, a.activity),
                        enabled: true,
                    })
                    .collect();
                self.picker = Some(Picker::new(PickKind::Agents, rows));
                Action::None
            }
            (Some("agent"), Some(id)) => {
                let rest = cmd.split_whitespace().skip(2).collect::<Vec<_>>().join(" ");
                let full = cmd.splitn(3, ' ').nth(2).unwrap_or("").trim().to_string();
                let (action, text) = match rest.as_str() {
                    "pause" | "resume" | "stop" => (rest.clone(), String::new()),
                    "" => {
                        self.items.push(Item::Error(format!("/agent {id} MESSAGE, or /agent {id} pause|resume|stop")));
                        return Action::None;
                    }
                    _ => ("send".to_string(), full),
                };
                Action::Op(Op::Agent { id: id.to_string(), action, text })
            }
            (Some("agent"), None) => {
                self.items.push(Item::Error("/agent ID MESSAGE, or /agent ID pause|resume|stop (/agents lists them)".into()));
                Action::None
            }
            (Some("model"), None) => Action::Op(Op::ModelList),
            (Some("model"), arg) => Action::Op(Op::Model(arg.map(String::from))),
            (Some("rewind"), _) if self.busy => {
                self.items.push(Item::Error("/rewind waits for the turn to end (Ctrl-C interrupts it)".into()));
                Action::None
            }
            (Some("rewind"), _) => Action::Op(Op::RewindList),
            (Some("theme"), Some(t)) if ["auto", "dark", "light"].contains(&t) => Action::Op(Op::Theme(t.to_string())),
            (Some("theme"), _) => {
                self.items.push(Item::Error("/theme auto|dark|light".into()));
                Action::None
            }
            (Some("vim"), _) => {
                self.vim = !self.vim;
                self.normal = false;
                self.items.push(Item::Notice(if self.vim { "vim keys: Esc for normal mode (h l w b 0 $ x dd dw D i a A I, j k history)" } else { "the usual keys again" }.into()));
                Action::None
            }
            (Some("mouse"), _) => {
                self.mouse = !self.mouse;
                self.items.push(Item::Notice(if self.mouse { "prima takes the mouse again: wheel scrolls, clicks fold output" } else { "the terminal has the mouse: select text as usual; PageUp/PageDown scroll" }.into()));
                Action::Mouse(self.mouse)
            }
            (Some("login"), p) => {
                let provider = p.unwrap_or("anthropic").to_string();
                if !["anthropic", "openai", "gemini", "openai-chat"].contains(&provider.as_str()) {
                    self.items.push(Item::Error(format!("unknown provider {provider}: anthropic, openai, gemini or openai-chat")));
                    return Action::None;
                }
                self.secret = Some((provider, String::new()));
                Action::None
            }
            (Some("logout"), p) => Action::Op(Op::Logout(p.map(String::from))),
            (Some("effort"), arg) => Action::Op(Op::Effort(arg.map(String::from))),
            (Some("settings"), _) => Action::Op(Op::Settings),
            (Some("set"), Some(key)) => {
                // The rest of the line after the key, spaces and all (a list's commas).
                let value = cmd.trim_start().strip_prefix("set").unwrap_or_default().trim_start().strip_prefix(key).unwrap_or_default().trim().to_string();
                Action::Op(Op::Set(key.to_string(), value))
            }
            (Some("status" | "usage"), _) => Action::Op(Op::Status),
            (Some("export"), _) => Action::Op(Op::Export),
            (Some("mcp"), arg) => Action::Op(Op::Mcp(arg.map(String::from))),
            (Some("copy"), arg) => match self.reply_to_copy(arg) {
                Some(t) => Action::Copy(t),
                None => {
                    self.items.push(Item::Error("nothing to copy".into()));
                    Action::None
                }
            },
            (Some("context"), _) if self.busy => {
                self.items.push(Item::Error("/context waits for the turn to end (Ctrl-C interrupts it)".into()));
                Action::None
            }
            (Some("context"), _) => Action::Editor(EditTarget::Transcript),
            (Some(name @ ("undo" | "redo" | "diff")), arg) => {
                if self.busy {
                    self.items.push(Item::Error(format!("/{name} waits for the turn to end (Ctrl-C interrupts it)")));
                    return Action::None;
                }
                match name {
                    "undo" => Action::Op(Op::Undo),
                    "redo" => Action::Op(Op::Redo),
                    _ => Action::Op(Op::Diff(arg.map(String::from))),
                }
            }
            (Some("thinking"), _) => {
                self.show_thinking = !self.show_thinking;
                self.items.push(Item::Notice(format!("reasoning {}", if self.show_thinking { "shown" } else { "hidden" })));
                Action::None
            }
            (Some("mode"), Some(m)) => match m {
                "auto" => Action::SetMode(Mode::Auto),
                "ask" => Action::SetMode(Mode::Ask),
                "yolo" => Action::SetMode(Mode::Yolo),
                _ => {
                    self.items.push(Item::Error(format!("unknown mode {m}: auto, ask or yolo")));
                    Action::None
                }
            },
            (Some("mode"), None) => {
                self.items.push(Item::Notice(format!("mode: {} (/mode auto|ask|yolo switches)", self.mode)));
                Action::None
            }
            (name, _) => {
                let name = name.unwrap_or("");
                let near = self.closest(name).map(|c| format!("; did you mean /{c}?")).unwrap_or_default();
                self.items.push(Item::Error(format!("unknown command /{name}, not sent{near} (/help lists them)")));
                Action::None
            }
        }
    }
}

/// The path in a paste, when the paste is one path to an image file (as a terminal pastes a dragged file:
/// perhaps quoted, perhaps with escaped spaces).
fn image_path(text: &str) -> Option<std::path::PathBuf> {
    let t = text.trim();
    if t.contains('\n') {
        return None;
    }
    let t = t.trim_matches(|c| c == '\'' || c == '"').replace("\\ ", " ");
    let t = t.strip_prefix("file://").unwrap_or(&t);
    let p = std::path::PathBuf::from(t);
    let ext = p.extension()?.to_string_lossy().to_lowercase();
    (["png", "jpg", "jpeg", "gif", "webp"].contains(&ext.as_str()) && p.is_file()).then_some(p)
}

pub fn media_type(path: &std::path::Path) -> &'static str {
    match path.extension().map(|e| e.to_string_lossy().to_lowercase()).as_deref() {
        Some("jpg" | "jpeg") => "image/jpeg",
        Some("gif") => "image/gif",
        Some("webp") => "image/webp",
        _ => "image/png",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(c: KeyCode) -> KeyEvent {
        KeyEvent::new(c, KeyModifiers::NONE)
    }
    fn ctrl(c: char) -> KeyEvent {
        KeyEvent::new(KeyCode::Char(c), KeyModifiers::CONTROL)
    }

    #[test]
    fn typing_submitting_and_streaming() {
        let mut a = App::new("m", Mode::Auto, "s");
        for c in "hé".chars() {
            a.key(key(KeyCode::Char(c)));
        }
        a.key(key(KeyCode::Left));
        a.key(key(KeyCode::Char('x')));
        assert_eq!(a.input, "hxé");
        assert_eq!(a.key(key(KeyCode::Enter)), Action::Submit("hxé".into()));
        assert!(a.busy);
        a.apply(Event::Text("Hel".into()));
        a.apply(Event::Text("lo".into()));
        a.apply(Event::ToolStart { id: "1".into(), command: "ls".into(), escalate: false });
        a.apply(Event::ToolDecision { id: "1".into(), ran: true, how: "sandboxed".into() });
        a.apply(Event::ToolEnd { id: "1".into(), result: "a\n[exit 0, 0.0s]".into(), ok: true });
        a.apply(Event::TurnEnd { status: Status::Done, reply: "Hello".into() });
        assert!(!a.busy);
        assert_eq!(a.items[1], Item::Assistant("Hello".into()));
        assert!(matches!(&a.items[2], Item::Tool { ran: Some(true), ok: true, .. }));
    }

    #[test]
    fn live_output_keeps_whole_characters_and_overwrites_progress() {
        let mut l = LiveOut::default();
        let han = "가".as_bytes();
        l.push(b"one\n");
        l.push(&han[..2]);
        assert_eq!(l.current, "", "half a character waits");
        l.push(&han[2..]);
        l.push(b"\n\x1b[32mgreen\x1b[0m\r\n");
        l.push(b"10%\r20%\r30%");
        assert_eq!(l.tail(), ["one", "가", "green", "30%"]);
        l.push(b"\na\nb\nc\nd\n");
        assert_eq!(l.tail(), ["a", "b", "c", "d"], "the last few lines only");
        assert_eq!(strip_escapes("\x1b]0;title\x07x\x1b[1;31my"), "xy");
    }

    #[test]
    fn a_subagent_opens_from_the_list_and_esc_comes_back() {
        let mut a = App::new("m", Mode::Auto, "s");
        a.picker = Some(Picker::new(PickKind::Agents, vec![PickRow { id: "a1".into(), name: "task".into(), detail: "working".into(), enabled: true }]));
        assert_eq!(a.key(ctrl('o')), Action::Peek("a1".into()));
        a.peek = Some(Peek { id: "a1".into(), session: None, items: vec![] });
        a.busy = true;
        assert_eq!(a.key(key(KeyCode::Esc)), Action::None, "Esc closes the view, not the turn");
        assert!(a.peek.is_none());
        assert_eq!(a.key(key(KeyCode::Esc)), Action::Interrupt);
        a.busy = false;
        assert_eq!(a.key(KeyEvent::new(KeyCode::Left, KeyModifiers::ALT)), Action::Cycle(-1));
        assert_eq!(a.key(KeyEvent::new(KeyCode::Right, KeyModifiers::ALT)), Action::Cycle(1));
    }

    #[test]
    fn a_question_is_answered_from_the_input_or_declined() {
        let mut a = App::new("m", Mode::Auto, "s");
        let (tx, mut rx) = oneshot::channel();
        a.question = Some(Question { text: "Which colour?".into(), reply: tx });
        a.key(key(KeyCode::Enter));
        assert!(a.question.is_some(), "an empty answer is not sent");
        for c in "blue".chars() {
            a.key(key(KeyCode::Char(c)));
        }
        assert_eq!(a.key(key(KeyCode::Enter)), Action::None);
        assert_eq!(rx.try_recv().unwrap(), Some("blue".into()));
        assert!(a.input.is_empty() && matches!(a.items.last(), Some(Item::User(t)) if t == "blue"));
        let (tx, mut rx) = oneshot::channel();
        a.question = Some(Question { text: "Again?".into(), reply: tx });
        a.busy = true;
        assert_eq!(a.key(key(KeyCode::Esc)), Action::None, "Esc declines, it does not stop the turn");
        assert_eq!(rx.try_recv().unwrap(), None);
    }

    #[test]
    fn set_takes_the_rest_of_the_line_as_the_value() {
        let mut a = App::new("m", Mode::Auto, "s");
        assert_eq!(a.command("set sandbox.allow_hosts crates.io, *.pypi.org"), Action::Op(Op::Set("sandbox.allow_hosts".into(), "crates.io, *.pypi.org".into())));
        assert_eq!(a.command("set max_cost_usd"), Action::Op(Op::Set("max_cost_usd".into(), String::new())));
        assert_eq!(a.command("settings"), Action::Op(Op::Settings));
    }

    #[test]
    fn ctrl_x_stops_a_running_command_only() {
        let mut a = App::new("m", Mode::Auto, "s");
        a.busy = true;
        assert_eq!(a.key(ctrl('x')), Action::None, "no command running");
        a.items.push(Item::Tool { id: "c1".into(), command: "sleep 9".into(), escalate: false, how: None, ran: Some(true), result: None, ok: false });
        assert_eq!(a.key(ctrl('x')), Action::CancelCommand);
        a.apply(Event::ToolEnd { id: "c1".into(), result: "[interrupted by the person]".into(), ok: false });
        assert_eq!(a.key(ctrl('x')), Action::None);
    }

    #[test]
    fn ctrl_c_interrupts_then_clears_then_quits() {
        let mut a = App::new("m", Mode::Auto, "s");
        a.busy = true;
        assert_eq!(a.key(ctrl('c')), Action::Interrupt);
        a.busy = false;
        a.key(key(KeyCode::Char('x')));
        assert_eq!(a.key(ctrl('c')), Action::None);
        assert_eq!(a.key(ctrl('c')), Action::Quit);
    }

    #[test]
    fn approval_takes_the_keys() {
        let mut a = App::new("m", Mode::Ask, "s");
        let (tx, mut rx) = oneshot::channel();
        a.approval = Some(Approval { command: "git push".into(), why: "ask mode".into(), reply: tx });
        assert_eq!(a.key(key(KeyCode::Char('q'))), Action::None);
        assert!(a.approval.is_some());
        a.key(key(KeyCode::Char('y')));
        assert!(a.approval.is_none());
        assert_eq!(rx.try_recv(), Ok(true));
    }

    #[test]
    fn shift_enter_is_a_newline() {
        let mut a = App::new("m", Mode::Auto, "s");
        a.key(key(KeyCode::Char('a')));
        assert_eq!(a.key(KeyEvent::new(KeyCode::Enter, KeyModifiers::SHIFT)), Action::None);
        a.key(key(KeyCode::Char('b')));
        assert_eq!(a.input, "a\nb");
        assert_eq!(a.key(key(KeyCode::Enter)), Action::Submit("a\nb".into()));
    }

    #[test]
    fn scrolling_stops_at_the_top() {
        let mut a = App::new("m", Mode::Auto, "s");
        a.drawn_lines = 100;
        a.view_height = 30;
        a.key(key(KeyCode::PageUp));
        assert_eq!(a.scroll, 28);
        for _ in 0..5 {
            a.key(key(KeyCode::PageUp));
        }
        assert_eq!(a.scroll, 70);
        a.scroll_by(-100);
        assert_eq!(a.scroll, 0);
    }

    fn typed(a: &mut App, text: &str) {
        for c in text.chars() {
            a.key(key(KeyCode::Char(c)));
        }
    }

    #[test]
    fn commands_complete_as_they_are_typed() {
        let mut a = App::new("m", Mode::Auto, "s");
        typed(&mut a, "/");
        assert_eq!(a.suggestions().len(), COMMANDS.len());
        typed(&mut a, "q");
        assert_eq!(a.suggestions().iter().map(|s| s.text.as_str()).collect::<Vec<_>>(), ["/quit"]);
        assert_eq!(a.key(key(KeyCode::Enter)), Action::Quit);

        let mut a = App::new("m", Mode::Auto, "s");
        typed(&mut a, "/mo");
        a.key(key(KeyCode::Tab));
        assert_eq!(a.input, "/mode ");
        assert_eq!(a.suggestions().len(), 3);
        a.key(key(KeyCode::Down));
        assert_eq!(a.key(key(KeyCode::Enter)), Action::SetMode(Mode::Ask));
        assert!(a.input.is_empty());
    }

    #[test]
    fn enter_on_a_command_needing_an_argument_fills_it_in() {
        let mut a = App::new("m", Mode::Auto, "s");
        typed(&mut a, "/m");
        assert_eq!(a.key(key(KeyCode::Enter)), Action::None);
        assert_eq!(a.input, "/mode ");
        typed(&mut a, "y");
        assert_eq!(a.key(key(KeyCode::Tab)), Action::None);
        assert_eq!(a.input, "/mode yolo");
        assert!(a.suggestions().is_empty());
        assert_eq!(a.key(key(KeyCode::Enter)), Action::SetMode(Mode::Yolo));
    }

    #[test]
    fn esc_hides_the_list_and_text_is_not_completed() {
        let mut a = App::new("m", Mode::Auto, "s");
        typed(&mut a, "/h");
        a.key(key(KeyCode::Esc));
        assert!(a.suggestions().is_empty());
        typed(&mut a, "e");
        assert_eq!(a.suggestions().len(), 1);
        let mut b = App::new("m", Mode::Auto, "s");
        typed(&mut b, "look at /tmp");
        assert!(b.suggestions().is_empty());
    }

    #[test]
    fn help_lists_every_command() {
        let mut a = App::new("m", Mode::Auto, "s");
        a.input = "/help".into();
        a.cursor = 5;
        a.hide_suggestions = true;
        a.key(key(KeyCode::Enter));
        let Some(Item::Notice(text)) = a.items.last() else { panic!() };
        for c in COMMANDS {
            assert!(text.contains(&format!("/{}", c.name)) && text.contains(c.help), "{text}");
        }
        a.input = "/nope".into();
        a.key(key(KeyCode::Enter));
        assert!(matches!(a.items.last(), Some(Item::Error(e)) if e.contains("/help")));
    }

    #[test]
    fn skills_and_saved_commands_complete_and_go_to_the_model() {
        let mut a = App::new("m", Mode::Auto, "s");
        a.extra = vec![("release".into(), "skill: cut a release".into()), ("fix".into(), "command: fix an issue".into())];
        typed(&mut a, "/rel");
        assert_eq!(a.suggestions().iter().map(|s| s.text.as_str()).collect::<Vec<_>>(), ["/release"]);
        a.key(key(KeyCode::Tab));
        typed(&mut a, " 1.2");
        assert_eq!(a.key(key(KeyCode::Enter)), Action::Submit("/release 1.2".into()));
        a.busy = false;
        a.input = "/skills".into();
        a.cursor = 7;
        a.hide_suggestions = true;
        a.key(key(KeyCode::Enter));
        assert!(matches!(a.items.last(), Some(Item::Notice(t)) if t.contains("/release") && t.contains("command: fix")));
    }

    #[test]
    fn slash_mode() {
        let mut a = App::new("m", Mode::Auto, "s");
        a.input = "/mode ask".into();
        assert_eq!(a.key(key(KeyCode::Enter)), Action::SetMode(Mode::Ask));
    }

    #[test]
    fn the_session_picker_opens_picks_and_trashes() {
        let mut a = App::new("m", Mode::Auto, "s");
        a.input = "/resume".into();
        a.cursor = 7;
        a.hide_suggestions = true;
        assert_eq!(a.key(key(KeyCode::Enter)), Action::Op(Op::Resume { all: false }));
        let row = |id: &str| PickRow { id: id.into(), name: format!("session {id}"), detail: "now".into(), enabled: true };
        a.picker = Some(Picker::new(PickKind::Sessions, vec![row("a"), row("b")]));
        // Typing does not reach the input while it is open.
        a.key(key(KeyCode::Char('x')));
        assert!(a.input.is_empty());
        a.key(key(KeyCode::Down));
        assert_eq!(a.key(ctrl('d')), Action::Op(Op::Trash("b".into())));
        assert_eq!(a.key(ctrl('a')), Action::Op(Op::Resume { all: true }));
        assert_eq!(a.key(key(KeyCode::Enter)), Action::Op(Op::Open("b".into())));
        assert!(a.picker.is_none());
        a.busy = true;
        a.input = "/fork".into();
        a.cursor = 5;
        a.hide_suggestions = true;
        assert_eq!(a.key(key(KeyCode::Enter)), Action::None, "not while the model works");
        a.busy = false;
        a.input = "/rename the big refactor".into();
        a.cursor = a.input.chars().count();
        assert_eq!(a.key(key(KeyCode::Enter)), Action::Op(Op::Rename("the big refactor".into())));
    }

    #[test]
    fn history_queue_and_take_back() {
        let mut a = App::new("m", Mode::Auto, "s");
        typed(&mut a, "first");
        assert_eq!(a.key(key(KeyCode::Enter)), Action::Submit("first".into()));
        // While the model works, Enter queues for its next step.
        typed(&mut a, "also this");
        assert_eq!(a.key(key(KeyCode::Enter)), Action::None);
        assert_eq!(a.queued.lock().unwrap().iter().map(|q| q.text.as_str()).collect::<Vec<_>>(), ["also this"]);
        // ↑ on an empty input takes it back before the model reads it.
        a.key(key(KeyCode::Up));
        assert_eq!(a.input, "also this");
        assert!(a.queued.lock().unwrap().is_empty());
        a.input.clear();
        a.cursor = 0;
        a.apply(Event::TurnEnd { status: Status::Done, reply: String::new() });
        // ↑/↓ go through what was sent, and back to what was being written.
        a.key(key(KeyCode::Up));
        assert_eq!(a.input, "also this");
        a.key(key(KeyCode::Up));
        assert_eq!(a.input, "first");
        a.key(key(KeyCode::Down));
        a.key(key(KeyCode::Down));
        assert_eq!(a.input, "");
        // Ctrl-R finds an older message holding what is typed.
        typed(&mut a, "fir");
        a.key(ctrl('r'));
        assert_eq!(a.input, "first");
        a.apply(Event::Delivered(vec!["late".into()]));
        assert_eq!(a.items.last(), Some(&Item::User("late".into())));
    }

    #[test]
    fn shell_lines_pastes_files_and_near_misses() {
        let mut a = App::new("m", Mode::Auto, "s");
        typed(&mut a, "!ls -la");
        assert_eq!(a.key(key(KeyCode::Enter)), Action::Shell { command: "ls -la".into(), share: true });
        typed(&mut a, "!!git status");
        assert_eq!(a.key(key(KeyCode::Enter)), Action::Shell { command: "git status".into(), share: false });
        // A long paste is one token in the input and whole in the message.
        let long = (1..=8).map(|i| format!("line {i}")).collect::<Vec<_>>().join("\n");
        typed(&mut a, "see ");
        a.paste(&long);
        assert_eq!(a.input, "see [paste #1: 8 lines]");
        assert_eq!(a.key(key(KeyCode::Enter)), Action::Submit(format!("see {long}")));
        a.busy = false;
        // @ completes files, name matches first.
        a.files = vec!["src/main.rs".into(), "docs/domain.md".into(), "README.md".into()];
        typed(&mut a, "look at @mai");
        let s = a.suggestions();
        assert_eq!(s[0].text, "look at @src/main.rs ");
        assert_eq!(s.len(), 2);
        a.key(key(KeyCode::Enter));
        assert_eq!(a.input, "look at @src/main.rs ", "Enter fills the path in, it does not send");
        a.input.clear();
        a.cursor = 0;
        // A mistyped command is not sent, and the nearest is offered.
        typed(&mut a, "/statsu");
        a.hide_suggestions = true;
        assert_eq!(a.key(key(KeyCode::Enter)), Action::None);
        assert!(matches!(a.items.last(), Some(Item::Error(e)) if e.contains("did you mean /status")), "{:?}", a.items.last());
        assert_eq!(a.input, "/statsu", "left in the input to correct");
        a.input.clear();
        a.cursor = 0;
        typed(&mut a, "/usr/local/bin is not on PATH");
        a.hide_suggestions = true;
        assert_eq!(a.key(key(KeyCode::Enter)), Action::Submit("/usr/local/bin is not on PATH".into()));
        a.busy = false;
        // /init goes to the model as a message.
        typed(&mut a, "/init");
        a.hide_suggestions = true;
        assert_eq!(a.key(key(KeyCode::Enter)), Action::Submit("/init".into()));
    }

    #[test]
    fn copy_takes_a_reply_or_its_code() {
        let mut a = App::new("m", Mode::Auto, "s");
        a.items.push(Item::Assistant("older".into()));
        a.items.push(Item::Assistant("Run:\n```sh\ncargo test\n```\ndone".into()));
        assert_eq!(a.reply_to_copy(None).unwrap(), "Run:\n```sh\ncargo test\n```\ndone");
        assert_eq!(a.reply_to_copy(Some("2")).unwrap(), "older");
        assert_eq!(a.reply_to_copy(Some("code")).unwrap(), "cargo test\n");
        assert_eq!(a.reply_to_copy(Some("9")), None);
    }

    #[test]
    fn a_login_key_is_never_shown_kept_or_sent() {
        let mut a = App::new("m", Mode::Auto, "s");
        typed(&mut a, "/login openai");
        a.hide_suggestions = true;
        assert_eq!(a.key(key(KeyCode::Enter)), Action::None);
        typed(&mut a, "sk-secret");
        a.paste("-more");
        assert_eq!(a.key(key(KeyCode::Enter)), Action::Op(Op::Login { provider: "openai".into(), key: "sk-secret-more".into() }));
        assert!(a.secret.is_none() && a.input.is_empty());
        assert!(!a.sent.iter().any(|t| t.contains("sk-secret")));
        assert!(!format!("{:?}", a.items).contains("sk-secret"));
    }

    #[test]
    fn vim_keys_find_and_jumps() {
        let mut a = App::new("m", Mode::Auto, "s");
        a.vim = true;
        typed(&mut a, "one two three");
        a.key(key(KeyCode::Esc));
        assert!(a.normal);
        a.key(key(KeyCode::Char('0')));
        a.key(key(KeyCode::Char('w')));
        assert_eq!(a.cursor, 4);
        a.key(key(KeyCode::Char('d')));
        a.key(key(KeyCode::Char('w')));
        assert_eq!(a.input, "one three");
        a.key(key(KeyCode::Char('x')));
        assert_eq!(a.input, "one hree");
        a.key(key(KeyCode::Char('A')));
        assert!(!a.normal);
        typed(&mut a, "!");
        assert_eq!(a.input, "one hree!");
        a.key(key(KeyCode::Esc));
        a.key(key(KeyCode::Char('d')));
        a.key(key(KeyCode::Char('d')));
        assert_eq!(a.input, "");
        a.key(key(KeyCode::Char('i')));
        // Ctrl-F: typing looks for words; Enter, n and N move between matches; Esc closes.
        a.key(ctrl('f'));
        typed(&mut a, "err");
        assert_eq!(a.find.as_ref().unwrap().query, "err");
        a.find.as_mut().unwrap().hits = 3;
        a.key(key(KeyCode::Enter));
        a.key(key(KeyCode::Char('n')));
        a.key(key(KeyCode::Char('n')));
        a.key(key(KeyCode::Char('n')));
        assert_eq!(a.find.as_ref().unwrap().current, 2, "no further than the oldest");
        a.key(key(KeyCode::Char('N')));
        assert_eq!(a.find.as_ref().unwrap().current, 1);
        a.key(key(KeyCode::Esc));
        assert!(a.find.is_none() && a.input.is_empty());
        a.key(KeyEvent::new(KeyCode::Up, KeyModifiers::ALT));
        assert_eq!(a.jump, -1);
        assert_eq!(a.key(KeyEvent::new(KeyCode::Char('p'), KeyModifiers::ALT)), Action::Op(Op::ModelList));
    }

    #[test]
    fn esc_esc_on_an_empty_input_rewinds_and_pickers_pick_by_kind() {
        let mut a = App::new("m", Mode::Auto, "s");
        a.key(key(KeyCode::Esc));
        assert_eq!(a.key(key(KeyCode::Esc)), Action::Op(Op::RewindList));
        let row = |id: &str, ok: bool| PickRow { id: id.into(), name: id.into(), detail: String::new(), enabled: ok };
        a.picker = Some(Picker::new(PickKind::Rewind, vec![row("1", false), row("0", true)]));
        assert_eq!(a.key(key(KeyCode::Enter)), Action::None, "a changed message cannot be picked");
        a.key(key(KeyCode::Down));
        assert_eq!(a.key(key(KeyCode::Enter)), Action::Op(Op::Rewind(0)));
        a.picker = Some(Picker::new(PickKind::Models, vec![row("claude-sonnet-5-5", true)]));
        assert_eq!(a.key(key(KeyCode::Enter)), Action::Op(Op::Model(Some("claude-sonnet-5-5".into()))));
        a.picker = Some(Picker::new(PickKind::Sessions, vec![row("s1", true)]));
        a.key(ctrl('r'));
        typed(&mut a, "big refactor");
        assert_eq!(a.key(key(KeyCode::Enter)), Action::Op(Op::RenameSession { id: "s1".into(), name: "big refactor".into() }));
    }

    #[test]
    fn a_dragged_image_file_goes_with_the_message() {
        let d = tempfile::tempdir().unwrap();
        let img = d.path().join("shot one.png");
        std::fs::write(&img, b"\x89PNGdata").unwrap();
        let mut a = App::new("m", Mode::Auto, "s");
        typed(&mut a, "what is this ");
        a.paste(&format!("'{}'", img.display()));
        assert_eq!(a.input, "what is this [image #1: shot one.png]");
        assert_eq!(a.key(key(KeyCode::Enter)), Action::Submit("what is this [image #1: shot one.png]".into()));
        assert_eq!(a.shared, vec![prima_core::agent::Attachment::Image { media_type: "image/png".into(), data: b"\x89PNGdata".to_vec() }]);
        // While the model works, a message with an image is not queued (the queue carries text only).
        a.busy = true;
        a.shared.clear();
        a.paste(&img.display().to_string());
        typed(&mut a, " later");
        a.key(key(KeyCode::Enter));
        assert!(a.queued.lock().unwrap().is_empty() && a.input.contains("[image #1"), "{:?}", a.input);
        a.input.clear();
        a.cursor = 0;
        a.images.clear();
        // A token deleted from the input leaves its image behind.
        a.busy = false;
        a.shared.clear();
        a.paste(&img.display().to_string().replace(' ', "\\ "));
        a.input.clear();
        a.cursor = 0;
        typed(&mut a, "never mind");
        a.key(key(KeyCode::Enter));
        assert!(a.shared.is_empty());
    }

    fn sub(id: &str, state: &str) -> prima_core::subagents::Info {
        prima_core::subagents::Info { id: id.into(), agent: None, task: format!("task {id}"), state: state.into(), activity: "$ cargo test".into(), cost_usd: 0.01, ..Default::default() }
    }

    #[test]
    fn subagents_take_instructions_and_approvals_queue() {
        let mut a = App::new("m", Mode::Auto, "s");
        a.subagents = vec![sub("a1", "working"), sub("a2", "idle")];
        typed(&mut a, "/agent a1 also check the docs");
        a.hide_suggestions = true;
        assert_eq!(a.key(key(KeyCode::Enter)), Action::Op(Op::Agent { id: "a1".into(), action: "send".into(), text: "also check the docs".into() }));
        typed(&mut a, "/agent a2 stop");
        a.hide_suggestions = true;
        assert_eq!(a.key(key(KeyCode::Enter)), Action::Op(Op::Agent { id: "a2".into(), action: "stop".into(), text: String::new() }));
        // While one works, what would end it is refused.
        typed(&mut a, "/new");
        a.hide_suggestions = true;
        assert_eq!(a.key(key(KeyCode::Enter)), Action::None);
        assert!(matches!(a.items.last(), Some(Item::Error(e)) if e.contains("subagents")));
        // The picker: Enter readies a message, Ctrl-P pauses a working one.
        typed(&mut a, "/agents");
        a.hide_suggestions = true;
        a.key(key(KeyCode::Enter));
        assert_eq!(a.key(ctrl('p')), Action::Op(Op::Agent { id: "a1".into(), action: "pause".into(), text: String::new() }));
        typed(&mut a, "/agents");
        a.hide_suggestions = true;
        a.key(key(KeyCode::Enter));
        a.key(key(KeyCode::Down));
        a.key(key(KeyCode::Enter));
        assert_eq!(a.input, "/agent a2 ");
        // Two approvals at once: the second waits, and is shown when the first is answered.
        let (t1, mut r1) = oneshot::channel();
        let (t2, mut r2) = oneshot::channel();
        a.approval = Some(Approval { command: "one".into(), why: "subagent a1".into(), reply: t1 });
        a.approvals.push_back(Approval { command: "two".into(), why: "subagent a2".into(), reply: t2 });
        a.key(key(KeyCode::Char('y')));
        assert_eq!(r1.try_recv(), Ok(true));
        assert_eq!(a.approval.as_ref().unwrap().command, "two");
        a.key(key(KeyCode::Char('n')));
        assert_eq!(r2.try_recv(), Ok(false));
        assert!(a.approval.is_none());
    }
}
