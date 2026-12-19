//! The terminal interface: the agent works in its own task; the interface draws its events and sends it what you
//! type. A command that needs your decision arrives as an approval request with a channel for the answer.

mod app;
mod markdown;
mod osc;
mod view;
mod wrap;

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use anyhow::Result;
use crossterm::event::{Event as TermEvent, EventStream, KeyEventKind, MouseButton, MouseEventKind};
use futures_util::StreamExt;
use prima_core::agent::{Event, Status};
use prima_core::config::{Config, Mode};
use prima_core::provider::Spec;
use prima_core::session::Session;
use tokio::sync::{mpsc, oneshot};
use tokio_util::sync::CancellationToken;

use app::{Action, App, Approval, Item};

enum ToUi {
    Agent(Event),
    /// Something to show that is not the model's: the result of a command.
    Show(Item),
    /// Another session is open now.
    Switched {
        shown: Vec<prima_core::api::Shown>,
        model: String,
        id: String,
        workdir: PathBuf,
        note: String,
        inbox: Arc<Mutex<Vec<prima_core::agent::Queued>>>,
    },
    Model(String),
    Files(Vec<String>),
    RewindPoints(Vec<(String, bool)>),
    /// The conversation was rewound: what it shows now, and the message to put back in the input.
    Rewound { shown: Vec<prima_core::api::Shown>, text: String },
    /// A `!` command ended: its item, its output, and whether to share it with the next message.
    ShellDone { id: String, command: String, output: String, ok: bool, share: bool },
    Approve { command: String, why: String, reply: oneshot::Sender<bool> },
    Ask { question: String, reply: oneshot::Sender<Option<String>> },
}

enum ToAgent {
    Submit { text: String, attached: Vec<prima_core::agent::Attachment> },
    /// A subagent reported while the session was idle: a turn with its report.
    Wake,
    SetMode(Mode),
    Op(app::Op),
}

/// Puts a command to the person through the interface.
struct UiApprover(mpsc::UnboundedSender<ToUi>);

#[async_trait::async_trait]
impl prima_core::gate::Approver for UiApprover {
    fn can_ask(&self) -> bool {
        true
    }

    async fn ask(&self, question: &str) -> Option<Option<String>> {
        let (tx, rx) = oneshot::channel();
        self.0.send(ToUi::Ask { question: question.into(), reply: tx }).ok()?;
        // The interface gone (it quit) is no answer.
        Some(rx.await.ok().flatten())
    }

    async fn approve(&self, command: &str, why: &str) -> Option<bool> {
        let (tx, rx) = oneshot::channel();
        self.0.send(ToUi::Approve { command: command.into(), why: why.into(), reply: tx }).ok()?;
        rx.await.ok()
    }
}

type Rgb = (u8, u8, u8);

/// What the start-up probe found: the background colour, whether the terminal takes the status protocol (OSC
/// 7501) and kitty graphics.
type Probed = (Option<Rgb>, bool, bool);

/// The terminal modes the interface sets; undone however it ends, and around an editor or a suspend.
struct TermGuard(bool);

impl TermGuard {
    /// Take the terminal; with *probe*, also read its background colour (first, while nothing else is reading).
    fn enter(probe: bool, mouse: bool) -> Result<(ratatui::DefaultTerminal, Self, Probed)> {
        use crossterm::event::{EnableBracketedPaste, EnableMouseCapture, KeyboardEnhancementFlags, PushKeyboardEnhancementFlags};
        let terminal = ratatui::init();
        let bg = if probe { terminal_background() } else { (None, false, false) };
        let mut guard = TermGuard(false);
        // Terminals that speak the kitty keyboard protocol tell Shift+Enter from Enter; elsewhere Alt+Enter and
        // Ctrl-J still insert a newline. The mouse is captured for wheel scrolling; pastes come whole.
        if crossterm::terminal::supports_keyboard_enhancement().unwrap_or(false) {
            crossterm::execute!(std::io::stdout(), PushKeyboardEnhancementFlags(KeyboardEnhancementFlags::DISAMBIGUATE_ESCAPE_CODES))?;
            guard.0 = true;
        }
        crossterm::execute!(std::io::stdout(), EnableBracketedPaste)?;
        if mouse {
            crossterm::execute!(std::io::stdout(), EnableMouseCapture)?;
        }
        Ok((terminal, guard, bg))
    }
}

impl Drop for TermGuard {
    fn drop(&mut self) {
        use crossterm::{event, execute};
        if self.0 {
            let _ = execute!(std::io::stdout(), event::PopKeyboardEnhancementFlags);
        }
        let _ = execute!(std::io::stdout(), event::DisableMouseCapture, event::DisableBracketedPaste);
        ratatui::restore();
    }
}

/// What the loop does once the key stream is let go: the terminal is handed to something else for a while.
enum Away {
    Editor(app::EditTarget),
    Suspend,
}

/// The interface. *base* is the settings before a session chose its provider, for opening other sessions.
#[allow(clippy::too_many_arguments)]
pub async fn run(base: Config, cfg: Config, spec: Spec, home: PathBuf, session: Session, mut cwd: PathBuf, key: String) -> Result<()> {
    let (ui_tx, mut ui_rx) = mpsc::unbounded_channel::<ToUi>();
    let (agent_tx, mut agent_rx) = mpsc::unbounded_channel::<ToAgent>();
    let ev_tx = ui_tx.clone();
    let events: prima_core::agent::EventFn = Arc::new(move |e| {
        let _ = ev_tx.send(ToUi::Agent(e));
    });
    let approver: Arc<dyn prima_core::gate::Approver> = Arc::new(UiApprover(ui_tx.clone()));
    let (theme, editor_mode, mouse, notify) = (cfg.theme.clone(), cfg.editor_mode.clone(), cfg.mouse, cfg.notify.clone());
    let wake = cfg.subagents.wake;
    let mut agent = crate::build_agent(cfg, &spec, home.clone(), session, cwd.clone(), &key, approver.clone(), events.clone())?;
    let mut app = App::new(&agent.model_name, agent.mode(), &agent.session.id);
    restore_history(&mut app, &agent.shown());
    app.extra = extra_commands(&agent.home, &agent.workdir);
    app.agents = agents(&home);
    app.queued = agent.inbox();
    app.sent = sent_before(&agent.session);
    app.vim = editor_mode == "vim";
    app.mouse = mouse;
    app.notify = notify;
    list_files_later(&ui_tx, &home, &cwd, &agent.session.id);

    let cancel: Arc<Mutex<CancellationToken>> = Arc::new(Mutex::new(CancellationToken::new()));
    let agent_cancel = cancel.clone();
    // The command running now and what stops it alone: read by the interface while the agent is busy in a turn.
    let call: Arc<Mutex<prima_core::agent::RunningCall>> = Arc::new(Mutex::new(agent.running_call_handle()));
    let agent_call = call.clone();
    let done_tx = ui_tx.clone();
    tokio::spawn(async move {
        while let Some(msg) = agent_rx.recv().await {
            let show = |item: Item| {
                let _ = done_tx.send(ToUi::Show(item));
            };
            match msg {
                ToAgent::SetMode(m) => agent.set_mode(m),
                ToAgent::Op(op @ (app::Op::New | app::Op::Fork | app::Op::Open(_))) => {
                    let home = agent.home.clone();
                    let opened = match &op {
                        app::Op::New => Session::create(&home).map(|s| (s, "a new session".to_string())),
                        app::Op::Fork => agent.session.fork(&home).map(|s| (s, format!("a fork of {}; that one stays as it was", agent.session.id))),
                        app::Op::Open(id) => Session::open(&home, id).map(|s| (s, "continued session".to_string())),
                        _ => unreachable!(),
                    };
                    // A session goes on in its own folder, with the same checks as at startup, and with the model and
                    // effort in use now when its transcript is in this provider's format.
                    let (provider, model, effort) = (agent.provider_name().to_string(), agent.model_name.clone(), agent.effort().to_string());
                    let switched = opened.and_then(|(session, note)| {
                        let workdir = session.workdir().filter(|w| w.is_dir()).unwrap_or_else(|| agent.workdir.clone());
                        let mut c = base.clone();
                        c.mode = agent.mode();
                        if c.mode != Mode::Yolo && !prima_core::sandbox::available() {
                            anyhow::bail!("no sandbox is available on this system");
                        }
                        let same = session.provider().is_none_or(|p| p == provider);
                        let (cfg, spec, key) = crate::prepare(c, same.then_some(provider.as_str()), same.then_some(model.as_str()), &home, &session)?;
                        let mut a = crate::build_agent(cfg, &spec, home.clone(), session, workdir.clone(), &key, approver.clone(), events.clone())?;
                        if same {
                            let _ = a.set_effort(&effort);
                        }
                        let note = if workdir != agent.workdir { format!("{note}, in {}", workdir.display()) } else { note };
                        Ok((a, note))
                    });
                    match switched {
                        Ok((a, note)) => {
                            agent = a;
                            *agent_call.lock().unwrap() = agent.running_call_handle();
                            let _ = done_tx.send(ToUi::Switched {
                                shown: agent.shown(),
                                model: agent.model_name.clone(),
                                id: agent.session.id.clone(),
                                workdir: agent.workdir.clone(),
                                note,
                                inbox: agent.inbox(),
                            });
                        }
                        Err(e) => show(Item::Error(format!("{e:#}"))),
                    }
                }
                ToAgent::Op(app::Op::Rename(t)) => show(match agent.session.set_title(&t) {
                    Ok(()) => Item::Notice(format!("this session is now called {t:?}")),
                    Err(e) => Item::Error(format!("{e:#}")),
                }),
                ToAgent::Op(app::Op::Model(None)) => {
                    show(Item::Notice(format!("model: {} ({}); /model NAME switches to another of the provider's", agent.model_name, agent.provider_name())))
                }
                ToAgent::Op(app::Op::Model(Some(m))) => match agent.set_model(&m) {
                    Ok(()) => {
                        let _ = done_tx.send(ToUi::Model(m.clone()));
                        show(Item::Notice(format!("model: {m}")));
                    }
                    Err(e) => show(Item::Error(format!("{e:#}"))),
                },
                ToAgent::Op(app::Op::Effort(None)) => show(Item::Notice(format!("effort: {} (/effort {})", agent.effort(), prima_core::agent::EFFORTS.join("|")))),
                ToAgent::Op(app::Op::Effort(Some(e))) => show(match agent.set_effort(&e) {
                    Ok(()) => Item::Notice(format!("effort: {e}")),
                    Err(err) => Item::Error(format!("{err:#}")),
                }),
                ToAgent::Op(app::Op::Status) => show(Item::Notice(status(&agent))),
                ToAgent::Op(app::Op::Agent { id, action, text }) => {
                    let Some(m) = agent.manager() else {
                        show(Item::Error("subagents need prima's own program, which could not be found".into()));
                        continue;
                    };
                    let r = match action.as_str() {
                        // The person's words: only the interface marks an instruction so.
                        "send" => m.send(&id, &text, true).await,
                        "resume" => m.send(&id, "Continue where you left off.", true).await,
                        "pause" => m.pause(&id).await,
                        "stop" => m.stop(&id).await,
                        other => Err(format!("unknown action {other}")),
                    };
                    show(match r {
                        Ok(m) => Item::Notice(m),
                        Err(e) => Item::Error(e),
                    });
                }
                ToAgent::Wake => {
                    let token = {
                        let mut c = agent_cancel.lock().unwrap();
                        *c = CancellationToken::new();
                        c.clone()
                    };
                    if let Err(e) = agent.wake(&token).await {
                        let _ = done_tx.send(ToUi::Agent(Event::TurnEnd { status: Status::Error, reply: format!("{e:#}") }));
                    }
                    turn_changes(&mut agent, &show).await;
                }
                ToAgent::Op(app::Op::RewindList) => {
                    let _ = done_tx.send(ToUi::RewindPoints(agent.rewind_points()));
                }
                ToAgent::Op(app::Op::Rewind(i)) => match agent.rewind(i).await {
                    Ok(text) => {
                        let _ = done_tx.send(ToUi::Rewound { shown: agent.shown(), text });
                    }
                    Err(e) => show(Item::Error(format!("{e:#}"))),
                },
                ToAgent::Op(op) => {
                    let item = match op {
                        app::Op::Undo => match agent.undo().await {
                            Ok(m) => Item::Notice(m),
                            Err(e) => Item::Error(format!("{e:#}")),
                        },
                        app::Op::Redo => match agent.redo().await {
                            Ok(m) => Item::Notice(m),
                            Err(e) => Item::Error(format!("{e:#}")),
                        },
                        app::Op::Diff(arg) => match agent.diff(arg.as_deref()).await {
                            Ok(d) if d == "no changes" => Item::Notice(d),
                            Ok(d) => Item::Diff(d),
                            Err(e) => Item::Error(format!("{e:#}")),
                        },
                        _ => continue,
                    };
                    show(item);
                }
                ToAgent::Submit { text, attached } => {
                    let token = {
                        let mut c = agent_cancel.lock().unwrap();
                        *c = CancellationToken::new();
                        c.clone()
                    };
                    if let Err(e) = agent.submit_with(&text, &attached, &token).await {
                        let _ = done_tx.send(ToUi::Agent(Event::TurnEnd { status: Status::Error, reply: format!("{e:#}") }));
                    }
                    turn_changes(&mut agent, &show).await;
                }
            }
        }
    });

    let (mut terminal, mut guard, (bg, status_protocol, kitty)) = TermGuard::enter(true, app.mouse)?;
    // Images in the conversation, where the terminal draws them.
    if kitty {
        app.graphics = Some(osc::cell_pixels().unwrap_or((8, 16)));
    }
    let mut images = osc::Images::default();
    // What the terminal is told about prima: its state, and how to bring this session back.
    let mut status = osc::Status::new(status_protocol);
    let mut resume = osc::Resume::from_env();
    resume.session(&app.session, &cwd);
    let (mut doing, mut ended): (String, Option<(Status, String)>) = (String::new(), None);
    let truecolor = std::env::var("COLORTERM").is_ok_and(|v| v == "truecolor" || v == "24bit");
    app.user_bg = shade(themed(bg, &theme), truecolor);
    let mut keys = EventStream::new();
    let mut tick = tokio::time::interval(Duration::from_millis(120));
    let shell_cancel: Arc<Mutex<Option<CancellationToken>>> = Arc::default();
    loop {
        terminal.draw(|f| view::draw(f, &mut app))?;
        if app.graphics.is_some() {
            let all: Vec<&Item> = app.items.iter().chain(app.peek.iter().flat_map(|p| p.items.iter())).collect();
            images.sync(&app.placements, |id| {
                all.iter().find_map(|i| match i {
                    Item::Image { id: i, png, .. } if *i == id => Some(png.clone()),
                    _ => None,
                })
            });
        }
        let mut away: Option<Away> = None;
        tokio::select! {
            Some(Ok(mut ev)) = keys.next() => {
                // A terminal's late answer to the background query (a multiplexer such as tmux or artty may
                // answer the device-attributes query itself, at once, and pass this one on to the terminal) comes
                // as keys: Alt+']', the reply, then ESC '\' or BEL. It arrives at once; drop it.
                if let TermEvent::Key(k) = &ev
                    && is_reply_start(k)
                {
                    let mut held = vec![*k];
                    let mut next = None;
                    loop {
                        match tokio::time::timeout(Duration::from_millis(50), keys.next()).await {
                            Ok(Some(Ok(TermEvent::Key(k)))) if k.kind != KeyEventKind::Press => {}
                            Ok(Some(Ok(TermEvent::Key(k)))) if reply_char(&k).is_some() && held.len() < 512 => held.push(k),
                            Ok(Some(Ok(e))) => {
                                next = Some(e);
                                break;
                            }
                            _ => break,
                        }
                    }
                    let text: String = held[1..].iter().filter_map(reply_char).collect();
                    let ended = matches!(&next, Some(TermEvent::Key(k)) if is_reply_end(k));
                    if ended && looks_like_reply(&text) {
                        continue;
                    }
                    // Typed after all: the keys as they came.
                    for k in held {
                        let _ = app.key(k);
                    }
                    match next {
                        Some(e) => ev = e,
                        None => continue,
                    }
                }
                if let TermEvent::Mouse(m) = &ev {
                    match m.kind {
                        MouseEventKind::ScrollUp => { app.scroll_by(3); }
                        MouseEventKind::ScrollDown => { app.scroll_by(-3); }
                        MouseEventKind::Down(MouseButton::Left) => app.click(m.row),
                        _ => {}
                    }
                }
                if let TermEvent::Paste(text) = &ev {
                    app.paste(text);
                }
                if let TermEvent::Key(k) = ev {
                    if k.kind != KeyEventKind::Press {
                        continue;
                    }
                    match app.key(k) {
                        Action::None => {}
                        Action::Quit => break,
                        Action::Peek(id) => {
                            let session = app.subagents.iter().find(|a| a.id == id).and_then(|a| a.session.clone());
                            let items = peek_items(&home, session.as_deref());
                            app.scroll = 0;
                            app.peek = Some(app::Peek { id, session, items });
                        }
                        Action::Cycle(step) => match neighbour(&home, &cwd, &app.session, step) {
                            Some(id) => { let _ = agent_tx.send(ToAgent::Op(app::Op::Open(id))); }
                            None => app.items.push(Item::Notice("no other session in this folder".into())),
                        },
                        Action::CancelCommand => {
                            let running = call.lock().unwrap().lock().unwrap().clone();
                            if let Some((_, token)) = running {
                                token.cancel();
                            }
                        }
                        Action::Interrupt => {
                            cancel.lock().unwrap().cancel();
                            if let Some(c) = shell_cancel.lock().unwrap().take() {
                                c.cancel();
                            }
                        }
                        Action::Submit(text) => {
                            let attached = std::mem::take(&mut app.shared);
                            let _ = agent_tx.send(ToAgent::Submit { text, attached });
                        }
                        Action::Shell { command, share } => {
                            app.shell_seq += 1;
                            let id = format!("shell-{}", app.shell_seq);
                            app.items.push(Item::Tool {
                                id: id.clone(),
                                command: format!("{} {command}", if share { "!" } else { "!!" }),
                                escalate: false,
                                how: Some("your shell".into()),
                                ran: Some(true),
                                result: None,
                                ok: false,
                            });
                            app.shell_running = true;
                            let token = CancellationToken::new();
                            *shell_cancel.lock().unwrap() = Some(token.clone());
                            run_shell(ui_tx.clone(), id, command, share, cwd.clone(), token);
                        }
                        Action::Editor(target) => away = Some(Away::Editor(target)),
                        Action::Mouse(on) => {
                            let _ = if on {
                                crossterm::execute!(std::io::stdout(), crossterm::event::EnableMouseCapture)
                            } else {
                                crossterm::execute!(std::io::stdout(), crossterm::event::DisableMouseCapture)
                            };
                        }
                        Action::PasteImage => match clipboard_image() {
                            Ok(data) => app.attach_image("clipboard.png", "image/png", data),
                            Err(e) => app.items.push(Item::Error(format!("no image to paste: {e:#}"))),
                        },
                        Action::Suspend => away = Some(Away::Suspend),
                        Action::Redraw => {
                            let _ = terminal.clear();
                        }
                        Action::Copy(text) => app.items.push(match copy(&text) {
                            Ok(how) => Item::Notice(format!("copied {} characters ({how})", text.chars().count())),
                            Err(e) => Item::Error(format!("could not copy: {e:#}")),
                        }),
                        Action::Op(app::Op::Resume { all }) => {
                            app.picker = Some(picker(&home, &cwd, all));
                        }
                        Action::Op(app::Op::Trash(id)) => {
                            if id == app.session {
                                app.items.push(Item::Error("this session is open; open another before moving it to the trash".into()));
                                app.picker = None;
                            } else {
                                if let Err(e) = Session::open(&home, &id).and_then(|s| s.trash(&home)) {
                                    app.items.push(Item::Error(format!("{e:#}")));
                                }
                                let all = app.picker.as_ref().is_some_and(|p| p.all);
                                let selected = app.picker.as_ref().map(|p| p.selected).unwrap_or(0);
                                let mut p = picker(&home, &cwd, all);
                                p.selected = selected.min(p.rows.len().saturating_sub(1));
                                app.picker = Some(p);
                            }
                        }
                        Action::Op(app::Op::Export) => {
                            let path = Session::sessions_dir(&home).join(&app.session).join(format!("export-{}.html", unix_now()));
                            app.items.push(match std::fs::write(&path, export_html(&app)) {
                                Ok(()) => Item::Notice(format!("saved {}", path.display())),
                                Err(e) => Item::Error(format!("could not save the page: {e}")),
                            });
                        }
                        Action::Op(app::Op::Mcp(name)) => mcp_listing(ui_tx.clone(), home.clone(), name),
                        Action::Op(app::Op::ModelList) => {
                            let provider = prima_core::provider::infer(&app.model).unwrap_or("");
                            let models = prima_core::provider::known_models(provider);
                            if models.is_empty() {
                                app.items.push(Item::Notice(format!("model: {}; /model NAME switches", app.model)));
                            } else {
                                let rows = models
                                    .iter()
                                    .map(|m| {
                                        let price = prima_core::meter::price(m).map(|(r, _)| format!("${} in / ${} out per Mtok", r[0], r[3])).unwrap_or_default();
                                        let now = if *m == app.model { "current · " } else { "" };
                                        app::PickRow { id: m.to_string(), name: m.to_string(), detail: format!("{now}{price}"), enabled: true }
                                    })
                                    .collect();
                                app.picker = Some(app::Picker::new(app::PickKind::Models, rows));
                            }
                        }
                        Action::Op(app::Op::RenameSession { id, name }) => {
                            match Session::open(&home, &id).and_then(|s| s.set_title(&name)) {
                                Ok(()) => {
                                    let (all, selected) = app.picker.as_ref().map(|p| (p.all, p.selected)).unwrap_or((false, 0));
                                    let mut p = picker(&home, &cwd, all);
                                    p.selected = selected.min(p.rows.len().saturating_sub(1));
                                    app.picker = Some(p);
                                }
                                Err(e) => app.items.push(Item::Error(format!("{e:#}"))),
                            }
                        }
                        Action::Op(app::Op::Login { provider, key }) => {
                            app.items.push(match prima_core::config::save_api_key(&home, &provider, &key) {
                                Ok(()) => Item::Notice(format!("saved the {provider} key to {} (only your account can read it); sessions started from now on use it", home.join("auth.json").display())),
                                Err(e) => Item::Error(format!("could not save the key: {e:#}")),
                            });
                        }
                        Action::Op(app::Op::Logout(provider)) => {
                            let saved = prima_core::config::saved_keys(&home);
                            let which = match provider {
                                Some(p) => Some(p),
                                None if saved.len() == 1 => Some(saved[0].clone()),
                                None => None,
                            };
                            app.items.push(match which {
                                None if saved.is_empty() => Item::Notice("no saved keys (a key in the environment stays)".into()),
                                None => Item::Error(format!("which one? /logout {}", saved.join("|"))),
                                Some(p) => match prima_core::config::remove_api_key(&home, &p) {
                                    Ok(true) => Item::Notice(format!("removed the saved {p} key (a key in the environment stays; this session keeps the key it started with)")),
                                    Ok(false) => Item::Notice(format!("no saved {p} key")),
                                    Err(e) => Item::Error(format!("{e:#}")),
                                },
                            });
                        }
                        Action::Op(app::Op::Theme(t)) => {
                            app.user_bg = shade(themed(bg, &t), truecolor);
                            app.rendered.borrow_mut().clear();
                            app.items.push(Item::Notice(format!("theme: {t} (set `theme = \"{t}\"` in config.toml to keep it)")));
                        }
                        Action::Op(app::Op::Settings) => match crate::settings::all(&home) {
                            Ok(rows) => {
                                let rows = rows
                                    .into_iter()
                                    .map(|(s, v)| app::PickRow {
                                        id: s.key.to_string(),
                                        name: s.key.to_string(),
                                        detail: format!("{} · {}", if v.is_empty() { "(unset)" } else { &v }, s.help),
                                        enabled: true,
                                    })
                                    .collect();
                                app.picker = Some(app::Picker::new(app::PickKind::Settings, rows));
                            }
                            Err(e) => app.items.push(Item::Error(format!("{e:#}"))),
                        },
                        Action::Op(app::Op::Set(key, value)) => match crate::settings::set(&home, &key, &value) {
                            Ok(written) => {
                                // What has a live counterpart takes effect now; the rest with the next session.
                                let now = match key.as_str() {
                                    "mode" => {
                                        let m = match written.as_str() {
                                            "ask" => Mode::Ask,
                                            "yolo" => Mode::Yolo,
                                            _ => Mode::Auto,
                                        };
                                        app.mode = m;
                                        let _ = agent_tx.send(ToAgent::SetMode(m));
                                        true
                                    }
                                    "effort" => {
                                        let _ = agent_tx.send(ToAgent::Op(app::Op::Effort(Some(written.clone()))));
                                        true
                                    }
                                    "theme" => {
                                        app.user_bg = shade(themed(bg, &written), truecolor);
                                        app.rendered.borrow_mut().clear();
                                        true
                                    }
                                    "editor_mode" => {
                                        app.vim = written == "vim";
                                        true
                                    }
                                    "mouse" => {
                                        app.mouse = written == "true" || written == "on" || written == "yes";
                                        let _ = if app.mouse {
                                            crossterm::execute!(std::io::stdout(), crossterm::event::EnableMouseCapture)
                                        } else {
                                            crossterm::execute!(std::io::stdout(), crossterm::event::DisableMouseCapture)
                                        };
                                        true
                                    }
                                    _ => false,
                                };
                                app.items.push(Item::Notice(format!(
                                    "{key} = {written} in {}{}",
                                    prima_core::config::Config::path(&home).display(),
                                    if now { "" } else { " (from the next session)" }
                                )));
                            }
                            Err(e) => app.items.push(Item::Error(format!("{e:#}"))),
                        },
                        Action::Op(op) => { let _ = agent_tx.send(ToAgent::Op(op)); }
                        Action::SetMode(m) => {
                            if m != Mode::Yolo && !prima_core::sandbox::available() {
                                app.items.push(Item::Error("no sandbox on this system; only yolo mode works here".into()));
                            } else {
                                app.mode = m;
                                app.items.push(Item::Notice(format!("mode: {m}{}", if app.busy { " (from the next command)" } else { "" })));
                                let _ = agent_tx.send(ToAgent::SetMode(m));
                            }
                        }
                    }
                }
            }
            Some(msg) = ui_rx.recv() => match msg {
                ToUi::Agent(e) => {
                    match &e {
                        Event::ToolStart { command, .. } => doing = format!("$ {}", command.lines().next().unwrap_or_default()),
                        // The whole reply: a terminal may hand it on (artty ask); osc.rs fits it to the limit.
                        Event::TurnEnd { status, reply } => ended = Some((*status, reply.clone())),
                        _ => {}
                    }
                    let ended = match &e {
                        Event::TurnEnd { status, .. } => Some(*status),
                        _ => None,
                    };
                    let reported = matches!(&e, Event::Reported(_));
                    app.apply(e);
                    if let Some(status) = ended {
                        after_turn(&mut app, status, &agent_tx);
                    }
                    // A report while idle wakes the model (unless `[subagents] wake = false`); while it works, the
                    // report goes in at its next step.
                    if reported && wake && !app.busy {
                        app.busy = true;
                        app.turn_started = Some(std::time::Instant::now());
                        let _ = agent_tx.send(ToAgent::Wake);
                    }
                }
                ToUi::Show(item) => app.items.push(item),
                ToUi::Model(m) => app.model = m,
                ToUi::RewindPoints(points) => {
                    if points.is_empty() {
                        app.items.push(Item::Notice("nothing to rewind to yet".into()));
                    } else {
                        // Newest first; the id is the message's index.
                        let rows = points
                            .iter()
                            .enumerate()
                            .rev()
                            .map(|(i, (text, ok))| app::PickRow {
                                id: i.to_string(),
                                name: text.lines().next().unwrap_or_default().to_string(),
                                detail: if *ok { String::new() } else { "changed since".into() },
                                enabled: *ok,
                            })
                            .collect();
                        app.picker = Some(app::Picker::new(app::PickKind::Rewind, rows));
                    }
                }
                ToUi::Rewound { shown, text } => {
                    let (model, id) = (app.model.clone(), app.session.clone());
                    app.reset(&model, &id);
                    restore_history(&mut app, &shown);
                    app.items.retain(|i| !matches!(i, Item::Notice(n) if n == "continued session"));
                    app.items.push(Item::Notice("rewound: the message is back in the input to edit and send".into()));
                    app.input = text;
                    app.cursor = app.input.chars().count();
                }
                ToUi::Files(f) => app.files = f,
                ToUi::ShellDone { id, command, output, ok, share } => {
                    app.shell_running = false;
                    shell_cancel.lock().unwrap().take();
                    if let Some(Item::Tool { result, ok: k, .. }) = app.items.iter_mut().rev().find(|i| matches!(i, Item::Tool { id: t, .. } if *t == id)) {
                        *result = Some(output.clone());
                        *k = ok;
                    }
                    if share {
                        app.shared.push(prima_core::agent::Attachment::Text(format!(
                            "[the person ran this in their own shell, and shares its output with this message]\n$ {command}\n{output}"
                        )));
                        app.items.push(Item::Notice("its output goes with your next message".into()));
                    }
                }
                ToUi::Switched { shown, model, id, workdir, note, inbox } => {
                    app.reset(&model, &id);
                    restore_history(&mut app, &shown);
                    app.items.retain(|i| !matches!(i, Item::Notice(n) if n == "continued session"));
                    app.items.push(Item::Notice(note));
                    app.extra = extra_commands(&home, &workdir);
                    app.queued = inbox;
                    if let Ok(s) = Session::open(&home, &id) {
                        app.sent = sent_before(&s);
                    }
                    list_files_later(&ui_tx, &home, &workdir, &id);
                    resume.session(&id, &workdir);
                    ended = None;
                    cwd = workdir;
                }
                ToUi::Ask { question, reply } => {
                    app.items.push(Item::Notice(format!("the agent asks: {question}")));
                    if let Some(old) = app.question.replace(app::Question { text: question, reply }) {
                        let _ = old.reply.send(None);
                    }
                }
                ToUi::Approve { command, why, reply } => {
                    let a = Approval { command, why, reply };
                    // One at a time; the rest wait their turn, none is dropped unanswered.
                    if app.approval.is_some() { app.approvals.push_back(a) } else { app.approval = Some(a) }
                }
            },
            _ = tick.tick() => {
                app.spinner = app.spinner.wrapping_add(1);
                // A subagent on view is read again about once a second, as it works.
                if app.spinner.is_multiple_of(8)
                    && let Some(p) = &mut app.peek
                {
                    if p.session.is_none() {
                        p.session = app.subagents.iter().find(|a| a.id == p.id).and_then(|a| a.session.clone());
                    }
                    p.items = peek_items(&home, p.session.as_deref());
                }
            }
        }
        // The terminal's view of prima: waiting on the person, working, or how the last turn ended.
        if let Some(q) = &app.question {
            status.set("blocked", Some("question"), &q.text);
        } else if let Some(a) = &app.approval {
            status.set("blocked", Some("permission"), &format!("run outside the sandbox: {}", a.command.lines().next().unwrap_or_default()));
        } else if app.busy {
            status.set("working", None, if doing.is_empty() { "thinking" } else { &doing });
        } else {
            doing.clear();
            match &ended {
                Some((Status::Done, reply)) => status.set("done", None, reply),
                Some((Status::Error | Status::ContextFull | Status::MaxCost | Status::MaxTurns | Status::Refused, reply)) => status.set("error", None, reply),
                _ => status.set("idle", None, ""),
            }
        }
        if let Some(away) = away {
            // The terminal goes to the editor (or the shell) and comes back as it was.
            drop(keys);
            drop(guard);
            let result = match away {
                Away::Suspend => {
                    // SAFETY: stops this process as Ctrl-Z would; it continues on `fg`.
                    unsafe { libc::raise(libc::SIGTSTP) };
                    Ok(None)
                }
                Away::Editor(app::EditTarget::Input) => edit_text(&app.input).map(Some),
                Away::Editor(app::EditTarget::Transcript) => {
                    let p = Session::sessions_dir(&home).join(&app.session).join("context/transcript.json");
                    run_editor(&p).map(|_| None)
                }
            };
            (terminal, guard, _) = TermGuard::enter(false, app.mouse)?;
            keys = EventStream::new();
            // A fresh terminal draws every cell; the screen is wiped without asking the terminal anything.
            let _ = crossterm::execute!(std::io::stdout(), crossterm::terminal::Clear(crossterm::terminal::ClearType::All));
            match result {
                Ok(Some(text)) => {
                    app.input = text.trim_end().to_string();
                    app.cursor = app.input.chars().count();
                }
                Ok(None) => {}
                Err(e) => app.items.push(Item::Error(format!("{e:#}"))),
            }
        }
    }
    cancel.lock().unwrap().cancel();
    // Ended as asked: the pane should not bring prima back.
    images.clear();
    status.set("idle", None, "");
    resume.clear();
    drop(terminal);
    drop(guard);
    Ok(())
}

/// After a turn: messages still queued go back to the input when it was stopped, else they are the next message.
/// A long turn rings the bell.
fn after_turn(app: &mut App, status: Status, agent_tx: &mpsc::UnboundedSender<ToAgent>) {
    if app.turn_started.take().is_some_and(|t| t.elapsed() > Duration::from_secs(30)) {
        notify(&app.notify, status);
    }
    let left: Vec<String> = std::mem::take(&mut *app.queued.lock().unwrap()).into_iter().map(|q| q.text).collect();
    if left.is_empty() {
        return;
    }
    if status == Status::Interrupted || status == Status::Error {
        let mut text = left.join("\n\n");
        if !app.input.is_empty() {
            text = format!("{text}\n\n{}", app.input);
        }
        app.input = text;
        app.cursor = app.input.chars().count();
        app.items.push(Item::Notice("what you queued is back in the input".into()));
        return;
    }
    let text = left.join("\n\n");
    app.busy = true;
    app.turn_started = Some(std::time::Instant::now());
    app.items.push(Item::User(text.clone()));
    let attached = std::mem::take(&mut app.shared);
    let _ = agent_tx.send(ToAgent::Submit { text, attached });
}

/// Tell the person a long turn ended: the bell, a desktop notification, or nothing.
fn notify(how: &str, status: Status) {
    use std::io::Write;
    match how {
        "off" => {}
        "system" => {
            let text = format!("the turn ended ({status:?})");
            let _ = if cfg!(target_os = "macos") {
                std::process::Command::new("osascript")
                    .arg("-e")
                    .arg(format!("display notification {text:?} with title \"prima\""))
                    .stdout(std::process::Stdio::null())
                    .stderr(std::process::Stdio::null())
                    .spawn()
            } else {
                std::process::Command::new("notify-send").arg("prima").arg(&text).stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null()).spawn()
            };
        }
        _ => {
            let _ = std::io::stdout().write_all(b"\x07");
            let _ = std::io::stdout().flush();
        }
    }
}

/// The background the shade is made from: the terminal's under `auto`, else black or white.
fn themed(probed: Option<Rgb>, theme: &str) -> Option<Rgb> {
    match theme {
        "dark" => Some((0, 0, 0)),
        "light" => Some((255, 255, 255)),
        _ => probed,
    }
}

/// A PNG from the clipboard: `osascript` on macOS, `wl-paste` or `xclip` elsewhere.
fn clipboard_image() -> Result<Vec<u8>> {
    if cfg!(target_os = "macos") {
        let out = std::process::Command::new("osascript").args(["-e", "the clipboard as «class PNGf»"]).output()?;
        let text = String::from_utf8_lossy(&out.stdout);
        // «data PNGf89504E47…»
        let hex = text.trim().strip_prefix("«data PNGf").and_then(|t| t.strip_suffix('»')).ok_or_else(|| anyhow::anyhow!("the clipboard holds no image"))?;
        return (0..hex.len()).step_by(2).map(|i| u8::from_str_radix(&hex[i..i + 2], 16).map_err(anyhow::Error::from)).collect();
    }
    for (tool, args) in [("wl-paste", &["--type", "image/png"][..]), ("xclip", &["-selection", "clipboard", "-t", "image/png", "-o"][..])] {
        if let Ok(o) = std::process::Command::new(tool).args(args).stderr(std::process::Stdio::null()).output()
            && o.status.success()
            && o.stdout.starts_with(b"\x89PNG")
        {
            return Ok(o.stdout);
        }
    }
    anyhow::bail!("the clipboard holds no image (or neither wl-paste nor xclip is installed)")
}

/// What the person sent in this session before, for ↑.
fn sent_before(session: &Session) -> Vec<String> {
    prima_core::ledger::Ledger::new(session.ledger_path())
        .entries()
        .unwrap_or_default()
        .into_iter()
        .filter_map(|e| match e {
            prima_core::ledger::Entry::User { text } if text.starts_with("[the person rewound") => None,
            prima_core::ledger::Entry::User { text } => Some(
                ["\n(the person's own skill", "\n(the person's saved command", "\n(prima's /"]
                    .iter()
                    .fold(text.as_str(), |t, cut| t.split(cut).next().unwrap_or(t))
                    .to_string(),
            ),
            _ => None,
        })
        .collect()
}

fn agents(home: &std::path::Path) -> Vec<(String, String)> {
    prima_core::skills::agents(home).into_iter().map(|a| (a.name, a.description)).collect()
}

fn unix_now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// The files of the working directory for `@`, listed in the background.
fn list_files_later(tx: &mpsc::UnboundedSender<ToUi>, home: &std::path::Path, cwd: &std::path::Path, session: &str) {
    let (tx, home, cwd, session) = (tx.clone(), home.to_path_buf(), cwd.to_path_buf(), session.to_string());
    tokio::task::spawn_blocking(move || {
        let _ = tx.send(ToUi::Files(list_files(&home, &cwd, &session)));
    });
}

/// What `.gitignore` leaves, through prima's own snapshot repository (never the project's git, whose config a
/// sandboxed command can write); else a bounded walk.
pub fn list_files(home: &std::path::Path, cwd: &std::path::Path, session: &str) -> Vec<String> {
    const MAX: usize = 20_000;
    if let Ok(s) = prima_core::snapshot::Snapshots::new(home, cwd, session)
        && let Ok(files) = s.list_files(MAX)
    {
        return files;
    }
    if dirs::home_dir().is_some_and(|h| h == cwd) {
        return vec![];
    }
    let mut out = Vec::new();
    let mut stack = vec![cwd.to_path_buf()];
    while let Some(d) = stack.pop() {
        let Ok(rd) = std::fs::read_dir(&d) else { continue };
        for e in rd.flatten() {
            let name = e.file_name().to_string_lossy().into_owned();
            if name.starts_with('.') || name == "node_modules" || name == "target" {
                continue;
            }
            let p = e.path();
            match e.file_type() {
                Ok(t) if t.is_dir() => stack.push(p),
                Ok(t) if t.is_file() => {
                    if let Ok(rel) = p.strip_prefix(cwd) {
                        out.push(rel.to_string_lossy().into_owned());
                    }
                    if out.len() >= MAX {
                        return out;
                    }
                }
                _ => {}
            }
        }
    }
    out.sort();
    out
}

/// Run a `!` command in the person's own shell, outside the sandbox: it is theirs, typed by them.
fn run_shell(tx: mpsc::UnboundedSender<ToUi>, id: String, command: String, share: bool, cwd: PathBuf, cancel: CancellationToken) {
    tokio::spawn(async move {
        let shell = std::env::var("SHELL").ok().filter(|s| !s.is_empty()).unwrap_or_else(|| "/bin/bash".into());
        let child = tokio::process::Command::new(&shell)
            .arg("-c")
            .arg(&command)
            .current_dir(&cwd)
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .kill_on_drop(true)
            .spawn();
        let (output, ok) = match child {
            Err(e) => (format!("could not run {shell}: {e}"), false),
            Ok(child) => tokio::select! {
                r = child.wait_with_output() => match r {
                    Ok(o) => {
                        let mut text = String::from_utf8_lossy(&o.stdout).into_owned();
                        text.push_str(&String::from_utf8_lossy(&o.stderr));
                        let code = o.status.code().map(|c| c.to_string()).unwrap_or_else(|| "signal".into());
                        (format!("{}\n[exit {code}]", clip_middle(text.trim_end(), 20_000)), o.status.success())
                    }
                    Err(e) => (format!("{e}"), false),
                },
                _ = cancel.cancelled() => ("[stopped]".to_string(), false),
            },
        };
        let _ = tx.send(ToUi::ShellDone { id, command, output, ok, share });
    });
}

fn clip_middle(s: &str, max: usize) -> String {
    let n = s.chars().count();
    if n <= max {
        return s.to_string();
    }
    let head: String = s.chars().take(max / 2).collect();
    let tail: String = s.chars().skip(n - max / 2).collect();
    format!("{head}\n…[{} characters cut]…\n{tail}", n - max)
}

/// `$VISUAL`, `$EDITOR`, or vi, on *path*.
fn run_editor(path: &std::path::Path) -> Result<()> {
    let editor = std::env::var("VISUAL").or_else(|_| std::env::var("EDITOR")).ok().filter(|e| !e.trim().is_empty()).unwrap_or_else(|| "vi".into());
    // The variable may hold arguments (`code --wait`); the shell splits them.
    let status = std::process::Command::new("sh").arg("-c").arg(format!("{editor} \"$1\"")).arg("sh").arg(path).status()?;
    if !status.success() {
        anyhow::bail!("{editor} exited with {status}");
    }
    Ok(())
}

/// The message being written, edited in `$EDITOR`.
fn edit_text(text: &str) -> Result<String> {
    let dir = tempfile::tempdir()?;
    let p = dir.path().join("message.md");
    std::fs::write(&p, text)?;
    run_editor(&p)?;
    Ok(std::fs::read_to_string(&p)?)
}

/// To the clipboard: the system's tool where there is one, else the terminal's (OSC 52).
fn copy(text: &str) -> Result<&'static str> {
    use std::io::Write;
    for (tool, args) in [("pbcopy", &[][..]), ("wl-copy", &[][..]), ("xclip", &["-selection", "clipboard"][..]), ("xsel", &["--clipboard", "--input"][..])] {
        if let Ok(mut c) = std::process::Command::new(tool).args(args).stdin(std::process::Stdio::piped()).stdout(std::process::Stdio::null()).stderr(std::process::Stdio::null()).spawn() {
            c.stdin.take().unwrap().write_all(text.as_bytes())?;
            if c.wait()?.success() {
                return Ok(tool);
            }
        }
    }
    use base64::Engine;
    let mut out = std::io::stdout();
    write!(out, "\x1b]52;c;{}\x07", base64::engine::general_purpose::STANDARD.encode(text))?;
    out.flush()?;
    Ok("terminal")
}

/// `/status`: what this session runs with and has spent.
fn status(agent: &crate::RealAgent) -> String {
    let t = &agent.meter.totals;
    let ctx = agent.context_estimate();
    let window = agent.context_window().map(|w| format!(" / {}", prima_core::meter::group(w))).unwrap_or_default();
    let sandbox = match prima_core::sandbox::kind() {
        Some(prima_core::sandbox::Kind::Seatbelt) => "Seatbelt",
        Some(prima_core::sandbox::Kind::Bubblewrap) => "bubblewrap",
        None => "none",
    };
    let servers: Vec<String> = prima_core::mcp::load(&agent.home).map(|m| m.into_keys().collect()).unwrap_or_default();
    let all = prima_core::skills::skills(&agent.home, &agent.workdir);
    let (commands, skills) = (all.iter().filter(|s| s.own).count(), all.iter().filter(|s| !s.own).count());
    let named = prima_core::skills::agents(&agent.home).len();
    let cost = if t.cost_known { format!("${:.2}", t.cost_usd) } else { format!("${:.2} (some calls unpriced)", t.cost_usd) };
    format!(
        "model {} ({}), effort {}, mode {}\nsession {}{} in {}\ncontext ~{}{window} tokens · {} requests · in {} (cached {}) out {} · {cost} (classifier ${:.2}, subagents ${:.2})\nsandbox {sandbox} · undo {} · MCP servers: {} · {commands} skills of yours, {skills} of the repository's, {named} named agents",
        agent.model_name,
        agent.provider_name(),
        agent.effort(),
        agent.mode(),
        agent.session.id,
        agent.session.title().map(|t| format!(" ({t})")).unwrap_or_default(),
        agent.workdir.display(),
        prima_core::meter::group(ctx),
        t.turn,
        prima_core::meter::group(t.input_tokens),
        prima_core::meter::group(t.cached_tokens),
        prima_core::meter::group(t.output_tokens),
        t.classifier_cost_usd,
        t.subagent_cost_usd,
        agent.undo_off().map(|w| format!("off ({w})")).unwrap_or_else(|| "on".into()),
        if servers.is_empty() { "none".into() } else { servers.join(", ") },
    )
}

/// `/mcp`: the servers, or one server's tools.
fn mcp_listing(tx: mpsc::UnboundedSender<ToUi>, home: PathBuf, name: Option<String>) {
    tokio::spawn(async move {
        let item = match (prima_core::mcp::load(&home), name) {
            (Err(e), _) => Item::Error(format!("{e:#}")),
            (Ok(all), None) if all.is_empty() => Item::Notice("no MCP servers; add one with `prima mcp add NAME -- COMMAND` or `--url URL`".into()),
            (Ok(all), None) => Item::Notice(format!(
                "MCP servers (/mcp NAME lists one's tools):\n{}",
                all.iter()
                    .map(|(n, s)| format!("  {n}  {}", s.url.clone().unwrap_or_else(|| format!("{} {}", s.command.clone().unwrap_or_default(), s.args.join(" ")))))
                    .collect::<Vec<_>>()
                    .join("\n")
            )),
            (Ok(all), Some(n)) => match all.get(&n) {
                None => Item::Error(format!("no MCP server named {n}")),
                Some(spec) => {
                    let listed = async {
                        let mut c = prima_core::mcp::Client::connect(spec).await?;
                        let t = c.tools().await;
                        c.close().await;
                        t
                    };
                    match tokio::time::timeout(Duration::from_secs(60), listed).await {
                        Ok(Ok(tools)) => Item::Notice(format!("{n}:\n{}", prima_core::mcp::tool_lines(&tools))),
                        Ok(Err(e)) => Item::Error(format!("{n}: {e:#}")),
                        Err(_) => Item::Error(format!("{n}: no answer within 60s")),
                    }
                }
            },
        };
        let _ = tx.send(ToUi::Show(item));
    });
}

/// After a turn: what it changed in the files, as one item (nothing when nothing changed or there are no
/// snapshots). Paths are shown from the working directory.
async fn turn_changes(agent: &mut crate::RealAgent, show: &impl Fn(Item)) {
    let Some((files, patch)) = agent.message_changes().await else { return };
    let root = format!("{}/", agent.workdir.display());
    let files = files.into_iter().map(|(op, path, _)| (op, path.strip_prefix(&root).unwrap_or(&path).to_string())).collect();
    show(Item::Changes { files, patch: patch.replace(&root, "") });
}

/// The conversation as one self-contained page. Everything in it is escaped: replies and outputs are not ours.
fn export_html(app: &App) -> String {
    fn esc(s: &str) -> String {
        s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;").replace('\'', "&#39;")
    }
    let mut body = String::new();
    for i in &app.items {
        match i {
            Item::User(t) => body.push_str(&format!("<div class=\"user\">{}</div>\n", esc(t))),
            Item::Assistant(t) => body.push_str(&format!("<div class=\"assistant\">{}</div>\n", esc(t))),
            Item::Tool { command, result, ok, .. } => body.push_str(&format!(
                "<details class=\"tool{}\"><summary>$ {}</summary><pre>{}</pre></details>\n",
                if *ok { "" } else { " failed" },
                esc(command),
                esc(result.as_deref().unwrap_or(""))
            )),
            Item::Diff(d) | Item::Changes { patch: d, .. } => body.push_str(&format!("<pre class=\"diff\">{}</pre>\n", esc(d))),
            Item::Image { label, png, .. } => {
                use base64::Engine;
                body.push_str(&format!(
                    "<figure><img alt=\"{}\" style=\"max-width:100%\" src=\"data:image/png;base64,{}\"><figcaption>{}</figcaption></figure>\n",
                    esc(label),
                    base64::engine::general_purpose::STANDARD.encode(png.as_slice()),
                    esc(label)
                ));
            }
            Item::Notice(_) | Item::Error(_) | Item::Thinking(_) => {}
        }
    }
    format!(
        "<!doctype html>\n<html><head><meta charset=\"utf-8\"><meta name=\"viewport\" content=\"width=device-width\">\n<title>prima {}</title>\n<style>\nbody{{font:15px/1.5 system-ui,sans-serif;max-width:860px;margin:2em auto;padding:0 16px;color:#222;background:#fff}}\n.user,.assistant{{white-space:pre-wrap;margin:1em 0}}\n.user{{background:#f2f2f2;padding:.6em .9em;border-radius:6px}}\npre{{white-space:pre-wrap;font:13px/1.4 ui-monospace,monospace;background:#f8f8f8;padding:.6em}}\nsummary{{font:13px ui-monospace,monospace;color:#555;cursor:pointer}}\n.failed summary{{color:#b00}}\n@media (prefers-color-scheme:dark){{body{{color:#ddd;background:#161616}}.user{{background:#262626}}pre{{background:#1e1e1e}}summary{{color:#aaa}}}}\n</style></head><body>\n<h1>prima {}</h1>\n{body}</body></html>\n",
        esc(&app.session),
        esc(&app.session)
    )
}

/// The terminal's background colour, asked with OSC 11. A device-attributes query goes after it: every terminal
/// answers that one, so its reply ends the wait at once on terminals that ignore OSC 11.
fn terminal_background() -> Probed {
    use std::io::Write;
    use std::time::Instant;
    let mut out = std::io::stdout();
    // The Program Status query too: a terminal that takes the protocol answers it, before the device attributes.
    // And kitty's graphics query: answered before the device attributes by a terminal that draws images.
    if out.write_all(osc::QUERY_7501).and_then(|_| out.write_all(osc::QUERY_KITTY)).and_then(|_| out.write_all(b"\x1b]11;?\x1b\\\x1b[c")).and_then(|_| out.flush()).is_err() {
        return (None, false, false);
    }
    let mut deadline = Instant::now() + Duration::from_millis(1000);
    let mut buf = Vec::new();
    loop {
        let left = deadline.saturating_duration_since(Instant::now()).as_millis() as i32;
        let mut pfd = libc::pollfd { fd: 0, events: libc::POLLIN, revents: 0 };
        // SAFETY: one valid pollfd; read into a buffer of the given length.
        if left <= 0 || unsafe { libc::poll(&mut pfd, 1, left) } <= 0 {
            break;
        }
        let mut chunk = [0u8; 256];
        let n = unsafe { libc::read(0, chunk.as_mut_ptr().cast(), chunk.len()) };
        if n <= 0 {
            break;
        }
        buf.extend_from_slice(&chunk[..n as usize]);
        if da_reply_ended(&buf) {
            if osc11_ended(&buf) {
                break;
            }
            // A multiplexer may have answered the second query itself; the terminal's colour can still be on its
            // way. A little longer for it (terminals without OSC 11 pay this once, at start).
            deadline = deadline.min(Instant::now() + Duration::from_millis(200));
        }
    }
    (parse_osc11(&String::from_utf8_lossy(&buf)), osc::answered_7501(&buf), osc::answered_kitty(&buf))
}

fn is_reply_start(k: &crossterm::event::KeyEvent) -> bool {
    use crossterm::event::{KeyCode, KeyModifiers};
    // `ESC ]` (OSC) or `ESC _` (APC: a kitty graphics answer).
    k.kind == KeyEventKind::Press && matches!(k.code, KeyCode::Char(']') | KeyCode::Char('_')) && k.modifiers == KeyModifiers::ALT
}

/// ESC '\' (Alt+'\') or BEL (Ctrl-G).
fn is_reply_end(k: &crossterm::event::KeyEvent) -> bool {
    use crossterm::event::{KeyCode, KeyModifiers};
    (k.code == KeyCode::Char('\\') && k.modifiers == KeyModifiers::ALT) || (k.code == KeyCode::Char('g') && k.modifiers == KeyModifiers::CONTROL)
}

fn reply_char(k: &crossterm::event::KeyEvent) -> Option<char> {
    use crossterm::event::{KeyCode, KeyModifiers};
    match k.code {
        KeyCode::Char(c) if (k.modifiers - KeyModifiers::SHIFT).is_empty() && !c.is_control() => Some(c),
        _ => None,
    }
}

/// What follows `ESC ]` in a terminal's reply: a number, ';', then its value (`11;rgb:2121/2525/2b2b`).
fn looks_like_reply(text: &str) -> bool {
    let digits = text.chars().take_while(char::is_ascii_digit).count();
    (digits > 0 && text[digits..].starts_with(';')) || (text.starts_with('G') && text.contains(';'))
}

/// An OSC 11 reply in *buf*, ended (BEL or ESC '\').
fn osc11_ended(buf: &[u8]) -> bool {
    let Some(at) = buf.windows(4).position(|w| w == b"]11;") else { return false };
    let rest = &buf[at + 4..];
    rest.contains(&0x07) || rest.windows(2).any(|w| w == b"\x1b\\")
}

fn da_reply_ended(buf: &[u8]) -> bool {
    let Some(at) = buf.windows(3).position(|w| w == b"\x1b[?") else { return false };
    buf[at + 3..].iter().find(|b| !(b.is_ascii_digit() || **b == b';')) == Some(&b'c')
}

/// `rgb:RRRR/GGGG/BBBB` (1 to 4 hex digits a channel) from an OSC 11 reply.
fn parse_osc11(reply: &str) -> Option<(u8, u8, u8)> {
    let rest = &reply[reply.find("rgb:")? + 4..];
    let mut ch = rest.split('/').map(|p| {
        let hex: String = p.chars().take_while(char::is_ascii_hexdigit).collect();
        let v = u32::from_str_radix(&hex, 16).ok()?;
        let max = (1u32 << (4 * hex.len() as u32)) - 1;
        Some((v * 255 / max.max(1)) as u8)
    });
    Some((ch.next()??, ch.next()??, ch.next()??))
}

/// A shade a little lighter than a dark background, or a little darker than a light one. Without 24-bit colour,
/// the nearest step of the 256-colour grey ramp that differs from the background.
fn shade(bg: Option<(u8, u8, u8)>, truecolor: bool) -> ratatui::style::Color {
    use ratatui::style::Color;
    let Some((r, g, b)) = bg else { return Color::Indexed(236) };
    let luma = 0.299 * r as f32 + 0.587 * g as f32 + 0.114 * b as f32;
    let (target, amount) = if luma < 128.0 { (255.0, 0.10) } else { (0.0, 0.07) };
    let mix = |c: u8| (c as f32 + (target - c as f32) * amount).round() as u8;
    if truecolor {
        return Color::Rgb(mix(r), mix(g), mix(b));
    }
    // Grey ramp 232..=255 is 8, 18, ..., 238.
    let step = |v: f32| ((v - 8.0) / 10.0).round().clamp(0.0, 23.0) as i32;
    let base = step(luma);
    let want = step(mix(luma.round() as u8) as f32);
    let k = if want != base { want } else if luma < 128.0 { (base + 1).min(23) } else { (base - 1).max(0) };
    Color::Indexed(232 + k as u8)
}

/// The picker's rows: this folder's sessions, or every folder's.
fn picker(home: &std::path::Path, cwd: &std::path::Path, all: bool) -> app::Picker {
    let now = std::time::SystemTime::now();
    let rows = Session::list(home, if all { None } else { Some(cwd) })
        .into_iter()
        .map(|i| {
            let ago = now.duration_since(i.used).map(|d| d.as_secs()).unwrap_or(0);
            let when = match ago {
                0..60 => "just now".to_string(),
                60..3600 => format!("{} min ago", ago / 60),
                3600..86400 => format!("{} h ago", ago / 3600),
                _ => format!("{} days ago", ago / 86400),
            };
            let detail = if all { format!("{when} · {}", i.workdir.display()) } else { when };
            app::PickRow { id: i.session.id.clone(), name: i.name().to_string(), detail, enabled: true }
        })
        .collect();
    let mut p = app::Picker::new(app::PickKind::Sessions, rows);
    p.all = all;
    p
}

/// The skills one can type as `/NAME`, for the `/` list; a built-in command keeps its name.
pub fn extra_commands(home: &std::path::Path, cwd: &std::path::Path) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = prima_core::skills::skills(home, cwd)
        .into_iter()
        .filter(|s| s.user_invocable)
        .map(|s| {
            let whose = if s.own { "your skill" } else { "the repository's skill" };
            (s.name, if s.description.is_empty() { whose.to_string() } else { format!("{whose}: {}", s.description) })
        })
        .collect();
    out.retain(|(n, _)| !app::COMMANDS.iter().any(|c| c.name == n) && n != "exit");
    out
}

/// Show an earlier conversation when a session is continued.
/// An earlier conversation as the interface's items: the person's messages (not the harness's), replies, commands
/// with how they went, notes.
fn shown_items(shown: &[prima_core::api::Shown]) -> Vec<Item> {
    use prima_core::api::Shown;
    shown
        .iter()
        .filter_map(|s| match s {
            Shown::User(t) if !t.starts_with("<context>") && !t.starts_with("[harness]") => Some(Item::User(t.clone())),
            Shown::User(_) => None,
            Shown::Assistant(t) => Some(Item::Assistant(t.clone())),
            Shown::Call { id, input, ran, how, result } => Some(Item::Tool {
                id: id.clone(),
                command: input["command"].as_str().unwrap_or_default().into(),
                escalate: input["escalate"].as_bool().unwrap_or(false),
                how: how.clone(),
                ran: Some(ran.unwrap_or(true)),
                result: Some(result.as_ref().map(|r| r.0.clone()).unwrap_or_default()),
                ok: *ran != Some(false) && result.as_ref().is_none_or(|r| r.1),
            }),
            Shown::Note(t) => Some(Item::Notice(t.clone())),
        })
        .collect()
}

fn restore_history(app: &mut App, shown: &[prima_core::api::Shown]) {
    app.items.extend(shown_items(shown));
    if !app.items.is_empty() {
        app.items.push(Item::Notice("continued session".into()));
    }
}

/// A subagent's conversation, from its own journal (it may be working, finished or asleep).
fn peek_items(home: &Path, session: Option<&str>) -> Vec<Item> {
    match session.and_then(|s| Session::open(home, s).ok()) {
        Some(s) => {
            let items = shown_items(&prima_core::journal::Journal::new(&s.state_dir()).shown());
            if items.is_empty() { vec![Item::Notice("nothing yet".into())] } else { items }
        }
        None => vec![Item::Notice("it has not started yet".into())],
    }
}

/// The session *step* places from the current one among this folder's, oldest first (wrapping); none when there
/// is no other.
fn neighbour(home: &Path, cwd: &Path, current: &str, step: i32) -> Option<String> {
    let mut ids: Vec<String> = Session::list(home, Some(cwd)).into_iter().map(|i| i.session.id).collect();
    ids.sort();
    if ids.len() < 2 && ids.iter().any(|i| i == current) {
        return None;
    }
    let n = ids.len() as i32;
    let at = match ids.iter().position(|i| i == current) {
        Some(p) => p as i32 + step,
        // A session not in the list yet (nothing said in it): Alt-← goes to the newest.
        None => if step < 0 { n - 1 } else { 0 },
    };
    ids.get(at.rem_euclid(n.max(1)) as usize).cloned()
}

#[cfg(test)]
mod tests {

    #[test]
    fn sessions_cycle_in_the_order_they_were_made() {
        let d = tempfile::tempdir().unwrap();
        let (home, work) = (d.path().join("home"), d.path().join("work"));
        std::fs::create_dir_all(&work).unwrap();
        let work = work.canonicalize().unwrap();
        let mut ids = Vec::new();
        for n in 0..3 {
            let s = Session::create(&home).unwrap();
            s.set_workdir(&work).unwrap();
            std::fs::write(s.ledger_path(), format!("{{\"ts\":1,\"kind\":\"user\",\"text\":\"m{n}\"}}\n")).unwrap();
            std::fs::write(s.transcript_path(), "{\"messages\":[]}").unwrap();
            ids.push(s.id.clone());
            std::thread::sleep(std::time::Duration::from_millis(1100));
        }
        ids.sort();
        assert_eq!(neighbour(&home, &work, &ids[1], 1).as_deref(), Some(ids[2].as_str()));
        assert_eq!(neighbour(&home, &work, &ids[2], 1).as_deref(), Some(ids[0].as_str()), "wraps");
        assert_eq!(neighbour(&home, &work, &ids[0], -1).as_deref(), Some(ids[2].as_str()));
        assert_eq!(neighbour(&home, &work, "not-listed", -1).as_deref(), Some(ids[2].as_str()), "a new one goes to the newest");
    }
    use super::*;
    use ratatui::style::Color;

    #[test]
    fn a_late_background_reply_is_told_from_typing() {
        use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
        assert!(looks_like_reply("11;rgb:2121/2525/2b2b"));
        assert!(!looks_like_reply("hello") && !looks_like_reply("11") && !looks_like_reply(";x"));
        assert!(is_reply_start(&KeyEvent::new(KeyCode::Char(']'), KeyModifiers::ALT)));
        // A kitty graphics answer (`ESC _ G i=31 ; OK ESC \`) arriving late is a reply too.
        assert!(is_reply_start(&KeyEvent::new(KeyCode::Char('_'), KeyModifiers::ALT)) && looks_like_reply("Gi=31;OK"));
        assert!(!looks_like_reply("Good"), "a word typed after Alt-_ is not");
        assert!(!is_reply_start(&KeyEvent::new(KeyCode::Char(']'), KeyModifiers::NONE)));
        assert!(is_reply_end(&KeyEvent::new(KeyCode::Char('\\'), KeyModifiers::ALT)));
        assert!(is_reply_end(&KeyEvent::new(KeyCode::Char('g'), KeyModifiers::CONTROL)));
        assert_eq!(reply_char(&KeyEvent::new(KeyCode::Char('B'), KeyModifiers::SHIFT)), Some('B'));
        assert_eq!(reply_char(&KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE)), None);
    }

    #[test]
    fn background_replies_parse() {
        assert_eq!(parse_osc11("\x1b]11;rgb:1e1e/1e1e/2e2e\x1b\\\x1b[?62;22c"), Some((30, 30, 46)));
        assert_eq!(parse_osc11("\x1b]11;rgb:ff/ff/ff\x07"), Some((255, 255, 255)));
        assert_eq!(parse_osc11("\x1b[?1;2c"), None);
        assert!(da_reply_ended(b"\x1b]11;rgb:0/0/0\x07\x1b[?62;22c"));
        assert!(!da_reply_ended(b"\x1b]11;rgb:0/0/0\x07\x1b[?62;2"));
        assert!(osc11_ended(b"\x1b[?62;22c\x1b]11;rgb:0/0/0\x1b\\"));
        assert!(osc11_ended(b"\x1b]11;rgb:0/0/0\x07"));
        assert!(!osc11_ended(b"\x1b[?62;22c\x1b]11;rgb:0/0"));
    }

    #[test]
    fn an_export_escapes_everything_it_did_not_write() {
        let mut app = App::new("m", Mode::Auto, "s<1>");
        app.items.push(Item::User("<script>alert(1)</script>".into()));
        app.items.push(Item::Assistant("a & b \"q\"".into()));
        app.items.push(Item::Tool { id: "1".into(), command: "echo '<img src=x>'".into(), escalate: false, how: None, ran: Some(true), result: Some("</pre><b>".into()), ok: true });
        let page = export_html(&app);
        assert!(!page.contains("<script>") && !page.contains("<img") && !page.contains("</pre><b>") && !page.contains("s<1>"), "{page}");
        assert!(page.contains("&lt;script&gt;") && page.contains("a &amp; b &quot;q&quot;"));
    }

    #[test]
    fn the_shade_moves_away_from_the_background() {
        assert_eq!(shade(Some((0, 0, 0)), true), Color::Rgb(26, 26, 26));
        assert_eq!(shade(Some((255, 255, 255)), true), Color::Rgb(237, 237, 237));
        assert_eq!(shade(Some((0, 0, 0)), false), Color::Indexed(234));
        assert_eq!(shade(Some((255, 255, 255)), false), Color::Indexed(254));
        assert_eq!(shade(None, true), Color::Indexed(236));
    }
}
