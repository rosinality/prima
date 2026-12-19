use ratatui::Frame;
use ratatui::layout::{Constraint, Layout, Rect};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};
use ratatui::widgets::{Block, Borders, Clear, Paragraph, Wrap};
use unicode_width::UnicodeWidthChar;

use super::markdown;
use super::wrap::{breaks, wrap};

use super::app::{App, Item};

const SPIN: [&str; 4] = ["⠋", "⠙", "⠸", "⠴"];

fn push(lines: &mut Vec<Line<'static>>, text: &str, width: usize, prefix: &'static str, style: Style) {
    let inner = width.saturating_sub(prefix.chars().count());
    for (i, l) in wrap(text, inner).into_iter().enumerate() {
        let p = if i == 0 { prefix } else { &"      "[..prefix.chars().count().min(6)] };
        lines.push(Line::from(vec![Span::styled(p.to_string(), style), Span::styled(l, style)]));
    }
}

fn tail(text: &str, n: usize) -> (String, usize) {
    let all: Vec<&str> = text.lines().collect();
    let skipped = all.len().saturating_sub(n);
    (all[skipped..].join("\n"), skipped)
}

/// An assistant message as Markdown, indented under the conversation; kept until its text or the width changes.
fn assistant(app: &App, index: usize, text: &str, width: usize) -> Vec<Line<'static>> {
    let key = (width, text.len());
    if let Some((k, lines)) = app.rendered.borrow().get(&index)
        && *k == key
    {
        return lines.clone();
    }
    let lines: Vec<Line<'static>> = markdown::render(text.trim_start_matches('\n'), width.saturating_sub(2))
        .into_iter()
        .map(|l| {
            let mut spans = vec![Span::raw("  ")];
            spans.extend(l.spans);
            Line::from(spans)
        })
        .collect();
    app.rendered.borrow_mut().insert(index, (key, lines.clone()));
    lines
}

/// The conversation's lines, and for each the tool call it belongs to (where a click toggles its output).
/// The conversation's lines, the tool call each belongs to, and the line where each of the person's messages
/// starts.
pub fn conversation(app: &App, width: usize) -> (Vec<Line<'static>>, Vec<Option<usize>>, Vec<usize>) {
    match &app.peek {
        // A subagent's own conversation, keyed apart from this one's (renders cached, outputs opened).
        Some(p) => conversation_of(app, &p.items, PEEK_KEYS, width),
        None => conversation_of(app, &app.items, 0, width),
    }
}

/// Where a subagent's items are keyed, so that they never meet this conversation's.
pub const PEEK_KEYS: usize = 1 << 40;

fn conversation_of(app: &App, items: &[Item], base: usize, width: usize) -> (Vec<Line<'static>>, Vec<Option<usize>>, Vec<usize>) {
    app.image_anchors.borrow_mut().clear();
    let mut lines: Vec<Line<'static>> = Vec::new();
    let mut owners: Vec<Option<usize>> = Vec::new();
    let mut starts: Vec<usize> = Vec::new();
    let dim = Style::default().fg(Color::DarkGray);
    for (index, item) in items.iter().enumerate() {
        let index = base + index;
        let owner = matches!(item, Item::Tool { .. } | Item::Changes { .. }).then_some(index);
        match item {
            Item::User(t) => {
                lines.push(Line::default());
                starts.push(lines.len());
                // A band in a shade just off the terminal's background, across the whole width.
                let band = Style::default().bg(app.user_bg);
                for (i, l) in wrap(t, width.saturating_sub(3)).into_iter().enumerate() {
                    let pad = width.saturating_sub(2 + super::wrap::width(&l));
                    lines.push(Line::from(vec![
                        Span::styled(if i == 0 { PROMPT } else { "  " }, band.fg(Color::DarkGray)),
                        Span::styled(l, band),
                        Span::styled(" ".repeat(pad), band),
                    ]));
                }
            }
            Item::Assistant(t) => lines.extend(assistant(app, index, t, width)),
            Item::Thinking(t) if app.show_thinking => {
                let (t, _) = tail(t.trim(), 6);
                push(&mut lines, &t, width, "  ∴ ", dim.add_modifier(Modifier::ITALIC));
            }
            Item::Thinking(_) => {}
            Item::Tool { id, command, escalate, how, ran, result, ok } => {
                let yours = id.starts_with("shell-");
                let (badge, color) = match (ran, escalate) {
                    _ if yours => ("your shell", Color::Magenta),
                    (Some(false), _) => ("refused", Color::Red),
                    (_, true) => ("outside sandbox", Color::Yellow),
                    _ => ("sandbox", Color::Green),
                };
                lines.push(Line::from(vec![
                    Span::styled("  ● bash ", Style::default().fg(color).add_modifier(Modifier::BOLD)),
                    Span::styled(format!("[{badge}]"), Style::default().fg(color)),
                    Span::styled(
                        match how.as_deref() {
                            Some(h) if h != "sandboxed" && !yours => format!(" {h}"),
                            _ => String::new(),
                        },
                        dim,
                    ),
                ]));
                let (cmd, more) = {
                    let all: Vec<&str> = command.lines().collect();
                    (all.iter().take(6).copied().collect::<Vec<_>>().join("\n"), all.len().saturating_sub(6))
                };
                push(&mut lines, &cmd, width, "    $ ", Style::default().fg(Color::Gray));
                if more > 0 {
                    lines.push(Line::styled(format!("      … {more} more lines"), dim));
                }
                match result {
                    Some(r) if !r.trim().is_empty() => {
                        // The last line is the harness's "[exit 0, 1.2s]"; the output above it is folded away
                        // until clicked.
                        let (body, status) = match r.trim_end().rsplit_once('\n') {
                            Some((b, s)) if s.starts_with('[') => (b, s),
                            None if r.starts_with('[') => ("", r.trim_end()),
                            _ => (r.trim_end(), ""),
                        };
                        let n = if body.is_empty() { 0 } else { body.lines().count() };
                        let style = if *ok { dim } else { Style::default().fg(Color::Red) };
                        let open = app.expanded.contains(&index);
                        if n == 0 {
                            lines.push(Line::styled(format!("    {status}"), style));
                        } else if !open {
                            let what = if n == 1 { "1 line".to_string() } else { format!("{n} lines") };
                            lines.push(Line::from(vec![
                                Span::styled(format!("    ▸ {what} of output "), dim),
                                Span::styled(status.to_string(), style),
                            ]));
                        } else {
                            lines.push(Line::styled("    ▾ output", dim));
                            push(&mut lines, body, width, "    ", style);
                            if !status.is_empty() {
                                lines.push(Line::styled(format!("    {status}"), style));
                            }
                        }
                    }
                    Some(_) => {}
                    None if *ran != Some(false) => {
                        // What it writes, as it writes it: the last few lines.
                        if let Some(live) = app.live.get(id) {
                            for l in live.tail() {
                                let l: String = l.chars().take(width.saturating_sub(6)).collect();
                                lines.push(Line::styled(format!("    │ {l}"), dim));
                            }
                        }
                        lines.push(Line::styled(format!("    {} running", SPIN[app.spinner % 4]), dim));
                    }
                    None => {}
                }
            }
            Item::Notice(n) => push(&mut lines, n, width, "  · ", dim),
            Item::Error(e) => push(&mut lines, e, width, "  ! ", Style::default().fg(Color::Red)),
            Item::Image { label, cols, rows, pixels, .. } => {
                if app.graphics.is_some() && (*cols as usize) + 4 <= width {
                    // Room for it: blank rows the terminal draws the image over, then its name.
                    app.image_anchors.borrow_mut().push((lines.len(), index));
                    for _ in 0..*rows {
                        lines.push(Line::default());
                    }
                    lines.push(Line::styled(format!("    {label}"), dim));
                } else {
                    lines.push(Line::styled(format!("  ▣ {label} ({}×{})", pixels.0, pixels.1), dim));
                }
            }
            Item::Changes { files, patch } => {
                let names: Vec<String> = files.iter().take(4).map(|(op, p)| match op.as_str() {
                    "add" => format!("+{p}"),
                    "delete" => format!("-{p}"),
                    _ => p.clone(),
                }).collect();
                let more = files.len().saturating_sub(4);
                let open = app.expanded.contains(&index);
                let head = format!(
                    "  {} {} changed: {}{}",
                    if open { "▾" } else { "▸" },
                    if files.len() == 1 { "1 file".to_string() } else { format!("{} files", files.len()) },
                    names.join(", "),
                    if more > 0 { format!(" and {more} more") } else { String::new() }
                );
                push(&mut lines, &head, width, "", Style::default().fg(Color::Cyan));
                if open {
                    for l in patch.lines() {
                        let style = if l.starts_with('+') && !l.starts_with("+++") {
                            Style::default().fg(Color::Green)
                        } else if l.starts_with('-') && !l.starts_with("---") {
                            Style::default().fg(Color::Red)
                        } else {
                            dim
                        };
                        push(&mut lines, l, width, "    ", style);
                    }
                }
            }
            Item::Diff(d) => {
                for l in d.lines() {
                    let style = if l.starts_with("+++") || l.starts_with("---") || l.starts_with("diff --git") {
                        Style::default().add_modifier(Modifier::BOLD)
                    } else if l.starts_with('+') {
                        Style::default().fg(Color::Green)
                    } else if l.starts_with('-') {
                        Style::default().fg(Color::Red)
                    } else if l.starts_with("@@") {
                        Style::default().fg(Color::Cyan)
                    } else {
                        dim
                    };
                    push(&mut lines, l, width, "  ", style);
                }
            }
        }
        owners.resize(lines.len(), owner);
    }
    (lines, owners, starts)
}

const PROMPT: &str = "❯ ";

pub fn draw(f: &mut Frame, app: &mut App) {
    let area = f.area();
    // The input: a prompt between two rules, growing with its text up to 8 rows.
    let text_width = area.width.saturating_sub(super::wrap::width(PROMPT) as u16).max(4) as usize;
    let input_chars: Vec<char> = app.input.chars().collect();
    let ranges = breaks(&app.input, text_width);
    let input_rows = ranges.len().clamp(1, 8);
    // The subagents, below the input: one row each for those awake, at most four (and a count of the rest).
    // Asleep and stopped ones leave the panel; /agents lists them, and a message wakes them.
    let awake: Vec<&prima_core::subagents::Info> = app.subagents.iter().filter(|a| a.state != "asleep" && a.state != "stopped").collect();
    let shown_agents = if awake.is_empty() { 0 } else { awake.len().min(4) + usize::from(app.subagents.len() > awake.len().min(4)) };
    // The model's question, above the input that answers it.
    let question_rows = app.question.as_ref().map(|q| wrap(&q.text, area.width.saturating_sub(4) as usize).len().min(6) as u16 + 2).unwrap_or(0);
    let [body, question, input, agents, status] = Layout::vertical([
        Constraint::Min(3),
        Constraint::Length(question_rows),
        Constraint::Length(input_rows as u16 + 2),
        Constraint::Length(shown_agents as u16),
        Constraint::Length(1),
    ])
    .areas(area);
    if let Some(q) = &app.question {
        let block = Block::default()
            .borders(Borders::ALL)
            .border_style(Style::default().fg(Color::Cyan))
            .title(" the agent asks ")
            .title_bottom(" type your answer · Enter sends · Esc declines ");
        f.render_widget(Paragraph::new(q.text.clone()).wrap(Wrap { trim: false }).block(block), question);
    }
    if shown_agents > 0 {
        let mut rows: Vec<Line> = awake
            .iter()
            .take(4)
            .map(|a| {
                let (mark, color) = match a.state.as_str() {
                    "working" | "starting" => (SPIN[app.spinner % 4], Color::Cyan),
                    "paused" => ("‖", Color::Yellow),
                    "idle" => ("✓", Color::Green),
                    "asleep" => ("z", Color::DarkGray),
                    s if s.starts_with("failed") => ("✗", Color::Red),
                    _ => ("·", Color::DarkGray),
                };
                let who = a.agent.as_deref().map(|n| format!(" {n}")).unwrap_or_default();
                let task: String = a.task.chars().take(40).collect();
                Line::from(vec![
                    Span::styled(format!(" {mark} {}{who} ", a.id), Style::default().fg(color).add_modifier(Modifier::BOLD)),
                    Span::raw(format!("{task} ")),
                    Span::styled(format!("· {} · ${:.2} · {}", a.state, a.cost_usd, a.activity), Style::default().fg(Color::DarkGray)),
                ])
            })
            .collect();
        let rest = app.subagents.len() - awake.len().min(4);
        if rest > 0 {
            rows.push(Line::styled(format!("   … {rest} more (/agents)"), Style::default().fg(Color::DarkGray)));
        }
        f.render_widget(Paragraph::new(rows), agents);
    }

    // A subagent on view: its own conversation, under a line saying whose it is.
    let body = match &app.peek {
        Some(p) => {
            let [head, rest] = Layout::vertical([Constraint::Length(1), Constraint::Min(1)]).areas(body);
            f.render_widget(
                Paragraph::new(Line::styled(
                    format!(" subagent {}: its own conversation (read-only) · Esc goes back ", p.id),
                    Style::default().fg(Color::Black).bg(Color::Cyan),
                )),
                head,
            );
            rest
        }
        None => body,
    };
    let (mut lines, owners, starts) = conversation(app, body.width as usize);
    let height = body.height as usize;
    // Hold a scrolled-up view in place while output arrives below it.
    if app.scroll > 0 && lines.len() > app.drawn_lines {
        app.scroll += lines.len() - app.drawn_lines;
    }
    app.drawn_lines = lines.len();
    app.view_height = height;
    // Alt-↑/↓: put the previous (or next) of the person's messages at the top of the view.
    if app.jump != 0 {
        let top = lines.len().saturating_sub(height + app.scroll);
        let target = if app.jump < 0 { starts.iter().rev().find(|&&l| l < top) } else { starts.iter().find(|&&l| l > top) };
        if let Some(&l) = target {
            app.scroll = lines.len().saturating_sub(l + height);
        } else if app.jump > 0 {
            app.scroll = 0;
        }
        app.jump = 0;
    }
    // Ctrl-F: the matching lines, newest first; the current one is brought into view and marked.
    if let Some(f) = app.find.as_mut().filter(|f| !f.query.is_empty()) {
        let q = f.query.to_lowercase();
        let hits: Vec<usize> = (0..lines.len())
            .rev()
            .filter(|&i| lines[i].spans.iter().map(|s| s.content.as_ref()).collect::<String>().to_lowercase().contains(&q))
            .collect();
        f.hits = hits.len();
        f.current = f.current.min(hits.len().saturating_sub(1));
        for &i in &hits {
            for sp in lines[i].spans.iter_mut() {
                sp.style = sp.style.bg(Color::Indexed(58));
            }
        }
        if let Some(&i) = hits.get(f.current) {
            for sp in lines[i].spans.iter_mut() {
                sp.style = sp.style.add_modifier(Modifier::REVERSED);
            }
            let top = lines.len().saturating_sub(height + app.scroll);
            if i < top || i >= top + height {
                app.scroll = lines.len().saturating_sub(i + height / 2 + 1);
            }
        }
    }
    app.scroll = app.scroll.min(lines.len().saturating_sub(height));
    let start = lines.len().saturating_sub(height + app.scroll);
    app.body_top = body.y;
    // The images wholly in view, where the terminal is to draw them (one cut by the edge is left as its name).
    let items: &[Item] = match &app.peek {
        Some(p) => &p.items,
        None => &app.items,
    };
    let base = if app.peek.is_some() { PEEK_KEYS } else { 0 };
    let placements: Vec<(u32, u16, u16, u16, u16)> = app
        .image_anchors
        .borrow()
        .iter()
        .filter_map(|&(line, index)| match items.get(index - base) {
            Some(Item::Image { id, cols, rows, .. }) if line >= start && line + *rows as usize <= start + height => {
                Some((*id, body.x + 4, body.y + (line - start) as u16, *cols, *rows))
            }
            _ => None,
        })
        .collect();
    app.placements = placements;
    app.row_owner = owners.into_iter().skip(start).take(height).collect();
    let visible: Vec<Line> = lines.into_iter().skip(start).take(height).collect();
    f.render_widget(Paragraph::new(visible), body);

    let rule = Block::default().borders(Borders::TOP | Borders::BOTTOM).border_style(Style::default().fg(Color::DarkGray));
    let inner = rule.inner(input);
    f.render_widget(rule, input);
    // Keep the cursor's row in view when the text is taller than the box.
    let cursor_row = ranges.iter().rposition(|r| r.start <= app.cursor).unwrap_or(0);
    let first = cursor_row.saturating_sub(input_rows - 1);
    let shown: Vec<Line> = ranges
        .iter()
        .enumerate()
        .skip(first)
        .take(input_rows)
        .map(|(i, r)| {
            let p = if i == 0 { PROMPT } else { "  " };
            let row: String = input_chars[r.clone()].iter().collect();
            Line::from(vec![Span::styled(p, Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD)), Span::raw(row)])
        })
        .collect();
    f.render_widget(Paragraph::new(shown), inner);
    // `/login`: the key is never drawn, only how many characters it has.
    if let Some((provider, key)) = &app.secret {
        let line = Line::from(vec![
            Span::styled(format!("{provider} API key (hidden, Enter saves, Esc cancels): "), Style::default().fg(Color::Yellow)),
            Span::raw("•".repeat(key.chars().count().min(40))),
        ]);
        f.render_widget(Clear, inner);
        f.render_widget(Paragraph::new(line), inner);
    }
    // Messages waiting for the model's next step, just above the input.
    let queued: Vec<String> = app.queued.lock().unwrap().iter().map(|q| q.text.clone()).collect();
    if !queued.is_empty() {
        let n = (queued.len() as u16).min(body.height.saturating_sub(1).max(1));
        let r = Rect { x: body.x, y: body.y + body.height - n, width: body.width, height: n };
        let w = body.width.saturating_sub(24) as usize;
        let rows: Vec<Line> = queued
            .iter()
            .skip(queued.len() - n as usize)
            .enumerate()
            .map(|(i, q)| {
                let first: String = q.lines().next().unwrap_or_default().chars().take(w).collect();
                let hint = if i + 1 == n as usize { "  (↑ takes it back)" } else { "" };
                Line::from(vec![
                    Span::styled("  queued ", Style::default().fg(Color::Yellow)),
                    Span::raw(first),
                    Span::styled(hint, Style::default().fg(Color::DarkGray)),
                ])
            })
            .collect();
        f.render_widget(Clear, r);
        f.render_widget(Paragraph::new(rows), r);
    }
    // Completions for a command being typed, in a list just above the input.
    let list = app.suggestions();
    if !list.is_empty() && app.approval.is_none() {
        let n = list.len().min(body.height as usize);
        let first = app.selected.min(list.len() - 1).saturating_sub(n - 1);
        let label_w = list.iter().map(|s| s.label.chars().count()).max().unwrap_or(0);
        let r = Rect { x: body.x, y: body.y + body.height - n as u16, width: body.width, height: n as u16 };
        let rows: Vec<Line> = list
            .iter()
            .enumerate()
            .skip(first)
            .take(n)
            .map(|(i, s)| {
                let on = i == app.selected.min(list.len() - 1);
                let style = if on { Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD) } else { Style::default() };
                Line::from(vec![
                    Span::styled(format!("{} {:label_w$}  ", if on { "›" } else { " " }, s.label), style),
                    Span::styled(s.help.clone(), Style::default().fg(Color::DarkGray)),
                ])
            })
            .collect();
        f.render_widget(Clear, r);
        f.render_widget(Paragraph::new(rows), r);
    }
    if app.approval.is_none() {
        let start = ranges.get(cursor_row).map(|r| r.start).unwrap_or(0);
        let col: usize = input_chars[start..app.cursor.min(input_chars.len())].iter().map(|c| c.width().unwrap_or(0)).sum();
        let x = (inner.x as usize + 2 + col).min((inner.x + inner.width).saturating_sub(1) as usize) as u16;
        f.set_cursor_position((x, inner.y + (cursor_row - first) as u16));
    }

    let mode_style = match app.mode {
        prima_core::config::Mode::Yolo => Style::default().fg(Color::Black).bg(Color::Red),
        prima_core::config::Mode::Ask => Style::default().fg(Color::Black).bg(Color::Yellow),
        prima_core::config::Mode::Auto => Style::default().fg(Color::Black).bg(Color::Green),
    };
    let mut spans = vec![Span::styled(format!(" {} ", app.mode), mode_style)];
    if app.busy {
        spans.push(Span::styled(format!(" {} working", SPIN[app.spinner % 4]), Style::default().fg(Color::Cyan)));
        if app.command_running() {
            spans.push(Span::styled(" · ^X stops the command, Esc the turn", Style::default().fg(Color::DarkGray)));
        }
    }
    if app.scroll > 0 {
        spans.push(Span::styled(format!(" ↓ {} lines below", app.scroll), Style::default().fg(Color::Yellow)));
    }
    if let Some(fd) = &app.find {
        let at = if fd.hits == 0 { "no match".to_string() } else { format!("{}/{}", fd.current + 1, fd.hits) };
        let how = if fd.typing { "Enter to look" } else { "Enter/n older, N newer, Esc closes" };
        spans.push(Span::styled(format!(" find: {}▏ {at} · {how} ", fd.query), Style::default().fg(Color::Black).bg(Color::Yellow)));
    }
    if app.vim && app.normal {
        spans.push(Span::styled(" NORMAL ", Style::default().fg(Color::Black).bg(Color::Blue)));
    }
    spans.extend([
        Span::styled(format!(" {} ", app.model), Style::default().fg(Color::Gray)),
    ]);
    // How full the context is: a gauge, yellow past 70%, red past 90%.
    if let Some((used, Some(size))) = app.usage.filter(|u| u.1.is_some_and(|s| s > 0)) {
        let pct = (used as f64 / size as f64 * 100.0).min(100.0);
        let filled = ((pct / 100.0) * 8.0).round() as usize;
        let color = if pct >= 90.0 { Color::Red } else if pct >= 70.0 { Color::Yellow } else { Color::DarkGray };
        spans.push(Span::styled(format!("{}{} {pct:.0}% ", "▰".repeat(filled), "▱".repeat(8 - filled)), Style::default().fg(color)));
    }
    spans.extend([
        Span::styled(app.meter.clone(), Style::default().fg(Color::DarkGray)),
        Span::styled(format!("  {}", app.session), Style::default().fg(Color::DarkGray)),
    ]);
    f.render_widget(Paragraph::new(Line::from(spans)), status);

    if let Some(p) = &app.picker {
        use super::app::PickKind;
        let title = match (p.kind, p.all) {
            (PickKind::Sessions, true) => " sessions in every folder ",
            (PickKind::Sessions, false) => " sessions in this folder ",
            (PickKind::Models, _) => " models (or /model NAME for another) ",
            (PickKind::Rewind, _) => " rewind to before which message? (conversation and files) ",
            (PickKind::Agents, _) => " subagents ",
            (PickKind::Settings, _) => " settings (~/.prima/config.toml) ",
        };
        let help = match (p.kind, &p.renaming) {
            (_, Some(name)) => format!(" new name: {name}▏ Enter saves · Esc cancels "),
            (PickKind::Sessions, None) => " Enter open · Ctrl-A all folders · Ctrl-R rename · Ctrl-D to the trash · Esc close ".to_string(),
            (PickKind::Models, None) => " Enter switch · Esc close ".to_string(),
            (PickKind::Rewind, None) => " Enter rewinds, and puts the message back in the input · Esc close ".to_string(),
            (PickKind::Agents, None) => " Enter write to it · Ctrl-O see its conversation · Ctrl-P pause or resume · Ctrl-K stop · Esc close ".to_string(),
            (PickKind::Settings, None) => " Enter edits it in the input (/set KEY VALUE) · Esc close ".to_string(),
        };
        let mut rows: Vec<Line> = Vec::new();
        if p.rows.is_empty() {
            rows.push(Line::styled("  none yet", Style::default().fg(Color::DarkGray)));
        }
        let h = body.height.saturating_sub(3) as usize;
        let first = p.selected.saturating_sub(h.saturating_sub(1));
        for (i, r) in p.rows.iter().enumerate().skip(first).take(h.max(1)) {
            let on = i == p.selected;
            let style = match (on, r.enabled) {
                (true, true) => Style::default().fg(Color::Cyan).add_modifier(Modifier::BOLD),
                (true, false) => Style::default().fg(Color::DarkGray).add_modifier(Modifier::BOLD),
                (false, false) => Style::default().fg(Color::DarkGray),
                _ => Style::default(),
            };
            let name: String = r.name.chars().take(body.width.saturating_sub(30) as usize).collect();
            rows.push(Line::from(vec![
                Span::styled(format!("{} {name}", if on { "›" } else { " " }), style),
                Span::styled(format!("  {}", r.detail), Style::default().fg(Color::DarkGray)),
            ]));
        }
        let block = Block::default()
            .borders(Borders::ALL)
            .border_style(Style::default().fg(Color::Cyan))
            .title(title)
            .title_bottom(help);
        f.render_widget(Clear, body);
        f.render_widget(Paragraph::new(rows).block(block), body);
    }

    if let Some(a) = &app.approval {
        let w = area.width.saturating_sub(8).min(100);
        let text = format!("{}\n\n{}\n\n[y] run it outside the sandbox   [n] refuse", a.why, a.command);
        let h = (wrap(&text, w.saturating_sub(4) as usize).len() as u16 + 2).min(area.height.saturating_sub(2));
        let r = Rect { x: area.x + (area.width - w) / 2, y: area.y + (area.height.saturating_sub(h)) / 2, width: w, height: h };
        f.render_widget(Clear, r);
        let block = Block::default()
            .borders(Borders::ALL)
            .border_style(Style::default().fg(Color::Yellow))
            .title(" run outside the sandbox? ");
        f.render_widget(Paragraph::new(text).wrap(Wrap { trim: false }).block(block), r);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use prima_core::agent::Event;
    use prima_core::config::Mode;
    use ratatui::{Terminal, backend::TestBackend};

    #[test]
    fn assistant_text_is_markdown_and_input_wraps_by_words() {
        let mut app = App::new("m", Mode::Auto, "s");
        app.items.push(Item::Assistant("## Plan\n\n- **read** the file".into()));
        app.input = "one two three four five".into();
        app.cursor = app.input.chars().count();
        let mut t = Terminal::new(TestBackend::new(16, 12)).unwrap();
        t.draw(|f| draw(f, &mut app)).unwrap();
        let buf = t.backend().buffer().clone();
        let row = |y: u16| (0..16).map(|x| buf[(x, y)].symbol().to_string()).collect::<String>();
        let screen: Vec<String> = (0..12).map(row).collect();
        assert!(screen.iter().any(|r| r.starts_with("  Plan ")), "{screen:?}");
        assert!(screen.iter().any(|r| r.starts_with("  • read the")), "{screen:?}");
        // 14 columns for text: words move down whole.
        assert!(screen.iter().any(|r| r.starts_with("❯ one two three")), "{screen:?}");
        assert!(screen.iter().any(|r| r.starts_with("  four five")), "{screen:?}");
        assert_eq!(t.get_cursor_position().unwrap().x, 2 + 9);
        // The rendering is cached until the text grows.
        assert_eq!(app.rendered.borrow().len(), 1);
        if let Some(Item::Assistant(s)) = app.items.last_mut() {
            s.push_str(" now");
        }
        t.draw(|f| draw(f, &mut app)).unwrap();
        let screen: String = t.backend().buffer().content().iter().map(|c| c.symbol()).collect();
        assert!(screen.contains("file now"), "{screen}");
    }

    #[test]
    fn renders_a_turn_and_an_approval() {
        let mut app = App::new("claude-opus-5-5", Mode::Auto, "s");
        app.items.push(Item::User("list files".into()));
        app.apply(Event::ToolStart { id: "1".into(), command: "git push".into(), escalate: true });
        app.apply(Event::ToolDecision { id: "1".into(), ran: false, how: "blocked: pushes to main".into() });
        app.apply(Event::Meter("[harness] turn 1 | context 1,000 tokens".into()));
        let (tx, _rx) = tokio::sync::oneshot::channel();
        app.approval = Some(super::super::app::Approval { command: "curl x".into(), why: "ask mode".into(), reply: tx });
        let mut t = Terminal::new(TestBackend::new(80, 20)).unwrap();
        t.draw(|f| draw(f, &mut app)).unwrap();
        let screen: String = t.backend().buffer().content().iter().map(|c| c.symbol()).collect();
        assert!(screen.contains("❯ list files"));
        assert!(screen.contains("[refused]"));
        assert!(screen.contains("run outside the sandbox?"));
        assert!(screen.contains("turn 1 | context 1,000 tokens"));
        assert!(screen.contains(" auto "));
        assert!(!screen.contains("Enter sends"));
    }

    #[test]
    fn a_scrolled_view_holds_while_output_arrives() {
        let mut app = App::new("m", Mode::Auto, "s");
        for i in 0..50 {
            app.items.push(Item::Notice(format!("line {i}")));
        }
        let mut t = Terminal::new(TestBackend::new(40, 12)).unwrap();
        t.draw(|f| draw(f, &mut app)).unwrap();
        app.scroll_by(5);
        t.draw(|f| draw(f, &mut app)).unwrap();
        let cells = |t: &Terminal<TestBackend>| t.backend().buffer().content().iter().map(|c| c.symbol().to_string()).collect::<Vec<_>>();
        let before = cells(&t);
        app.items.push(Item::Notice("new".into()));
        t.draw(|f| draw(f, &mut app)).unwrap();
        let after = cells(&t);
        assert_eq!(app.scroll, 6);
        // The conversation rows (above the input) are unchanged.
        assert_eq!(before[..40 * 7], after[..40 * 7]);
        assert!(after.concat().contains("↓ 6 lines below"));
    }

    fn screen_rows(t: &Terminal<TestBackend>) -> Vec<String> {
        let buf = t.backend().buffer();
        (0..buf.area.height).map(|y| (0..buf.area.width).map(|x| buf[(x, y)].symbol().to_string()).collect()).collect()
    }

    #[test]
    fn user_messages_sit_on_a_band_across_the_width() {
        let mut app = App::new("m", Mode::Auto, "s");
        app.user_bg = Color::Rgb(40, 40, 40);
        app.items.push(Item::User("hello there".into()));
        let mut t = Terminal::new(TestBackend::new(30, 10)).unwrap();
        t.draw(|f| draw(f, &mut app)).unwrap();
        let rows = screen_rows(&t);
        let y = rows.iter().position(|r| r.starts_with("❯ hello there")).unwrap() as u16;
        let buf = t.backend().buffer();
        assert!((0..30).all(|x| buf[(x, y)].bg == Color::Rgb(40, 40, 40)));
        assert_ne!(buf[(2, y)].fg, Color::Cyan);
    }

    #[test]
    fn command_output_is_folded_until_clicked() {
        let mut app = App::new("m", Mode::Auto, "s");
        app.apply(Event::ToolStart { id: "1".into(), command: "ls".into(), escalate: false });
        app.apply(Event::ToolDecision { id: "1".into(), ran: true, how: "sandboxed".into() });
        app.apply(Event::ToolEnd { id: "1".into(), result: "Cargo.toml\nsrc\n[exit 0, 0.1s]".into(), ok: true });
        app.apply(Event::ToolStart { id: "2".into(), command: "true".into(), escalate: false });
        app.apply(Event::ToolEnd { id: "2".into(), result: "[exit 0, 0.0s]".into(), ok: true });
        let mut t = Terminal::new(TestBackend::new(50, 14)).unwrap();
        t.draw(|f| draw(f, &mut app)).unwrap();
        let rows = screen_rows(&t);
        assert!(rows.iter().any(|r| r.contains("▸ 2 lines of output [exit 0, 0.1s]")), "{rows:?}");
        assert!(!rows.iter().any(|r| r.contains("Cargo.toml")));
        // A command with no output shows only its status, with nothing to unfold.
        assert!(rows.iter().any(|r| r.trim() == "[exit 0, 0.0s]"), "{rows:?}");

        let y = rows.iter().position(|r| r.contains("▸ 2 lines")).unwrap() as u16;
        app.click(y);
        t.draw(|f| draw(f, &mut app)).unwrap();
        let rows = screen_rows(&t);
        assert!(rows.iter().any(|r| r.contains("Cargo.toml")) && rows.iter().any(|r| r.contains("▾ output")), "{rows:?}");
        // Clicking the command's own line folds it again; a click elsewhere does nothing.
        let y = rows.iter().position(|r| r.contains("$ ls")).unwrap() as u16;
        app.click(y);
        app.click(13);
        t.draw(|f| draw(f, &mut app)).unwrap();
        assert!(!screen_rows(&t).iter().any(|r| r.contains("Cargo.toml")));
        app.toggle_all();
        assert_eq!(app.expanded.len(), 2);
        app.toggle_all();
        assert!(app.expanded.is_empty());
    }

    #[test]
    fn completions_show_above_the_input() {
        let mut app = App::new("m", Mode::Auto, "s");
        app.input = "/".into();
        app.cursor = 1;
        let mut t = Terminal::new(TestBackend::new(80, 60)).unwrap();
        t.draw(|f| draw(f, &mut app)).unwrap();
        let buf = t.backend().buffer().clone();
        let row = |y: u16| (0..80).map(|x| buf[(x, y)].symbol().to_string()).collect::<String>();
        // The list sits just above the input's top rule, one row a command, in order.
        let rule = (0..60).find(|&y| row(y).starts_with("────")).unwrap();
        let n = super::super::app::COMMANDS.len() as u16;
        assert!(row(rule - n).starts_with("› /help "), "{:?}", row(rule - n));
        assert!(row(rule - n + 1).contains("/mode auto|ask|yolo"), "{:?}", row(rule - n + 1));
        assert!((rule - n..rule).any(|y| row(y).contains("/skills")));
        assert!(row(rule - 1).contains("/quit") && row(rule - 1).contains("leave prima"), "{:?}", row(rule - 1));
    }

    #[test]
    fn multiline_input_has_a_prompt_and_no_side_borders() {
        let mut app = App::new("m", Mode::Auto, "s");
        app.input = "first\nsecond".into();
        app.cursor = app.input.chars().count();
        let mut t = Terminal::new(TestBackend::new(40, 12)).unwrap();
        t.draw(|f| draw(f, &mut app)).unwrap();
        let buf = t.backend().buffer().clone();
        let row = |y: u16| (0..40).map(|x| buf[(x, y)].symbol().to_string()).collect::<String>();
        assert!(row(8).starts_with("❯ first"), "{:?}", row(8));
        assert!(row(9).starts_with("  second"), "{:?}", row(9));
        assert!(row(7).starts_with("────"));
        assert_eq!(t.get_cursor_position().unwrap(), ratatui::layout::Position { x: 8, y: 9 });
    }

    #[test]
    fn queued_messages_show_above_the_input() {
        let mut app = App::new("m", Mode::Auto, "s");
        app.busy = true;
        app.queued.lock().unwrap().push(prima_core::agent::Queued { text: "also fix the docs".into(), person: true, ..Default::default() });
        let mut t = Terminal::new(TestBackend::new(60, 12)).unwrap();
        t.draw(|f| draw(f, &mut app)).unwrap();
        let buf = t.backend().buffer().clone();
        let row = |y: u16| (0..60).map(|x| buf[(x, y)].symbol().to_string()).collect::<String>();
        let rule = (0..12).find(|&y| row(y).starts_with("────")).unwrap();
        assert!(row(rule - 1).contains("queued also fix the docs") && row(rule - 1).contains("takes it back"), "{:?}", row(rule - 1));
    }

    #[test]
    fn find_and_jump_bring_lines_into_view() {
        let mut app = App::new("m", Mode::Auto, "s");
        app.items.push(Item::User("first question".into()));
        app.items.push(Item::Notice("the needle is here".into()));
        for i in 0..60 {
            app.items.push(Item::Notice(format!("line {i}")));
        }
        app.items.push(Item::User("second question".into()));
        let mut t = Terminal::new(TestBackend::new(60, 14)).unwrap();
        let screen = |t: &Terminal<TestBackend>| {
            let buf = t.backend().buffer().clone();
            (0..14).map(|y| (0..60).map(|x| buf[(x, y)].symbol().to_string()).collect::<String>()).collect::<Vec<_>>().join("\n")
        };
        t.draw(|f| draw(f, &mut app)).unwrap();
        assert!(!screen(&t).contains("needle"));
        app.find = Some(super::super::app::Find { query: "NEEDLE".into(), typing: false, ..Default::default() });
        t.draw(|f| draw(f, &mut app)).unwrap();
        assert!(screen(&t).contains("the needle is here") && screen(&t).contains("find: NEEDLE▏ 1/1"), "{}", screen(&t));
        app.find = None;
        app.scroll = 0;
        t.draw(|f| draw(f, &mut app)).unwrap();
        // Alt-↑ from the bottom (where the newest is in view): the one before goes to the top; Alt-↓ back down.
        assert!(screen(&t).contains("second question"));
        app.jump = -1;
        t.draw(|f| draw(f, &mut app)).unwrap();
        assert!(screen(&t).lines().next().unwrap().contains("first question"), "{}", screen(&t));
        app.jump = 1;
        t.draw(|f| draw(f, &mut app)).unwrap();
        // The last message cannot reach the top: the view ends at the bottom.
        assert!(screen(&t).contains("second question") && app.scroll == 0, "{}", screen(&t));
    }

    #[test]
    fn live_output_changes_and_the_context_gauge_are_drawn() {
        let mut app = App::new("m", Mode::Auto, "s");
        app.busy = true;
        app.items.push(Item::Tool { id: "c1".into(), command: "cargo test".into(), escalate: false, how: None, ran: Some(true), result: None, ok: false });
        app.apply(prima_core::agent::Event::Output { id: "c1".into(), data: b"running 3 tests\ntest a ... ok\n".to_vec() });
        app.items.push(Item::Changes { files: vec![("add".into(), "new.rs".into()), ("modify".into(), "lib.rs".into())], patch: "+++ new.rs\n+fn x() {}\n".into() });
        app.apply(prima_core::agent::Event::Usage { used: 75_000, size: Some(100_000), cost_usd: None });
        let mut t = Terminal::new(TestBackend::new(100, 20)).unwrap();
        t.draw(|f| draw(f, &mut app)).unwrap();
        let buf = t.backend().buffer().clone();
        let screen: String = (0..20).map(|y| (0..100).map(|x| buf[(x, y)].symbol().to_string()).collect::<String>() + "\n").collect();
        assert!(screen.contains("│ test a ... ok"), "{screen}");
        assert!(screen.contains("2 files changed: +new.rs, lib.rs"), "{screen}");
        assert!(screen.contains("75%") && screen.contains("^X stops the command"), "{screen}");
    }

    #[test]
    fn a_subagent_on_view_replaces_the_conversation() {
        let mut app = App::new("m", Mode::Auto, "s");
        app.items.push(Item::User("parent's own message".into()));
        app.peek = Some(super::super::app::Peek { id: "a1".into(), session: Some("x".into()), items: vec![Item::Assistant("the child's reply".into())] });
        let mut t = Terminal::new(TestBackend::new(100, 16)).unwrap();
        t.draw(|f| draw(f, &mut app)).unwrap();
        let buf = t.backend().buffer().clone();
        let screen: String = (0..16).map(|y| (0..100).map(|x| buf[(x, y)].symbol().to_string()).collect::<String>() + "\n").collect();
        assert!(screen.contains("subagent a1: its own conversation") && screen.contains("the child's reply"), "{screen}");
        assert!(!screen.contains("parent's own message"));
    }

    #[test]
    fn an_image_is_given_rows_and_a_place_or_named() {
        let mut png = std::io::Cursor::new(Vec::new());
        image::RgbImage::new(200, 100).write_to(&mut png, image::ImageFormat::Png).unwrap();
        let mut app = App::new("m", Mode::Auto, "s");
        app.graphics = Some((10, 20));
        let item = app.image_item("image #1", "image/png", png.get_ref()).unwrap();
        assert!(matches!(&item, Item::Image { cols: 20, rows: 5, pixels: (200, 100), .. }), "{item:?}");
        app.items.push(Item::User("look".into()));
        app.items.push(item);
        let mut t = Terminal::new(TestBackend::new(100, 20)).unwrap();
        t.draw(|f| draw(f, &mut app)).unwrap();
        assert_eq!(app.placements.len(), 1, "in view: placed");
        let (_, x, _, cols, rows) = app.placements[0];
        assert_eq!((x, cols, rows), (4, 20, 5));
        // Without kitty graphics: its name and size.
        app.graphics = None;
        t.draw(|f| draw(f, &mut app)).unwrap();
        let buf = t.backend().buffer().clone();
        let screen: String = (0..20).map(|y| (0..100).map(|x| buf[(x, y)].symbol().to_string()).collect::<String>() + "\n").collect();
        assert!(screen.contains("▣ image #1 (200×100)") && app.placements.is_empty(), "{screen}");
    }

    #[test]
    fn subagents_show_below_the_input() {
        let mut app = App::new("m", Mode::Auto, "s");
        let info = |id: &str, state: &str| prima_core::subagents::Info {
            id: id.into(), agent: Some("reviewer".into()), task: "review the diff".into(), state: state.into(), activity: "$ git diff".into(), cost_usd: 0.12, ..Default::default()
        };
        app.subagents = (1..=6).map(|i| info(&format!("a{i}"), if i == 1 { "working" } else { "idle" })).collect();
        let mut t = Terminal::new(TestBackend::new(100, 16)).unwrap();
        t.draw(|f| draw(f, &mut app)).unwrap();
        let buf = t.backend().buffer().clone();
        let row = |y: u16| (0..100).map(|x| buf[(x, y)].symbol().to_string()).collect::<String>();
        let rules: Vec<u16> = (0..16).filter(|&y| row(y).starts_with("────")).collect();
        let below = rules[1] + 1;
        assert!(row(below).contains("a1 reviewer") && row(below).contains("working · $0.12 · $ git diff"), "{:?}", row(below));
        assert!(row(below + 4).contains("… 2 more (/agents)"), "{:?}", row(below + 4));
        // Asleep ones leave the panel and are only counted; all asleep, the panel goes.
        app.subagents = vec![info("a1", "asleep"), info("a2", "working"), info("a3", "asleep")];
        t.draw(|f| draw(f, &mut app)).unwrap();
        let buf = t.backend().buffer().clone();
        let row = |y: u16| (0..100).map(|x| buf[(x, y)].symbol().to_string()).collect::<String>();
        let rules: Vec<u16> = (0..16).filter(|&y| row(y).starts_with("────")).collect();
        assert!(row(rules[1] + 1).contains("a2 reviewer"), "{:?}", row(rules[1] + 1));
        assert!(row(rules[1] + 2).contains("… 2 more (/agents)"), "{:?}", row(rules[1] + 2));
        app.subagents = vec![info("a1", "asleep")];
        t.draw(|f| draw(f, &mut app)).unwrap();
        let buf = t.backend().buffer().clone();
        let row = |y: u16| (0..100).map(|x| buf[(x, y)].symbol().to_string()).collect::<String>();
        assert!(row(15).contains("auto") && row(14).starts_with("────"));
        // None: nothing drawn, the status line right under the input.
        app.subagents.clear();
        t.draw(|f| draw(f, &mut app)).unwrap();
        let buf = t.backend().buffer().clone();
        let row = |y: u16| (0..100).map(|x| buf[(x, y)].symbol().to_string()).collect::<String>();
        assert!(row(15).contains("auto") && row(14).starts_with("────"));
    }
}
