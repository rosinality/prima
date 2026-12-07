//! Markdown to styled terminal lines: headings, emphasis, code, lists, quotes, links, rules and tables, word
//! wrapped to the width. Text that is still streaming in renders as it stands (an open code fence runs to the end).

use pulldown_cmark::{Alignment, CodeBlockKind, Event, HeadingLevel, Options, Parser, Tag, TagEnd};
use ratatui::style::{Color, Modifier, Style};
use ratatui::text::{Line, Span};

use super::wrap::{width as text_width, wrap, wrap_spans};

fn dim() -> Style {
    Style::default().fg(Color::DarkGray)
}

fn code_style() -> Style {
    Style::default().fg(Color::Yellow)
}

/// A block that prefixes each of its lines: a list item (its marker on the first line, spaces after) or a quote.
struct Container {
    first: String,
    rest: String,
    style: Style,
    used: bool,
}

struct Table {
    aligns: Vec<Alignment>,
    rows: Vec<Vec<String>>,
    head: usize,
    cell: String,
}

struct Renderer {
    width: usize,
    out: Vec<Line<'static>>,
    runs: Vec<(String, Style)>,
    styles: Vec<Style>,
    containers: Vec<Container>,
    /// For each open list, the next item's number (`None` for bullets).
    lists: Vec<Option<u64>>,
    gap: bool,
    code: Option<String>,
    table: Option<Table>,
    /// Open links: their target and where their text starts in `runs`.
    links: Vec<(String, usize)>,
}

pub fn render(text: &str, width: usize) -> Vec<Line<'static>> {
    let mut r = Renderer {
        width: width.max(8),
        out: Vec::new(),
        runs: Vec::new(),
        styles: Vec::new(),
        containers: Vec::new(),
        lists: Vec::new(),
        gap: false,
        code: None,
        table: None,
        links: Vec::new(),
    };
    let opts = Options::ENABLE_TABLES | Options::ENABLE_STRIKETHROUGH | Options::ENABLE_TASKLISTS;
    for e in Parser::new_ext(text, opts) {
        r.event(e);
    }
    // Close whatever is still open, as text may stop mid-block while streaming.
    if let Some(code) = r.code.take() {
        r.code_block(&code);
    }
    if r.table.is_some() {
        r.end_table();
    }
    r.flush();
    r.out
}

impl Renderer {
    fn style(&self) -> Style {
        self.styles.iter().fold(Style::default(), |a, s| a.patch(*s))
    }

    fn prefix_width(&self) -> usize {
        self.containers.iter().map(|c| text_width(&c.rest)).sum()
    }

    fn avail(&self) -> usize {
        self.width.saturating_sub(self.prefix_width()).max(4)
    }

    /// The prefix for the next line; a list marker is shown on its item's first line only.
    fn prefix(&mut self) -> Vec<Span<'static>> {
        self.containers
            .iter_mut()
            .map(|c| {
                let p = if c.used { c.rest.clone() } else { c.first.clone() };
                c.used = true;
                Span::styled(p, c.style)
            })
            .collect()
    }

    fn emit(&mut self, lines: Vec<Vec<Span<'static>>>) {
        for content in lines {
            let mut spans = self.prefix();
            spans.extend(content);
            self.out.push(Line::from(spans));
        }
    }

    fn flush(&mut self) {
        if self.runs.iter().all(|(t, _)| t.trim().is_empty()) {
            self.runs.clear();
            return;
        }
        let lines = wrap_spans(&std::mem::take(&mut self.runs), self.avail());
        self.emit(lines);
    }

    fn block_start(&mut self) {
        self.flush();
        if self.gap && !self.out.is_empty() {
            let blank: Vec<Span<'static>> =
                self.containers.iter().map(|c| Span::styled(c.rest.trim_end().to_string(), c.style)).collect();
            self.out.push(Line::from(blank));
        }
        self.gap = false;
    }

    fn block_end(&mut self) {
        self.flush();
        self.gap = true;
    }

    fn push_text(&mut self, t: &str, style: Style) {
        if let Some(table) = &mut self.table {
            table.cell.push_str(t);
        } else {
            self.runs.push((t.to_string(), style));
        }
    }

    fn event(&mut self, e: Event) {
        if let Some(code) = &mut self.code {
            match e {
                Event::Text(t) => code.push_str(&t),
                Event::End(TagEnd::CodeBlock) => {
                    let code = self.code.take().unwrap_or_default();
                    self.code_block(&code);
                }
                _ => {}
            }
            return;
        }
        match e {
            Event::Start(tag) => self.start(tag),
            Event::End(tag) => self.end(tag),
            Event::Text(t) => {
                let s = self.style();
                self.push_text(&t, s);
            }
            Event::Code(t) => self.push_text(&t, code_style()),
            Event::Html(t) | Event::InlineHtml(t) => self.push_text(&t, dim()),
            Event::SoftBreak => {
                let s = self.style();
                self.push_text(" ", s);
            }
            Event::HardBreak => self.push_text("\n", Style::default()),
            Event::Rule => {
                self.block_start();
                let line = vec![Span::styled("─".repeat(self.avail()), dim())];
                self.emit(vec![line]);
                self.gap = true;
            }
            Event::TaskListMarker(done) => self.push_text(if done { "[x] " } else { "[ ] " }, dim()),
            Event::FootnoteReference(l) => self.push_text(&format!("[^{l}]"), dim()),
            Event::InlineMath(t) | Event::DisplayMath(t) => self.push_text(&t, code_style()),
        }
    }

    fn start(&mut self, tag: Tag) {
        match tag {
            Tag::Paragraph => self.block_start(),
            Tag::Heading { level, .. } => {
                self.block_start();
                let s = Style::default().add_modifier(Modifier::BOLD);
                self.styles.push(match level {
                    HeadingLevel::H1 => s.fg(Color::Cyan).add_modifier(Modifier::UNDERLINED),
                    HeadingLevel::H2 => s.fg(Color::Cyan),
                    _ => s,
                });
            }
            Tag::BlockQuote(_) => {
                self.block_start();
                self.containers.push(Container { first: "│ ".into(), rest: "│ ".into(), style: dim(), used: false });
            }
            Tag::CodeBlock(kind) => {
                self.block_start();
                if let CodeBlockKind::Fenced(lang) = kind
                    && !lang.is_empty()
                {
                    let label = vec![Span::styled(lang.to_string(), dim().add_modifier(Modifier::ITALIC))];
                    self.emit(vec![label]);
                }
                self.code = Some(String::new());
            }
            Tag::List(start) => {
                self.block_start();
                self.lists.push(start);
            }
            Tag::Item => {
                self.flush();
                self.gap = false;
                let depth = self.lists.len().saturating_sub(1);
                let marker = match self.lists.last_mut() {
                    Some(Some(n)) => {
                        *n += 1;
                        format!("{}. ", *n - 1)
                    }
                    _ => format!("{} ", ["•", "◦", "▪"][depth % 3]),
                };
                let rest = " ".repeat(text_width(&marker));
                self.containers.push(Container { first: marker, rest, style: dim(), used: false });
            }
            Tag::Emphasis => self.styles.push(Style::default().add_modifier(Modifier::ITALIC)),
            Tag::Strong => self.styles.push(Style::default().add_modifier(Modifier::BOLD)),
            Tag::Strikethrough => self.styles.push(Style::default().add_modifier(Modifier::CROSSED_OUT)),
            Tag::Link { dest_url, .. } | Tag::Image { dest_url, .. } => {
                self.styles.push(Style::default().fg(Color::Blue).add_modifier(Modifier::UNDERLINED));
                self.links.push((dest_url.to_string(), self.runs.len()));
            }
            Tag::Table(aligns) => {
                self.block_start();
                self.table = Some(Table { aligns, rows: Vec::new(), head: 0, cell: String::new() });
            }
            Tag::TableHead | Tag::TableRow => {
                if let Some(t) = &mut self.table {
                    t.rows.push(Vec::new());
                }
            }
            Tag::TableCell => {
                if let Some(t) = &mut self.table {
                    t.cell.clear();
                }
            }
            _ => {}
        }
    }

    fn end(&mut self, tag: TagEnd) {
        match tag {
            TagEnd::Paragraph => self.block_end(),
            TagEnd::Heading(_) => {
                self.styles.pop();
                self.block_end();
            }
            TagEnd::BlockQuote(_) => {
                self.flush();
                self.containers.pop();
                self.gap = true;
            }
            TagEnd::List(_) => {
                self.flush();
                self.lists.pop();
                self.gap = true;
            }
            TagEnd::Item => {
                self.flush();
                self.containers.pop();
            }
            TagEnd::Emphasis | TagEnd::Strong | TagEnd::Strikethrough => {
                self.styles.pop();
            }
            TagEnd::Link | TagEnd::Image => {
                self.styles.pop();
                if let Some((url, at)) = self.links.pop() {
                    let text: String = self.runs[at.min(self.runs.len())..].iter().map(|(t, _)| t.as_str()).collect();
                    if !url.is_empty() && text.trim() != url && !url.starts_with('#') {
                        self.push_text(&format!(" ({url})"), dim());
                    }
                }
            }
            TagEnd::TableCell => {
                if let Some(t) = &mut self.table {
                    let cell = std::mem::take(&mut t.cell);
                    if let Some(row) = t.rows.last_mut() {
                        row.push(cell.trim().to_string());
                    }
                }
            }
            TagEnd::TableHead => {
                if let Some(t) = &mut self.table {
                    t.head = t.rows.len();
                }
            }
            TagEnd::Table => {
                self.end_table();
                self.gap = true;
            }
            _ => {}
        }
    }

    fn code_block(&mut self, code: &str) {
        self.containers.push(Container { first: "▏ ".into(), rest: "▏ ".into(), style: dim(), used: false });
        let avail = self.avail();
        for line in code.strip_suffix('\n').unwrap_or(code).split('\n') {
            let lines = wrap_spans(&[(line.to_string(), code_style())], avail);
            self.emit(lines);
        }
        self.containers.pop();
        self.gap = true;
    }

    fn end_table(&mut self) {
        let Some(t) = self.table.take() else { return };
        let cols = t.rows.iter().map(|r| r.len()).max().unwrap_or(0);
        if cols == 0 {
            return;
        }
        let mut widths: Vec<usize> =
            (0..cols).map(|c| t.rows.iter().filter_map(|r| r.get(c)).map(|s| text_width(s)).max().unwrap_or(0).max(1)).collect();
        // Narrow the widest column until the table fits.
        let room = self.avail().saturating_sub(3 * (cols - 1));
        while widths.iter().sum::<usize>() > room {
            let (i, w) = widths.iter().enumerate().max_by_key(|(_, w)| **w).map(|(i, w)| (i, *w)).unwrap();
            if w <= 3 {
                break;
            }
            widths[i] = w - 1;
        }
        let sep = Span::styled(" │ ", dim());
        let mut lines: Vec<Vec<Span<'static>>> = Vec::new();
        for (ri, row) in t.rows.iter().enumerate() {
            let cells: Vec<Vec<String>> =
                (0..cols).map(|c| wrap(row.get(c).map(String::as_str).unwrap_or(""), widths[c])).collect();
            let height = cells.iter().map(Vec::len).max().unwrap_or(1);
            let style = if ri < t.head { Style::default().add_modifier(Modifier::BOLD) } else { Style::default() };
            for k in 0..height {
                let mut spans = Vec::new();
                for c in 0..cols {
                    if c > 0 {
                        spans.push(sep.clone());
                    }
                    let s = cells[c].get(k).map(String::as_str).unwrap_or("");
                    let pad = widths[c].saturating_sub(text_width(s));
                    let (l, r) = match t.aligns.get(c) {
                        Some(Alignment::Right) => (pad, 0),
                        Some(Alignment::Center) => (pad / 2, pad - pad / 2),
                        _ => (0, pad),
                    };
                    spans.push(Span::styled(format!("{}{s}{}", " ".repeat(l), " ".repeat(r)), style));
                }
                lines.push(spans);
            }
            if ri + 1 == t.head {
                let rule: Vec<String> = widths.iter().map(|w| "─".repeat(*w)).collect();
                lines.push(vec![Span::styled(rule.join("─┼─"), dim())]);
            }
        }
        self.emit(lines);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(lines: &[Line]) -> Vec<String> {
        lines.iter().map(|l| l.spans.iter().map(|s| s.content.as_ref()).collect::<String>().trim_end().to_string()).collect()
    }

    fn style_of(lines: &[Line], word: &str) -> Style {
        lines.iter().flat_map(|l| l.spans.iter()).find(|s| s.content.contains(word)).map(|s| s.style).unwrap()
    }

    #[test]
    fn paragraphs_wrap_and_inline_styles_show() {
        let md = "Some **bold** and *italic* and `code` here, wrapped by words.\n\nSecond paragraph.";
        let out = render(md, 24);
        assert_eq!(text(&out), ["Some bold and italic and", "code here, wrapped by", "words.", "", "Second paragraph."]);
        assert!(style_of(&out, "bold").add_modifier.contains(Modifier::BOLD));
        assert!(style_of(&out, "italic").add_modifier.contains(Modifier::ITALIC));
        assert_eq!(style_of(&out, "code").fg, Some(Color::Yellow));
    }

    #[test]
    fn headings_lose_their_hashes() {
        let out = render("# Title\n\ntext\n\n## Sub", 40);
        assert_eq!(text(&out), ["Title", "", "text", "", "Sub"]);
        assert!(style_of(&out, "Title").add_modifier.contains(Modifier::UNDERLINED));
    }

    #[test]
    fn lists_hang_their_wrapped_lines() {
        let out = render("- first item that wraps around\n- second\n  1. one\n  2. two\n\nafter", 20);
        assert_eq!(
            text(&out),
            ["• first item that", "  wraps around", "• second", "  1. one", "  2. two", "", "after"]
        );
    }

    #[test]
    fn code_blocks_keep_their_layout() {
        let out = render("```rust\nfn main() {\n    let x = 1;\n}\n```\nafter", 40);
        assert_eq!(text(&out), ["rust", "▏ fn main() {", "▏     let x = 1;", "▏ }", "", "after"]);
        // Still streaming: an open fence runs to the end.
        assert_eq!(text(&render("```\nopen", 40)), ["▏ open"]);
    }

    #[test]
    fn quotes_links_and_rules() {
        let out = render("> quoted text\n\nsee [docs](https://example.com) and <https://a.b>\n\n---", 60);
        assert_eq!(text(&out), ["│ quoted text", "", "see docs (https://example.com) and https://a.b", "", &"─".repeat(60)]);
    }

    #[test]
    fn tables_align_and_shrink_to_fit() {
        let md = "| name | n |\n|---|--:|\n| alpha | 1 |\n| b | 22 |";
        assert_eq!(text(&render(md, 40)), ["name  │  n", "──────┼───", "alpha │  1", "b     │ 22"]);
        let wide = "| a | b |\n|---|---|\n| one two three four | x |";
        let out = text(&render(wide, 14));
        assert!(out.iter().all(|l| text_width(l) <= 14), "{out:?}");
        assert_eq!(out[2], "one two    │ x");
    }

    #[test]
    fn korean_wraps_at_spaces() {
        assert_eq!(text(&render("안녕하세요 반갑습니다 오늘", 12)), ["안녕하세요", "반갑습니다", "오늘"]);
    }
}
