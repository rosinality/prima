//! Word wrapping by display width. Lines break at spaces; a word wider than the line is the only thing ever cut.
//! Chinese and Japanese characters may break anywhere, as they are written without spaces; Korean is written with
//! spaces between words and breaks only there.

use std::ops::Range;

use ratatui::style::Style;
use ratatui::text::Span;
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

pub fn width(s: &str) -> usize {
    s.width()
}

fn char_width(c: char) -> usize {
    c.width().unwrap_or(0)
}

fn is_hangul(c: char) -> bool {
    matches!(c, '\u{1100}'..='\u{11FF}' | '\u{3130}'..='\u{318F}' | '\u{A960}'..='\u{A97F}' | '\u{AC00}'..='\u{D7AF}' | '\u{D7B0}'..='\u{D7FF}')
}

/// A character that can stand alone at a break: wide (CJK) and not Hangul.
fn breaks_alone(c: char) -> bool {
    char_width(c) >= 2 && !is_hangul(c)
}

/// The lines *text* wraps to in *width* columns, as char ranges. `\n` ends a line and belongs to none. The spaces
/// at a break stay at the end of the line before it, so the ranges of one paragraph are contiguous (a cursor can
/// be placed in them); trim them when drawing.
pub fn breaks(text: &str, width: usize) -> Vec<Range<usize>> {
    let width = width.max(1);
    let chars: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let mut base = 0;
    for raw in chars.split(|&c| c == '\n') {
        let mut start = 0; // of the current line, within `raw`
        let mut col = 0;
        let mut i = 0;
        while i < raw.len() {
            // One token: a run of spaces, a lone breakable wide char, or a word.
            let j = if raw[i].is_whitespace() {
                i + raw[i..].iter().take_while(|c| c.is_whitespace()).count()
            } else if breaks_alone(raw[i]) {
                i + 1
            } else {
                i + raw[i..].iter().take_while(|&&c| !c.is_whitespace() && !breaks_alone(c)).count()
            };
            let w: usize = raw[i..j].iter().map(|&c| char_width(c)).sum();
            if raw[i].is_whitespace() || col + w <= width {
                // Spaces may hang past the edge; they are trimmed when drawn.
                col += w;
            } else {
                if start < i {
                    out.push(base + start..base + i);
                    start = i;
                    col = 0;
                }
                // A word wider than the line is cut where it fills it.
                for (k, &c) in raw.iter().enumerate().take(j).skip(i) {
                    let cw = char_width(c);
                    if col + cw > width && col > 0 {
                        out.push(base + start..base + k);
                        start = k;
                        col = 0;
                    }
                    col += cw;
                }
            }
            i = j;
        }
        out.push(base + start..base + raw.len());
        base += raw.len() + 1;
    }
    out
}

/// *text* wrapped to *width* columns, trailing spaces at each break removed.
pub fn wrap(text: &str, width: usize) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    breaks(text, width).into_iter().map(|r| chars[r].iter().collect::<String>().trim_end().to_string()).collect()
}

/// Styled text wrapped to *width* columns: one span list per line.
pub fn wrap_spans(runs: &[(String, Style)], width: usize) -> Vec<Vec<Span<'static>>> {
    let text: String = runs.iter().map(|(t, _)| t.as_str()).collect();
    let styles: Vec<Style> = runs.iter().flat_map(|(t, s)| t.chars().map(move |_| *s)).collect();
    let chars: Vec<char> = text.chars().collect();
    breaks(&text, width)
        .into_iter()
        .map(|r| {
            let mut end = r.end;
            while end > r.start && chars[end - 1].is_whitespace() {
                end -= 1;
            }
            let mut spans: Vec<Span<'static>> = Vec::new();
            let mut cur = String::new();
            let mut style = None;
            for k in r.start..end {
                if style.is_some_and(|s| s != styles[k]) {
                    spans.push(Span::styled(std::mem::take(&mut cur), style.unwrap()));
                }
                style = Some(styles[k]);
                cur.push(chars[k]);
            }
            if let Some(s) = style {
                spans.push(Span::styled(cur, s));
            }
            spans
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn breaks_between_words() {
        assert_eq!(wrap("the quick brown fox", 10), ["the quick", "brown fox"]);
        assert_eq!(wrap("the quick brown fox", 9), ["the quick", "brown fox"]);
        assert_eq!(wrap("the quick brown fox", 8), ["the", "quick", "brown", "fox"]);
        assert_eq!(wrap("a\n\nb", 10), ["a", "", "b"]);
        assert_eq!(wrap("", 10), [""]);
    }

    #[test]
    fn only_overlong_words_are_cut() {
        assert_eq!(wrap("see abcdefghij now", 4), ["see", "abcd", "efgh", "ij", "now"]);
        assert_eq!(wrap("go abcdefgh", 6), ["go", "abcdef", "gh"]);
    }

    #[test]
    fn leading_indent_is_kept() {
        assert_eq!(wrap("    let x = 1;", 20), ["    let x = 1;"]);
    }

    #[test]
    fn korean_breaks_at_spaces_and_chinese_anywhere() {
        assert_eq!(wrap("안녕하세요 반갑습니다", 12), ["안녕하세요", "반갑습니다"]);
        assert_eq!(wrap("我们今天去公园", 6), ["我们今", "天去公", "园"]);
        // An overlong Korean word is still cut, by width.
        assert_eq!(wrap("한국어입니다", 4), ["한국", "어입", "니다"]);
    }

    #[test]
    fn ranges_are_contiguous_for_a_cursor() {
        let r = breaks("ab cd\nef", 3);
        assert_eq!(r, [0..3, 3..5, 6..8]);
    }

    #[test]
    fn styles_follow_their_text() {
        let bold = Style::default().add_modifier(ratatui::style::Modifier::BOLD);
        let lines = wrap_spans(&[("plain ".into(), Style::default()), ("bold words".into(), bold)], 11);
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0].iter().map(|s| s.content.as_ref()).collect::<String>(), "plain bold");
        assert_eq!(lines[0][1].style, bold);
        assert_eq!(lines[1][0].content, "words");
    }
}
