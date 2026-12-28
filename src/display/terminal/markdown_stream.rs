//! Render complete prose lines and fenced blocks so Markdown split across provider
//! chunks receives the same treatment as a completed assistant message.
use super::{format_markdown, sanitize_terminal_text};

#[derive(Debug, Default)]
pub struct AssistantMarkdownStream {
    pending_line: String,
    block: String,
    fence: Option<(char, usize)>,
    table: String,
    table_candidate: Option<String>,
}

pub(super) struct MarkdownBlock {
    pub source: String,
    literal: bool,
    trim_final_newline: bool,
}

impl MarkdownBlock {
    pub fn render(&self) -> String {
        if self.literal {
            return self.source.clone();
        }
        let mut rendered = format_markdown(&self.source);
        if self.trim_final_newline && rendered.ends_with('\n') {
            rendered.pop();
        }
        rendered
    }
}

fn formatted(source: String) -> MarkdownBlock {
    MarkdownBlock {
        source,
        literal: false,
        trim_final_newline: false,
    }
}

impl AssistantMarkdownStream {
    pub fn push(&mut self, text: &str) -> String {
        self.push_blocks(text)
            .iter()
            .map(MarkdownBlock::render)
            .collect()
    }

    pub(super) fn push_blocks(&mut self, text: &str) -> Vec<MarkdownBlock> {
        let mut out = Vec::new();
        for character in sanitize_terminal_text(text).chars() {
            self.pending_line.push(character);
            if character != '\n' {
                continue;
            }
            let line = std::mem::take(&mut self.pending_line);
            if let Some((marker, length)) = self.fence {
                self.block.push_str(&line);
                if closes_fence(&line, marker, length) {
                    out.push(formatted(std::mem::take(&mut self.block)));
                    self.fence = None;
                }
            } else if let Some(fence) = opening_fence(&line) {
                self.flush_table(&mut out);
                self.fence = Some(fence);
                self.block = line;
            } else if !self.table.is_empty() {
                if is_table_row(&line) {
                    self.table.push_str(&line);
                } else {
                    self.flush_table(&mut out);
                    self.push_prose_line(line, &mut out);
                }
            } else if let Some(candidate) = self.table_candidate.take() {
                if is_table_separator(&line) {
                    self.table = candidate;
                    self.table.push_str(&line);
                } else {
                    out.push(formatted(candidate));
                    self.push_prose_line(line, &mut out);
                }
            } else {
                self.push_prose_line(line, &mut out);
            }
        }
        out
    }

    fn push_prose_line(&mut self, line: String, out: &mut Vec<MarkdownBlock>) {
        if fence_parts(&line).is_some_and(|(_, length, _)| length >= 3) {
            out.push(MarkdownBlock {
                source: line,
                literal: true,
                trim_final_newline: false,
            });
        } else if is_table_row(&line) {
            self.table_candidate = Some(line);
        } else {
            out.push(formatted(line));
        }
    }

    fn flush_table(&mut self, out: &mut Vec<MarkdownBlock>) {
        if !self.table.is_empty() {
            out.push(formatted(std::mem::take(&mut self.table)));
        }
        if let Some(candidate) = self.table_candidate.take() {
            out.push(formatted(candidate));
        }
    }

    /// Flush incomplete blocks on message completion, cancellation, or error.
    pub fn finish(&mut self) -> String {
        self.finish_blocks()
            .iter()
            .map(MarkdownBlock::render)
            .collect()
    }

    pub(super) fn finish_blocks(&mut self) -> Vec<MarkdownBlock> {
        let mut state = std::mem::take(self);
        let final_table_row = !state.table.is_empty() && is_table_row(&state.pending_line);
        if final_table_row {
            state.table.push_str(&state.pending_line);
            state.pending_line.clear();
        }
        let mut out = Vec::new();
        state.flush_table(&mut out);
        if final_table_row && let Some(block) = out.last_mut() {
            block.trim_final_newline = true;
        }
        if state.fence.is_some() || opening_fence(&state.pending_line).is_some() {
            state.block.push_str(&state.pending_line);
            out.push(formatted(state.block));
        } else if !state.pending_line.is_empty() {
            let mut block = formatted(state.pending_line);
            block.trim_final_newline = true;
            out.push(block);
        }
        out
    }
}

/// Markdown image spans from the parser, so code, escaping and paths with
/// spaces have the same meaning in streaming replies and session replay.
pub(super) fn markdown_images(source: &str) -> Vec<(std::ops::Range<usize>, String, String)> {
    use pulldown_cmark::{Event, Parser, Tag, TagEnd};
    if !source.contains("![") {
        return Vec::new();
    }
    let mut images = Vec::new();
    let mut current: Option<(std::ops::Range<usize>, String, String)> = None;
    let mut depth = 0;
    for (event, span) in Parser::new(source).into_offset_iter() {
        match event {
            Event::Start(Tag::Image { dest_url, .. }) => {
                if depth == 0 {
                    current = Some((span, String::new(), dest_url.into_string()));
                }
                depth += 1;
            }
            Event::End(TagEnd::Image) => {
                depth -= 1;
                if depth == 0
                    && let Some(image) = current.take()
                {
                    images.push(image);
                }
            }
            Event::Text(text) | Event::Code(text) => {
                if let Some((_, alt, _)) = current.as_mut() {
                    alt.push_str(&text);
                }
            }
            _ => {}
        }
    }
    images
}

fn is_table_row(line: &str) -> bool {
    line.contains('|')
}

fn is_table_separator(line: &str) -> bool {
    if !line.contains('|') {
        return false;
    }
    let trimmed = line.trim().trim_matches('|');
    !trimmed.is_empty()
        && trimmed.split('|').all(|cell| {
            let cell = cell.trim().trim_matches(':');
            cell.len() >= 3 && cell.bytes().all(|byte| byte == b'-')
        })
}

fn fence_parts(line: &str) -> Option<(char, usize, &str)> {
    let trimmed = line.trim_start_matches(' ');
    if line.len() - trimmed.len() > 3 {
        return None;
    }
    let marker = trimmed.chars().next()?;
    if !matches!(marker, '`' | '~') {
        return None;
    }
    let length = trimmed.chars().take_while(|&ch| ch == marker).count();
    Some((marker, length, &trimmed[length..]))
}

fn opening_fence(line: &str) -> Option<(char, usize)> {
    fence_parts(line)
        .filter(|(marker, length, rest)| *length >= 3 && (*marker != '`' || !rest.contains('`')))
        .map(|(marker, length, _)| (marker, length))
}

fn closes_fence(line: &str, marker: char, length: usize) -> bool {
    fence_parts(line).is_some_and(|(closing_marker, closing_length, rest)| {
        closing_marker == marker
            && closing_length >= length
            && rest.trim_matches([' ', '\t', '\n']).is_empty()
    })
}

#[cfg(test)]
mod local_image_tests {
    use super::*;

    #[test]
    fn image_markup_is_parsed_in_stream_order_outside_code() {
        let mut stream = AssistantMarkdownStream::default();
        assert!(stream.push_blocks("Before ![chart](<./a ").is_empty());
        let blocks = stream.push_blocks("b.png>) after\n```md\n![not shown](./code.png)\n```\n");
        let mut images = blocks
            .iter()
            .flat_map(|block| markdown_images(&block.source));
        let (_, alt, path) = images.next().unwrap();
        assert_eq!((alt.as_str(), path.as_str()), ("chart", "./a b.png"));
        assert!(images.next().is_none());
        assert!(markdown_images(r"\![escaped](./x.png) `![code](./x.png)`").is_empty());
    }
}
