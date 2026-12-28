use std::collections::HashMap;
use std::io::{self, IsTerminal, Write};
use std::sync::Mutex;

use chrono::Local;
use unicode_segmentation::UnicodeSegmentation;
use unicode_width::UnicodeWidthStr;

mod inline_image;
mod live;
mod markdown_stream;
mod markdown_table;
mod spawn_activity;
pub use live::LiveRenderer;
pub use markdown_stream::AssistantMarkdownStream;
use markdown_stream::{MarkdownBlock, markdown_images};

use crate::agent::{AgentMessage, ImageAttachment, ToolCall, ToolResult, ToolStatus};
use crate::tools::SpawnActivity;

const RESET: &str = "\x1b[0m";
const DIM: &str = "\x1b[2m";
const ITALIC: &str = "\x1b[3m";
const BOLD: &str = "\x1b[1m";
const CYAN: &str = "\x1b[36m";
const GREEN: &str = "\x1b[32m";
const RED: &str = "\x1b[31m";
const DEFAULT_TOOL_WIDTH: usize = 120;
const TOOL_PREVIEW_LINES: usize = 2;
const TOOL_PREVIEW_MAX_CHARS: usize = 240;
const SPINNER_FRAMES: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏"];

#[derive(Clone, Debug)]
struct ActiveToolCall {
    call: ToolCall,
    triggered_at: String,
}

#[derive(Default)]
pub(crate) struct ToolOutputContext<'a> {
    pub number: Option<usize>,
    pub update: Option<ToolOutputUpdate<'a>>,
}

pub(crate) struct ToolOutputUpdate<'a> {
    pub number: usize,
    pub original: &'a ToolResult,
    pub kept: Option<&'a str>,
    pub model: &'a str,
}

#[derive(Debug, Default)]
struct AssistantReply {
    markdown: AssistantMarkdownStream,
    started: bool,
    pending_breaks: usize,
}

impl AssistantReply {
    #[cfg(test)]
    fn push(&mut self, text: &str) -> String {
        let rendered = self.markdown.push(text);
        self.separate(rendered)
    }

    #[cfg(test)]
    fn finish(&mut self) -> String {
        let rendered = self.markdown.finish();
        let mut output = self.separate(rendered);
        self.finish_line(&mut output);
        output
    }

    fn finish_line(&mut self, output: &mut String) {
        if !output.is_empty() && !output.ends_with('\n') {
            output.push('\n');
        }
        self.started = false;
        self.pending_breaks = 0;
    }

    fn separate(&mut self, rendered: String) -> String {
        let text = if self.started {
            rendered.as_str()
        } else {
            if rendered.trim().is_empty() {
                return String::new();
            }
            self.started = true;
            self.pending_breaks = 1;
            rendered.trim_start_matches('\n')
        };
        // Emit the line ending now, but defer extra paragraph breaks until
        // there's another paragraph. They must not pad the footer.
        let body = text.trim_end_matches('\n');
        let breaks = text.len() - body.len();
        if body.is_empty() {
            self.pending_breaks += breaks;
            return String::new();
        }
        let mut output = "\n".repeat(self.pending_breaks);
        output.push_str(body);
        if breaks > 0 {
            output.push('\n');
        }
        self.pending_breaks = breaks.saturating_sub(1);
        output
    }
}

#[cfg(test)]
mod assistant_reply_tests {
    use super::AssistantReply;

    #[test]
    fn reply_ends_on_a_fresh_line_without_losing_paragraph_breaks() {
        for ending in ["", "\n", "\n\n"] {
            let mut reply = AssistantReply::default();
            let mut output = reply.push("First\n\n");
            output.push_str(&reply.push("Last"));
            output.push_str(&reply.push(ending));
            output.push_str(&reply.finish());
            assert_eq!(output, "\nFirst\n\nLast\n");
        }
    }

    #[test]
    fn reply_separator_is_deferred_until_visible_output_and_resets_on_finish() {
        let mut reply = AssistantReply::default();
        assert!(reply.push("\n\n").is_empty());
        assert!(reply.finish().is_empty());
        assert!(reply.push("Buffered reply").is_empty());
        assert_eq!(reply.finish(), "\nBuffered reply\n");
        assert_eq!(reply.push("First line\n"), "\nFirst line\n");
        assert_eq!(reply.push("Second line\n"), "Second line\n");
        assert!(reply.finish().is_empty());
    }
}

#[derive(Debug)]
pub struct TerminalDisplay {
    live_enabled: bool,
    inline_images: bool,
    active_calls: Mutex<HashMap<String, ActiveToolCall>>,
    assistant_stream: Mutex<AssistantReply>,
    // Serialize whole rendering transactions, not just individual print! calls.
    renderer: Mutex<Option<LiveRenderer>>,
}

impl Default for TerminalDisplay {
    fn default() -> Self {
        Self::new()
    }
}

impl TerminalDisplay {
    pub fn new() -> Self {
        Self {
            live_enabled: std::env::var("AGENT_NO_LIVE").ok().as_deref() != Some("1"),
            inline_images: inline_image::supported(
                io::stdout().is_terminal(),
                std::env::var("TERM_PROGRAM").ok().as_deref(),
                std::env::var("TERM").ok().as_deref(),
                std::env::var_os("TMUX").is_some() || std::env::var_os("STY").is_some(),
            ),
            active_calls: Mutex::new(HashMap::new()),
            assistant_stream: Mutex::new(AssistantReply::default()),
            renderer: Mutex::new(None),
        }
    }

    pub fn live_enabled(&self) -> bool {
        self.live_enabled
    }

    /// Set the terminal title without interleaving an active render transaction.
    pub fn set_terminal_title(&self, title: &str) {
        if io::stdout().is_terminal()
            && let Ok(_renderer) = self.renderer.lock()
        {
            write_render_transaction(&format!("\x1b]0;{title}\x07"), false);
        }
    }

    pub fn assistant_stream_remainder(streamed: &str, final_content: &str) -> String {
        if final_content.is_empty() || streamed.ends_with(final_content) {
            return String::new();
        }
        if let Some(remainder) = final_content.strip_prefix(streamed) {
            return remainder.to_string();
        }

        let overlap = final_content
            .char_indices()
            .map(|(index, _)| index)
            .chain(std::iter::once(final_content.len()))
            .filter(|&length| length > 0 && length <= streamed.len())
            .rev()
            .find(|&length| streamed.ends_with(&final_content[..length]))
            .unwrap_or_default();
        if overlap > 0 {
            return final_content[overlap..].to_string();
        }

        format!("\n{final_content}")
    }

    pub fn format_standalone_footer(status_line: &str, session_id: &str) -> String {
        if io::stdout().is_terminal()
            && let Ok((width, height)) = crossterm::terminal::size()
        {
            let width = usize::from(width.saturating_sub(1));
            let status = fit_footer_status(&working_input_preview(status_line), width);
            let mut footer = format!("\n{DIM}{status}{RESET}");
            if height > 4
                && let Some(id) = footer_session_line(session_id, width)
            {
                footer.push('\n');
                footer.push_str(&id);
            }
            footer
        } else {
            format!("\n{status_line}")
        }
    }

    fn transaction(&self, update: impl FnOnce(&mut LiveRenderer) -> String) {
        let Ok(mut renderer) = self.renderer.lock() else {
            return;
        };
        let Some(renderer) = renderer.as_mut() else {
            return;
        };
        let mut rendered = Self::resize_if_needed(renderer);
        rendered.push_str(&update(renderer));
        write_render_transaction(&rendered, true);
    }

    fn output(&self, text: &str) {
        if !text.is_empty() {
            self.output_with(text, |renderer| renderer.output(text));
        }
    }

    fn output_with(&self, text: &str, update: impl FnOnce(&mut LiveRenderer) -> String) {
        let Ok(mut renderer) = self.renderer.lock() else {
            return;
        };
        if let Some(renderer) = renderer.as_mut() {
            let mut rendered = Self::resize_if_needed(renderer);
            rendered.push_str(&update(renderer));
            write_render_transaction(&rendered, true);
        } else {
            write_render_transaction(text, false);
        }
    }

    fn resize_if_needed(renderer: &mut LiveRenderer) -> String {
        if let Ok((width, height)) = crossterm::terminal::size()
            && renderer.size() != (width.max(1), height.max(1))
        {
            renderer.resize_at(width, height, terminal_cursor_position())
        } else {
            String::new()
        }
    }

    fn output_reply_image(&self, text: &str, image: &ImageAttachment) -> bool {
        if !self.inline_images {
            return false;
        }
        let mut preview = String::new();
        let (width, height) = inline_image::thumbnail_size(image);
        if !inline_image::encode_thumbnail(image, &mut preview, width, height) {
            return false;
        }
        let Ok(mut renderer) = self.renderer.lock() else {
            return false;
        };
        if let Some(renderer) = renderer.as_mut() {
            let mut rendered = Self::resize_if_needed(renderer);
            rendered.push_str(&renderer.begin_output(text));
            rendered.push_str(&preview);
            write_render_transaction(&rendered, false);
            let cursor = io::stdin()
                .is_terminal()
                .then(terminal_cursor_position)
                .flatten();
            write_render_transaction(&renderer.resume_after_image(cursor), true);
        } else {
            write_render_transaction(&format!("{text}{preview}"), false);
        }
        true
    }

    pub fn render_turn_submitted(&self, status_line: &str, session_id: &str) {
        self.start_live(status_line, session_id, |live, status| {
            let cursor = io::stdin()
                .is_terminal()
                .then(terminal_cursor_position)
                .flatten();
            live.start_at(status, cursor)
        });
    }

    pub(crate) fn start_voice(&self, status_line: &str, session_id: &str) {
        self.start_live(status_line, session_id, LiveRenderer::start_voice);
    }

    pub(crate) fn render_plain_text(&self, text: &str) {
        self.output(&sanitize_terminal_text(text));
    }

    fn start_live(
        &self,
        status_line: &str,
        session_id: &str,
        start: fn(&mut LiveRenderer, &str) -> String,
    ) {
        if self.live_enabled
            && io::stdout().is_terminal()
            && let Ok((width, height)) = crossterm::terminal::size()
            && let Ok(mut renderer) = self.renderer.lock()
        {
            let mut live = LiveRenderer::new(width, height).with_session_id(session_id);
            write_render_transaction(&start(&mut live, status_line), true);
            *renderer = Some(live);
        }
    }

    pub fn update_working_footer(&self, status_line: &str) {
        self.transaction(|renderer| renderer.status(status_line));
    }

    pub fn update_working_input(&self, input: &str, cursor: usize, mode: &str) {
        self.transaction(|renderer| {
            renderer.input(input, cursor, mode, &working_directory_prompt())
        });
    }

    pub fn update_spinner(&self, frame_index: usize) {
        self.transaction(|renderer| renderer.spinner(frame_index));
    }

    pub fn finish_turn(&self) {
        self.finish_assistant_stream();
        let Ok(mut calls) = self.active_calls.lock() else {
            return;
        };
        calls.clear();
        let Ok(mut renderer) = self.renderer.lock() else {
            return;
        };
        if let Some(mut live) = renderer.take() {
            let mut rendered = String::new();
            if let Ok((width, height)) = crossterm::terminal::size()
                && live.size() != (width.max(1), height.max(1))
            {
                rendered.push_str(&live.resize_at(width, height, terminal_cursor_position()));
            }
            rendered.push_str(&live.finish());
            write_render_transaction(&rendered, true);
        }
    }

    pub fn render_assistant_delta(&self, text: &str) {
        if let Ok(mut stream) = self.assistant_stream.lock() {
            let blocks = stream.markdown.push_blocks(text);
            self.render_assistant_blocks(&mut stream, blocks, false);
        }
    }

    pub fn finish_assistant_stream(&self) {
        if let Ok(mut stream) = self.assistant_stream.lock() {
            let blocks = stream.markdown.finish_blocks();
            self.render_assistant_blocks(&mut stream, blocks, true);
        }
    }

    fn render_assistant_blocks(
        &self,
        stream: &mut AssistantReply,
        blocks: Vec<MarkdownBlock>,
        finish: bool,
    ) {
        let mut text = String::new();
        for block in blocks {
            self.render_assistant_part(stream, &block.source, || block.render(), &mut text);
        }
        if finish {
            stream.finish_line(&mut text);
        }
        self.output(&text);
    }

    fn render_assistant_part(
        &self,
        stream: &mut AssistantReply,
        source: &str,
        default: impl FnOnce() -> String,
        text: &mut String,
    ) {
        let images = markdown_images(source);
        if images.is_empty() {
            text.push_str(&stream.separate(default()));
            return;
        }
        let mut start = 0;
        let mut prose = String::new();
        for (span, alt, reference) in images {
            prose.push_str(&source[start..span.start]);
            start = span.end;
            let alt = if alt.trim().is_empty() { "Image" } else { &alt };
            if let Some(image) = self
                .inline_images
                .then(|| reply_image(&reference))
                .flatten()
            {
                if !prose.trim().is_empty() {
                    text.push_str(&stream.separate(format_markdown(prose.trim_end())));
                    if !text.ends_with('\n') {
                        text.push('\n');
                    }
                }
                text.push_str(
                    &stream.separate(format!("{DIM}{}{RESET}\n", working_input_preview(alt))),
                );
                if self.output_reply_image(text, &image) {
                    text.clear();
                } else {
                    text.push_str(&format!("({})\n", working_input_preview(&reference)));
                }
                prose.clear();
            } else {
                // Remote images stay links; missing or unsupported local files
                // keep a readable path. No network requests during rendering.
                match url::Url::parse(&reference) {
                    Ok(url) if matches!(url.scheme(), "http" | "https") => {
                        prose.push_str(&source[span.start + 1..span.end]);
                    }
                    _ => {
                        prose.push_str(&format!("{alt} ({reference})"));
                    }
                }
            }
        }
        prose.push_str(&source[start..]);
        if !prose.trim().is_empty() {
            text.push_str(&stream.separate(format_markdown(prose.trim_start_matches(' '))));
        }
    }

    fn render_user_input(&self, content: &str, images: &[ImageAttachment]) {
        use reedline::{DefaultPrompt, Prompt, PromptEditMode, PromptViMode};

        // Sessions save the message, not the original prompt's directory or
        // clock. Use the current directory and don't invent a timestamp.
        let prompt = DefaultPrompt::default();
        let left = tool_line(&prompt.render_prompt_left());
        let indicator = prompt.render_prompt_indicator(PromptEditMode::Vi(PromptViMode::Insert));
        let left = prompt.get_prompt_color().paint(left);
        let indicator = prompt.get_indicator_color().paint(indicator);
        let continuation = prompt
            .get_prompt_multiline_color()
            .paint(prompt.render_prompt_multiline_indicator());
        // Match Reedline's default input highlighter (palette white).
        const INPUT_COLOR: &str = "\x1b[37m";
        let content = sanitize_terminal_text(content);
        let mut lines = content.split('\n');
        let mut rendered = format!(
            "\n{left}{indicator}{INPUT_COLOR}{}{RESET}\n",
            lines.next().unwrap_or_default()
        );
        for line in lines {
            rendered.push_str(&format!("{continuation}{INPUT_COLOR}{line}{RESET}\n"));
        }
        rendered.push_str(&self.attachment_fallback(images));
        self.output(&rendered);
    }

    fn attachment_fallback(&self, images: &[ImageAttachment]) -> String {
        let mut text = String::new();
        for image in images {
            if let Some(label) = &image.label {
                text.push_str(&format!(
                    "[attached image: {}]\n",
                    working_input_preview(label)
                ));
            } else {
                text.push_str("[attached image]\n");
            }
        }
        text
    }

    pub(crate) fn render_user_attachments(&self, images: &[ImageAttachment]) {
        if !images.is_empty() {
            self.output(&self.attachment_fallback(images));
        }
    }

    pub fn render_new_message(&self, message: &AgentMessage) {
        match message {
            AgentMessage::System { .. } | AgentMessage::Tool(_) => {}
            AgentMessage::Monitor { content } => {
                self.output(&format!(
                    "\n[Monitor] {}\n",
                    sanitize_terminal_text(content)
                ));
            }
            AgentMessage::User { content } => self.render_user_input(content, &[]),
            AgentMessage::UserWithImages { content, images } => {
                self.render_user_input(content, images);
            }
            AgentMessage::Assistant(assistant) => {
                if !assistant.content.trim().is_empty() {
                    let source = sanitize_terminal_text(&assistant.content);
                    if markdown_images(&source).is_empty() {
                        self.output(&format!(
                            "\n{}\n",
                            self.format_assistant_content(&source).trim_matches('\n')
                        ));
                    } else {
                        let mut stream = AssistantReply::default();
                        let mut blocks = stream.markdown.push_blocks(&source);
                        blocks.extend(stream.markdown.finish_blocks());
                        self.render_assistant_blocks(&mut stream, blocks, true);
                    }
                }
            }
        }
    }

    pub fn render_tool_result(&self, result: &ToolResult) {
        self.render_tool_result_with_context(result, ToolOutputContext::default());
    }

    pub(crate) fn render_tool_result_with_context(
        &self,
        result: &ToolResult,
        context: ToolOutputContext<'_>,
    ) {
        // Hold call state through rendering, always before the renderer lock.
        // Starts/results cannot interleave their state and display updates.
        let Ok(mut calls) = self.active_calls.lock() else {
            return;
        };
        let active = calls.remove(&result.tool_call_id);
        let rendered = self.format_tool_result_with_call(result, active.as_ref(), context);
        self.output_with(&rendered, |renderer| {
            renderer.tool_result(&result.tool_call_id, &rendered)
        });
    }

    /// Update a live subagent row, keyed by group and zero-based index.
    /// Use the parent tool-call ID as the group so its result can clear any
    /// unfinished rows. A fully settled group appends one summary line.
    /// Ignored when no live turn is active (including pipes and AGENT_NO_LIVE).
    pub fn render_spawn_activity(&self, activity: &SpawnActivity) {
        self.transaction(|renderer| renderer.spawn_activity(activity));
    }

    pub fn render_tool_start(&self, call: &ToolCall) {
        let Ok(mut calls) = self.active_calls.lock() else {
            return;
        };
        let triggered_at = Local::now().format("%H:%M:%S").to_string();
        calls.insert(
            call.id.clone(),
            ActiveToolCall {
                call: call.clone(),
                triggered_at: triggered_at.clone(),
            },
        );
        // Without a live renderer (pipes / AGENT_NO_LIVE), emit only the final
        // result. Never commit a Running preview to permanent scrollback.
        self.transaction(|renderer| renderer.tool_start_at(call, Some(&triggered_at)));
    }

    pub fn format_assistant_content(&self, content: &str) -> String {
        format_markdown(&sanitize_terminal_text(content))
    }

    pub fn format_tool_start(&self, call: &ToolCall) -> String {
        ToolEntry::new(&call.name, Some(call), None).render(
            VisualToolStatus::Running,
            Some(&Local::now().format("%H:%M:%S").to_string()),
            None,
            None,
            &[],
        )
    }

    pub fn format_tool_result(&self, result: &ToolResult) -> String {
        self.format_tool_result_with_call(result, None, ToolOutputContext::default())
    }

    pub fn format_tool_result_for_call(
        &self,
        result: &ToolResult,
        call: Option<&ToolCall>,
    ) -> String {
        self.format_tool_result_for_call_with_context(result, call, ToolOutputContext::default())
    }

    pub(crate) fn format_tool_result_for_call_with_context(
        &self,
        result: &ToolResult,
        call: Option<&ToolCall>,
        context: ToolOutputContext<'_>,
    ) -> String {
        let active_call = call.map(|call| ActiveToolCall {
            call: call.clone(),
            triggered_at: String::new(),
        });
        self.format_tool_result_with_call(result, active_call.as_ref(), context)
    }

    fn format_tool_result_with_call(
        &self,
        result: &ToolResult,
        call: Option<&ActiveToolCall>,
        context: ToolOutputContext<'_>,
    ) -> String {
        if let Some(update) = context.update {
            return format_context_update(result, call, update);
        }
        if result.name == "communicate" {
            let message = sanitize_terminal_text(&result.content);
            let number = context
                .number
                .map(|number| format!("Tool output #{number}\n"))
                .unwrap_or_default();
            return format!("\n{DIM}{number}{ITALIC}{message}{RESET}\n");
        }

        let exit_code = extract_shell_exit_code(&result.name, &result.content);
        let visual_status = visual_status(result.status.clone(), exit_code);
        let triggered_at = call
            .filter(|active| !active.triggered_at.is_empty())
            .map(|active| active.triggered_at.as_str());
        let entry = ToolEntry::new(&result.name, call.map(|active| &active.call), Some(result));
        let mut output = Vec::new();
        let result_content = sanitize_terminal_text(&remove_shell_exit_code_marker(
            &result.name,
            &result.content,
        ));
        if !result_content.trim().is_empty() {
            let preview = preview_tool_output(&result_content).and_then(|preview| {
                let link = full_text_link(&result.content, "Open full output").ok()?;
                Some((preview, link))
            });
            // Never hide output if the complete file cannot be created.
            let content = preview
                .as_ref()
                .map_or(result_content.as_str(), |(text, _)| text);
            let formatted = format_tool_content(&result.name, content);
            output.extend(
                formatted
                    .lines()
                    .skip(usize::from(entry.hide_file_header))
                    .map(str::to_string),
            );
            if let Some((_, link)) = preview {
                output.push(styled(DIM, "…"));
                output.push(link);
            }
        }
        entry.render(
            visual_status,
            triggered_at,
            result.elapsed_ms,
            context.number,
            &output,
        )
    }
}

fn format_context_update(
    result: &ToolResult,
    call: Option<&ActiveToolCall>,
    update: ToolOutputUpdate<'_>,
) -> String {
    let mut body = vec![format!(
        "Tool output #{} · {}",
        update.number,
        sanitize_terminal_text(&update.original.name)
    )];
    if let Some(kept) = update.kept {
        let saved =
            crate::agent::context::count_text_tokens(&update.original.content, update.model)
                .saturating_sub(crate::agent::context::count_text_tokens(kept, update.model));
        body.push(format!(
            "{} lines · Context saved: ~{saved} tokens",
            tool_output_counts(update.original, Some(kept))
        ));
        let mut links = Vec::new();
        if !kept.is_empty()
            && let Ok(link) = full_text_link(kept, "View kept")
        {
            links.push(link);
        }
        let discarded = discarded_output(&update.original.content, kept);
        if !discarded.is_empty()
            && let Ok(link) = full_text_link(&discarded, "View discarded")
        {
            links.push(link);
        }
        if !links.is_empty() {
            body.push(links.join(" · "));
        }
    } else {
        body.push("Original restored to context".into());
    }
    ToolEntry::new(&result.name, call.map(|active| &active.call), None).render(
        visual_status(result.status.clone(), None),
        call.filter(|call| !call.triggered_at.is_empty())
            .map(|call| call.triggered_at.as_str()),
        result.elapsed_ms,
        None,
        &body,
    )
}

fn discarded_output(original: &str, kept: &str) -> String {
    // Excerpts are exact substrings, but no offsets were recorded. Remove the
    // first unused occurrence of each excerpt and keep the remaining spans in order.
    let mut ranges = Vec::<std::ops::Range<usize>>::new();
    for excerpt in kept
        .split(crate::agent::context_edit::EXCERPT_SEPARATOR)
        .filter(|text| !text.is_empty())
    {
        if let Some(range) = original
            .match_indices(excerpt)
            .map(|(start, text)| start..start + text.len())
            .find(|range| {
                ranges
                    .iter()
                    .all(|used| used.end <= range.start || range.end <= used.start)
            })
        {
            ranges.push(range);
        }
    }
    ranges.sort_unstable_by_key(|range| range.start);
    let mut from = 0;
    let mut discarded = String::new();
    for range in ranges {
        discarded.push_str(&original[from..range.start]);
        from = range.end;
    }
    discarded.push_str(&original[from..]);
    discarded
}

fn tool_output_counts(original: &ToolResult, kept: Option<&str>) -> String {
    // Browser snapshots are single-line JSON. Measure the page text, not the
    // JSON envelope or duplicated link metadata.
    let page_lines = (original.name == "browser")
        .then(|| serde_json::from_str::<serde_json::Value>(&original.content).ok())
        .flatten()
        .and_then(|snapshot| Some(snapshot.get("text")?.as_str()?.lines().count()))
        .filter(|&lines| lines > 0);
    let total = page_lines.unwrap_or_else(|| original.content.lines().count());
    let kept = kept.map_or(total, |kept| {
        // The harness inserts an ellipsis between excerpts; it is not a retained line.
        kept.split(crate::agent::context_edit::EXCERPT_SEPARATOR)
            .map(|excerpt| {
                // Exact excerpts copied from the JSON text can contain escaped newlines.
                if page_lines.is_some()
                    && excerpt.contains(r"\n")
                    && let Ok(decoded) = serde_json::from_str::<String>(&format!("\"{excerpt}\""))
                {
                    return decoded.lines().count();
                }
                excerpt.lines().count()
            })
            .sum::<usize>()
            .min(total)
    });
    format!("Kept {kept} / Discarded {}", total - kept)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum VisualToolStatus {
    Running,
    Done,
    Error(Option<i32>),
}

fn visual_status(status: ToolStatus, exit_code: Option<i32>) -> VisualToolStatus {
    match status {
        ToolStatus::Error => VisualToolStatus::Error(exit_code),
        ToolStatus::Success if exit_code.is_some_and(|code| code != 0) => {
            VisualToolStatus::Error(exit_code)
        }
        ToolStatus::Success => VisualToolStatus::Done,
    }
}

fn reply_image(reference: &str) -> Option<ImageAttachment> {
    use crate::tools::image::{image_path_type, load_local_image};
    use std::path::{Path, PathBuf};
    if reference.chars().any(char::is_control) {
        return None;
    }
    let path = match url::Url::parse(reference) {
        Ok(url) if url.scheme() == "file" => url.to_file_path().ok()?,
        Ok(_) => return None,
        Err(_) if reference.starts_with("//") => return None,
        Err(_) => {
            let path = Path::new(reference);
            if path.is_file() || !reference.contains('%') {
                PathBuf::from(path)
            } else {
                // Markdown authors may percent-encode spaces in a local path.
                let absolute = std::path::absolute(path).ok()?;
                let raw_url = format!("file://{}", absolute.to_str()?);
                url::Url::parse(&raw_url).ok()?.to_file_path().ok()?
            }
        }
    };
    image_path_type(&path)?;
    load_local_image(&path).ok()
}

fn tool_label(name: &str) -> &str {
    match name {
        "run_shell_command" => "Shell",
        "read_file" => "Read file",
        "write_file" => "Write file",
        "search_replace" => "Edit file",
        "browser" => "Browser",
        "anonymous_browser_session" => "Browser script",
        "fetch" => "Fetch",
        "display_image" => "Show image",
        "gen_image" => "Generate image",
        "spawn" => "Subagents",
        "manage_tool_output" => "Tool context",
        _ => name,
    }
}

struct ToolEntry<'a> {
    label: String,
    headline: String,
    subject: Option<String>,
    url: Option<String>,
    requested_url: Option<String>,
    timeout: Option<u64>,
    call: Option<&'a ToolCall>,
    hide_file_header: bool,
}

impl<'a> ToolEntry<'a> {
    fn new(name: &str, call: Option<&'a ToolCall>, result: Option<&ToolResult>) -> Self {
        let field = |key| call.and_then(|call| call.arguments.get(key));
        let text = |key| field(key).and_then(serde_json::Value::as_str);
        let label = tool_line(tool_label(name));
        let file_path = result
            .filter(|_| name == "read_file")
            .and_then(|result| result.content.lines().next()?.strip_prefix("[FILE]: "));
        let page = result
            .filter(|_| name == "browser")
            .and_then(|result| serde_json::from_str::<serde_json::Value>(&result.content).ok());
        let page_text = |key| {
            page.as_ref()?
                .get(key)?
                .as_str()
                .filter(|text| !text.trim().is_empty())
        };
        let requested_url = matches!(name, "browser" | "anonymous_browser_session" | "fetch")
            .then(|| text("url"))
            .flatten();
        let url = page_text("url").or(requested_url);
        let path = matches!(name, "read_file" | "write_file" | "search_replace")
            .then(|| text("path").or(file_path))
            .flatten();
        let subject = path.or_else(|| page_text("title")).or(url);
        let intent = text("intent").filter(|intent| !intent.trim().is_empty());
        let headline = intent
            .or(subject)
            .map(tool_line)
            .unwrap_or_else(|| label.clone());
        Self {
            label,
            headline,
            subject: subject.filter(|_| intent.is_some()).map(tool_line),
            url: url.filter(|url| Some(*url) != subject).map(tool_line),
            requested_url: requested_url
                .filter(|requested| Some(*requested) != url)
                .map(|url| format!("Requested: {}", tool_line(url))),
            timeout: (name == "run_shell_command")
                .then(|| field("timeout")?.as_u64())
                .flatten(),
            call,
            hide_file_header: file_path.is_some() && file_path == path,
        }
    }

    fn heading(&self, status: VisualToolStatus, color: bool) -> String {
        let (mark, style, suffix) = match status {
            VisualToolStatus::Running => ("›", CYAN, " — running".into()),
            VisualToolStatus::Done => ("✓", GREEN, String::new()),
            VisualToolStatus::Error(Some(code)) => ("×", RED, format!(" — exit {code}")),
            VisualToolStatus::Error(None) => ("×", RED, " — failed".into()),
        };
        if color {
            format!(
                "{} {}{suffix}",
                styled(style, mark),
                styled(BOLD, &self.headline)
            )
        } else {
            format!("{mark} {}{suffix}", self.headline)
        }
    }

    fn metadata(&self, time: Option<&str>, elapsed: Option<u64>, number: Option<usize>) -> String {
        let mut fields = Vec::new();
        if self.label != self.headline {
            fields.push(self.label.clone());
        }
        fields.extend(number.map(|n| format!("Tool output #{n}")));
        fields.extend(time.map(str::to_string));
        fields.extend(elapsed.map(format_elapsed));
        fields.extend(self.timeout.map(|seconds| format!("timeout {seconds} s")));
        fields.join(" · ")
    }

    fn details(&self, link_full_text: bool) -> Vec<String> {
        self.subject
            .iter()
            .chain(&self.url)
            .chain(&self.requested_url)
            .cloned()
            .chain(
                self.call
                    .into_iter()
                    .flat_map(|call| format_args_lines(call, link_full_text)),
            )
            .collect()
    }

    fn render(
        &self,
        status: VisualToolStatus,
        time: Option<&str>,
        elapsed: Option<u64>,
        number: Option<usize>,
        output: &[String],
    ) -> String {
        let title = self.heading(status, true);
        let metadata = self.metadata(time, elapsed, number);
        let width = crossterm::terminal::size()
            .map(|(width, _)| usize::from(width))
            .unwrap_or(DEFAULT_TOOL_WIDTH);
        format_tool_entry_at_width(
            &title,
            &metadata,
            &self.details(status != VisualToolStatus::Running),
            output,
            width,
        )
    }
}

fn tool_line(text: &str) -> String {
    working_input_preview(&sanitize_terminal_text(text.trim()))
}

fn format_elapsed(elapsed_ms: u64) -> String {
    if elapsed_ms < 1_000 {
        format!("{elapsed_ms} ms")
    } else if elapsed_ms < 10_000 {
        format!("{:.1} s", elapsed_ms as f64 / 1_000.0)
    } else {
        format!(
            "{} s",
            elapsed_ms / 1_000 + u64::from(elapsed_ms % 1_000 >= 500)
        )
    }
}

fn format_args_lines(call: &ToolCall, link_full_text: bool) -> Vec<String> {
    let Some(args) = call.arguments.as_object() else {
        return Vec::new();
    };
    if args.is_empty() {
        return Vec::new();
    }

    let mut lines = Vec::new();
    for (key, value) in args {
        let field = (call.name.as_str(), key.as_str());
        if (key == "intent" && value.as_str().is_some_and(|text| !text.trim().is_empty()))
            // The completed progress message is printed inline, not as a running preview.
            || matches!(field, ("communicate", "message") | (crate::agent::context_edit::TOOL_NAME, "keep"))
            || matches!(
                field,
                ("read_file" | "write_file" | "search_replace", "path")
                    | ("browser" | "anonymous_browser_session" | "fetch", "url")
            ) && value.is_string()
            || field == ("run_shell_command", "timeout") && value.as_u64().is_some()
        {
            continue;
        }
        let key = tool_line(key);
        let raw = value.as_str();
        if matches!(
            field,
            ("write_file", "contents") | ("search_replace", "old_text" | "new_text")
        ) && let Some(text) = raw
        {
            lines.push(format!("{key}=[{} bytes]", text.len()));
            continue;
        }
        let rendered = match raw {
            Some(text) => sanitize_terminal_text(text),
            None => sanitize_terminal_text(&value.to_string()),
        };
        let label = match field {
            ("run_shell_command", "cmd") => Some("Open full command"),
            ("anonymous_browser_session", "javascript") => Some("Open full script"),
            _ => None,
        };
        let preview = label.and_then(|_| preview_tool_output(&rendered));
        let link = if link_full_text {
            label.zip(raw).and_then(|(label, text)| {
                preview.as_ref()?;
                full_text_link(text, label).ok()
            })
        } else {
            None
        };
        let rendered = match preview {
            Some(preview) if !link_full_text || link.is_some() => format!("{preview}…"),
            _ => rendered,
        };
        let prefix = if field == ("run_shell_command", "cmd") {
            "$ ".into()
        } else {
            format!("{key}=")
        };
        let mut rendered_lines = rendered.lines();
        if let Some(first) = rendered_lines.next() {
            lines.push(format!("{prefix}{first}"));
            lines.extend(rendered_lines.map(str::to_string));
        } else {
            lines.push(prefix);
        }
        lines.extend(link);
    }
    lines
}

fn preview_tool_output(content: &str) -> Option<String> {
    let lines: Vec<&str> = content.lines().take(TOOL_PREVIEW_LINES + 1).collect();
    let long = lines.len() > TOOL_PREVIEW_LINES || content.chars().count() > TOOL_PREVIEW_MAX_CHARS;
    if !long {
        return None;
    }
    let preview: String = lines
        .into_iter()
        .take(TOOL_PREVIEW_LINES)
        .collect::<Vec<_>>()
        .join("\n");
    Some(preview.chars().take(TOOL_PREVIEW_MAX_CHARS).collect())
}

fn full_text_link(content: &str, label: &str) -> io::Result<String> {
    let mut file = tempfile::Builder::new()
        .prefix("agent-tool-output-")
        .suffix(".txt")
        .tempfile()?;
    file.write_all(content.as_bytes())?;
    let url = url::Url::from_file_path(file.path())
        .map_err(|_| io::Error::other("cannot create file URL for tool output"))?;
    file.keep()?;
    Ok(styled(
        CYAN,
        &format!("\x1b]8;;{url}\x1b\\{label}\x1b]8;;\x1b\\"),
    ))
}

fn format_tool_content(name: &str, content: &str) -> String {
    if content.contains("\nDiff:\n") {
        return color_diff(content);
    }
    if name == "read_file" {
        return highlight_read_file(content).unwrap_or_else(|| content.to_string());
    }
    content.to_string()
}

fn format_tool_entry_at_width(
    title: &str,
    metadata: &str,
    details: &[String],
    output: &[String],
    width: usize,
) -> String {
    let width = width.saturating_sub(1).max(1);
    let mut out = String::from("\n");
    let mut append = |first: &str, rest: &str, text: &str| {
        for (index, line) in wrap_visible(text, width - visible_width(rest))
            .into_iter()
            .enumerate()
        {
            out.push_str(if index == 0 { first } else { rest });
            out.push_str(&line);
            out.push('\n');
        }
    };
    let indent = if width >= 6 { "  " } else { "" };
    let rule = if width >= 6 {
        "  \x1b[2m│\x1b[0m "
    } else {
        ""
    };
    append("", indent, title);
    let mut metadata_row = String::new();
    for field in metadata.split(" · ").filter(|field| !field.is_empty()) {
        if !metadata_row.is_empty()
            && metadata_row.width() + 3 + field.width() > width - indent.len()
        {
            append(indent, indent, &styled(DIM, &metadata_row));
            metadata_row.clear();
        }
        if !metadata_row.is_empty() {
            metadata_row.push_str(" · ");
        }
        metadata_row.push_str(field);
    }
    if !metadata_row.is_empty() {
        append(indent, indent, &styled(DIM, &metadata_row));
    }
    for line in details {
        append(indent, indent, line);
    }
    for line in output {
        append(rule, rule, line);
    }
    out
}

fn styled(style: &str, text: &str) -> String {
    format!("{style}{text}{RESET}")
}

fn extract_shell_exit_code(name: &str, content: &str) -> Option<i32> {
    if name == "run_shell_command" {
        extract_exit_code(content)
    } else {
        None
    }
}

fn extract_exit_code(content: &str) -> Option<i32> {
    let marker = "(exit code:";
    let rest = content.split_once(marker)?.1;
    let code = rest.split_once(')')?.0.trim();
    code.parse::<i32>().ok()
}

fn remove_shell_exit_code_marker(name: &str, content: &str) -> String {
    if name == "run_shell_command" {
        remove_exit_code_marker(content)
    } else {
        content.to_string()
    }
}

fn remove_exit_code_marker(content: &str) -> String {
    if let Some((before, _)) = content.split_once("(exit code:") {
        before.trim_end().to_string()
    } else {
        content.to_string()
    }
}

/// Makes externally supplied text inert before it reaches a terminal. Renderer
/// generated SGR sequences are added only after this boundary.
pub(crate) fn sanitize_terminal_text(text: &str) -> String {
    text.chars()
        .map(|character| match character {
            '\x1b' => '␛',
            character if character.is_control() && character != '\n' && character != '\t' => '�',
            character => character,
        })
        .collect()
}

fn visible_width(text: &str) -> usize {
    strip_ansi(text).width()
}

fn wrap_visible(text: &str, max_width: usize) -> Vec<String> {
    let max_width = max_width.max(1);
    let mut out = Vec::new();
    let mut line = String::new();
    let mut visible = 0;
    let mut remaining = text;
    // Generated style runs use one SGR at a time; syntax highlighting
    // replaces the previous foreground on each token.
    let mut sgr = "";
    let mut link = None;
    const CLOSE_LINK: &str = "\x1b]8;;\x1b\\";
    while !remaining.is_empty() {
        if remaining.starts_with("\x1b]8;;")
            && let Some(end) = remaining.find("\x1b\\")
        {
            let sequence = &remaining[..end + 2];
            link = (sequence != CLOSE_LINK).then_some(sequence);
            line.push_str(sequence);
            remaining = &remaining[end + 2..];
            continue;
        }
        if remaining.starts_with("\x1b[")
            && let Some(end) = remaining.find('m')
        {
            let sequence = &remaining[..=end];
            sgr = if sequence == RESET { "" } else { sequence };
            line.push_str(sequence);
            remaining = &remaining[end + 1..];
            continue;
        }
        let end = remaining.find('\x1b').unwrap_or(remaining.len());
        // An unrecognized escape is not expected from our formatters. Still
        // consume it as text rather than spinning on a zero-length segment.
        let end = if end == 0 { 1 } else { end };
        for grapheme in remaining[..end].graphemes(true) {
            let width = if grapheme == "\t" {
                4
            } else {
                grapheme.width()
            };
            if visible > 0 && visible + width > max_width {
                if link.is_some() {
                    line.push_str(CLOSE_LINK);
                }
                if !sgr.is_empty() {
                    line.push_str(RESET);
                }
                out.push(std::mem::take(&mut line));
                line.push_str(sgr);
                if let Some(open) = link {
                    line.push_str(open);
                }
                visible = 0;
            }
            if grapheme == "\t" {
                let spaces = width.min(max_width);
                line.push_str(&" ".repeat(spaces));
                visible += spaces;
            } else {
                line.push_str(grapheme);
                visible += width;
            }
        }
        remaining = &remaining[end..];
    }
    if !line.is_empty() || out.is_empty() {
        if link.is_some() {
            line.push_str(CLOSE_LINK);
        }
        if !sgr.is_empty() {
            line.push_str(RESET);
        }
        out.push(line);
    }
    out
}

fn strip_ansi(text: &str) -> String {
    let mut out = String::new();
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\x1b' {
            if chars.peek() == Some(&']') {
                chars.next();
                while let Some(next) = chars.next() {
                    if next == '\x1b' && chars.peek() == Some(&'\\') {
                        chars.next();
                        break;
                    }
                }
            } else {
                for next in chars.by_ref() {
                    if next == 'm' {
                        break;
                    }
                }
            }
        } else {
            out.push(ch);
        }
    }
    out
}

fn working_directory_prompt() -> String {
    let path = std::env::current_dir()
        .map(|path| path.display().to_string())
        .unwrap_or_else(|_| "no path".to_string());
    if let Some(home) = std::env::var_os("HOME") {
        let home = std::path::PathBuf::from(home).display().to_string();
        if path == home {
            return "~".to_string();
        }
        if let Some(suffix) = path.strip_prefix(&format!("{home}/")) {
            return format!("~/{suffix}");
        }
    }
    path
}

fn working_input_preview(text: &str) -> String {
    text.chars()
        .map(|character| match character {
            '\n' => '↵',
            '\r' => '↵',
            '\t' => '→',
            character if character.is_control() => '�',
            character => character,
        })
        .collect()
}

fn char_byte_index(text: &str, character_index: usize) -> usize {
    text.char_indices()
        .nth(character_index)
        .map(|(index, _)| index)
        .unwrap_or(text.len())
}

fn footer_session_line(session_id: &str, width: usize) -> Option<String> {
    const LABEL: &str = "sessionId: ";
    let id = working_input_preview(session_id);
    if id.is_empty() || width < 9 {
        return None;
    }
    // Prefer a copyable UUID over its label. If even that won't fit,
    // clearly mark the short prefix as incomplete.
    let line = if LABEL.len() + id.width() <= width {
        format!("{LABEL}{id}")
    } else if id.width() <= width {
        id
    } else {
        let label = if width >= LABEL.len() + 9 { LABEL } else { "" };
        format!("{label}{}…", truncate_to_width(&id, 8))
    };
    Some(styled(DIM, &line))
}

fn fit_footer_status(status: &str, width: usize) -> String {
    if status.width() > width && status.starts_with("Cost: ") {
        // The first three fields are cost, context, and model. Keep session
        // badges after them even when the details no longer fit.
        let mut fields = status.splitn(4, "   ");
        let cost = fields.next().unwrap_or_default();
        if let Some(badges) = fields.nth(2) {
            let suffix_width = badges.width() + 3;
            if width >= cost.width() + suffix_width {
                let details = &status[..status.len() - badges.len() - 3];
                let available = width - suffix_width;
                let prefix = if available > cost.width() {
                    format!("{}…", truncate_to_width(details, available - 1).trim_end())
                } else {
                    cost.to_string()
                };
                return format!("{prefix}   {badges}");
            }
            if badges
                .rsplit("   ")
                .next()
                .is_some_and(|badge| badge.starts_with("monitors:"))
            {
                // If even cost plus badges won't fit, favor the active checks.
                let mut remaining = badges;
                while remaining.width() > width {
                    let Some((_, rest)) = remaining.split_once("   ") else {
                        break;
                    };
                    remaining = rest;
                }
                return truncate_to_width(remaining, width);
            }
        }
    }
    truncate_to_width(status, width)
}

fn truncate_to_width(text: &str, width: usize) -> String {
    let mut used = 0;
    text.graphemes(true)
        .take_while(|grapheme| {
            used += grapheme.width();
            used <= width
        })
        .collect()
}

fn terminal_cursor_position() -> Option<(u16, u16)> {
    let _input = super::TERMINAL_INPUT.lock().ok()?;
    crossterm::cursor::position().ok()
}

fn write_render_transaction(rendered: &str, synchronized: bool) {
    let mut out = io::stdout().lock();
    // Supporting terminals present footer erasure, output, and redraw as one
    // frame. Unsupported terminals safely ignore synchronized-output mode.
    if synchronized && out.is_terminal() {
        let _ = out.write_all(b"\x1b[?2026h");
    }
    let _ = out.write_all(rendered.as_bytes());
    if synchronized && out.is_terminal() {
        let _ = out.write_all(b"\x1b[?2026l");
    }
    let _ = out.flush();
}

fn format_markdown(content: &str) -> String {
    let code_blocks = markdown_code_blocks(content);
    if code_blocks.is_empty() {
        return render_markdown_with_termimad(content);
    }

    let mut out = String::new();
    let mut cursor = 0;
    for block in code_blocks {
        if cursor < block.source_start {
            out.push_str(&render_markdown_with_termimad(
                &content[cursor..block.source_start],
            ));
        }
        out.push_str(&format_highlighted_code_block(&block.language, &block.code));
        cursor = block.source_end;
    }
    if cursor < content.len() {
        out.push_str(&render_markdown_with_termimad(&content[cursor..]));
    }
    out
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct MarkdownCodeBlock {
    source_start: usize,
    source_end: usize,
    language: String,
    code: String,
}

#[derive(Clone, Debug)]
struct ActiveMarkdownCodeBlock {
    source_start: usize,
    source_end: usize,
    language: String,
    code: String,
}

fn render_markdown_with_termimad(content: &str) -> String {
    // minimad (termimad's parser) recognizes *emphasis* but not _emphasis_.
    // Use CommonMark spans so code, escaped underscores, and identifiers stay intact.
    use pulldown_cmark::{Event, Parser, Tag};
    let mut normalized = content.as_bytes().to_vec();
    let mut links = Vec::new();
    let mut clickable = Vec::new();
    // Private-use sentinels survive termimad's formatting. Never interpret them
    // if they already occur in model text.
    let can_mark_links = !content.contains(['\u{e000}', '\u{e001}', '\u{e002}', '\u{e003}']);
    // termimad measures sentinel characters as visible cell content. In a
    // table they cause undersized cells and shifted borders on link rows.
    let table_ranges: Vec<_> = Parser::new_ext(content, pulldown_cmark::Options::ENABLE_TABLES)
        .into_offset_iter()
        .filter_map(|(event, range)| matches!(event, Event::Start(Tag::Table(_))).then_some(range))
        .collect();
    for (event, range) in Parser::new(content).into_offset_iter() {
        match event {
            Event::Start(Tag::Emphasis)
                if normalized.get(range.start) == Some(&b'_')
                    && normalized.get(range.end.saturating_sub(1)) == Some(&b'_') =>
            {
                normalized[range.start] = b'*';
                normalized[range.end - 1] = b'*';
            }
            Event::Start(Tag::Link { dest_url, .. }) => {
                let source = &content[range.clone()];
                if source.starts_with('[')
                    && let Some(label_end) = source.find("](")
                {
                    let label = &source[1..label_end];
                    let destination = dest_url.as_ref();
                    let safe_url = url::Url::parse(destination).ok().filter(|url| {
                        matches!(url.scheme(), "http" | "https")
                            && url.username().is_empty()
                            && url.password().is_none()
                            && !destination.chars().any(char::is_control)
                    });
                    if can_mark_links
                        && safe_url.is_some()
                        && !table_ranges
                            .iter()
                            .any(|table| table.start <= range.start && range.start < table.end)
                    {
                        let index = clickable.len();
                        clickable.push(destination.to_string());
                        links.push((
                            range,
                            format!("\u{e000}{index}\u{e001}{label}\u{e002}{index}\u{e003} ({destination})"),
                        ));
                    } else {
                        links.push((range, format!("{label} ({destination})")));
                    }
                }
            }
            _ => {}
        }
    }
    // Work backwards so byte offsets from the CommonMark parser remain valid.
    for (range, replacement) in links.into_iter().rev() {
        normalized.splice(range, replacement.into_bytes());
    }
    let normalized =
        String::from_utf8(normalized).expect("ASCII marker replacements preserve UTF-8");
    // A table ending in the terminal's last column triggers autowrap in many
    // terminals, putting the next border on a new physical line.
    let width = usize::from(termimad::terminal_size().0)
        .saturating_sub(1)
        .max(5);
    let skin = termimad::MadSkin::default_dark();
    let mut text =
        termimad::minimad::parse_text(&normalized, termimad::minimad::Options::default());
    add_table_borders(&mut text);
    let mut rendered = markdown_table::render(text, &skin, width);
    for (index, destination) in clickable.iter().enumerate() {
        rendered = rendered.replace(
            &format!("\u{e000}{index}\u{e001}"),
            &format!("\x1b]8;;{destination}\x1b\\"),
        );
        rendered = rendered.replace(&format!("\u{e002}{index}\u{e003}"), "\x1b]8;;\x1b\\");
    }
    rendered
}

fn add_table_borders(text: &mut termimad::minimad::Text<'_>) {
    use termimad::minimad::{Line, TableRule};

    let mut index = 0;
    while index < text.lines.len() {
        if !matches!(text.lines[index], Line::TableRow(_) | Line::TableRule(_)) {
            index += 1;
            continue;
        }
        let start = index;
        while index < text.lines.len()
            && matches!(text.lines[index], Line::TableRow(_) | Line::TableRule(_))
        {
            index += 1;
        }
        let end = index;
        let Some(aligns) = text.lines[start..end].iter().find_map(|line| match line {
            Line::TableRule(rule) => Some(rule.cells.clone()),
            _ => None,
        }) else {
            continue;
        };
        let mut additions = vec![start];
        for row in start + 1..end {
            if matches!(text.lines[row], Line::TableRow(_))
                && matches!(text.lines[row - 1], Line::TableRow(_))
            {
                additions.push(row);
            }
        }
        additions.push(end);
        let count = additions.len();
        for at in additions.into_iter().rev() {
            text.lines.insert(
                at,
                Line::TableRule(TableRule {
                    cells: aligns.clone(),
                }),
            );
        }
        index = end + count;
    }
}

fn markdown_code_blocks(content: &str) -> Vec<MarkdownCodeBlock> {
    use pulldown_cmark::{CodeBlockKind, Event, Options, Parser, Tag, TagEnd};

    let mut blocks = Vec::new();
    let mut active: Option<ActiveMarkdownCodeBlock> = None;

    for (event, range) in Parser::new_ext(content, Options::all()).into_offset_iter() {
        match event {
            Event::Start(Tag::CodeBlock(kind)) => {
                let language = match kind {
                    CodeBlockKind::Fenced(info) => info
                        .split_whitespace()
                        .next()
                        .unwrap_or_default()
                        .to_string(),
                    CodeBlockKind::Indented => String::new(),
                };
                active = Some(ActiveMarkdownCodeBlock {
                    source_start: range.start,
                    source_end: range.end,
                    language,
                    code: String::new(),
                });
            }
            Event::Text(text) => {
                if let Some(block) = &mut active {
                    block.code.push_str(&text);
                }
            }
            Event::End(TagEnd::CodeBlock) => {
                if let Some(block) = active.take() {
                    blocks.push(MarkdownCodeBlock {
                        source_start: block.source_start,
                        source_end: block.source_end,
                        language: block.language,
                        code: block.code,
                    });
                }
            }
            _ => {}
        }
    }

    blocks
}

fn format_highlighted_code_block(language: &str, code: &str) -> String {
    let highlighted = highlight_code(code, language).unwrap_or_else(|| code.to_string());
    let mut out = String::new();
    if !out.ends_with('\n') {
        out.push('\n');
    }
    out.push_str(highlighted.trim_end_matches('\n'));
    out.push('\n');
    out
}

fn highlight_code(code: &str, language: &str) -> Option<String> {
    let syntax_set = syntect::parsing::SyntaxSet::load_defaults_newlines();
    let syntax = if language.is_empty() {
        syntax_set.find_syntax_plain_text()
    } else {
        syntax_set
            .find_syntax_by_token(language)
            .or_else(|| syntax_set.find_syntax_by_extension(language))
            .unwrap_or_else(|| syntax_set.find_syntax_plain_text())
    };
    highlight_with_syntax_set(code, syntax, &syntax_set)
}

fn highlight_with_syntax_set(
    code: &str,
    syntax: &syntect::parsing::SyntaxReference,
    syntax_set: &syntect::parsing::SyntaxSet,
) -> Option<String> {
    let theme_set = syntect::highlighting::ThemeSet::load_defaults();
    let theme = theme_set
        .themes
        .get("base16-ocean.dark")
        .or_else(|| theme_set.themes.values().next())?;
    let mut highlighter = syntect::easy::HighlightLines::new(syntax, theme);
    let mut out = String::new();
    for line in syntect::util::LinesWithEndings::from(code) {
        let ranges = highlighter.highlight_line(line, syntax_set).ok()?;
        out.push_str(&syntect::util::as_24_bit_terminal_escaped(
            &ranges[..],
            false,
        ));
    }
    Some(out)
}

fn color_diff(content: &str) -> String {
    content
        .lines()
        .map(|line| {
            if line.starts_with('+') && !line.starts_with("+++") {
                format!("\x1b[32m{line}\x1b[0m")
            } else if line.starts_with('-') && !line.starts_with("---") {
                format!("\x1b[31m{line}\x1b[0m")
            } else if line.starts_with("@@") {
                format!("\x1b[36m{line}\x1b[0m")
            } else {
                line.to_string()
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn highlight_read_file(content: &str) -> Option<String> {
    let (header, body) = content.split_once('\n')?;
    let path = header.strip_prefix("[FILE]: ")?.trim();
    let extension = std::path::Path::new(path)
        .extension()
        .and_then(|extension| extension.to_str());
    let syntax_set = syntect::parsing::SyntaxSet::load_defaults_newlines();
    let syntax = extension
        .and_then(|extension| syntax_set.find_syntax_by_extension(extension))
        .unwrap_or_else(|| syntax_set.find_syntax_plain_text());
    let mut out = String::new();
    out.push_str(header);
    out.push('\n');
    out.push_str(&highlight_with_syntax_set(body, syntax, &syntax_set)?);
    Some(out)
}

#[cfg(test)]
mod context_count_tests {
    use super::*;

    #[test]
    fn narrow_entries_wrap_unicode_and_isolate_hyperlinks_from_the_rule() {
        let link = "\x1b]8;;file:///tmp/output\x1b\\";
        let label = "Open full output";
        for width in [8, 16, 40, 80] {
            let body = [
                "漢字🙂e\u{301}".repeat(10),
                format!("{link}{label}\x1b]8;;\x1b\\"),
            ];
            let rendered = format_tool_entry_at_width("✓ Fetch", "1.2 s", &[], &body, width);
            let plain = strip_ansi(&rendered);
            assert!(
                plain.lines().all(|line| line.width() < width),
                "width {width}: {plain}"
            );
            assert_eq!(plain.matches('漢').count(), 10);
            assert_eq!(plain.matches('🙂').count(), 10);
            let label_rows: Vec<_> = rendered
                .lines()
                .filter(|line| line.contains(link))
                .collect();
            assert_eq!(
                label_rows
                    .iter()
                    .map(|line| strip_ansi(line).trim_start_matches("  │ ").to_string())
                    .collect::<String>(),
                label
            );
            for line in label_rows {
                assert!(line.find('│') < line.find(link));
                assert!(line.ends_with("\x1b]8;;\x1b\\"));
            }
        }
    }

    #[test]
    fn discarded_link_uses_the_remaining_original_text() {
        let keep = ["keep", "later", "keep"].join(crate::agent::context_edit::EXCERPT_SEPARATOR);
        assert_eq!(
            discarded_output("αkeep middle keep βlater!", &keep),
            "α middle  β!"
        );
        assert_eq!(discarded_output("original\n", ""), "original\n");
    }

    #[test]
    fn browser_trim_counts_page_text_not_the_json_envelope() {
        let result = ToolResult {
            tool_call_id: "snapshot".into(),
            name: "browser".into(),
            status: ToolStatus::Success,
            content: serde_json::json!({
                "url": "https://example.com/",
                "text": "Title\nUseful fact\nAnother fact\nNavigation\nFooter\n",
                "links": [{"href": "https://example.com/", "text": "Home"}]
            })
            .to_string(),
            elapsed_ms: None,
            subagent_usages: Vec::new(),
            context_edit: None,
            images: Vec::new(),
        };
        assert_eq!(
            tool_output_counts(&result, Some("Useful fact")),
            "Kept 1 / Discarded 4"
        );
        assert_eq!(
            tool_output_counts(&result, Some(r"Useful fact\nAnother fact")),
            "Kept 2 / Discarded 3"
        );
        assert_eq!(
            tool_output_counts(&result, Some("")),
            "Kept 0 / Discarded 5"
        );
        assert_eq!(tool_output_counts(&result, None), "Kept 5 / Discarded 0");
        let shell = ToolResult {
            name: "run_shell_command".into(),
            ..result
        };
        assert_eq!(
            tool_output_counts(&shell, Some("Useful fact")),
            "Kept 1 / Discarded 0"
        );
    }
}
