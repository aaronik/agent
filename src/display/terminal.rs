use std::collections::HashMap;
use std::io::{self, IsTerminal, Write};
use std::sync::Mutex;

use chrono::Local;
use unicode_segmentation::UnicodeSegmentation;
use unicode_width::UnicodeWidthStr;

mod live;
mod markdown_stream;
mod spawn_activity;
pub use live::LiveRenderer;
pub use markdown_stream::AssistantMarkdownStream;

use crate::agent::{AgentMessage, ToolCall, ToolResult, ToolStatus};
use crate::tools::SpawnActivity;

const RESET: &str = "\x1b[0m";
const DIM: &str = "\x1b[2m";
const ITALIC: &str = "\x1b[3m";
const GREY: &str = "\x1b[90m";
const CYAN: &str = "\x1b[36m";
const GREEN: &str = "\x1b[32m";
const RED: &str = "\x1b[31m";
const PANEL_MIN_WIDTH: usize = 42;
const PANEL_MAX_WIDTH: usize = 120;
const PANEL_PADDING: usize = 2;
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

#[derive(Debug)]
pub struct TerminalDisplay {
    live_enabled: bool,
    active_calls: Mutex<HashMap<String, ActiveToolCall>>,
    assistant_stream: Mutex<AssistantMarkdownStream>,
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
            active_calls: Mutex::new(HashMap::new()),
            assistant_stream: Mutex::new(AssistantMarkdownStream::default()),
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

    pub fn format_standalone_footer(status_line: &str) -> String {
        let status = if io::stdout().is_terminal()
            && let Ok((width, _)) = crossterm::terminal::size()
        {
            fit_footer_status(status_line, usize::from(width.saturating_sub(1)))
        } else {
            status_line.to_string()
        };
        format!("\n\n{status}")
    }

    fn transaction(&self, update: impl FnOnce(&mut LiveRenderer) -> String) {
        let Ok(mut renderer) = self.renderer.lock() else {
            return;
        };
        let Some(renderer) = renderer.as_mut() else {
            return;
        };
        let mut rendered = String::new();
        if let Ok((width, height)) = crossterm::terminal::size()
            && renderer.size() != (width.max(1), height.max(1))
        {
            rendered.push_str(&renderer.resize_at(width, height, terminal_cursor_position()));
        }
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
        let rendered = if let Some(renderer) = renderer.as_mut() {
            let mut rendered = String::new();
            if let Ok((width, height)) = crossterm::terminal::size()
                && renderer.size() != (width.max(1), height.max(1))
            {
                rendered.push_str(&renderer.resize_at(width, height, terminal_cursor_position()));
            }
            rendered.push_str(&update(renderer));
            rendered
        } else {
            text.to_string()
        };
        write_render_transaction(&rendered, renderer.is_some());
    }

    pub fn render_turn_submitted(&self, status_line: &str) {
        self.start_live(status_line, LiveRenderer::start);
    }

    pub(crate) fn start_voice(&self, status_line: &str) {
        self.start_live(status_line, LiveRenderer::start_voice);
    }

    pub(crate) fn render_plain_text(&self, text: &str) {
        self.output(&sanitize_terminal_text(text));
    }

    fn start_live(&self, status_line: &str, start: fn(&mut LiveRenderer, &str) -> String) {
        if self.live_enabled
            && io::stdout().is_terminal()
            && let Ok((width, height)) = crossterm::terminal::size()
            && let Ok(mut renderer) = self.renderer.lock()
        {
            let mut live = LiveRenderer::new(width, height);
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
            self.output(&stream.push(text));
        }
    }

    pub fn finish_assistant_stream(&self) {
        if let Ok(mut stream) = self.assistant_stream.lock() {
            self.output(&stream.finish());
        }
    }

    pub fn render_new_message(&self, message: &AgentMessage) {
        match message {
            AgentMessage::System { .. } | AgentMessage::Tool(_) => {}
            AgentMessage::Monitor { content } => {
                self.output(&format!(
                    "\n[Monitor] {}\n\n",
                    sanitize_terminal_text(content)
                ));
            }
            AgentMessage::User { content } => {
                self.output(&format!("\n{}\n\n", sanitize_terminal_text(content)));
            }
            AgentMessage::UserWithImages { content, images } => {
                self.output(&format!(
                    "\n{}\n[attached {} image(s)]\n\n",
                    sanitize_terminal_text(content),
                    images.len()
                ));
            }
            AgentMessage::Assistant(assistant) => {
                if !assistant.content.trim().is_empty() {
                    self.output(&format!(
                        "\n{}\n",
                        self.format_assistant_content(&assistant.content)
                    ));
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
        calls.insert(
            call.id.clone(),
            ActiveToolCall {
                call: call.clone(),
                triggered_at: Local::now().format("%H:%M:%S").to_string(),
            },
        );
        // Without a live renderer (pipes / AGENT_NO_LIVE), emit only the final
        // result. Never commit a Running preview to permanent scrollback.
        self.transaction(|renderer| renderer.tool_start(call));
    }

    pub fn format_assistant_content(&self, content: &str) -> String {
        format_markdown(&sanitize_terminal_text(content))
    }

    pub fn format_tool_start(&self, call: &ToolCall) -> String {
        let title = tool_title(
            &call.name,
            VisualToolStatus::Running,
            Some(&Local::now().format("%H:%M:%S").to_string()),
        );
        let body = tool_call_body(call, false);
        format_panel(&title, &body)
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
        if result.name == "communicate" && context.number.is_none() {
            let elapsed = result
                .elapsed_ms
                .map(|elapsed_ms| format!(" ({})", format_elapsed(elapsed_ms)))
                .unwrap_or_default();
            let message = sanitize_terminal_text(result.content.trim());
            if let Some(preview) = preview_tool_output(&message)
                && let Ok(link) = full_text_link(&result.content, "Open full output")
            {
                return format!("{DIM}{ITALIC}{preview}…{elapsed}{RESET}\n{link}\n");
            }
            return format!("{DIM}{ITALIC}{message}{elapsed}{RESET}\n");
        }

        let exit_code = extract_shell_exit_code(&result.name, &result.content);
        let visual_status = visual_status(result.status.clone(), exit_code);
        let triggered_at = call
            .filter(|active| !active.triggered_at.is_empty())
            .map(|active| active.triggered_at.as_str());
        let title = tool_result_title(&result.name, visual_status, result.elapsed_ms, triggered_at);
        let mut body = call
            .map(|active| tool_call_body(&active.call, true))
            .unwrap_or_default();
        if let Some(number) = context.number {
            body.push(styled(DIM, &format!("Tool output #{number}")));
        }
        let result_content = sanitize_terminal_text(&remove_shell_exit_code_marker(
            &result.name,
            &result.content,
        ));
        if !result_content.trim().is_empty() {
            let preview = preview_tool_output(&result_content);
            if let Some(preview) = preview {
                if let Ok(link) = full_text_link(&result.content, "Open full output") {
                    let preview = format_tool_content(&result.name, &preview);
                    body.extend(preview.lines().map(str::to_string));
                    body.push(styled(DIM, "…"));
                    body.push(link);
                } else {
                    // Never hide output if the complete file cannot be created.
                    body.extend(
                        format_tool_content(&result.name, &result_content)
                            .lines()
                            .map(str::to_string),
                    );
                }
            } else {
                body.extend(
                    format_tool_content(&result.name, &result_content)
                        .lines()
                        .map(str::to_string),
                );
            }
        }
        if body.is_empty() {
            body.push(styled(DIM, ""));
        }
        format_panel(&title, &body)
    }
}

fn format_context_update(
    result: &ToolResult,
    call: Option<&ActiveToolCall>,
    update: ToolOutputUpdate<'_>,
) -> String {
    let title = tool_result_title(
        &result.name,
        visual_status(result.status.clone(), None),
        result.elapsed_ms,
        call.filter(|call| !call.triggered_at.is_empty())
            .map(|call| call.triggered_at.as_str()),
    );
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
    format_panel(&title, &body)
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

fn tool_title(name: &str, status: VisualToolStatus, triggered_at: Option<&str>) -> String {
    let name = sanitize_terminal_text(name);
    let triggered_at = triggered_at
        .map(|time| format!("  {}", styled(DIM, time)))
        .unwrap_or_default();
    let status_text = match status {
        VisualToolStatus::Running => styled(CYAN, "[> Running]"),
        VisualToolStatus::Done => styled(GREEN, "[OK Done]"),
        VisualToolStatus::Error(Some(code)) => styled(RED, &format!("[ERR Done ({code})]")),
        VisualToolStatus::Error(None) => styled(RED, "[ERR Done]"),
    };
    format!("{}  {status_text}{triggered_at}", styled(CYAN, &name))
}

fn tool_result_title(
    name: &str,
    status: VisualToolStatus,
    elapsed_ms: Option<u64>,
    triggered_at: Option<&str>,
) -> String {
    let mut title = tool_title(name, status, triggered_at);
    if let Some(elapsed_ms) = elapsed_ms {
        title.push_str(&format!("  {}", styled(DIM, &format_elapsed(elapsed_ms))));
    }
    title
}

fn format_elapsed(elapsed_ms: u64) -> String {
    if elapsed_ms < 1_000 {
        format!("{elapsed_ms}ms")
    } else if elapsed_ms < 10_000 {
        format!("{:.1}s", elapsed_ms as f64 / 1_000.0)
    } else {
        format!("{}s", (elapsed_ms + 500) / 1_000)
    }
}

fn tool_call_body(call: &ToolCall, link_full_text: bool) -> Vec<String> {
    format_args_lines(call, link_full_text)
        .into_iter()
        .map(|line| styled(DIM, &line))
        .collect()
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
        if field == (crate::agent::context_edit::TOOL_NAME, "keep") {
            continue;
        }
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
        let preview = if label.is_some() || field == ("communicate", "message") {
            preview_tool_output(&rendered)
        } else {
            None
        };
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
        let mut rendered_lines = rendered.lines();
        if let Some(first) = rendered_lines.next() {
            lines.push(format!("{key}={first}"));
            lines.extend(rendered_lines.map(str::to_string));
        } else {
            lines.push(format!("{key}="));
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
    Ok(format!("\x1b]8;;{url}\x1b\\{label}\x1b]8;;\x1b\\"))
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

fn format_panel(title: &str, body: &[String]) -> String {
    let width = crossterm::terminal::size()
        .map(|(width, _)| usize::from(width))
        .unwrap_or(PANEL_MAX_WIDTH + 1);
    format_panel_at_width(title, body, width)
}

pub fn format_panel_at_width(title: &str, body: &[String], width: usize) -> String {
    let terminal_max = width.saturating_sub(1).clamp(1, PANEL_MAX_WIDTH);
    // On narrow terminals use plain wrapped lines instead of forcing a panel
    // whose borders/title are wider than the screen.
    if terminal_max < PANEL_MIN_WIDTH {
        let mut out = String::from("\n");
        for line in std::iter::once(title).chain(body.iter().map(String::as_str)) {
            for line in wrap_visible(line, terminal_max) {
                out.push_str(&line);
                out.push_str(RESET);
                out.push('\n');
            }
        }
        return out;
    }
    let content_width = panel_content_width(title, body, terminal_max);
    let panel_width = content_width + PANEL_PADDING * 2 + 2;
    let title_prefix = format!("{}╭─ {title} ", GREY);
    let top_fill = panel_width
        .saturating_sub(visible_width(&title_prefix))
        .saturating_sub(1);

    let mut out = String::new();
    out.push('\n');
    out.push_str(&title_prefix);
    out.push_str(&"─".repeat(top_fill));
    out.push_str(&format!("╮{RESET}\n"));

    let body_lines = if body.is_empty() {
        vec![String::new()]
    } else {
        body.to_vec()
    };
    for line in body_lines {
        for line in wrap_visible(&line, content_width) {
            let padding = content_width.saturating_sub(visible_width(&line));
            out.push_str(&format!(
                "{GREY}│{RESET}{}{line}{}{}{GREY}│{RESET}\n",
                " ".repeat(PANEL_PADDING),
                " ".repeat(padding),
                " ".repeat(PANEL_PADDING)
            ));
        }
    }

    out.push_str(&format!(
        "{GREY}╰{}╯{RESET}\n",
        "─".repeat(panel_width.saturating_sub(2))
    ));
    out
}

fn panel_content_width(title: &str, body: &[String], terminal_max: usize) -> usize {
    let title_width = visible_width(title).saturating_add(2);
    let body_width = body
        .iter()
        .map(|line| visible_width(line))
        .max()
        .unwrap_or(0);
    title_width
        .max(body_width)
        .max(PANEL_MIN_WIDTH - PANEL_PADDING * 2 - 2)
        .min(terminal_max - PANEL_PADDING * 2 - 2)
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
    while !remaining.is_empty() {
        if remaining.starts_with("\x1b]8;;")
            && let Some(end) = remaining.find("\x1b\\")
        {
            line.push_str(&remaining[..end + 2]);
            remaining = &remaining[end + 2..];
            continue;
        }
        if remaining.starts_with("\x1b[")
            && let Some(end) = remaining.find('m')
        {
            line.push_str(&remaining[..=end]);
            remaining = &remaining[end + 1..];
            continue;
        }
        let grapheme = remaining.graphemes(true).next().expect("nonempty text");
        let width = grapheme.width();
        if visible > 0 && visible + width > max_width {
            out.push(std::mem::take(&mut line));
            visible = 0;
        }
        line.push_str(grapheme);
        visible += width;
        remaining = &remaining[grapheme.len()..];
    }
    if !line.is_empty() || out.is_empty() {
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
    let formatted = termimad::FmtText::from_text(&skin, text, Some(width));
    let mut rendered = formatted.to_string();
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
