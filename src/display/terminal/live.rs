//! A transient footer over an append-only, normal-screen transcript.
//!
//! Before writing output we erase the footer, write normally, and reserve space
//! with ordinary full-screen line feeds. No partial scroll region, reverse
//! scrolling, or cursor-up deletion of durable output is used. A small terminal
//! parser tracks cursor/wrap/SGR state across streamed chunks; it is not a second
//! scrollback buffer. The real terminal owns the transcript.
use unicode_segmentation::UnicodeSegmentation;
use unicode_width::UnicodeWidthStr;

use super::spawn_activity::{Change, SpawnRows};
use crate::tools::SpawnActivity;

use super::{
    CYAN, DIM, RESET, SPINNER_FRAMES, ToolEntry, VisualToolStatus, char_byte_index,
    fit_footer_status, footer_session_line, styled, truncate_to_width, working_input_preview,
};

fn wrap_preview(text: &str, width: usize) -> Vec<String> {
    let mut lines = vec![String::new()];
    for grapheme in text.graphemes(true) {
        if lines.last().expect("one line").width() + grapheme.width() > width {
            lines.push(String::new());
        }
        if grapheme.width() <= width {
            lines.last_mut().expect("one line").push_str(grapheme);
        }
    }
    lines
}

pub struct LiveRenderer {
    terminal: vt100::Parser,
    width: u16,
    height: u16,
    active: bool,
    show_input: bool,
    status: String,
    session_id: String,
    input: String,
    cursor: usize,
    mode: String,
    prompt: String,
    frame: usize,
    running_tools: Vec<(String, String, Option<String>)>,
    spawn_rows: SpawnRows,
}

impl std::fmt::Debug for LiveRenderer {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("LiveRenderer")
            .field("size", &self.size())
            .field("active", &self.active)
            .finish_non_exhaustive()
    }
}

impl LiveRenderer {
    pub fn new(width: u16, height: u16) -> Self {
        let width = width.max(1);
        let height = height.max(1);
        Self {
            terminal: vt100::Parser::new(height, width, 0),
            width,
            height,
            active: false,
            show_input: true,
            status: String::new(),
            session_id: String::new(),
            input: String::new(),
            cursor: 0,
            mode: "INSERT".into(),
            prompt: super::working_directory_prompt(),
            frame: 0,
            running_tools: Vec::new(),
            spawn_rows: SpawnRows::default(),
        }
    }

    pub fn with_session_id(mut self, session_id: &str) -> Self {
        self.session_id = session_id.to_owned();
        self
    }

    pub fn size(&self) -> (u16, u16) {
        (self.width, self.height)
    }

    pub fn start(&mut self, status: &str) -> String {
        self.start_at(status, None)
    }

    pub(super) fn start_at(&mut self, status: &str, cursor: Option<(u16, u16)>) -> String {
        self.start_with_input(status, true, cursor)
    }

    pub fn start_voice(&mut self, status: &str) -> String {
        self.start_with_input(status, false, None)
    }

    fn start_with_input(
        &mut self,
        status: &str,
        show_input: bool,
        cursor: Option<(u16, u16)>,
    ) -> String {
        self.show_input = show_input;
        self.active = true;
        self.status = status.into();
        // The submitted prompt already ends on a fresh row. Restore it after
        // resetting scroll margins (which homes the cursor). If the terminal
        // cannot report its position, scroll a fresh row into view as before.
        let prefix = match cursor {
            Some((0, row)) if row < self.height => format!("\x1b[?25l\x1b[r\x1b[{};1H", row + 1),
            _ => format!("\x1b[?25l\x1b[r\x1b[{};1H\r\n", self.height),
        };
        self.terminal.process(prefix.as_bytes());
        format!("{prefix}{}", self.draw())
    }

    fn restore_cursor(&self) -> String {
        let screen = self.terminal.screen();
        let mut out = String::from_utf8_lossy(&screen.cursor_state_formatted()).into_owned();
        out.push_str(&String::from_utf8_lossy(&screen.attributes_formatted()));
        out.push_str("\x1b[?25l");
        out
    }

    fn clear(&self) -> String {
        let row = self.terminal.screen().cursor_position().0;
        if row + 1 >= self.height {
            return String::new();
        }
        format!("{RESET}\x1b[{};1H\x1b[J{}", row + 2, self.restore_cursor())
    }

    pub fn input_lines(&self) -> Vec<String> {
        if !self.show_input || self.height < 4 || self.width < 6 {
            return Vec::new();
        }
        // Leave a spare column so drawing the footer never triggers autowrap.
        let width = usize::from(self.width - 3);
        let max_rows = usize::from(self.height.saturating_sub(4).clamp(1, 6));
        let indicator = if self.mode == "NORMAL" { "〉" } else { ": " };
        let prompt = truncate_to_width(&working_input_preview(&self.prompt), width / 2);
        let prefix = format!("{prompt}{indicator}");
        let split = char_byte_index(&self.input, self.cursor);
        // Preserve explicit newlines; sanitize all other terminal controls.
        let clean = |text: &str| {
            text.split('\n')
                .map(working_input_preview)
                .collect::<Vec<_>>()
                .join("\n")
        };
        let marked = format!(
            "{}│{}",
            clean(&self.input[..split]),
            clean(&self.input[split..])
        );
        let mut lines = vec![truncate_to_width(&prefix, width.saturating_sub(1))];
        let mut cursor_row = 0;
        // The marker is tracked by its offset, not by searching for a glyph the
        // user may also have typed. Grapheme segmentation keeps emoji and
        // combining characters together when wrapping.
        let marker_offset = clean(&self.input[..split]).len();
        for (offset, grapheme) in marked.grapheme_indices(true) {
            if grapheme == "\n" {
                lines.push(String::new());
                continue;
            }
            let grapheme_width = grapheme.width();
            if lines.last().expect("one line").width() + grapheme_width > width {
                lines.push(String::new());
            }
            if offset == marker_offset {
                cursor_row = lines.len() - 1;
            }
            if grapheme_width <= width {
                lines.last_mut().expect("one line").push_str(grapheme);
            }
        }
        let first = cursor_row.saturating_sub(max_rows - 1);
        lines
            .into_iter()
            .skip(first)
            .take(max_rows)
            .enumerate()
            .map(|(index, line)| {
                let indicator = if index == 0 {
                    SPINNER_FRAMES[self.frame % SPINNER_FRAMES.len()]
                } else {
                    " "
                };
                format!("{indicator} {line}")
            })
            .collect()
    }

    /// Running calls never enter the terminal's durable transcript. Keep a
    /// stable order and update by ID so overlapping calls complete independently.
    pub fn tool_start(&mut self, call: &crate::agent::ToolCall) -> String {
        self.tool_start_at(call, None)
    }

    pub(super) fn tool_start_at(
        &mut self,
        call: &crate::agent::ToolCall,
        time: Option<&str>,
    ) -> String {
        let mut out = self.clear();
        let entry = ToolEntry::new(&call.name, Some(call), None);
        let summary = entry.heading(VisualToolStatus::Running, false);
        let metadata = entry.metadata(time, None, None);
        let details = std::iter::once(metadata)
            .chain(entry.details(false))
            .filter(|line| !line.is_empty())
            .map(|line| format!("  {}", working_input_preview(&line)))
            .collect::<Vec<_>>()
            .join("\n");
        let details = (!details.is_empty()).then_some(details);
        if let Some((_, preview, old_details)) = self
            .running_tools
            .iter_mut()
            .find(|(id, _, _)| id == &call.id)
        {
            *preview = summary;
            *old_details = details;
        } else {
            self.running_tools.push((call.id.clone(), summary, details));
        }
        out.push_str(&self.draw());
        out
    }

    pub fn tool_result(&mut self, id: &str, completed: &str) -> String {
        self.spawn_rows.close(id);
        self.running_tools
            .retain(|(running_id, _, _)| running_id != id);
        self.output(completed)
    }

    /// Render an update in the transient area, or commit a single summary line.
    pub fn spawn_activity(&mut self, activity: &SpawnActivity) -> String {
        if !self.active {
            return String::new();
        }
        match self.spawn_rows.update(activity, usize::from(self.width)) {
            Change::None => String::new(),
            Change::Redraw => {
                let mut out = self.clear();
                out.push_str(&self.draw());
                out
            }
            Change::Complete(summary) => {
                let prefix = if self.terminal.screen().cursor_position().1 > 0 {
                    "\n"
                } else {
                    ""
                };
                self.output(&format!("{RESET}{prefix}{summary}\n"))
            }
        }
    }

    fn activity_lines(&self, input_rows: usize) -> Vec<String> {
        // Preserve the input viewport, status, separator, and an output row.
        let budget = usize::from(self.height).saturating_sub(input_rows + 3);
        let spawn_budget = budget.saturating_sub(usize::from(!self.running_tools.is_empty()));
        let spawn = self
            .spawn_rows
            .lines(spawn_budget, usize::from(self.width - 1));
        let mut lines = self.tool_lines(budget - spawn.len());
        lines.extend(spawn);
        lines
    }

    fn tool_lines(&self, budget: usize) -> Vec<String> {
        if budget == 0 {
            return Vec::new();
        }
        let width = usize::from(self.width - 1);
        let mut lines = Vec::new();
        let mut shown = 0;
        for (id, summary, details) in &self.running_tools {
            // Child rows already identify the tasks; do not repeat the raw spawn arguments.
            let details = details.as_ref().filter(|_| !self.spawn_rows.contains(id));
            // Reserve space for the arguments and an overflow indicator for other calls.
            let remaining = self.running_tools.len() - shown - 1;
            let reserved = usize::from(remaining > 0) + usize::from(details.is_some());
            if lines.len() + 1 + usize::from(remaining > 0) > budget {
                break;
            }
            let summary_rows = wrap_preview(summary, width);
            let available = budget.saturating_sub(lines.len() + reserved).max(1);
            if summary_rows.len() > available {
                lines.extend(summary_rows.into_iter().take(available));
                if let Some(last) = lines.last_mut() {
                    *last = format!("{}…", truncate_to_width(last, width.saturating_sub(1)));
                }
            } else {
                lines.extend(summary_rows);
            }
            if let Some(details) = details
                && lines.len() < budget.saturating_sub(usize::from(remaining > 0))
            {
                let detail_rows: Vec<_> = details
                    .lines()
                    .flat_map(|line| wrap_preview(line, width))
                    .collect();
                let available = budget - lines.len() - usize::from(remaining > 0);
                if detail_rows.len() > available {
                    lines.extend(detail_rows.into_iter().take(available));
                    if let Some(last) = lines.last_mut() {
                        *last = format!("{}…", truncate_to_width(last, width.saturating_sub(1)));
                    }
                } else {
                    lines.extend(detail_rows);
                }
            }
            shown += 1;
        }
        if shown < self.running_tools.len() {
            lines.push(truncate_to_width(
                &format!(
                    "› … {} more tools running",
                    self.running_tools.len() - shown
                ),
                width,
            ));
        }
        lines
    }

    fn draw(&mut self) -> String {
        if !self.active {
            return String::new();
        }
        let lines = self.input_lines();
        if self.height < 4 || self.width < 6 {
            return self.restore_cursor();
        }
        let activity = self.activity_lines(lines.len());
        let activity_rows = activity.len() as u16;
        let width = usize::from(self.width - 1);
        // Only use spare space: never evict activity, input or the transcript cursor.
        let (row, col) = self.terminal.screen().cursor_position();
        // A newline-terminated response already leaves a blank cursor row.
        let separator = u16::from(col != 0 || activity_rows != 0);
        let mut reserve = lines.len() as u16 + activity_rows + 1 + separator;
        let session_line = if reserve + 1 < self.height {
            footer_session_line(&self.session_id, width)
        } else {
            None
        };
        reserve += u16::from(session_line.is_some());
        let available = self.height - row - 1;
        let mut out = String::new();
        if available < reserve {
            let growth = reserve - available;
            // Ordinary LF at the full-screen bottom preserves native scrollback.
            let scroll = format!("\x1b[{};1H{}", self.height, "\r\n".repeat(growth as usize));
            out.push_str(&scroll);
            self.terminal.process(scroll.as_bytes());
            let new_row = row.saturating_sub(growth);
            let reposition = format!("\x1b[{};{}H", new_row + 1, col.min(self.width - 1) + 1);
            self.terminal.process(reposition.as_bytes());
            // CUP cancels pending wrap. Re-draw the final cell to restore it.
            if col >= self.width {
                let mut cell_col = self.width - 1;
                if self
                    .terminal
                    .screen()
                    .cell(new_row, cell_col)
                    .is_some_and(|cell| cell.is_wide_continuation())
                {
                    cell_col = cell_col.saturating_sub(1);
                }
                let cell = self
                    .terminal
                    .screen()
                    .cell(new_row, cell_col)
                    .map(|cell| cell.contents().to_string())
                    .unwrap_or_default();
                let wrap = format!("\x1b[{};{}H{cell}", new_row + 1, cell_col + 1);
                self.terminal.process(wrap.as_bytes());
            }
        }
        let row = self.terminal.screen().cursor_position().0;
        out.push_str(&format!("{RESET}\x1b[{};1H\x1b[J", row + 2));
        for (index, line) in activity.iter().enumerate() {
            let line = if let Some(rest) = line.strip_prefix('›') {
                format!("{}{rest}", styled(CYAN, "›"))
            } else if line.starts_with("[Spawn ") {
                styled(CYAN, line)
            } else {
                line.clone()
            };
            out.push_str(&format!("\x1b[{};1H{line}{RESET}", row + 2 + index as u16));
        }
        let status_row = row + 2 + activity_rows + separator;
        let status = fit_footer_status(&working_input_preview(&self.status), width);
        out.push_str(&format!("\x1b[{status_row};1H{DIM}{status}{RESET}"));
        let mut next_row = status_row + 1;
        if let Some(id) = session_line {
            out.push_str(&format!("\x1b[{next_row};1H{id}"));
            next_row += 1;
        }
        for line in lines {
            out.push_str(&format!("\x1b[{next_row};1H\x1b[0;36m{line}{RESET}"));
            next_row += 1;
        }
        out.push_str(&self.restore_cursor());
        out
    }

    pub fn output(&mut self, text: &str) -> String {
        let mut out = self.begin_output(text);
        out.push_str(&self.draw());
        out
    }

    pub(super) fn begin_output(&mut self, text: &str) -> String {
        let mut out = self.clear();
        // The Unix input mode retains OPOST; explicit CRLF also works in raw
        // mode and in the terminal-state parser. Extra CR from ONLCR is harmless.
        let text = text.replace('\n', "\r\n");
        self.terminal.process(text.as_bytes());
        out.push_str(&text);
        out
    }

    pub(super) fn resume_after_image(&mut self, cursor: Option<(u16, u16)>) -> String {
        // The image protocol moves the real cursor by a variable number of
        // rows. The vt100 parser doesn't know about graphics.
        let (mut out, pos) = match cursor {
            Some((col, row)) => (
                String::new(),
                format!(
                    "\x1b[{};{}H",
                    row.min(self.height - 1) + 1,
                    col.min(self.width - 1) + 1
                ),
            ),
            // Do not risk erasing image rows if the cursor query failed.
            None => {
                let pos = format!("\x1b[{};1H\r\n", self.height);
                (pos.clone(), pos)
            }
        };
        self.terminal.process(pos.as_bytes());
        out.push_str(&self.draw());
        out
    }

    pub fn status(&mut self, status: &str) -> String {
        let mut out = self.clear();
        self.status = status.into();
        out.push_str(&self.draw());
        out
    }

    pub fn input(&mut self, input: &str, cursor: usize, mode: &str, prompt: &str) -> String {
        let mut out = self.clear();
        self.input = input.into();
        self.cursor = cursor;
        self.mode = mode.into();
        self.prompt = prompt.into();
        out.push_str(&self.draw());
        out
    }

    pub fn spinner(&mut self, frame: usize) -> String {
        self.frame = frame;
        self.draw()
    }

    pub fn resize(&mut self, width: u16, height: u16) -> String {
        self.resize_at(width, height, None)
    }

    /// The runtime supplies the terminal's actual cursor after reflow, rather
    /// than guessing how a particular emulator resized its screen.
    pub fn resize_at(&mut self, width: u16, height: u16, cursor: Option<(u16, u16)>) -> String {
        let (width, height) = (width.max(1), height.max(1));
        if (width, height) == self.size() {
            return String::new();
        }
        self.width = width;
        self.height = height;
        self.terminal.screen_mut().set_size(height, width);
        if let Some((col, row)) = cursor {
            self.terminal.process(
                format!(
                    "\x1b[{};{}H",
                    row.min(height - 1) + 1,
                    col.min(width - 1) + 1
                )
                .as_bytes(),
            );
        }
        let mut out = self.clear();
        out.push_str(&self.draw());
        out
    }

    pub fn finish(&mut self) -> String {
        let mut out = self.clear();
        self.active = false;
        self.running_tools.clear();
        self.spawn_rows = SpawnRows::default();
        // A streamed final response need not end in LF. Keep the next prompt
        // and session-id line separate from the final assistant text.
        if self.terminal.screen().cursor_position().1 > 0 {
            out.push_str("\r\n");
        }
        out.push_str("\x1b[0m\x1b[?25h");
        out
    }
}

#[cfg(test)]
mod image_tests {
    use super::*;

    #[test]
    fn redraw_after_external_image_does_not_erase_image_rows() {
        let mut renderer = LiveRenderer::new(40, 16);
        renderer.start_at("Working", Some((0, 0)));
        let committed = renderer.begin_output("A preview\n");
        assert!(!committed.contains("Working"));
        let redrawn = renderer.resume_after_image(Some((0, 9)));
        assert!(redrawn.contains("\x1b[11;1H\x1b[J"));
        assert!(redrawn.contains("Working"));
        assert_eq!(renderer.terminal.screen().cursor_position(), (9, 0));
    }
}
