use agent_rs::agent::{ToolCall, ToolResult, ToolStatus};
use agent_rs::display::TerminalDisplay;
use serde_json::json;

fn has_trigger_time(text: &str) -> bool {
    text.split_whitespace().any(|word| {
        let bytes = word.as_bytes();
        bytes.len() == 8
            && bytes[2] == b':'
            && bytes[5] == b':'
            && bytes
                .iter()
                .enumerate()
                .all(|(index, byte)| matches!(index, 2 | 5) || byte.is_ascii_digit())
    })
}

fn strip_ansi(text: &str) -> String {
    let mut out = String::new();
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\x1b' {
            if chars.peek() == Some(&']') {
                chars.next();
                while let Some(next) = chars.next() {
                    if next == '\x07' || (next == '\x1b' && chars.peek() == Some(&'\\')) {
                        if next == '\x1b' {
                            chars.next();
                        }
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
#[test]
fn assistant_markdown_renders_common_markdown_features() {
    let display = TerminalDisplay::new();
    let rendered = display.format_assistant_content(
        "# Title\n\nBefore **bold** and `inline`.\n\n- one\n- two\n\n```rust\nfn main() {\n    println!(\"hi\");\n}\n```\nAfter",
    );
    let plain = strip_ansi(&rendered);

    assert!(plain.contains("Title"));
    assert!(plain.contains("Before bold and inline."));
    assert!(plain.contains("one"));
    assert!(plain.contains("two"));
    assert!(plain.contains("fn main"));
    assert!(plain.contains("println!"));
    assert!(plain.contains("After"));
    assert!(!plain.contains("```"));
    assert!(
        rendered.contains("\x1b[38;2;"),
        "fenced code should be syntax-highlighted with syntect true-color ANSI"
    );
    assert_ne!(
        rendered, plain,
        "markdown renderer should apply terminal styling"
    );
}

#[test]
fn assistant_markdown_links_keep_visible_destinations_in_replay_and_stream() {
    use agent_rs::display::terminal::AssistantMarkdownStream;

    let source = "See [docs](https://example.com/docs) and [local](./README.md).\n";
    let replay = TerminalDisplay::new().format_assistant_content(source);
    let plain = strip_ansi(&replay);
    assert!(plain.contains("docs"), "{plain:?}");
    assert!(plain.contains("https://example.com/docs"), "{plain:?}");
    assert!(plain.contains("./README.md"), "{plain:?}");
    assert!(!plain.contains("](https://"), "{plain:?}");
    let mut stream = AssistantMarkdownStream::default();
    let mut rendered = String::new();
    for character in source.chars() {
        rendered.push_str(&stream.push(&character.to_string()));
    }
    rendered.push_str(&stream.finish());
    assert_eq!(rendered, replay);
    let protected = TerminalDisplay::new().format_assistant_content(
        "`[not a link](https://example.com)` and [漢字🙂](https://example.com/a_(b))",
    );
    let plain = strip_ansi(&protected);
    assert!(
        plain.contains("[not a link](https://example.com)"),
        "{plain:?}"
    );
    assert!(
        plain.contains("漢字🙂 (https://example.com/a_(b))"),
        "{plain:?}"
    );
}

#[test]
fn assistant_markdown_links_are_clickable_and_safe() {
    use agent_rs::display::terminal::AssistantMarkdownStream;

    let source = "See [docs](https://example.com/docs) and [local](./README.md).\n";
    let replay = TerminalDisplay::new().format_assistant_content(source);
    assert!(
        replay.contains("\x1b]8;;https://example.com/docs\x1b\\docs\x1b]8;;\x1b\\"),
        "{replay:?}"
    );
    assert!(!replay.contains("\x1b]8;;./README.md"));
    let mut stream = AssistantMarkdownStream::default();
    let mut rendered = String::new();
    for character in source.chars() {
        rendered.push_str(&stream.push(&character.to_string()));
    }
    rendered.push_str(&stream.finish());
    assert_eq!(rendered, replay);

    let protected = TerminalDisplay::new().format_assistant_content(
        "`[not a link](https://example.com)` [漢字🙂](https://example.com/a_(b)) [bad](javascript:alert(1))",
    );
    assert!(
        protected.contains("\x1b]8;;https://example.com/a_(b)\x1b\\漢字🙂\x1b]8;;\x1b\\"),
        "{protected:?}"
    );
    assert!(!protected.contains("\x1b]8;;javascript:"), "{protected:?}");
    assert_eq!(protected.matches("\x1b]8;;").count(), 2, "{protected:?}");
    let multiple = TerminalDisplay::new()
        .format_assistant_content("[first](https://example.com/1) [second](https://example.com/2)");
    assert!(
        multiple.contains("\x1b]8;;https://example.com/1\x1b\\first\x1b]8;;\x1b\\"),
        "{multiple:?}"
    );
    assert!(
        multiple.contains("\x1b]8;;https://example.com/2\x1b\\second\x1b]8;;\x1b\\"),
        "{multiple:?}"
    );
    assert_eq!(multiple.matches("\x1b]8;;").count(), 4);
}

#[test]
fn assistant_strikethrough_renders_in_replay_and_stream() {
    use agent_rs::display::terminal::AssistantMarkdownStream;

    let source = "Keep ~~obsolete~~ and `~~literal~~` intact.\n";
    let replay = TerminalDisplay::new().format_assistant_content(source);
    assert_eq!(
        strip_ansi(&replay),
        "Keep obsolete and ~~literal~~ intact.\n"
    );
    assert!(replay.contains("\x1b[9mobsolete"), "{replay:?}");
    let mut stream = AssistantMarkdownStream::default();
    let mut rendered = String::new();
    for character in source.chars() {
        rendered.push_str(&stream.push(&character.to_string()));
    }
    rendered.push_str(&stream.finish());
    assert_eq!(rendered, replay);
}

#[test]
fn assistant_tables_align_and_stream_without_raw_markdown() {
    use agent_rs::display::terminal::AssistantMarkdownStream;

    let source =
        "Before\n\n| Name | Value |\n| :--- | ---: |\n| 漢字 | 42 |\n| test | 7 |\n\nAfter\n";
    let replay = TerminalDisplay::new().format_assistant_content(source);
    let plain = strip_ansi(&replay);
    assert!(plain.contains("Before"));
    assert!(plain.contains("After"));
    assert!(!plain.contains(":---"), "{plain:?}");
    let rows: Vec<_> = plain
        .lines()
        .filter(|line| line.contains("漢字") || line.contains("test") || line.contains("Name"))
        .collect();
    assert_eq!(rows.len(), 3, "{plain:?}");
    let separators: Vec<_> = rows
        .iter()
        .map(|row| {
            row.match_indices('│')
                .map(|(index, _)| row[..index].width())
                .collect::<Vec<_>>()
        })
        .collect();
    assert!(separators[0].len() >= 3, "{plain:?}");
    assert_eq!(separators[0], separators[1]);
    assert_eq!(separators[1], separators[2]);
    let mut stream = AssistantMarkdownStream::default();
    let mut rendered = String::new();
    for character in source.chars() {
        rendered.push_str(&stream.push(&character.to_string()));
    }
    rendered.push_str(&stream.finish());
    assert_eq!(rendered, replay);
}

#[test]
fn assistant_tables_have_horizontal_borders_between_logical_rows() {
    use agent_rs::display::terminal::AssistantMarkdownStream;
    let detail = "A long detail that should wrap onto multiple physical lines without getting a rule through the middle of its cell. ".repeat(4);
    let source = format!(
        "Before\n\n| Person | Detail |\n| :--- | ---: |\n| Alice | {detail}|\n| Bob | short |\n\nAfter\n"
    );
    let replay = TerminalDisplay::new().format_assistant_content(&source);
    let plain = strip_ansi(&replay);
    let table: Vec<_> = plain
        .lines()
        .filter(|line| line.contains(['│', '─', '┌', '└']))
        .collect();
    assert!(table.first().unwrap().starts_with('┌'), "{plain}");
    assert!(table.last().unwrap().starts_with('└'), "{plain}");
    assert_eq!(
        table.iter().filter(|line| line.starts_with('├')).count(),
        2,
        "{plain}"
    );
    let alice = table
        .iter()
        .position(|line| line.contains("Alice"))
        .unwrap();
    let bob = table.iter().position(|line| line.contains("Bob")).unwrap();
    assert!(bob > alice + 2, "{plain}");
    assert_eq!(table[alice + 1].starts_with('│'), true, "{plain}");
    assert!(table[bob - 1].starts_with('├'), "{plain}");
    assert!(
        plain
            .lines()
            .all(|line| line.width() < usize::from(termimad::terminal_size().0)),
        "{plain}"
    );
    let mut stream = AssistantMarkdownStream::default();
    let mut rendered = String::new();
    for ch in source.chars() {
        rendered.push_str(&stream.push(&ch.to_string()));
    }
    rendered.push_str(&stream.finish());
    assert_eq!(rendered, replay);
}

#[test]
fn wide_assistant_table_cells_wrap_without_breaking_columns() {
    use agent_rs::display::terminal::AssistantMarkdownStream;

    let description = "A long explanation with several words that must wrap within this cell rather than pushing the next column off screen. ".repeat(8);
    let source = format!(
        "| Name | Description |\n| --- | --- |\n| 漢字 | {description}|\n| next | short |\n"
    );
    let replay = TerminalDisplay::new().format_assistant_content(&source);
    let plain = strip_ansi(&replay);
    assert!(plain.contains("off screen."), "{plain}");
    let rows: Vec<_> = plain.lines().filter(|line| line.contains('│')).collect();
    assert!(rows.len() > 4, "{plain}");
    let separators: Vec<_> = rows
        .iter()
        .map(|row| {
            row.match_indices('│')
                .map(|(i, _)| row[..i].width())
                .collect::<Vec<_>>()
        })
        .collect();
    assert!(separators.iter().all(|s| *s == separators[0]), "{plain}");
    let width = usize::from(termimad::terminal_size().0);
    assert!(plain.lines().all(|line| line.width() < width), "{plain}");

    let mut stream = AssistantMarkdownStream::default();
    let mut rendered = String::new();
    for character in source.chars() {
        rendered.push_str(&stream.push(&character.to_string()));
    }
    rendered.push_str(&stream.finish());
    assert_eq!(rendered, replay);
}

#[test]
fn long_assistant_table_columns_leave_room_for_shorter_columns() {
    use agent_rs::display::terminal::AssistantMarkdownStream;

    let width = usize::from(termimad::terminal_size().0);
    let details = "Details about the rollout and the expected results. ".repeat(width);
    let follow_up = "Check the metrics and update the documentation. ".repeat(width / 2);
    let source = format!(
        "| Details | Follow-up | Current status | ID |\n| --- | --- | --- | ---: |\n| {details}| {follow_up}| Ready for review | 7 |\n"
    );
    let replay = TerminalDisplay::new().format_assistant_content(&source);
    let plain = strip_ansi(&replay);
    let header = plain.lines().find(|line| line.starts_with('│')).unwrap();
    let cells: Vec<_> = header.split('│').skip(1).take(4).collect();
    assert_eq!(cells.len(), 4, "{header}");
    assert_eq!(cells[2].trim(), "Current status", "{header}");
    assert_eq!(cells[3].width(), 3, "compact IDs need no extra width");
    assert!(cells[0].width().abs_diff(cells[1].width()) <= 1, "{header}");
    assert!(plain.contains("Ready for review"));
    assert!(plain.lines().all(|line| line.width() < width));

    let mut stream = AssistantMarkdownStream::default();
    let mut streamed = String::new();
    for chunk in source.as_bytes().chunks(19) {
        streamed.push_str(&stream.push(std::str::from_utf8(chunk).unwrap()));
    }
    streamed.push_str(&stream.finish());
    assert_eq!(streamed, replay);
}

#[test]
fn assistant_table_with_long_links_keeps_each_physical_row_within_width() {
    let source = "| Item | Long link | Description |\n| --- | --- | --- |\n| Documentation | [A very long documentation link](https://docs.example.com/guides/getting-started/configuration/advanced-options?environment=production&feature=table-rendering&display=wide-cells) | A link with a long path and several query parameters. |\n| Report | [A lengthy report URL](https://reports.example.org/2026/03/analysis-of-very-wide-markdown-tables-and-how-long-hyperlinks-render-in-terminal-output) | Tests a long label and descriptive text that may wrap together. |\n| Download | [Download the example archive](https://downloads.example.net/releases/stable/2026/03/example-archive-with-an-especially-long-filename-and-version-number-1.2.3.tar.gz) | Tests a long filename in a link. |\n";
    let rendered = TerminalDisplay::new().format_assistant_content(source);
    let plain = strip_ansi(&rendered);
    let width = usize::from(termimad::terminal_size().0);
    assert!(plain.lines().all(|line| line.width() < width), "{plain}");
    let rows: Vec<_> = plain.lines().filter(|line| line.contains('│')).collect();
    assert!(rows.len() > 5, "{plain}");
    let borders: Vec<_> = rows
        .iter()
        .map(|row| {
            row.match_indices('│')
                .map(|(i, _)| row[..i].width())
                .collect::<Vec<_>>()
        })
        .collect();
    assert!(borders.iter().all(|b| b == &borders[0]), "{plain}");
    assert!(
        !rendered.contains("\x1b]8;;"),
        "table links should not corrupt cell widths"
    );
    let mut stream = agent_rs::display::terminal::AssistantMarkdownStream::default();
    let mut streamed = String::new();
    for chunk in source.as_bytes().chunks(7) {
        streamed.push_str(&stream.push(std::str::from_utf8(chunk).unwrap()));
    }
    streamed.push_str(&stream.finish());
    assert_eq!(streamed, rendered);
    let outside =
        TerminalDisplay::new().format_assistant_content("[outside](https://example.com)\n\n");
    assert!(outside.contains("\x1b]8;;https://example.com"));
}

#[test]
fn streaming_table_waits_for_final_row_to_choose_consistent_column_widths() {
    use agent_rs::display::terminal::AssistantMarkdownStream;

    let source = "| Name | Value |\n| --- | --- |\n| short | 1 |\n| a much longer final name | 200";
    let mut stream = AssistantMarkdownStream::default();
    let mut rendered = String::new();
    for line in source.split_inclusive('\n') {
        rendered.push_str(&stream.push(line));
    }
    assert!(rendered.is_empty(), "table must be buffered: {rendered:?}");
    rendered.push_str(&stream.finish());
    let replay = TerminalDisplay::new().format_assistant_content(source);
    assert_eq!(rendered, replay.trim_end_matches('\n'));
    let plain = strip_ansi(&rendered);
    let rows: Vec<_> = plain.lines().filter(|line| line.contains('│')).collect();
    assert!(rows.len() >= 3, "{plain}");
    let borders: Vec<_> = rows
        .iter()
        .map(|row| {
            row.match_indices('│')
                .map(|(i, _)| row[..i].width())
                .collect::<Vec<_>>()
        })
        .collect();
    assert!(borders.iter().all(|b| b == &borders[0]), "{plain}");
}

#[test]
fn streamed_tables_without_outer_pipes_and_lone_pipe_prose() {
    use agent_rs::display::terminal::AssistantMarkdownStream;
    let display = TerminalDisplay::new();
    for source in [
        "Name | Value\n--- | ---\nAlice | 10\nBob | 20\n",
        "Name | Value\n--- | ---\nAlice | 10\nBob | 20",
        "ordinary | prose\nnext line\n",
    ] {
        let mut stream = AssistantMarkdownStream::default();
        let mut rendered = String::new();
        for character in source.chars() {
            rendered.push_str(&stream.push(&character.to_string()));
        }
        rendered.push_str(&stream.finish());
        assert_eq!(
            rendered,
            display
                .format_assistant_content(source)
                .trim_end_matches('\n')
                .to_string()
                + if source.ends_with('\n') { "\n" } else { "" },
            "{source}"
        );
    }
}

#[test]
fn streamed_prose_renders_inline_markdown_across_chunks() {
    use agent_rs::display::terminal::AssistantMarkdownStream;

    let display = TerminalDisplay::new();
    for source in [
        "Use `code`, **bold**, and _italics_.\n",
        "Start **bold\ncontinues** after.\n",
        "Paragraph with `inline` and **strong**.\n\nNext _line_.",
    ] {
        let mut stream = AssistantMarkdownStream::default();
        let mut rendered = String::new();
        for character in source.chars() {
            rendered.push_str(&stream.push(&character.to_string()));
        }
        rendered.push_str(&stream.finish());
        assert_eq!(
            rendered,
            display
                .format_assistant_content(source)
                .trim_end_matches('\n')
                .to_string()
                + if source.ends_with('\n') { "\n" } else { "" },
            "{source}"
        );
        assert!(!strip_ansi(&rendered).contains("**"), "{rendered}");
    }
}

#[test]
fn replay_inline_markdown_uses_distinct_terminal_styles() {
    let rendered = TerminalDisplay::new().format_assistant_content("`code` **bold** _italic_");
    assert_eq!(strip_ansi(&rendered).trim(), "code bold italic");
    assert!(
        rendered.contains("\x1b[48;5;"),
        "inline code has no background: {rendered:?}"
    );
    assert!(
        rendered.contains("\x1b[1m"),
        "bold has no style: {rendered:?}"
    );
    assert!(
        rendered.contains("\x1b[3m"),
        "italic has no style: {rendered:?}"
    );
    let protected = TerminalDisplay::new().format_assistant_content(
        "`_literal_` escaped \\_word\\_ and some_identifier plus _italic_",
    );
    assert!(
        strip_ansi(&protected)
            .contains("_literal_ escaped \\_word\\_ and some_identifier plus italic"),
        "{protected:?}"
    );
    assert!(protected.contains("\x1b[3m"));
}

#[test]
fn streamed_fences_render_like_replay_across_chunk_boundaries() {
    use agent_rs::display::terminal::AssistantMarkdownStream;

    let display = TerminalDisplay::new();
    for source in [
        "```python\nprint('hello')\n```",
        "~~~~rust\nfn main() {}\n~~~\n~~~~\n",
        "```unknown\n漢字🙂\n```\n",
        "```python\nprint('unfinished')",
        "```\nliteral ``` inside code\n```\n",
        "   ```rust\n   fn main() {}\n   ```\n",
    ] {
        let mut stream = AssistantMarkdownStream::default();
        let mut rendered = String::new();
        for character in source.chars() {
            let delta = stream.push(&character.to_string());
            assert!(!delta.contains("```python"), "raw fence leaked: {delta}");
            rendered.push_str(&delta);
        }
        rendered.push_str(&stream.finish());
        assert_eq!(
            rendered,
            display.format_assistant_content(source),
            "{source}"
        );
        assert_eq!(stream.push("next response"), "");
        assert_eq!(
            stream.finish(),
            display
                .format_assistant_content("next response")
                .trim_end_matches('\n')
        );
    }
}

#[test]
fn streaming_prose_waits_for_complete_lines_and_preserves_fence_like_text() {
    use agent_rs::display::terminal::AssistantMarkdownStream;

    let display = TerminalDisplay::new();
    for source in [
        "ordinary prose",
        "inline ``` is not a block\n",
        "``not fenced\n",
        "    ```indented\n",
        "```bad`info\n",
    ] {
        let mut stream = AssistantMarkdownStream::default();
        let mut rendered = String::new();
        for character in source.chars() {
            rendered.push_str(&stream.push(&character.to_string()));
        }
        rendered.push_str(&stream.finish());
        if source == "```bad`info\n" {
            assert_eq!(rendered, source);
        } else {
            assert_eq!(
                rendered,
                display
                    .format_assistant_content(source)
                    .trim_end_matches('\n')
                    .to_string()
                    + if source.ends_with('\n') { "\n" } else { "" },
                "{source}"
            );
        }
    }
    let mut stream = AssistantMarkdownStream::default();
    assert!(stream.push("hello").is_empty());
    assert_eq!(stream.push(" world\n"), "hello world\n");
    assert!(stream.push("``").is_empty());
    assert!(stream.push("`python\nprint('hi')\n").is_empty());
    let rendered = stream.push("```\nAfter");
    assert!(rendered.contains("\x1b[38;2;"));
    assert!(strip_ansi(&rendered).contains("print('hi')"));
    assert!(!rendered.contains("```"));
    assert!(strip_ansi(&stream.finish()).contains("After"));
}

#[test]
fn streamed_code_survives_scrollback_and_interrupted_message_boundaries() {
    use agent_rs::display::terminal::AssistantMarkdownStream;

    let mut stream = AssistantMarkdownStream::default();
    let mut terminal = vt100::Parser::new(10, 40, 1000);
    let mut live = LiveRenderer::new(40, 10);
    feed(&mut terminal, live.start("CODE-STATUS"));
    assert!(stream.push("```python\n").is_empty());
    for index in 0..120 {
        assert!(
            stream
                .push(&format!("print('line-{index:03}')\n"))
                .is_empty()
        );
        feed(&mut terminal, live.spinner(index));
    }
    // Finishing an interrupted/unclosed block must not lose its contents.
    feed(&mut terminal, live.output(&stream.finish()));
    feed(&mut terminal, live.output(&stream.push("NEXT-MESSAGE\n")));
    feed(&mut terminal, live.finish());
    terminal.screen_mut().set_scrollback(1000);
    let mut transcript = String::new();
    loop {
        transcript.push_str(&terminal.screen().contents());
        let offset = terminal.screen().scrollback();
        if offset == 0 {
            break;
        }
        terminal
            .screen_mut()
            .set_scrollback(offset.saturating_sub(10));
    }
    for index in 0..120 {
        assert!(
            transcript.contains(&format!("line-{index:03}")),
            "{transcript}"
        );
    }
    assert!(transcript.contains("NEXT-MESSAGE"));
    assert!(!transcript.contains("```"));
    assert!(!transcript.contains("CODE-STATUS"));

    assert!(stream.push("```unknown\n\x1b[2J\n").is_empty());
    let interrupted = stream.finish();
    assert!(!interrupted.contains("\x1b[2J"));
    assert!(interrupted.contains("␛[2J"));
}

#[test]
fn streamed_assistant_final_render_only_appends_unstreamed_suffix() {
    assert_eq!(
        TerminalDisplay::assistant_stream_remainder("hello", "hello world"),
        " world"
    );
    assert_eq!(
        TerminalDisplay::assistant_stream_remainder("hello", "hello"),
        ""
    );
    assert_eq!(
        TerminalDisplay::assistant_stream_remainder("hello", "goodbye"),
        "\ngoodbye"
    );
    assert_eq!(
        TerminalDisplay::assistant_stream_remainder("hello worldhello world", "hello world"),
        ""
    );
}

#[test]
fn standalone_footer_keeps_a_blank_separator_above_status() {
    assert_eq!(
        TerminalDisplay::format_standalone_footer("Cost: $0", "id"),
        "\nCost: $0"
    );
}

#[test]
fn assistant_plain_text_content_is_preserved() {
    let display = TerminalDisplay::new();
    let rendered = display.format_assistant_content("Plain text");

    assert_eq!(strip_ansi(&rendered).trim(), "Plain text");
}

#[test]
fn tool_results_use_a_left_rule_without_raw_tool_call_json() {
    let display = TerminalDisplay::new();
    let rendered = display.format_tool_result(&ToolResult {
        tool_call_id: "call_1".to_string(),
        name: "run_shell_command".to_string(),
        status: ToolStatus::Success,
        content: "hi\n".to_string(),
        elapsed_ms: None,
        subagent_usages: Vec::new(),
        context_edit: None,
        images: Vec::new(),
    });

    assert_eq!(strip_ansi(&rendered).trim(), "✓ Shell\n  │ hi");
    assert!(!rendered.contains("tool_call_id"));
    assert!(!rendered.contains("\"cmd\""));
}

#[test]
fn shell_transcript_puts_intent_first_and_keeps_technical_details() {
    let display = TerminalDisplay::new();
    let call = ToolCall {
        id: "check".into(),
        name: "run_shell_command".into(),
        arguments: json!({"intent": "Check working tree", "cmd": "git status --short", "timeout": 10}),
    };
    let result = ToolResult {
        tool_call_id: call.id.clone(),
        name: call.name.clone(),
        status: ToolStatus::Success,
        content: " M notes.txt\n?? draft.txt\n".into(),
        elapsed_ms: Some(18),
        subagent_usages: Vec::new(),
        context_edit: None,
        images: Vec::new(),
    };
    let start = strip_ansi(&display.format_tool_start(&call));
    assert!(start.contains("› Check working tree — running\n  Shell · "));
    let done = strip_ansi(&display.format_tool_result_for_call(&result, Some(&call)));
    assert_eq!(
        done.trim(),
        "✓ Check working tree\n  Shell · 18 ms · timeout 10 s\n  $ git status --short\n  │  M notes.txt\n  │ ?? draft.txt"
    );
}

#[test]
fn read_file_keeps_the_resolved_path_when_it_differs_from_the_argument() {
    let display = TerminalDisplay::new();
    let call = ToolCall {
        id: "file".into(),
        name: "read_file".into(),
        arguments: json!({"intent": "Read project notes", "path": "~/notes.txt"}),
    };
    let result = ToolResult {
        tool_call_id: call.id.clone(),
        name: call.name.clone(),
        status: ToolStatus::Success,
        content: "[FILE]: /home/user/notes.txt\nA note\n".into(),
        elapsed_ms: None,
        subagent_usages: Vec::new(),
        context_edit: None,
        images: Vec::new(),
    };
    let rendered = strip_ansi(&display.format_tool_result_for_call(&result, Some(&call)));
    assert_eq!(
        rendered.trim(),
        "✓ Read project notes\n  Read file\n  ~/notes.txt\n  │ [FILE]: /home/user/notes.txt\n  │ A note"
    );
}

#[test]
fn browser_snapshot_leads_with_page_title_and_retains_the_full_result() {
    let display = TerminalDisplay::new();
    let call = ToolCall {
        id: "page".into(),
        name: "browser".into(),
        arguments: json!({"action": "snapshot", "tab_id": 4}),
    };
    let content = json!({"title": "Project notes", "url": "https://example.com/notes", "text": "x".repeat(320)}).to_string();
    let rendered = display.format_tool_result_for_call(
        &ToolResult {
            tool_call_id: call.id.clone(),
            name: call.name.clone(),
            status: ToolStatus::Success,
            content: content.clone(),
            elapsed_ms: None,
            subagent_usages: Vec::new(),
            context_edit: None,
            images: Vec::new(),
        },
        Some(&call),
    );
    assert!(
        strip_ansi(&rendered)
            .trim_start()
            .starts_with("✓ Project notes\n  Browser\n  https://example.com/notes")
    );
    assert!(rendered.contains("tab_id=4"));
    assert_eq!(read_linked_text(&rendered, "Open full output"), content);
}

#[test]
fn long_tool_output_has_short_preview_and_clickable_complete_file() {
    let display = TerminalDisplay::new();
    let content = (1..=25)
        .map(|number| format!("line {number}"))
        .collect::<Vec<_>>()
        .join("\n");
    let rendered = display.format_tool_result(&ToolResult {
        tool_call_id: "call_long".into(),
        name: "run_shell_command".into(),
        status: ToolStatus::Success,
        content: content.clone(),
        elapsed_ms: None,
        subagent_usages: Vec::new(),
        context_edit: None,
        images: Vec::new(),
    });
    assert!(rendered.contains("line 1"));
    assert!(rendered.contains("line 2"));
    assert!(!rendered.contains("line 3"));
    assert!(!rendered.contains("line 25"));
    assert!(rendered.contains("Open full output"));
    let url = rendered
        .split("\x1b]8;;")
        .nth(1)
        .expect("OSC 8 hyperlink")
        .split("\x1b\\")
        .next()
        .unwrap();
    let path = url::Url::parse(url).unwrap().to_file_path().unwrap();
    assert_eq!(std::fs::read_to_string(&path).unwrap(), content);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn write_file_summarizes_contents_in_running_and_completed_panels() {
    let contents = "payload line\n".repeat(100);
    let call = ToolCall {
        id: "write".into(),
        name: "write_file".into(),
        arguments: json!({"path": "notes.txt", "contents": contents}),
    };
    let result = ToolResult {
        tool_call_id: call.id.clone(),
        name: call.name.clone(),
        status: ToolStatus::Success,
        content: format!("Success\n\nDiff:\n{}", "+payload line\n".repeat(100)),
        context_edit: None,
        images: Vec::new(),
        elapsed_ms: None,
        subagent_usages: Vec::new(),
    };
    let display = TerminalDisplay::new();
    let completed = display.format_tool_result_for_call(&result, Some(&call));
    let mut live = LiveRenderer::new(100, 24);
    live.start("Working");
    for panel in [
        display.format_tool_start(&call),
        live.tool_start(&call),
        completed.clone(),
    ] {
        assert!(panel.contains("notes.txt"));
        assert!(panel.contains("contents=[1300 bytes]"));
        assert!(!panel.contains("payload line"));
    }
    let (url, _) = completed
        .split_once("\x1b]8;;")
        .unwrap()
        .1
        .split_once("\x1b\\")
        .unwrap();
    let path = url::Url::parse(url).unwrap().to_file_path().unwrap();
    assert_eq!(std::fs::read_to_string(&path).unwrap(), result.content);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn short_tool_output_has_no_file_link() {
    let display = TerminalDisplay::new();
    let rendered = display.format_tool_result(&ToolResult {
        tool_call_id: "call_short".into(),
        name: "fetch".into(),
        status: ToolStatus::Success,
        content: "line 1\nline 2".into(),
        elapsed_ms: None,
        subagent_usages: Vec::new(),
        context_edit: None,
        images: Vec::new(),
    });
    assert!(!rendered.contains("\x1b]8;;"));
    assert!(rendered.contains("line 2"));
}

fn read_linked_text(rendered: &str, label: &str) -> String {
    let (before, _) = rendered.split_once(&format!("\x1b\\{label}")).unwrap();
    let (_, url) = before.rsplit_once("\x1b]8;;").unwrap();
    let path = url::Url::parse(url).unwrap().to_file_path().unwrap();
    let text = std::fs::read_to_string(&path).unwrap();
    std::fs::remove_file(path).unwrap();
    text
}

#[test]
fn long_shell_commands_and_browser_scripts_have_compact_previews_and_links() {
    let display = TerminalDisplay::new();
    for (name, key, label) in [
        ("run_shell_command", "cmd", "Open full command"),
        (
            "anonymous_browser_session",
            "javascript",
            "Open full script",
        ),
    ] {
        for payload in ["first line\n".repeat(100), "first line ".repeat(100)] {
            let payload = format!("{payload}hidden tail");
            let call = ToolCall {
                id: "long".into(),
                name: name.into(),
                arguments: json!({(key): payload}),
            };
            let result = ToolResult {
                tool_call_id: call.id.clone(),
                name: call.name.clone(),
                status: ToolStatus::Success,
                content: "done".into(),
                elapsed_ms: None,
                subagent_usages: Vec::new(),
                context_edit: None,
                images: Vec::new(),
            };
            let start = display.format_tool_start(&call);
            let done = display.format_tool_result_for_call(&result, Some(&call));
            let mut live = LiveRenderer::new(100, 24);
            live.start("Working");
            for rendered in [&start, &done, &live.tool_start(&call)] {
                assert!(rendered.contains("first line"));
                assert!(!rendered.contains("hidden tail"));
                assert!(rendered.contains('…'));
            }
            assert_eq!(read_linked_text(&done, label), payload);
            assert!(!start.contains(label));
        }
    }
}

#[test]
fn search_replace_summarizes_both_payloads_and_keeps_the_linked_diff() {
    let display = TerminalDisplay::new();
    let call = ToolCall {
        id: "edit".into(),
        name: "search_replace".into(),
        arguments: json!({"path": "notes.txt", "old_text": "old\n".repeat(100), "new_text": "new\n".repeat(200)}),
    };
    let diff = "Successfully replaced 1 occurrence(s)\n\nDiff:\n-old\n+new\n";
    let result = ToolResult {
        tool_call_id: call.id.clone(),
        name: call.name.clone(),
        status: ToolStatus::Success,
        content: diff.into(),
        elapsed_ms: None,
        subagent_usages: Vec::new(),
        context_edit: None,
        images: Vec::new(),
    };
    let done = display.format_tool_result_for_call(&result, Some(&call));
    assert!(done.contains("notes.txt"));
    assert!(done.contains("old_text=[400 bytes]"));
    assert!(done.contains("new_text=[800 bytes]"));
    assert_eq!(read_linked_text(&done, "Open full output"), diff);
}

#[test]
fn long_communicate_messages_are_displayed_in_full() {
    let display = TerminalDisplay::new();
    let content = format!(
        "  first\n\nthird line\n{}final line  ",
        "long text ".repeat(40)
    );
    let call = ToolCall {
        id: "progress".into(),
        name: "communicate".into(),
        arguments: json!({"message": content}),
    };
    let result = ToolResult {
        tool_call_id: call.id.clone(),
        name: call.name.clone(),
        status: ToolStatus::Success,
        content: content.clone(),
        elapsed_ms: Some(12),
        subagent_usages: Vec::new(),
        context_edit: None,
        images: Vec::new(),
    };
    let rendered = display.format_tool_result_for_call(&result, Some(&call));
    assert_eq!(strip_ansi(&rendered), format!("\n{content}\n"));
    assert!(!rendered.contains("\x1b]8;;"));

    let mut live = LiveRenderer::new(40, 12);
    live.start("Working");
    let preview = live.tool_start(&call);
    assert!(!preview.contains("message=") && !preview.contains("…"));
    assert!(live.tool_result(&call.id, &rendered).contains("final line"));
}

#[test]
fn communicate_renders_as_progress_text_without_timing() {
    let display = TerminalDisplay::new();
    let rendered = display.format_tool_result(&ToolResult {
        tool_call_id: "call_1".to_string(),
        name: "communicate".to_string(),
        status: ToolStatus::Success,
        content: "working".to_string(),
        elapsed_ms: Some(0),
        subagent_usages: Vec::new(),
        context_edit: None,
        images: Vec::new(),
    });

    assert_eq!(strip_ansi(&rendered), "\nworking\n");
}

#[test]
fn tool_start_panel_summarizes_running_call() {
    let display = TerminalDisplay::new();
    let rendered = display.format_tool_start(&ToolCall {
        id: "call_1".to_string(),
        name: "fetch".to_string(),
        arguments: json!({"url": "https://example.com"}),
    });

    assert!(rendered.contains("Fetch"));
    assert!(rendered.contains(" — running"));
    assert!(strip_ansi(&rendered).contains("› https://example.com"));
    assert!(has_trigger_time(&strip_ansi(&rendered)));
}

#[test]
fn tool_result_panel_shows_elapsed_time() {
    let display = TerminalDisplay::new();
    let rendered = display.format_tool_result(&ToolResult {
        tool_call_id: "call_1".to_string(),
        name: "fetch".to_string(),
        status: ToolStatus::Success,
        content: "ok".to_string(),
        elapsed_ms: Some(1_234),
        subagent_usages: Vec::new(),
        context_edit: None,
        images: Vec::new(),
    });

    assert!(rendered.contains("✓"));
    assert!(rendered.contains("1.2 s"));
}

#[test]
fn no_live_env_disables_live_mode() {
    let _guard = EnvGuard::set("AGENT_NO_LIVE", "1");

    assert!(!TerminalDisplay::new().live_enabled());
}

#[test]
fn diff_panels_render_with_diff_ansi() {
    let display = TerminalDisplay::new();
    let rendered = display.format_tool_result(&ToolResult {
        tool_call_id: "call_1".to_string(),
        name: "search_replace".to_string(),
        status: ToolStatus::Success,
        content: "Successfully replaced 1 occurrence(s)\n\nDiff:\n--- a\n+++ b\n@@ -1 +1 @@\n-old\n+new\n".to_string(),
        elapsed_ms: None,
                subagent_usages: Vec::new(),
                context_edit: None,
                images: Vec::new(),
    });

    assert!(rendered.contains("Open full output"));
    let url = rendered
        .split("\x1b]8;;")
        .nth(1)
        .unwrap()
        .split("\x1b\\")
        .next()
        .unwrap();
    let path = url::Url::parse(url).unwrap().to_file_path().unwrap();
    let diff = std::fs::read_to_string(&path).unwrap();
    assert!(diff.contains("-old\n+new"));
    std::fs::remove_file(path).unwrap();
}

#[test]
fn read_file_content_with_exit_code_text_still_renders_success() {
    let display = TerminalDisplay::new();
    let rendered = display.format_tool_result(&ToolResult {
        tool_call_id: "call_1".to_string(),
        name: "read_file".to_string(),
        status: ToolStatus::Success,
        content: "[FILE]: ./notes.txt\nread_file  [ERR Done (7)]  0ms\n(exit code: 7)\n"
            .to_string(),
        elapsed_ms: Some(0),
        subagent_usages: Vec::new(),
        context_edit: None,
        images: Vec::new(),
    });

    assert!(strip_ansi(&rendered).contains("✓ ./notes.txt\n  Read file"));
    assert!(rendered.contains("✓"));
    assert!(rendered.contains("read_file  [ERR Done (7)]  0ms"));
    assert!(rendered.contains("Open full output"));
    let url = rendered
        .split("\x1b]8;;")
        .nth(1)
        .unwrap()
        .split("\x1b\\")
        .next()
        .unwrap();
    let path = url::Url::parse(url).unwrap().to_file_path().unwrap();
    assert!(
        std::fs::read_to_string(&path)
            .unwrap()
            .contains("(exit code: 7)")
    );
    std::fs::remove_file(path).unwrap();
}

#[test]
fn shell_command_exit_code_marker_still_renders_error() {
    let display = TerminalDisplay::new();
    let rendered = display.format_tool_result(&ToolResult {
        tool_call_id: "call_1".to_string(),
        name: "run_shell_command".to_string(),
        status: ToolStatus::Success,
        content: "boom\n(exit code: 7)".to_string(),
        elapsed_ms: None,
        subagent_usages: Vec::new(),
        context_edit: None,
        images: Vec::new(),
    });

    assert!(strip_ansi(&rendered).contains("× Shell — exit 7\n  │ boom"));
    assert!(!rendered.contains("(exit code: 7)"));
}

// Exercise the same state machine used by TerminalDisplay against a terminal,
// rather than asserting that potentially incorrect escape strings were emitted.
use agent_rs::display::terminal::LiveRenderer;
use unicode_width::UnicodeWidthStr;

fn feed(parser: &mut vt100::Parser, text: String) {
    parser.process(text.as_bytes());
}

#[test]
fn live_footer_leaves_one_blank_row_after_the_reply() {
    for reply in ["Answer", "Answer\n"] {
        let mut terminal = vt100::Parser::new(12, 80, 100);
        let mut live = LiveRenderer::new(80, 12).with_session_id("id");
        feed(&mut terminal, live.start("Cost: $0"));
        feed(&mut terminal, live.output(reply));
        let visible = terminal.screen().contents();
        assert!(visible.contains("Answer\n\nCost: $0"), "{visible:?}");
    }
}

#[test]
fn session_footer_fits_without_wrapping_or_displacing_input() {
    let id = "12345678-1234-1234-1234-123456789abc";
    for (width, height, expected) in [
        (80, 12, format!("sessionId: {id}")),
        (40, 12, id.to_string()),
        (24, 12, "sessionId: 12345678…".to_string()),
        (80, 4, String::new()),
    ] {
        let mut terminal = vt100::Parser::new(height, width, 100);
        let mut live = LiveRenderer::new(width, height).with_session_id(id);
        feed(&mut terminal, live.start("Cost: $0"));
        feed(&mut terminal, live.status("Cost: $1"));
        feed(&mut terminal, live.input("draft", 5, "INSERT", "~"));
        let visible = terminal.screen().contents();
        let rows: Vec<_> = visible.lines().collect();
        let status = rows.iter().position(|row| *row == "Cost: $1").unwrap();
        assert!(rows[status - 1].is_empty(), "{visible}");
        if !expected.is_empty() {
            assert_eq!(rows[status + 1], expected, "{visible}");
        }
        assert!(rows.last().unwrap().contains("draft│"), "{visible}");
        assert!(rows.iter().all(|row| row.width() < width.into()));
    }
}

#[test]
fn live_footer_keeps_trailing_mode_badges_when_details_are_clipped() {
    let mut terminal = vt100::Parser::new(12, 80, 100);
    let mut live = LiveRenderer::new(80, 12);
    feed(&mut terminal, live.start("Cost: $0.0093   Context 99% (1,000 C/1,234 I/1,050,000 T)   Model: openai:gpt-6.2-sol   git:allowed   fast:on"));
    let visible = terminal.screen().contents();
    let footer = visible.lines().find(|line| line.contains("Cost:")).unwrap();
    assert!(footer.starts_with("Cost: $0.0093"), "{footer}");
    assert!(footer.ends_with("git:allowed   fast:on"), "{footer}");
}

#[test]
fn live_footer_keeps_active_monitors_visible_on_narrow_terminals() {
    for width in [80, 40, 24] {
        let mut terminal = vt100::Parser::new(12, width, 100);
        let mut live = LiveRenderer::new(width, 12);
        feed(&mut terminal, live.start("Cost: $0.0093   Context 99% (1,000 C/1,234 I/1,050,000 T)   Model: openai:gpt-6.2-sol   git:allowed   fast:on   monitors:2"));
        let visible = terminal.screen().contents();
        assert!(
            visible.lines().any(|line| line.ends_with("monitors:2")),
            "{width} columns: {visible}"
        );
        if width >= 40 {
            assert!(
                visible.contains("git:allowed   fast:on   monitors:2"),
                "{visible}"
            );
        }
    }
}

#[test]
fn live_output_preserves_scrollback_and_cleans_up_the_footer() {
    let mut terminal = vt100::Parser::new(12, 40, 1000);
    let mut live = LiveRenderer::new(40, 12).with_session_id("session-marker");
    terminal.process(b"existing transcript\r\n");
    feed(&mut terminal, live.start("cost: $0"));
    for i in 0..100 {
        feed(&mut terminal, live.output(&format!("OUTPUT-{i:03}\n")));
        feed(&mut terminal, live.spinner(i));
    }
    feed(&mut terminal, live.finish());
    assert!(!terminal.screen().hide_cursor());
    let mut history = terminal.screen().contents();
    for offset in 1..=120 {
        terminal.screen_mut().set_scrollback(offset);
        history.push_str(&terminal.screen().contents());
    }
    assert!(history.contains("existing transcript"));
    for i in 0..100 {
        assert!(
            history.contains(&format!("OUTPUT-{i:03}")),
            "lost output {i}"
        );
    }
    assert!(!history.contains("cost: $0"));
    assert!(!history.contains("session-marker"));
    assert!(!history.contains("───"));
    assert!(!history.contains('⠋'));
    assert!(!history.contains('⠹'));
}

#[test]
fn live_input_wraps_unicode_and_keeps_the_cursor_in_view() {
    let mut live = LiveRenderer::new(24, 10);
    live.start("status");
    let input = "漢字🙂e\u{301}".repeat(40);
    live.input(
        &input,
        input.chars().count(),
        "INSERT",
        "/a/very/long/directory",
    );
    let rows = live.input_lines();
    assert!(rows.len() <= 6);
    assert!(rows.iter().all(|row| row.width() < 24));
    assert!(rows.iter().any(|row| row.contains('│')));
    live.input(&input, 0, "NORMAL", "/a/very/long/directory");
    assert!(live.input_lines().iter().any(|row| row.contains('│')));
}

#[test]
fn resizing_and_multiline_input_do_not_leave_spinner_or_status_remnants() {
    let mut terminal = vt100::Parser::new(24, 80, 1000);
    let mut live = LiveRenderer::new(80, 24);
    feed(&mut terminal, live.start("STATUS-MARKER"));
    feed(&mut terminal, live.output("before resize\n"));
    feed(
        &mut terminal,
        live.input(&"x".repeat(100), 100, "INSERT", "~/agent"),
    );
    for (width, height) in [(40, 12), (100, 35), (8, 4), (2, 2), (80, 24)] {
        terminal.screen_mut().set_size(height, width);
        feed(&mut terminal, live.resize(width, height));
        feed(
            &mut terminal,
            live.input("one\ntwo\nthree", 13, "INSERT", "~/agent"),
        );
        feed(&mut terminal, live.input("", 0, "INSERT", "~/agent"));
        feed(&mut terminal, live.spinner(3));
        feed(&mut terminal, live.output("after resize\n"));
    }
    feed(&mut terminal, live.finish());
    let visible = terminal.screen().contents();
    assert!(!visible.contains("STATUS-MARKER"), "{visible}");
    assert!(!visible.contains('⠸'), "{visible}");
    assert!(!visible.contains("~/agent"), "{visible}");
}

#[test]
fn live_stream_chunks_preserve_partial_lines_and_use_full_screen_scrolling() {
    let mut terminal = vt100::Parser::new(10, 30, 100);
    let mut live = LiveRenderer::new(30, 10);
    feed(&mut terminal, live.start("status"));
    for chunk in [
        "hello",
        " world",
        "\n",
        "漢字",
        "🙂",
        "!\n",
        "x".repeat(60).as_str(),
        "\nEND",
    ] {
        let rendered = live.output(chunk);
        assert!(!rendered.contains(";7r"));
        assert!(!rendered.contains("[1A\x1b[2K"));
        feed(&mut terminal, rendered);
        feed(&mut terminal, live.spinner(0));
    }
    feed(&mut terminal, live.finish());
    let visible = terminal.screen().contents();
    assert!(visible.contains("hello world"), "{visible}");
    assert!(visible.contains("漢字🙂!"), "{visible}");
    assert!(visible.contains("END"), "{visible}");
    assert!(!visible.contains("status"));
}

#[test]
fn tool_results_are_append_only_and_do_not_silently_drop_lines() {
    let display = TerminalDisplay::new();
    let content = (0..100)
        .map(|i| format!("line-{i:03}\n"))
        .collect::<String>();
    let rendered = display.format_tool_result(&ToolResult {
        tool_call_id: "large".into(),
        name: "fetch".into(),
        status: ToolStatus::Success,
        content: content.clone(),
        elapsed_ms: None,
        subagent_usages: Vec::new(),
        context_edit: None,
        images: Vec::new(),
    });
    assert!(!rendered.contains("\x1b[1A"));
    assert!(rendered.contains("line-000"));
    assert!(!rendered.contains("line-099"));
    let url = rendered
        .split("\x1b]8;;")
        .nth(1)
        .unwrap()
        .split("\x1b\\")
        .next()
        .unwrap();
    let path = url::Url::parse(url).unwrap().to_file_path().unwrap();
    assert_eq!(std::fs::read_to_string(&path).unwrap(), content);
    std::fs::remove_file(path).unwrap();
}

#[test]
fn multiline_cursor_near_the_start_is_visible_even_with_a_long_tail() {
    let mut live = LiveRenderer::new(30, 12);
    live.start("status");
    let input = format!("one\ntwo\n{}", "tail\n".repeat(50));
    live.input(&input, 5, "INSERT", "~/agent");
    assert!(live.input_lines().iter().any(|row| row.contains("t│wo")));
}

#[test]
fn pending_autowrap_survives_spinner_and_footer_growth() {
    let mut terminal = vt100::Parser::new(10, 20, 100);
    let mut live = LiveRenderer::new(20, 10);
    feed(&mut terminal, live.start("status"));
    feed(&mut terminal, live.output(&"x".repeat(20)));
    feed(
        &mut terminal,
        live.input("one\ntwo\nthree", 13, "INSERT", "~"),
    );
    feed(&mut terminal, live.spinner(5));
    feed(&mut terminal, live.output("Y\nEND"));
    feed(&mut terminal, live.finish());
    let screen = terminal.screen().contents();
    assert!(screen.contains(&"x".repeat(20)), "{screen}");
    assert!(screen.contains("Y\nEND"), "{screen}");
}

#[test]
fn long_input_keeps_an_animated_indicator_when_scrolled_to_the_cursor() {
    let mut live = LiveRenderer::new(20, 10);
    live.start("status");
    live.input(&"x".repeat(300), 300, "INSERT", "~/agent");
    live.spinner(2);
    assert!(live.input_lines()[0].starts_with("⠹ "));
}

#[test]
fn external_cursor_after_resize_is_used_instead_of_old_screen_coordinates() {
    let mut terminal = vt100::Parser::new(12, 40, 100);
    let mut live = LiveRenderer::new(40, 12);
    feed(&mut terminal, live.start("status"));
    feed(&mut terminal, live.output("before\n"));
    // Model an emulator that relocates the output cursor during resize.
    terminal.screen_mut().set_size(24, 80);
    terminal.process(b"\x1b[5;1Hanchor\r\n");
    feed(&mut terminal, live.resize_at(80, 24, Some((0, 5))));
    feed(&mut terminal, live.output("after\n"));
    feed(&mut terminal, live.finish());
    assert!(terminal.screen().contents().contains("anchor\nafter"));
}

struct EnvGuard {
    key: &'static str,
    previous: Option<String>,
}

impl EnvGuard {
    fn set(key: &'static str, value: &str) -> Self {
        let previous = std::env::var(key).ok();
        unsafe {
            std::env::set_var(key, value);
        }
        Self { key, previous }
    }
}

impl Drop for EnvGuard {
    fn drop(&mut self) {
        unsafe {
            match &self.previous {
                Some(value) => std::env::set_var(self.key, value),
                None => std::env::remove_var(self.key),
            }
        }
    }
}

#[test]
fn untrusted_content_cannot_emit_terminal_control_sequences() {
    let display = TerminalDisplay::new();
    let rendered = display.format_assistant_content("hello\x1b]52;c;secret\x07\x1b[2Jworld");
    assert!(!rendered.contains("\x1b]52"));
    assert!(!rendered.contains("\x1b[2J"));
    assert!(strip_ansi(&rendered).contains("␛"));
    let tool = display.format_tool_start(&ToolCall {
        id: "x".into(),
        name: "fetch".into(),
        arguments: json!({"url":"x\u{1b}[2J"}),
    });
    assert!(!tool.contains("\x1b[2J"));
}

fn transcript(terminal: &mut vt100::Parser) -> String {
    terminal.screen_mut().set_scrollback(0);
    let mut text = terminal.screen().contents();
    for offset in 1..=500 {
        terminal.screen_mut().set_scrollback(offset);
        text.push('\n');
        text.push_str(&terminal.screen().contents());
    }
    terminal.screen_mut().set_scrollback(0);
    text
}

#[test]
fn running_tools_are_transient_even_across_output_and_footer_growth() {
    let mut terminal = vt100::Parser::new(12, 80, 1000);
    let mut live = LiveRenderer::new(80, 12);
    feed(&mut terminal, live.start("status"));
    feed(&mut terminal, live.output("existing transcript\n"));
    let call = ToolCall {
        id: "one".into(),
        name: "fetch".into(),
        arguments: json!({"url": "https://example.com"}),
    };
    feed(&mut terminal, live.tool_start(&call));
    let visible = terminal.screen().contents();
    assert!(visible.contains(" — running"), "{visible}");
    assert!(visible.contains("https://example.com"), "{visible}");
    for i in 0..100 {
        feed(&mut terminal, live.output(&format!("OUTPUT-{i:03}\n")));
        feed(
            &mut terminal,
            live.input("one\ntwo\nthree\nfour", 18, "INSERT", "~"),
        );
        feed(&mut terminal, live.spinner(i));
        feed(&mut terminal, live.input("", 0, "INSERT", "~"));
    }
    let done = TerminalDisplay::new().format_tool_result_for_call(
        &ToolResult {
            tool_call_id: call.id.clone(),
            name: call.name.clone(),
            status: ToolStatus::Success,
            content: "RESULT-MARKER".into(),
            elapsed_ms: Some(123),
            subagent_usages: vec![],
            context_edit: None,
            images: Vec::new(),
        },
        Some(&call),
    );
    feed(&mut terminal, live.tool_result(&call.id, &done));
    assert!(terminal.screen().contents().contains("✓"));
    feed(&mut terminal, live.finish());
    let history = transcript(&mut terminal);
    assert!(!history.contains(" — running"), "{history}");
    assert!(history.contains("existing transcript"));
    assert!(history.contains("RESULT-MARKER"));
    for i in 0..100 {
        assert!(history.contains(&format!("OUTPUT-{i:03}")));
    }
}

#[test]
fn running_preview_wraps_full_command_across_rows() {
    let mut terminal = vt100::Parser::new(18, 60, 1000);
    let mut live = LiveRenderer::new(60, 18);
    feed(&mut terminal, live.start("status"));
    let command = format!("echo {} END-MARKER", "abcd ".repeat(14));
    feed(
        &mut terminal,
        live.tool_start(&ToolCall {
            id: "long".into(),
            name: "run_shell_command".into(),
            arguments: json!({"cmd": command, "intent": "Inspect output"}),
        }),
    );
    let visible = terminal.screen().contents();
    assert!(visible.contains(" — running"), "{visible}");
    assert!(
        visible.replace('\n', "").contains("END-MARKER"),
        "{visible}"
    );
    assert!(visible.contains("Inspect output"), "{visible}");
    assert!(!visible.contains('…'), "{visible}");
    feed(&mut terminal, live.tool_result("long", "completed\n"));
    feed(&mut terminal, live.finish());
    let history = transcript(&mut terminal);
    assert!(!history.contains("END-MARKER"), "{history}");
}

#[test]
fn running_preview_shows_intent_on_separate_line() {
    let mut terminal = vt100::Parser::new(12, 80, 1000);
    let mut live = LiveRenderer::new(80, 12);
    feed(&mut terminal, live.start("status"));
    feed(
        &mut terminal,
        live.tool_start(&ToolCall {
            id: "intent".into(),
            name: "run_shell_command".into(),
            arguments: json!({
                "cmd": "sleep 1",
                "intent": "Check the output",
                "timeout": 30
            }),
        }),
    );
    let visible = terminal.screen().contents();
    let lines: Vec<_> = visible.lines().collect();
    let first = lines
        .iter()
        .position(|line| line.contains(" — running"))
        .unwrap();
    assert_eq!(lines[first], "› Check the output — running", "{visible}");
    assert_eq!(lines[first + 1], "  Shell · timeout 30 s", "{visible}");
    assert_eq!(lines[first + 2], "  $ sleep 1", "{visible}");
    assert!(!visible.contains("intent="), "{visible}");
    feed(&mut terminal, live.tool_result("intent", "completed\n"));
    feed(&mut terminal, live.finish());
    assert!(!transcript(&mut terminal).contains("Check the output"));
}

#[test]
fn running_preview_tracks_call_ids_and_cancellation_cleans_up() {
    let mut terminal = vt100::Parser::new(12, 80, 1000);
    let mut live = LiveRenderer::new(80, 12);
    feed(&mut terminal, live.start("status"));
    for (id, name) in [("a", "FIRST"), ("b", "SECOND")] {
        feed(
            &mut terminal,
            live.tool_start(&ToolCall {
                id: id.into(),
                name: name.into(),
                arguments: json!({}),
            }),
        );
    }
    // A repeated notification updates rather than duplicates a running call.
    feed(
        &mut terminal,
        live.tool_start(&ToolCall {
            id: "a".into(),
            name: "FIRST".into(),
            arguments: json!({}),
        }),
    );
    assert_eq!(terminal.screen().contents().matches("FIRST").count(), 1);
    feed(&mut terminal, live.tool_result("b", "SECOND completed\n"));
    let visible = terminal.screen().contents();
    assert!(visible.contains("› FIRST — running"), "{visible}");
    assert!(!visible.contains("› SECOND — running"), "{visible}");
    feed(&mut terminal, live.finish());
    let history = transcript(&mut terminal);
    assert!(!history.contains(" — running"), "{history}");
    assert!(history.contains("SECOND completed"));
    assert!(!terminal.screen().hide_cursor());
}

#[test]
fn running_previews_are_bounded_sanitized_and_resize_safely() {
    let mut terminal = vt100::Parser::new(24, 80, 1000);
    let mut live = LiveRenderer::new(80, 24);
    feed(&mut terminal, live.start("status"));
    feed(&mut terminal, live.output("PRESERVE\n"));
    for i in 0..10 {
        let rendered = live.tool_start(&ToolCall {
            id: i.to_string(),
            name: "fetch".into(),
            arguments: json!({"url": format!("\u{1b}[2J{}", "漢字🙂\n".repeat(100))}),
        });
        assert!(!rendered.contains("\x1b[2J"));
        feed(&mut terminal, rendered);
    }
    assert!(terminal.screen().contents().contains('…'));
    // vt100 truncates screen cells on shrink rather than reflowing them like
    // native terminals. Put the marker into scrollback before a 2-column resize.
    feed(&mut terminal, live.output(&"history\n".repeat(40)));
    for (width, height) in [(40, 12), (100, 35), (8, 4), (2, 2), (80, 24)] {
        terminal.screen_mut().set_size(height, width);
        feed(&mut terminal, live.resize(width, height));
        feed(
            &mut terminal,
            live.input(&"draft".repeat(100), 500, "INSERT", "~"),
        );
        feed(&mut terminal, live.spinner(2));
        feed(&mut terminal, live.input("", 0, "INSERT", "~"));
    }
    feed(&mut terminal, live.finish());
    let history = transcript(&mut terminal);
    assert!(!history.contains(" — running"), "{history}");
    assert!(!history.contains("␛[2J"), "{history}");
    assert!(history.contains("PRESERVE"));
}

fn spawn_activity(
    group: &str,
    index: usize,
    total: usize,
    task: &str,
    state: agent_rs::tools::SpawnState,
) -> agent_rs::tools::SpawnActivity {
    agent_rs::tools::SpawnActivity {
        group: group.into(),
        index,
        total,
        task: task.into(),
        state,
    }
}

#[test]
fn voice_tool_activity_has_no_text_prompt_and_cleans_up() {
    use agent_rs::tools::SpawnState::{Done, Status};

    let mut terminal = vt100::Parser::new(24, 80, 100);
    let mut live = LiveRenderer::new(80, 24);
    feed(&mut terminal, live.start_voice("Model: gpt-realtime"));
    let call = ToolCall {
        id: "voice-spawn".into(),
        name: "spawn".into(),
        arguments: json!({"intent":"Delegate a task"}),
    };
    feed(&mut terminal, live.tool_start(&call));
    let activity = |state| spawn_activity("voice-spawn", 0, 1, "Review docs", state);
    feed(
        &mut terminal,
        live.spawn_activity(&activity(Status("Reading".into()))),
    );
    feed(&mut terminal, live.output("You: voice transcript\n"));
    let visible = terminal.screen().contents();
    for text in [
        "You: voice transcript",
        "› Delegate a task — running",
        "Review docs",
        "Reading",
        "Model: gpt-realtime",
    ] {
        assert!(visible.contains(text), "{visible}");
    }
    assert!(live.input_lines().is_empty());

    feed(&mut terminal, live.spawn_activity(&activity(Done)));
    feed(
        &mut terminal,
        live.tool_result(&call.id, "Final tool output\n"),
    );
    feed(&mut terminal, live.finish());
    let history = transcript(&mut terminal);
    for text in [
        "You: voice transcript",
        "Spawn: 1 done",
        "Final tool output",
    ] {
        assert_eq!(
            terminal.screen().contents().matches(text).count(),
            1,
            "{history}"
        );
    }
    for text in [" — running", "Reading", "Model: gpt-realtime"] {
        assert!(!history.contains(text), "{history}");
    }
    assert!(!terminal.screen().hide_cursor());
}

#[test]
fn spawn_activity_updates_in_place_and_leaves_one_summary() {
    use agent_rs::tools::SpawnState::*;

    let mut terminal = vt100::Parser::new(12, 80, 1000);
    let mut live = LiveRenderer::new(80, 12);
    feed(&mut terminal, live.start("footer"));
    feed(&mut terminal, live.output("previous transcript\n"));
    feed(&mut terminal, live.input("draft", 5, "INSERT", "~"));
    let mut first = spawn_activity("batch", 0, 3, "Inspect parser", Started);
    let mut second = spawn_activity("batch", 1, 3, "Review tests", Started);
    let mut third = spawn_activity("batch", 2, 3, "Check docs", Started);
    for activity in [&third, &second, &first] {
        feed(&mut terminal, live.spawn_activity(activity));
    }
    first.state = Status("reading inputs".into());
    feed(&mut terminal, live.spawn_activity(&first));
    first.state = Status("checking syntax".into());
    feed(&mut terminal, live.spawn_activity(&first));
    let visible = terminal.screen().contents();
    assert!(
        visible.contains("[Spawn 1/3] checking syntax · Inspect parser · 0s"),
        "{visible}"
    );
    assert!(visible.find("Inspect parser") < visible.find("Review tests"));
    assert_eq!(visible.matches("Inspect parser").count(), 1);
    assert!(!visible.contains("reading inputs"));
    for i in 0..30 {
        feed(&mut terminal, live.output(&format!("STREAM-{i:02}\n")));
        feed(&mut terminal, live.spinner(i));
    }
    first.state = Done;
    second.state = Failed;
    third.state = Cancelled;
    feed(&mut terminal, live.spawn_activity(&first));
    feed(&mut terminal, live.spawn_activity(&second));
    let visible = terminal.screen().contents();
    assert!(visible.contains("done · Inspect parser"), "{visible}");
    assert!(visible.contains("failed · Review tests"), "{visible}");
    assert!(!visible.contains("Spawn:"));
    feed(&mut terminal, live.output("unterminated output"));
    feed(&mut terminal, live.spawn_activity(&third));
    assert!(live.spawn_activity(&third).is_empty());
    first.state = Status("late status".into());
    assert!(live.spawn_activity(&first).is_empty());
    let visible = terminal.screen().contents();
    assert!(visible.contains("draft│"), "{visible}");
    assert!(visible.contains("footer"), "{visible}");
    feed(&mut terminal, live.tool_result("batch", "parent result\n"));
    feed(&mut terminal, live.finish());
    let history = transcript(&mut terminal);
    assert!(
        history
            .contains("unterminated output\nSpawn: 1 done, 1 failed, 1 cancelled\nparent result"),
        "{visible}"
    );
    assert!(history.contains("previous transcript"));
    for i in 0..30 {
        assert!(history.contains(&format!("STREAM-{i:02}")));
    }
    for transient in [
        "[Spawn",
        "Inspect parser",
        "Review tests",
        "Check docs",
        "draft│",
    ] {
        assert!(
            !history.contains(transient),
            "{transient} leaked into transcript"
        );
    }
    // The scrollback helper returns overlapping windows; count on the live screen.
    assert_eq!(terminal.screen().contents().matches("Spawn:").count(), 1);
}

#[test]
fn spawn_activity_shares_footer_space_and_cleans_up_incomplete_groups() {
    use agent_rs::tools::SpawnState::*;

    let mut terminal = vt100::Parser::new(12, 44, 100);
    let mut live = LiveRenderer::new(44, 12);
    feed(&mut terminal, live.start("working"));
    feed(&mut terminal, live.tool_start(&ToolCall {
        id: "a".into(),
        name: "spawn".into(),
        arguments: json!({"agents": [{"task": "a long parent preview that must not use all the available footer rows"}]}),
    }));
    feed(
        &mut terminal,
        live.spawn_activity(&spawn_activity(
            "a",
            0,
            2,
            "Task-A",
            Status("\x1b[2Jscan\nfiles".into()),
        )),
    );
    feed(
        &mut terminal,
        live.spawn_activity(&spawn_activity("b", 0, 1, "Task-B", Started)),
    );
    let visible = terminal.screen().contents();
    assert!(visible.contains("› Subagents — running"), "{visible}");
    assert!(visible.contains("scan↵files · Task-A"), "{visible}");
    assert!(visible.contains("Task-B"), "{visible}");
    assert!(!visible.contains("agents="), "{visible}");
    for i in 1..10 {
        let text = live.spawn_activity(&spawn_activity(
            "many",
            i,
            20,
            &"漢字🙂".repeat(90),
            Started,
        ));
        assert!(!text.contains("\x1b[2J"));
        feed(&mut terminal, text);
    }
    assert!(terminal.screen().contents().contains("more agents"));
    terminal.screen_mut().set_size(6, 32);
    feed(&mut terminal, live.resize(32, 6));
    assert!(terminal.screen().contents().contains("working"));
    terminal.screen_mut().set_size(12, 44);
    feed(&mut terminal, live.resize(44, 12));
    feed(&mut terminal, live.tool_result("a", "aborted parent\n"));
    assert!(!terminal.screen().contents().contains("Task-A"));
    assert!(terminal.screen().contents().contains("Task-B"));
    assert!(
        live.spawn_activity(&spawn_activity("a", 1, 2, "late", Started))
            .is_empty()
    );
    feed(&mut terminal, live.finish());
    let history = transcript(&mut terminal);
    assert!(history.contains("aborted parent"));
    assert!(!history.contains("[Spawn"));
    assert!(!history.contains("Spawn:"));
    assert!(!terminal.screen().hide_cursor());
    feed(&mut terminal, live.start("next turn"));
    feed(
        &mut terminal,
        live.spawn_activity(&spawn_activity("a", 0, 1, "new task", Started)),
    );
    assert!(terminal.screen().contents().contains("new task"));
}

#[test]
fn spawn_activity_fits_task_status_and_summary_without_wrapping() {
    use agent_rs::tools::SpawnState::*;

    let mut terminal = vt100::Parser::new(9, 30, 100);
    let mut live = LiveRenderer::new(30, 9);
    feed(&mut terminal, live.start("footer"));
    feed(
        &mut terminal,
        live.spawn_activity(&spawn_activity(
            "short",
            0,
            1,
            "Parser regression",
            Status("Scanning the repository for regression coverage".into()),
        )),
    );
    let visible = terminal.screen().contents();
    let row = visible
        .lines()
        .find(|line| line.contains("[Spawn"))
        .unwrap();
    assert!(row.contains("Scann"), "{row}");
    assert!(row.contains("Parser"), "{row}");
    feed(
        &mut terminal,
        live.spawn_activity(&spawn_activity("short", 0, 1, "", Done)),
    );
    feed(&mut terminal, live.finish());
    assert_eq!(terminal.screen().contents().trim(), "Spawn: 1✓ 0✗ 0−");
}
