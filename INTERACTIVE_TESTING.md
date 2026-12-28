# Interactive terminal testing

Run from the repository root with `cargo run -- ...`, not an installed `agent`.
Use a temporary `HOME` to avoid modifying real sessions/history; retain the real
`CARGO_HOME` and `RUSTUP_HOME`. Disable completion audio.

## Offline smoke

1. Start `cargo run -- --model mock --no-completion-sound` in a PTY with an
   explicit window size (for example 80 columns × 24 rows).
2. Feed the PTY output into a terminal emulator. Answer cursor-position requests
   (`ESC [ 6 n`) using the emulator's actual cursor, not a constant coordinate.
3. Type `run sleep 1; echo hi`, then Enter. Confirm a transient Running preview,
   then one completed panel and `Tool completed: hi`. Check screen plus scrollback:
   no Running preview should remain. Confirm a clean new prompt.
4. Repeat a turn; exit with Ctrl-C. Check cursor visibility and terminal modes.
5. Repeat with `AGENT_NO_LIVE=1` and with `--single`.

## Streaming / resize / type-ahead regression

Use a local OpenAI-compatible SSE server (no external provider required), with
`OLLAMA_URL=http://127.0.0.1:<port>` and `--model ollama:test`. Send chat completion
chunks containing sequential numbered lines with a short delay between chunks.

- Stream at least 120 numbered lines; also test long CJK/emoji lines that wrap.
- While streaming, type a long draft; paste multiple lines; move the cursor near
  the start/end and shrink the draft. The input viewport must retain the cursor.
- Resize 80×24 → 40×12 → 100×35. Also test a small window and restore it.
- Check **screen plus scrollback**, not just the raw PTY bytes: all numbered
  output must remain, with no spinner/status/input remnants in the transcript.
- After completion, the draft should be transferred intact to the next prompt.
- Abort a streaming turn using Escape twice; check footer cleanup and that the
  next prompt remains usable.
- Return a tool call whose command/result exceeds one screen. Confirm results
  are appended without erasing previous output and lines beyond 30 are visible.

An xterm-compatible emulator such as `@xterm/headless` plus `node-pty` can drive
this procedure without showing a browser. Install these only in a temporary test
directory. Resize after queued terminal writes have been parsed. Respect
synchronized-output frames (`CSI ? 2026 h/l`) when simulating a visible frame;
resizing between arbitrary transport chunks can intentionally interrupt a draw.

Automated screen-state regressions live in `tests/display_contract.rs` and use
`vt100`. They cover scrollback, partial stream chunks/pending wrap, cursor-based
resizing, Unicode input layout, tiny windows, footer cleanup and long results.
They complement rather than replace native terminal/reflow checks.

## Inline image previews

- In iTerm2, drop a PNG whose name contains spaces into the prompt. Continue
  typing and edit in Vim mode: the cursor should stay visible and there should
  be one editable prompt, with no graphics before or after submitting it.
- Ask the model to show the image, or stream `![Chart](<./chart with spaces.png>)`
  from a local chat-completion fixture. Confirm the reply is the only place the
  image appears, with no separate link line. In native iTerm2, Command-click
  the thumbnail to open the full-size image.
  Try a wide image to check that it does not reserve a square of empty rows.
  Repeat on resume and with `AGENT_NO_LIVE=1`.
- Repeat with another terminal or redirect stdout. Confirm the output contains
  the image path, not OSC 1337 or a base64 blob.
- A headless PTY test can simulate iTerm2 by interpreting multipart OSC 1337 as
  several occupied screen rows and answering cursor-position queries after
  those rows. Treat this as a cursor/layout check, not a native image decode test.

## Realtime voice tool activity

The Unix CLI parity regression runs in `cargo test` without audio hardware or
network services beyond two loopback mock providers. Run it directly with
`cargo test --lib text_and_voice_share_the_tool_display_contract`. It checks the
same live tool/status rows, progress messages, completed panels, and scrollback
cleanup in both modes, without requiring their prompts or footers to match.

Use a local WebSocket Realtime fixture (`AGENT_REALTIME_URL=ws://127.0.0.1:<port>`
and a dummy `OPENAI_API_KEY`) with `cargo run -- --talk --model openai:gpt-realtime
--no-completion-sound --single 'delegate a check'` in the same PTY setup. The CLI
still needs local audio devices; the fixture can ignore microphone frames and
return transcripts without sending audio. Set `AGENT_SPAWN_MODEL=mock` and
`AGENT_MOCK_TURN_DELAY_MS=1500` to make the child row easy to observe.

- On `response.create`, send `response.done` with a `spawn` function call (omit
  the child model to use the environment override). Check that the parent
  Running preview and child task/status appear before `function_call_output`.
- In the next response, issue `communicate` and a delayed `run_shell_command`.
  Check that progress text and the completed panels remain in scrollback, with
  one spawn summary and no Running or child status rows left behind.
- Resize while the child is running. Repeat with `--computer` (no desktop
  actions necessary) and `AGENT_NO_LIVE=1` (completed output only).
- Without `--single`, send a delayed shell call, press Esc to cancel, then
  Ctrl-T. Confirm the text prompt and cursor return cleanly.
