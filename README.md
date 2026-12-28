# Agent

My personal agent harness - starts up instantly, has talk mode, the tools I need including signed in chrome browser.

## Live tabs in your existing Chrome (unpacked extension)

1. In your normal Chrome profile open `chrome://extensions`, enable **Developer mode**, click **Load unpacked**, and select this repo's `chrome-extension` directory. No second profile or Chrome restart is needed. Open its toolbar popup and switch **Allow Agent to control its tabs** on (off by default). The choice persists across Chrome restarts.
2. Run `cargo run -- --model openai:gpt-6-sol` (or your usual tool-capable model). The enabled extension automatically connects once an agent calls `browser`; ask it to call `browser` with `action=status` if you want to check. Use `action=open` with a URL; new tabs open in the background by default and join a green tab group labeled **Agent**. The agent should pass `focus: true` with `action=open` only when you explicitly ask it to focus the tab or window; otherwise it must leave the tab in the background, even if a site appears to require focus. Use the returned `tab_id` for snapshot/screenshot/click/type/scroll/navigate/close; snapshots include the tab's group title and color so grouping can be verified. `screenshot` sends a PNG of the visible viewport to the model (not just base64 text), but Chrome can only capture the active tab in a window: it refuses background Agent tabs and never selects or focuses them implicitly. Only request `focus: true` when the user explicitly asks to focus the tab/window, or the user can select the Agent tab themselves before requesting a screenshot. Multiple harness processes share the bridge; if its host exits, another process takes over the listener on its next browser call. An in-flight action interrupted by host exit has an unknown outcome and is not automatically repeated. The popup refreshes its status while open. On first use, the harness waits up to 35 seconds for Chrome's reconnect alarm; if the extension still shows *Waiting*, reopen its popup to trigger a retry. Chrome may show a connection-refused warning while no agent bridge is running.
3. To stop access, switch **Allow Agent to control its tabs** off in the popup (or disable the extension in `chrome://extensions`). Switching off prevents tab actions but keeps a status-only bridge connection, so the harness can distinguish off from an unloaded extension; tabs remain open while the agent runs, and tabs belonging to the current conversation close on `/clear` or `/new`, or when its agent process exits (including abrupt disconnects if the bridge stays running). If the bridge host and extension disconnect together (for example on crash or Chrome restart), automatic cleanup cannot be guaranteed; check the Agent group manually. The extension can only act on tabs *it opened* since it was installed (ownership survives service-worker sleep); it cannot list or inspect pre-existing tabs. Reload the extension after changing its files.

The local bridge listens on `127.0.0.1:17777` while at least one hosting agent runs. There is no pairing secret: **any process on your machine can call the bridge while the extension is enabled**. Tab IDs are selectors, not authorization; the extension enforces only the narrower boundary that it must have opened a tab before acting on it. The extension requests `<all_urls>` host permission (required by Chrome for `captureVisibleTab`) plus tabs, tabGroups, scripting, storage and alarms permissions; the extension itself still restricts actions to Agent-owned HTTP(S) tabs. Chrome does not enforce that boundary for us, and the screenshot permission may trigger a broader warning on reload. Treat other locally running software as trusted. This is a minimal DOM-based browser tool (not Playwright): snapshots return the page title, complete rendered `document.body.innerText`, and all anchor links as JSON, not raw HTML or Markdown. Browser snapshots are not truncated by the extension or the harness, so large pages can use substantial model context; embedded frames, images, and shadow DOM are not represented by body text. Dynamic sites may require repeated snapshots after navigation, and browser UI/internal pages are inaccessible. For normal browsing, prefer `browser`. `anonymous_browser_session` remains an anonymous Playwright fallback for when live Chrome is unavailable or JavaScript control is needed; it always starts with a fresh empty profile and never copies your Chrome data. Its former `signed_in` argument is removed.

### Network and console diagnostics

Reload **Agent Live Tabs** in `chrome://extensions` and confirm version **0.2.1** or later for request-body lookup. Reloading clears recordings; start recording again and use a newly captured request ID. If you have an older Agent process hosting the bridge, restart it too. Chrome may display a debugging banner while recording; opening Chrome's own DevTools on the same tab can end the recording.

1. Open a tab with `browser` and call `devtools_start` with its `tab_id`. Only the agent session that opened the tab can use these inspection actions.
2. Reproduce the issue. To capture the initial page requests, call `navigate` after starting the recording.
3. Call `network` for recent events and request IDs. Pass `request_id` to inspect one request: redirect hops, request/response headers, HTTP status, timing, transfer sizes, initiator, cache/service-worker flags, TLS, and failures. Extra headers are listed in arrival order because Chrome can send them before or after their matching event. WebSocket and server-sent events include recent frame/message metadata, not payloads. Pass `network_body: "request"` or `"response"` with `request_id` for a preview of the final hop's body when Chrome still has it. Body previews are never fetched by default.

   `network_body: "request"` returns the final hop's method, URL (without query values), request Content-Type, response status and response Content-Type, plus a `body` object. For URL-encoded forms, it preserves the original field order, duplicate fields, and percent encoding; values under recognizable credential fields are replaced with `%5BREDACTED%5D`. Other content types are withheld. Check `body.status` (`complete`, `redacted`, `truncated`, or `unavailable`) and `body.exact` before treating a preview as byte-for-byte. Credential detection is based on field names, so a form can still contain sensitive data under an ordinary name.
4. Call `console` for recent console messages, JavaScript exceptions and browser log entries. Call `devtools_stop` when done. It detaches and clears the capture. Recording also ends if the tab closes, access is switched off, or the extension loses the bridge connection.

The summary shows up to 50 recent events and request IDs; details are retained for up to 100 request IDs, with up to 10 redirect hops each. Headers and body previews are capped. URLs omit credentials, query values and fragments. Header values are redacted except for a small allowlist of protocol and content headers. Paths, query parameter names, console text and requested body previews can still contain sensitive data. This is not a full HAR export: cross-process frame/worker coverage and body retention depend on what the attached Chrome tab target exposes.

These are read-only diagnostics, not a general DevTools Protocol or JavaScript execution interface.

## macOS Computer Use (experimental)

Start a hands-free session with an OpenAI Realtime model (`OPENAI_API_KEY` required):

```sh
cargo run -- --talk --computer --no-completion-sound
```

`-t -C` is the short form. `--computer` also works in text mode with a vision-capable model. It no longer takes a bundle ID: the tool can launch or switch apps and interact with any location on the built-in display, including the Dock, menus, and dialogs.

1. In **System Settings → Privacy & Security**, give your launching terminal (or Agent, if listed separately) **Microphone**, **Accessibility**, and **Screen & System Audio Recording** access. Restart the terminal if prompted. Screenshots require macOS 14 or newer. You can ask “Check computer permissions” to diagnose access.
2. Try: “Open TextEdit, make a new document, type ‘Computer Use test’, then switch to Finder. Don’t save anything.” You don’t have to switch apps yourself.
3. Say **“stop”** to interrupt. The harness cancels pending tool actions on speech start and does not start a new response to the stop command. Actions macOS already received cannot be undone. With `--wake-word`, bare “stop” still works.

For repeated actions, `press` accepts `bundle_id` plus an observed AX `identifier`, or `bundle_id` plus the exact visible `label` (`role` is optional for disambiguation). Repeat `menu_bar: true` for menus. Use several different selectors from one `inspect`, without sending `inspection` or `control`. Each press checks the last explicit observation and searches again in the same foreground process and AX window (or menu bar), even if the numeric IDs changed. Missing or ambiguous targets, incomplete live scans and scope changes fail without pressing. Inspect again after switching windows or using `open_app`. Input still invalidates numeric IDs. The original `inspection` + `control` pair remains snapshot-only. Prefer `type` for focused text and `key` for known shortcuts.

The agent can inspect foreground Accessibility controls or menus, click (including right- and double-click), drag, scroll, type, and press shortcuts. Screenshots are on-demand JPEGs of the **entire built-in display**, at most 1600 pixels on the long edge. Coordinates are pixels from the top-left of the returned image, not macOS display points. Use `screenshot` with `grid: true` for 50-pixel guides and labels every 100 pixels along the edges. The overlay changes only the returned image, not the desktop, image dimensions, or click mapping. For sequences such as selecting a chess piece and clicking its destination, reuse the latest frame for single left clicks as long as the targets stay put. The tool checks foreground process and display geometry, not pixel changes: capture again when input may navigate, open a dialog, or move targets. A new capture, drag, scroll, right-click, double-click, key, type, accessibility press, or app launch invalidates the previous frame. There’s no video stream or external-display fallback. The agent is instructed to wait for explicit confirmation before sending, buying, deleting, or similar actions; the tool cannot determine those effects from arbitrary native UI.

For a predictable result, combine an action with AX verification. For example, in a focused TextEdit window:

```json
{"action":"key","bundle_id":"com.apple.TextEdit","key":"o","modifiers":["cmd"],"wait_for":{"bundle_id":"com.apple.TextEdit","role":"AXButton","label":"Cancel","timeout_ms":3000},"intent":"Open the file chooser and verify it appears"}
```

`wait_for` inherits the action’s `bundle_id` unless overridden. With `open_app` or `inspect`, `wait_for: {}` waits for any focused window of that app. Use `inspect` with `wait_for` to wait without sending input. An AX wait can check an exact `window_title`, a case-sensitive `window_title_contains` substring of the reported title, a control exposed by AX (`identifier` or `role` + `label`, optionally `enabled`), or both. It returns `wait.status` (`matched` or `timed_out`) and the latest `wait.state`, including an inspection token when available. It checks the resulting state, even if it was already true; it never repeats the input. AX scans are bounded and can omit controls in large trees. An in-progress scan can finish after the wait budget. A timeout is not proof that the input failed.

When the result is visible but not exposed through AX (a canvas, for example), pass `wait_for.region_change` instead of an AX condition. Use a rectangle in the latest screenshot’s pixel coordinates and pass its `frame` token. The tool compares against that screenshot before dispatching input, samples only the selected rectangle for changes, then returns the latest whole-display screenshot and a new `wait.state.frame` on match or timeout when a fresh frame is available.

```json
{"action":"drag","frame":"<latest frame>","x":320,"y":695,"to_x":320,"to_y":557,"wait_for":{"bundle_id":"com.google.Chrome","region_change":{"x":40,"y":275,"width":70,"height":70,"settle_ms":250},"timeout_ms":2500},"intent":"Move a piece and watch a square affected by the reply"}
```

Choose a region that changes for the expected result, not just for your own input. If both updates affect the same region, use a longer `settle_ms` (default 400 ms) or make a second, observation-only call with `action: "screenshot"`, the returned frame, and the same visual condition. A pixel change does not prove a specific event happened. Exclude unrelated animation and blinking cursors. Visual waits require screen recording permission and stop if the foreground app or display changes.

**Privacy:** The model can see anything visible on the built-in display, including notifications and other apps. Screenshots are saved in the conversation, but only the latest computer screenshot is kept in model context. Close or hide sensitive material before using the feature. The opt-in lasts only for this process and is not passed to subagents.

## Subagent activity

When `spawn` runs in a live terminal, each child gets a temporary row showing its task, current tool intent or progress message, and elapsed time. “Waiting for model” means no tool is running. Children are marked done or failed individually; when the batch finishes, the rows collapse to one summary. Short terminals group overflow rows, and narrow terminals omit the clock. Piped output and `AGENT_NO_LIVE=1` keep the original final-result-only behavior. Results still reach the parent together, in request order.

## Commands

```sh
cargo fmt --check
cargo clippy -- -D warnings
cargo test
```

### Shell tab completion

With `agent` on your `PATH`, load completions for your shell:

- **zsh** (after `compinit`): `source <(agent --generate-completions zsh)`
- **Bash**: `eval "$(agent --generate-completions bash)"`
- **Fish**: `agent --generate-completions fish | source`

Try typing `agent --res` and pressing Tab to complete `--resume`. Put the
matching line in your shell's startup file to enable it in future terminals.
If you’re developing from this repo, use `cargo run -- -g zsh` (or the shell
of your choice) to generate the script; completion is registered for `agent`,
not `cargo run`.

### Running the agent

Run the mocked offline vertical slice:

```sh
cargo run -- --model mock --single "run echo hi"
```

`-s` / `--single` prints the final session cost after a text turn, including
tool rounds and any prior turns if you resumed a session.

Use `-F PATH` or `--folder PATH` to list saved sessions started in that exact
folder (not its subfolders), newest activity first. For example,
`agent --folder .` lists sessions started in the current folder. Each line shows
a session ID and, when available, its title or first prompt. Use
`agent --resume ID` to reopen a session.

Run with OpenAI:

```sh
OPENAI_API_KEY=... cargo run -- --model openai:gpt-6-sol
cargo run -- --model openai:gpt-6-sol --single --image screenshot.png "What is wrong here?"
```

Use `-f` or `--fast` to start with OpenAI Priority processing enabled, or type `/fast` in
an interactive text chat to toggle it for the session. The setting is saved
and restored when you resume. The footer shows `fast:on` after any `git:allowed`
badge; it indicates that Fast mode is requested, not the tier that served the
response. `/session` also shows the current setting. Fast mode requests
`service_tier: "priority"` without changing the model. Support depends on your
model and API project. Priority may cost more.
The `Cost` footer uses the tier OpenAI actually reports, including when a Fast
request is served at standard rates. Run `/pricing refresh` to update cached
LiteLLM rates. If the provider doesn't report a tier for a Fast request or a
needed Fast rate is missing, the footer marks that portion `unknown`.
Spawned OpenAI text agents inherit Fast mode when it is enabled in the parent
session. The toggle doesn't apply to Ollama, realtime voice, or background titles.

Use `-e` or `--trim-context` to enable model-directed tool-output trimming for a
text session, or toggle it with `/trim-context`. The setting is saved and shown
as `trim:on` in the footer. When enabled, large text tool results get numbered
headers. The model can keep exact excerpts after it has used a result and can
request the original again if needed. It can send a trim and its next tool call
in the same response, so batching needs no additional provider request. The
original tool result stays in the saved transcript. Turning the mode off sends
the untrimmed history again. The mode is off by default. Each trim has its
own compact tool panel, showing which output changed, line counts, and
estimated output tokens saved. Links open the kept and discarded text without
printing either in the panel.

Run with Ollama (using a vision-capable model):

```sh
OLLAMA_URL=http://localhost:11434 cargo run -- --model ollama:llama3.1
cargo run -- --model ollama:llava --single --image photo.jpg "Describe this image"
```

`--image PATH` works in text, `--single`, and `--command` modes and may be repeated.
For a voice conversation, start with `--talk --image photo.jpg "What should I notice?"`,
then discuss the image naturally. To speak one prompt and exit after its response, use
`--talk --single "What should I notice?"`. To require a spoken wake word at the beginning of each new request, run
`cargo run -- --talk --wake-word Computer` (or `-w Jarvis`). For example, “Computer, what time is it?”
triggers a reply; “What time is it, Computer?” does not. Matching ignores case, and the wake word is
removed from the request. Microphone audio still goes to OpenAI for transcription; non-matching turns
are removed from the realtime conversation. Speaking a new wake-word request during a reply stops
playback and replaces that reply once the new request has been transcribed; unlike ordinary talk
mode, it cannot interrupt at the instant you start speaking. Microphone audio continues to be sent
for transcription while the agent is speaking. An initial typed query still gets an
immediate response.
In an interactive text chat, drag an image from Finder into the
prompt, optionally add a question, and press Enter. This works on any turn, including resumed
chats. PNG, JPEG, GIF, and WebP files are supported. The selected model must support vision.

Dropped images stay as editable paths in the prompt and are still sent to the model as
attachments. Only assistant replies show thumbnails. To place a local image in a reply,
use Markdown such as `![Chart](./chart.png)`. Remote images stay links and are not fetched.
In iTerm2, previews fit within roughly 20 columns × 20 rows. Command-click the thumbnail
to open the full-size image. Other terminals show the path instead.

Refresh cached LiteLLM pricing data:

```sh
cargo run -- --update-pricing
```

List available models with input, cached-input (cache-read), and output prices
in USD per million tokens, using locally cached LiteLLM rates:

```sh
cargo run -- --models
```

`--list-models` and interactive `/models` show the same prices. Missing rates
appear as `unknown`; refresh them with the command above or `/pricing refresh`.

Agent state is stored under `$HOME/.agent`.
Pricing data is cached under `$HOME/.agent/pricing`.
User-level instructions are read from `$HOME/.agent/AGENTS.md`.

## Background monitors

In an interactive text chat, ask the agent to monitor a condition (for example, “Let me know when the build finishes”). The `monitor` tool starts a background shell check and returns control to the prompt. It polls until the command exits successfully (status 0), then wakes the agent once with a message labeled as a monitor event, not a user message. Failed checks retry at the configured interval.

The status footer and `/session` show an active count (for example, `monitors:2`). Use `/monitors` to see active monitor IDs, commands, intervals, and wake-up messages. Ask the agent to stop a monitor by ID when you no longer need it. Monitors are scoped to the running process: they stop when it exits and are not restored when a session is resumed. Use checks that are safe to run repeatedly; the tool runs them on your machine with your normal shell permissions. Background monitoring is unavailable in `--single` mode.

## Finding saved conversations

Use `/find browser playwright timeout` to search saved user and assistant messages.
Results rank by the number of distinct query words found anywhere in a conversation,
then by how many occur together in one message, then by most recently saved.
Partial matches are included; repeated words do not increase a result's score.
Matching is case-insensitive, splits filename components, and ignores common query
stopwords. It does not infer synonyms or correct typos.

Each result shows an excerpt around a match in its best-matching message and a
`/resume <session_id>` command. Search excludes the current session, tool output,
system messages, and compaction archives, and returns at most ten conversations.
It runs locally without model calls or an index. `/resume` completion remains a
quick picker based on opening-message previews.

## Terminal output

During a running text turn, type a note and press Enter to steer the agent's next model request. Notes are saved in the session; they do not interrupt an in-flight request or tool. Unsubmitted text remains in the next prompt.


Live output uses normal terminal scrollback. Running tools appear as compact,
transient previews above the input footer; only completed panels enter scrollback.
Previews are shortened to fit (at most three rows total, with an overflow count)
and hidden when the window is too small. Completed commands/results are not
shortened to a 30-line display preview (the tool layer's size limits still apply).
Long input wraps by display width and keeps the editing cursor visible.
Piped output and `AGENT_NO_LIVE=1` omit Running previews entirely.

Set `AGENT_NO_LIVE=1` to disable the working footer and animation. Supporting
terminals use synchronized output to avoid presenting half-drawn frames; a resize
that interrupts a frame can still behave differently across terminal emulators.
See [INTERACTIVE_TESTING.md](INTERACTIVE_TESTING.md) for regression checks.

## Skills

Create user skills at `~/.agent/skills/<name>/SKILL.md` or project skills at
`.agent/skills/<name>/SKILL.md`. Project skills override user skills with the same name.
The agent can author these files using its normal file tools. Invoke a skill with
`/<name> [arguments]`; discovered skills also appear in slash completion.

```md
---
name: review
description: Review code for correctness
---
Review the requested code, run relevant tests, and report concrete issues.
```
