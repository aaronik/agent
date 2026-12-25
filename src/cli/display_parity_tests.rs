//! Exercise the actual CLI mode dispatch and compare visible terminal behavior,
//! not the provider payloads, prompt layouts, or raw escape sequences.
use std::io::{Read, Write};
use std::os::fd::{AsRawFd, FromRawFd};
use std::os::unix::{fs::PermissionsExt, process::CommandExt};
use std::process::{Command, Stdio};
use std::time::Duration;

use clap::Parser;
use futures_util::{SinkExt, StreamExt};
use serde_json::{Value, json};
use tokio::net::TcpListener;
use tokio::time::{Instant, sleep, timeout};
use tokio_tungstenite::{accept_async, tungstenite::Message};
use wiremock::{Mock, MockServer, ResponseTemplate, matchers};

use super::{Args, run_from_cli_args};
use crate::session::{Session, SessionStore};

const COMMAND_ENV: &str = "AGENT_TEST_DISPLAY_PARITY_ARGS";
const CHILD_STATUS: &str = "Inspecting the display fixture";
const TASK: &str = "Review parity";
const PROGRESS: &str = "Continuing the display check";
const PROGRESS_END: &str = "The final line of the progress update";
const SHELL_INTENT: &str = "Check shell output";
const RESULT: &str = "SHELL_RESULT";
const FINISH: &str = "Display check complete";
const CONTINUATION: &str = "No further checks needed";
const SPAWN_SUMMARY: &str = "Spawn: 1 done";
const ROWS: u16 = 24;
const COLS: u16 = 100;

#[test]
fn display_parity_child() {
    let Ok(args) = std::env::var(COMMAND_ENV) else {
        return;
    };
    let args: Vec<String> = serde_json::from_str(&args).unwrap();
    let result = tokio::runtime::Runtime::new()
        .unwrap()
        .block_on(run_from_cli_args(Args::parse_from(args)));
    // Exit without appending libtest's result to the emulated CLI transcript.
    if let Err(error) = result {
        eprintln!("{error}");
        std::process::exit(1);
    }
    std::process::exit(0);
}

#[tokio::test]
async fn text_and_voice_share_the_tool_display_contract() {
    let calls = vec![
        call(
            "spawn",
            json!({"intent": "Delegate a display check", "agents": [{"task": TASK}]}),
        ),
        call(
            "communicate",
            json!({"intent": "Share progress", "message": format!("{PROGRESS}\nChecking the next step\n{PROGRESS_END}")}),
        ),
        call(
            "run_shell_command",
            json!({"intent": SHELL_INTENT, "cmd": "./shell-check"}),
        ),
    ];
    let text = MockServer::start().await;
    for (needle, response) in [
        (
            "function_call_output",
            json!({"output_text": format!("{FINISH}\n{CONTINUATION}")}),
        ),
        ("Check display parity", json!({"output": calls})),
    ] {
        let mut body = String::new();
        if needle == "function_call_output" {
            for delta in [format!("{FINISH}\n"), CONTINUATION.into()] {
                let event = json!({"type": "response.output_text.delta", "delta": delta});
                body.push_str(&format!("data: {event}\n\n"));
            }
        }
        let event = json!({"type": "response.completed", "response": response});
        body.push_str(&format!("data: {event}\n\ndata: [DONE]\n\n"));
        Mock::given(matchers::method("POST"))
            .and(matchers::path("/responses"))
            .and(matchers::body_string_contains(needle))
            .respond_with(ResponseTemplate::new(200).set_body_raw(body, "text/event-stream"))
            .with_priority(if needle == "function_call_output" {
                1
            } else {
                2
            })
            .expect(1)
            .mount(&text)
            .await;
    }
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let voice_url = format!("ws://{}/v1/realtime", listener.local_addr().unwrap());
    let voice = tokio::spawn(serve_realtime(listener, calls));

    for (mode, model, url) in [
        ("text", "openai:test", text.uri()),
        ("voice", "openai:gpt-realtime", voice_url),
    ] {
        check_terminal(mode, model, &url).await;
    }
    timeout(Duration::from_secs(2), voice)
        .await
        .unwrap()
        .unwrap();
}

fn call(name: &str, arguments: Value) -> Value {
    json!({"type": "function_call", "name": name, "call_id": name, "arguments": arguments.to_string()})
}

async fn serve_realtime(listener: TcpListener, calls: Vec<Value>) {
    let (stream, _) = listener.accept().await.unwrap();
    let mut socket = accept_async(stream).await.unwrap();
    let mut outputs = 0;
    while let Some(message) = socket.next().await {
        let message = message.unwrap();
        let Message::Text(message) = message else {
            continue;
        };
        let event: Value = serde_json::from_str(&message).unwrap();
        if event["item"]["type"] == "function_call_output" {
            outputs += 1;
        } else if event["type"] == "response.create" {
            if outputs == 0 {
                socket
                    .send(Message::Text(
                        json!({"type": "response.done", "response": {"output": calls}})
                            .to_string()
                            .into(),
                    ))
                    .await
                    .unwrap();
            } else {
                assert_eq!(outputs, calls.len());
                for event in [
                    json!({"type": "response.output_audio_transcript.done", "transcript": FINISH}),
                    json!({"type": "response.done", "response": {"output": []}}),
                ] {
                    socket
                        .send(Message::Text(event.to_string().into()))
                        .await
                        .unwrap();
                }
                while socket.next().await.is_some_and(|event| event.is_ok()) {}
                return;
            }
        }
    }
    panic!("voice client ended before receiving all tool results");
}

async fn check_terminal(mode: &str, model: &str, url: &str) {
    let home = tempfile::tempdir().unwrap();
    let store = SessionStore::with_root(home.path().join(".agent"));
    let mut session = Session::new("parity".into(), vec![]);
    session.title = Some("Display parity".into());
    store.save(&session).unwrap();
    let agent = home.path().join("worker");
    let shell = home.path().join("shell-check");
    for (script, start, result) in [
        (
            &agent,
            format!(
                r#"[ "$AGENT_CHILD_ACTIVITY" != 1 ] || printf '@agent-activity "{CHILD_STATUS}"\n' >&2"#
            ),
            "worker output",
        ),
        (&shell, String::new(), RESULT),
    ] {
        std::fs::write(
            script,
            format!("#!/bin/sh\n{start}\ni=0\nwhile [ ! -f \"$0.release\" ]; do\n    i=$((i + 1))\n    [ \"$i\" -lt 500 ] || exit 1\n    sleep .01\ndone\nprintf '%s\\n' '{result}'\n"),
        )
        .unwrap();
        std::fs::set_permissions(script, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    let mut args = vec![
        "agent",
        "--model",
        model,
        "--resume",
        "parity",
        "--single",
        "--no-completion-sound",
        "Check display parity",
    ];
    if mode == "voice" {
        args.push("--talk");
    }
    let mut command = Command::new(std::env::current_exe().unwrap());
    command
        .current_dir(home.path())
        .args([
            "--exact",
            "cli::display_parity_tests::display_parity_child",
            "--nocapture",
        ])
        .env(COMMAND_ENV, serde_json::to_string(&args).unwrap())
        .env("HOME", home.path())
        .env("AGENT_NO_LIVE", "0")
        .env("AGENT_TEST_DISABLE_VOICE_AUDIO", "1")
        .env("OPENAI_API_KEY", "parity-fixture")
        .env("AGENT_BASE_URL", url)
        .env("AGENT_REALTIME_URL", url)
        .env("AGENT_SPAWN_BIN", &agent)
        .env_remove("AGENT_VOICE_MODEL")
        .env_remove("AGENT_CHILD_ACTIVITY");
    // Hold each tool until the emulator has actually presented its live frame.
    let release =
        |script: &std::path::Path| std::fs::write(script.with_extension("release"), "").unwrap();
    let (mut master, mut child) = start_pty(command);
    let mut terminal = vt100::Parser::new(ROWS, COLS, 100);
    let mut recent = [0; 8];
    let (mut saw_spawn, mut saw_shell) = (false, false);
    let deadline = Instant::now() + Duration::from_secs(5);
    let status = loop {
        let mut buf = [0; 8192];
        let read = master.read(&mut buf).unwrap_or(0);
        for &byte in &buf[..read] {
            terminal.process(&[byte]);
            recent.rotate_left(1);
            recent[7] = byte;
            if recent.ends_with(b"\x1b[6n") {
                let (row, col) = terminal.screen().cursor_position();
                write!(master, "\x1b[{};{}R", row + 1, col + 1).unwrap();
            }
            if recent.ends_with(b"\x1b[?2026l") && !saw_shell {
                let screen = terminal.screen().contents();
                if !saw_spawn
                    && screen.contains("› Delegate a display check — running")
                    && screen.contains("[Spawn 1/1]")
                    && screen.contains(CHILD_STATUS)
                    && screen.contains(TASK)
                    && !screen.contains(SPAWN_SUMMARY)
                {
                    saw_spawn = true;
                    release(&agent);
                }
                if saw_spawn
                    && screen.contains(" — running")
                    && screen.contains(SHELL_INTENT)
                    && screen.contains(PROGRESS_END)
                    && !screen.contains("[Spawn 1/1]")
                {
                    saw_shell = true;
                    release(&shell);
                }
            }
        }
        if read == 0
            && let Some(status) = child.try_wait().unwrap()
        {
            break Some(status);
        }
        if Instant::now() > deadline {
            release(&agent);
            release(&shell);
            let _ = child.kill();
            child.wait().unwrap();
            break None;
        }
        sleep(Duration::from_millis(5)).await;
    };
    let transcript = transcript(&mut terminal);
    assert!(
        saw_spawn,
        "{mode}: missing live spawn preview and child status:\n{transcript}"
    );
    assert!(
        saw_shell,
        "{mode}: missing live shell preview or progress message:\n{transcript}"
    );
    assert!(
        status.is_some_and(|status| status.success()),
        "{mode}: {status:?}\n{transcript}"
    );
    for text in [SPAWN_SUMMARY, "[SPAWNED AGENT OUTPUT]", PROGRESS, FINISH] {
        assert!(
            transcript.contains(text),
            "{mode}: missing {text:?}\n{transcript}"
        );
    }
    let rows: Vec<_> = transcript.lines().collect();
    let progress = rows
        .iter()
        .position(|row| row.starts_with(PROGRESS))
        .unwrap();
    assert_eq!(
        rows.get(progress.wrapping_sub(1)),
        Some(&""),
        "{mode}: {transcript}"
    );
    assert_eq!(rows.get(progress + 1), Some(&"Checking the next step"));
    assert!(
        rows[progress + 2].starts_with(PROGRESS_END),
        "{mode}: {transcript}"
    );
    assert_eq!(rows.get(progress + 3), Some(&""), "{mode}: {transcript}");
    assert_eq!(
        transcript.matches(SPAWN_SUMMARY).count(),
        1,
        "{mode}: {transcript}"
    );
    for tool in ["Delegate a display check", SHELL_INTENT] {
        assert_eq!(
            transcript
                .lines()
                .filter(|line| line.contains(tool) && line.starts_with('✓'))
                .count(),
            1,
            "{mode}: expected exactly one completed {tool} panel\n{transcript}"
        );
    }
    let expected_reply = if mode == "text" {
        format!("{FINISH}\n{CONTINUATION}")
    } else {
        format!("Agent: {FINISH}")
    };
    assert_eq!(
        transcript.matches(FINISH).count(),
        1,
        "{mode}: {transcript}"
    );
    assert!(
        transcript.contains(&format!("  │ {RESULT}\n\n{expected_reply}")),
        "{mode}: expected one blank line between the tool result and reply\n{transcript}"
    );
    for text in [" — running", "[Spawn 1/1]", CHILD_STATUS] {
        assert!(
            !transcript.contains(text),
            "{mode}: leaked {text:?}\n{transcript}"
        );
    }
    assert!(
        !terminal.screen().hide_cursor(),
        "{mode}: cursor left hidden"
    );
}

fn transcript(terminal: &mut vt100::Parser) -> String {
    terminal.screen_mut().set_scrollback(usize::MAX);
    let oldest = terminal.screen().scrollback();
    let mut lines = String::new();
    for offset in (1..=oldest).rev() {
        terminal.screen_mut().set_scrollback(offset);
        if let Some(line) = terminal.screen().rows(0, COLS).next() {
            lines.push_str(&line);
            lines.push('\n');
        }
    }
    terminal.screen_mut().set_scrollback(0);
    lines.push_str(&terminal.screen().contents());
    lines
}

fn start_pty(mut command: Command) -> (std::fs::File, std::process::Child) {
    let (mut master, mut slave) = (0, 0);
    let mut size = libc::winsize {
        ws_row: ROWS,
        ws_col: COLS,
        ws_xpixel: 0,
        ws_ypixel: 0,
    };
    // SAFETY: openpty initializes both descriptors on success, transferring ownership.
    assert_eq!(
        unsafe {
            libc::openpty(
                &mut master,
                &mut slave,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                &mut size,
            )
        },
        0
    );
    // SAFETY: these are owned descriptors just opened by openpty.
    let master = unsafe { std::fs::File::from_raw_fd(master) };
    let slave = unsafe { std::fs::File::from_raw_fd(slave) };
    command
        .stdin(Stdio::from(slave.try_clone().unwrap()))
        .stdout(Stdio::from(slave.try_clone().unwrap()))
        .stderr(Stdio::from(slave));
    // SAFETY: only async-signal-safe libc calls after fork, before exec.
    unsafe {
        command.pre_exec(|| {
            if libc::setsid() == -1 || libc::ioctl(0, libc::TIOCSCTTY as _, 0) == -1 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
    // SAFETY: master is a live descriptor; nonblocking reads allow a deadline.
    assert_ne!(
        unsafe { libc::fcntl(master.as_raw_fd(), libc::F_SETFL, libc::O_NONBLOCK) },
        -1
    );
    (master, command.spawn().unwrap())
}
