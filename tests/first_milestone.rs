use agent_rs::cli::{completion_values_for_line, completion_values_for_line_with_models};
use agent_rs::session::SessionStore;
use assert_cmd::Command;
use predicates::prelude::PredicateBooleanExt;
use serde_json::json;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

/// Normal integration tests must never trigger host audio. Tests that verify
/// completion audio construct `Command` directly and replace `afplay`.
fn agent_command() -> Command {
    let mut command = Command::cargo_bin("agent").expect("agent binary");
    command.arg("--no-completion-sound");
    command
}

#[test]
fn folder_lists_matching_sessions_by_latest_update() {
    use agent_rs::agent::AgentMessage;
    use agent_rs::session::Session;

    let home = tempfile::tempdir().unwrap();
    let workspace = tempfile::tempdir().unwrap();
    let project = workspace.path().join("my project");
    let child = project.join("child");
    std::fs::create_dir_all(&child).unwrap();
    let store = SessionStore::with_root(home.path().join(".agent"));
    let now = chrono::Local::now();
    // Save in the opposite order from the sessions' activity timestamps.
    for (id, folder, minutes_ago, title) in [
        ("recent", Some(&project), 1, Some("Recent Work")),
        ("older", Some(&project), 5, None),
        ("child", Some(&child), 0, None),
        ("unknown", None, 0, None),
    ] {
        let mut messages = Vec::new();
        if let Some(folder) = folder {
            messages.push(AgentMessage::System {
                content: format!("[SYSTEM INFO] pwd: {}", folder.display()),
            });
        } else {
            messages.push(AgentMessage::User {
                content: format!("[SYSTEM INFO] pwd: {}", project.display()),
            });
        }
        messages.push(AgentMessage::User {
            content: "First\nprompt".into(),
        });
        let mut session = Session::new(id.into(), messages);
        session.updated_at = now - chrono::Duration::minutes(minutes_ago);
        session.title = title.map(str::to_owned);
        store.save(&session).unwrap();
    }
    std::fs::write(store.sessions_dir().join("broken.json"), "invalid JSON").unwrap();

    for flag in ["--folder", "-F"] {
        agent_command()
            .env("HOME", home.path())
            .env_remove("OPENAI_API_KEY")
            .current_dir(workspace.path())
            .args([flag, "my project"])
            .assert()
            .success()
            .stdout("recent\tRecent Work\nolder\tFirst prompt\n")
            .stderr("");
    }
    assert_eq!(store.list_session_ids().unwrap().len(), 5);
    assert_eq!(store.load(None).unwrap().session_id, "unknown");

    #[cfg(unix)]
    {
        let alias = workspace.path().join("alias");
        std::os::unix::fs::symlink(&project, &alias).unwrap();
        agent_command()
            .env("HOME", home.path())
            .arg("--folder")
            .arg(alias)
            .assert()
            .success()
            .stdout("recent\tRecent Work\nolder\tFirst prompt\n");
    }
}

#[test]
fn folder_with_no_saved_sessions_prints_nothing() {
    let home = tempfile::tempdir().unwrap();
    agent_command()
        .env("HOME", home.path())
        .args(["--folder", "."])
        .assert()
        .success()
        .stdout("")
        .stderr("");
    assert!(!home.path().join(".agent").exists());
}

#[test]
#[cfg(target_os = "macos")]
fn successful_text_turn_plays_completion_sound() {
    let temp_home = tempfile::tempdir().expect("temp home");
    let fake_bin = tempfile::tempdir().expect("fake bin");
    let sound_log = temp_home.path().join("sound.log");
    let afplay = fake_bin.path().join("afplay");
    std::fs::write(
        &afplay,
        "#!/bin/sh\nprintf '%s' \"$1\" > \"$AGENT_SOUND_LOG\"\n",
    )
    .expect("write fake afplay");
    use std::os::unix::fs::PermissionsExt;
    std::fs::set_permissions(&afplay, std::fs::Permissions::from_mode(0o755))
        .expect("make fake afplay executable");

    let path = format!(
        "{}:{}",
        fake_bin.path().display(),
        std::env::var("PATH").expect("PATH")
    );
    let mut cmd = Command::cargo_bin("agent").expect("agent binary");
    cmd.env("HOME", temp_home.path())
        .env("PATH", path)
        .env("AGENT_SOUND_LOG", &sound_log)
        .args(["--model", "mock", "--single", "run echo hi"])
        .assert()
        .success();

    for _ in 0..20 {
        if sound_log.exists() {
            break;
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
    assert_eq!(
        std::fs::read_to_string(sound_log).expect("completion sound was played"),
        "/System/Library/Sounds/Ping.aiff"
    );
}

#[test]
fn voice_startup_failure_prints_saved_session_id() {
    let home = tempfile::tempdir().unwrap();
    let output = agent_command()
        .env("HOME", home.path())
        .env_remove("OPENAI_API_KEY")
        .args(["--model", "openai:gpt-realtime", "--talk"])
        .assert()
        .failure()
        .get_output()
        .clone();
    let stdout = String::from_utf8(output.stdout).unwrap();
    let id = stdout
        .lines()
        .find_map(|line| line.strip_prefix("sessionId: "))
        .expect("voice errors must print the session ID");
    let store = SessionStore::with_root(home.path().join(".agent"));
    assert_eq!(store.load(Some(id)).unwrap().session_id, id);
    assert!(
        String::from_utf8(output.stderr)
            .unwrap()
            .contains("OPENAI_API_KEY")
    );
}

#[test]
#[cfg(unix)]
fn ctrl_c_at_prompt_prints_session_id_on_exit() {
    use std::io::{Read, Write};
    use std::os::fd::FromRawFd;
    use std::process::{Command as StdCommand, Stdio};
    use std::time::{Duration, Instant};

    let home = tempfile::tempdir().unwrap();
    let mut master = 0;
    let mut slave = 0;
    // SAFETY: openpty initializes both file descriptors on success.
    assert_eq!(
        unsafe {
            libc::openpty(
                &mut master,
                &mut slave,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        },
        0
    );
    // SAFETY: master and slave are owned descriptors returned by openpty.
    let mut master = unsafe { std::fs::File::from_raw_fd(master) };
    let slave = unsafe { std::fs::File::from_raw_fd(slave) };
    let slave_out = slave.try_clone().unwrap();
    let slave_err = slave.try_clone().unwrap();
    let mut child = StdCommand::new(assert_cmd::cargo::cargo_bin!("agent"))
        .env("HOME", home.path())
        .args(["--model", "mock", "--no-completion-sound"])
        .stdin(Stdio::from(slave))
        .stdout(Stdio::from(slave_out))
        .stderr(Stdio::from(slave_err))
        .spawn()
        .unwrap();
    // Set nonblocking mode so the test can time out rather than hang on a broken exit.
    let fd = std::os::fd::AsRawFd::as_raw_fd(&master);
    // SAFETY: fd is a live PTY descriptor.
    unsafe { libc::fcntl(fd, libc::F_SETFL, libc::O_NONBLOCK) };
    let mut output = Vec::new();
    let deadline = Instant::now() + Duration::from_secs(5);
    while !output.windows(11).any(|bytes| bytes == b"sessionId: ") {
        assert!(
            Instant::now() < deadline,
            "agent did not start: {}",
            String::from_utf8_lossy(&output)
        );
        let mut buf = [0; 4096];
        if let Ok(n) = master.read(&mut buf) {
            output.extend_from_slice(&buf[..n]);
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    while !output.windows(4).any(|bytes| bytes == b"\x1b[6n") {
        assert!(
            Instant::now() < deadline,
            "no cursor query: {}",
            String::from_utf8_lossy(&output)
        );
        let mut buf = [0; 4096];
        if let Ok(n) = master.read(&mut buf) {
            output.extend_from_slice(&buf[..n]);
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    master.write_all(b"\x1b[1;1R").unwrap();
    std::thread::sleep(Duration::from_millis(100));
    master.write_all(b"\x03").unwrap();
    while child.try_wait().unwrap().is_none() && Instant::now() < deadline {
        let mut buf = [0; 4096];
        if let Ok(n) = master.read(&mut buf) {
            output.extend_from_slice(&buf[..n]);
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    if child.try_wait().unwrap().is_none() {
        child.kill().unwrap();
        child.wait().unwrap();
        panic!(
            "agent did not exit after Ctrl-C: {}",
            String::from_utf8_lossy(&output)
        );
    }
    let mut buf = [0; 4096];
    while let Ok(n) = master.read(&mut buf) {
        if n == 0 {
            break;
        }
        output.extend_from_slice(&buf[..n]);
    }
    let output = String::from_utf8_lossy(&output);
    let id = output
        .lines()
        .find_map(|line| line.trim().strip_prefix("sessionId: "))
        .unwrap();
    let label = format!("sessionId: {id}");
    let (before_prompt, after_prompt) = output.split_once("\x1b[6n").unwrap();
    let rows: Vec<_> = before_prompt.lines().collect();
    let index = rows.iter().position(|row| row.contains("Cost: ")).unwrap();
    assert!(
        rows[..index].iter().any(|row| row.contains(&label)),
        "{output}"
    );
    // The preceding row contains invisible title and cursor-style escapes.
    let mut terminal = vt100::Parser::new(24, 120, 0);
    terminal.process(before_prompt.as_bytes());
    let screen = terminal.screen().contents();
    let (above, _) = screen.split_once("Cost: ").unwrap();
    assert!(
        above.ends_with("\n\n") && !above.ends_with("\n\n\n"),
        "{screen:?}"
    );
    let status = rows[index];
    assert!(status.starts_with("\x1b[2mCost: "), "{output}");
    assert!(status.ends_with("\x1b[0m"), "{output}");
    assert!(rows[index + 1].contains(&label), "{output}");
    assert_eq!(after_prompt.matches(&label).count(), 1, "{output}");
}

#[test]
#[cfg(unix)]
fn ctrl_c_while_title_request_in_flight_exits_immediately() {
    assert_prompt_exit_aborts_title(b"\x03");
}

#[test]
#[cfg(unix)]
fn ctrl_d_while_title_request_in_flight_exits_immediately() {
    assert_prompt_exit_aborts_title(b"\x04");
}

#[cfg(unix)]
fn assert_prompt_exit_aborts_title(exit_key: &[u8]) {
    use agent_rs::agent::AgentMessage;
    use agent_rs::session::Session;
    use std::io::{Read, Write};
    use std::os::fd::{AsRawFd, FromRawFd};
    use std::process::{Command as StdCommand, Stdio};
    use std::time::{Duration, Instant};

    let home = tempfile::tempdir().unwrap();
    let store = SessionStore::with_root(home.path().join(".agent"));
    let session = Session::new(
        "pending-title".into(),
        vec![AgentMessage::User {
            content: "hello".into(),
        }],
    );
    store.save(&session).unwrap();

    let (mut master, mut slave) = (0, 0);
    let mut size = libc::winsize {
        ws_row: 24,
        ws_col: 80,
        ws_xpixel: 0,
        ws_ypixel: 0,
    };
    // SAFETY: openpty initializes both descriptors and reads a valid window size.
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
    // SAFETY: these are owned descriptors returned by openpty.
    let mut master = unsafe { std::fs::File::from_raw_fd(master) };
    let slave = unsafe { std::fs::File::from_raw_fd(slave) };
    let mut child = StdCommand::new(assert_cmd::cargo::cargo_bin!("agent"))
        .env("HOME", home.path())
        .env("AGENT_MOCK_TITLE_DELAY_MS", "15000")
        .args([
            "--model",
            "mock",
            "--no-completion-sound",
            "--resume",
            &session.session_id,
        ])
        .stdin(Stdio::from(slave.try_clone().unwrap()))
        .stdout(Stdio::from(slave.try_clone().unwrap()))
        .stderr(Stdio::from(slave))
        .spawn()
        .unwrap();
    // SAFETY: master remains a live PTY descriptor throughout the test.
    assert_ne!(
        unsafe { libc::fcntl(master.as_raw_fd(), libc::F_SETFL, libc::O_NONBLOCK) },
        -1
    );
    let mut terminal = vt100::Parser::new(24, 80, 100);
    let mut output = Vec::new();
    let deadline = Instant::now() + Duration::from_secs(5);
    let mut answered_query = false;
    let mut pending_query = Vec::new();
    while Instant::now() < deadline {
        let mut buf = [0; 4096];
        if let Ok(n) = master.read(&mut buf) {
            output.extend_from_slice(&buf[..n]);
            for byte in &buf[..n] {
                terminal.process(&[*byte]);
                pending_query.push(*byte);
                if pending_query.ends_with(b"\x1b[6n") {
                    let (row, col) = terminal.screen().cursor_position();
                    write!(master, "\x1b[{};{}R", row + 1, col + 1).unwrap();
                    answered_query = true;
                }
            }
        }
        if answered_query {
            break;
        }
        std::thread::sleep(Duration::from_millis(10));
    }
    if !answered_query {
        child.kill().unwrap();
        child.wait().unwrap();
        panic!("no cursor query: {}", String::from_utf8_lossy(&output));
    }
    std::thread::sleep(Duration::from_millis(100));
    master.write_all(exit_key).unwrap();
    let deadline = Instant::now() + Duration::from_secs(2);
    let status = loop {
        let mut buf = [0; 4096];
        if let Ok(n) = master.read(&mut buf) {
            output.extend_from_slice(&buf[..n]);
        }
        if let Some(status) = child.try_wait().unwrap() {
            break status;
        }
        if Instant::now() >= deadline {
            child.kill().unwrap();
            child.wait().unwrap();
            panic!(
                "agent waited for the in-flight title after {exit_key:?}: {}",
                String::from_utf8_lossy(&output)
            );
        }
        std::thread::sleep(Duration::from_millis(10));
    };
    assert!(status.success(), "{}", String::from_utf8_lossy(&output));
    assert!(!output.windows(17).any(|s| s == b"Mock Conversation"));
    let saved = store.load(Some(&session.session_id)).unwrap();
    assert!(saved.title.is_none(), "{:?}", saved.title);
    assert!(saved.name_usages.is_empty());
}

#[test]
#[cfg(unix)]
fn tty_turn_sets_two_word_conversation_title() {
    use std::io::Read;
    use std::os::fd::FromRawFd;
    use std::process::{Command as StdCommand, Stdio};

    let home = tempfile::tempdir().unwrap();
    let mut master = 0;
    let mut slave = 0;
    // SAFETY: openpty initializes both descriptors on success.
    assert_eq!(
        unsafe {
            libc::openpty(
                &mut master,
                &mut slave,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        },
        0
    );
    // SAFETY: both descriptors are owned by this test.
    let mut master = unsafe { std::fs::File::from_raw_fd(master) };
    let slave = unsafe { std::fs::File::from_raw_fd(slave) };
    let mut child = StdCommand::new(assert_cmd::cargo::cargo_bin!("agent"))
        .env("HOME", home.path())
        .env("AGENT_NO_LIVE", "1")
        .env("AGENT_MOCK_TITLE_DELAY_MS", "350")
        .args([
            "--model",
            "mock",
            "--single",
            "--no-completion-sound",
            "Can you change the terminal title for this conversation?",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::from(slave.try_clone().unwrap()))
        .stderr(Stdio::from(slave))
        .spawn()
        .unwrap();
    let reader = std::thread::spawn(move || {
        let mut output = String::new();
        master.read_to_string(&mut output).unwrap();
        output
    });
    assert!(child.wait().unwrap().success());
    let output = reader.join().unwrap();
    let response_at = output.find("Tool completed: hi").expect("main response");
    let title_at = output
        .find("\x1b]0;Mock Conversation\x07")
        .expect("generated title");
    assert!(
        response_at < title_at,
        "title blocked the main response: {output}"
    );
    let store = SessionStore::with_root(home.path().join(".agent"));
    let saved = store.load(None).unwrap();
    assert_eq!(saved.title.as_deref(), Some("Mock Conversation"));
    assert!(
        saved
            .messages
            .iter()
            .any(|message| message.content().contains("Tool completed: hi"))
    );
}

#[test]
#[cfg(unix)]
fn fast_title_appears_before_slow_first_response_and_persists() {
    use std::io::Read;
    use std::os::fd::FromRawFd;
    use std::process::{Command as StdCommand, Stdio};
    let home = tempfile::tempdir().unwrap();
    let (mut master, mut slave) = (0, 0);
    // SAFETY: openpty initializes both descriptors on success.
    assert_eq!(
        unsafe {
            libc::openpty(
                &mut master,
                &mut slave,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        },
        0
    );
    // SAFETY: the descriptors returned by openpty are owned by this test.
    let mut master = unsafe { std::fs::File::from_raw_fd(master) };
    let slave = unsafe { std::fs::File::from_raw_fd(slave) };
    let mut child = StdCommand::new(assert_cmd::cargo::cargo_bin!("agent"))
        .env("HOME", home.path())
        .env("AGENT_NO_LIVE", "1")
        .env("AGENT_MOCK_TURN_DELAY_MS", "300")
        .args([
            "--model",
            "mock",
            "--single",
            "--no-completion-sound",
            "run echo hi",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::from(slave.try_clone().unwrap()))
        .stderr(Stdio::from(slave))
        .spawn()
        .unwrap();
    let reader = std::thread::spawn(move || {
        let mut output = String::new();
        master.read_to_string(&mut output).unwrap();
        output
    });
    assert!(child.wait().unwrap().success());
    let output = reader.join().unwrap();
    let title = output.find("\x1b]0;Mock Conversation\x07").expect("title");
    let response = output.find("Tool completed: hi").expect("response");
    assert!(title < response, "title waited for main response: {output}");
    let saved = SessionStore::with_root(home.path().join(".agent"))
        .load(None)
        .unwrap();
    assert_eq!(saved.title.as_deref(), Some("Mock Conversation"));
    assert_eq!(saved.name_usages.len(), 1);
    assert!(
        saved
            .messages
            .iter()
            .any(|message| message.content().contains("Tool completed: hi"))
    );
}

#[test]
fn mock_single_turn_executes_tool_and_saves_session() {
    let temp_home = tempfile::tempdir().expect("temp home");

    let mut cmd = agent_command();
    let output = cmd
        .env("HOME", temp_home.path())
        .args(["--model", "mock", "--single", "run echo hi"])
        .output()
        .expect("agent output");
    assert!(output.status.success());
    let stdout = String::from_utf8(output.stdout).expect("utf8 stdout");
    let printed_session_id = assert_single_guid_session_id_line(&stdout);
    assert!(!stdout.contains(" — running"));
    assert_eq!(stdout.matches("✓").count(), 1);
    let ok_index = stdout.find("✓").expect("completed tool panel");
    let final_index = stdout
        .find("Tool completed: hi")
        .expect("final assistant response");
    assert!(ok_index < final_index);

    let sessions_dir = temp_home.path().join(".agent").join("sessions");
    let entries = std::fs::read_dir(&sessions_dir)
        .expect("sessions dir")
        .collect::<Result<Vec<_>, _>>()
        .expect("session entries");
    assert_eq!(entries.len(), 1);

    let payload = std::fs::read_to_string(entries[0].path()).expect("session payload");
    let value: serde_json::Value = serde_json::from_str(&payload).expect("session json");
    assert_eq!(value["schema_version"], 1);
    assert_eq!(value["session_id"], printed_session_id.as_str());
    assert_eq!(value["messages"][0]["role"], "system");
    assert!(
        value["messages"]
            .as_array()
            .expect("messages")
            .iter()
            .any(|message| message["role"] == "tool"
                && message["name"] == "run_shell_command"
                && message["content"].as_str().unwrap_or("").contains("hi"))
    );
}

#[test]
fn default_store_uses_consolidated_agent_home_directory() {
    let temp_home = tempfile::tempdir().expect("temp home");

    let mut cmd = agent_command();
    cmd.env("HOME", temp_home.path())
        .args(["--model", "mock", "--single", "run echo hi"])
        .assert()
        .success();

    assert!(temp_home.path().join(".agent").join("sessions").exists());
    assert!(!temp_home.path().join(".agent-rs").exists());
}

#[test]
fn submitted_user_message_is_rendered_as_durable_output() {
    let temp_home = tempfile::tempdir().expect("temp home");

    let mut cmd = agent_command();
    let output = cmd
        .env("HOME", temp_home.path())
        .args(["--model", "mock", "--single", "a unique user message"])
        .output()
        .expect("agent output");

    assert!(output.status.success());
    let stdout = String::from_utf8(output.stdout).expect("utf8 stdout");
    assert_eq!(
        stdout.matches("a unique user message").count(),
        1,
        "{stdout}"
    );
}

#[test]
fn submitted_user_message_does_not_print_working_placeholder() {
    let temp_home = tempfile::tempdir().expect("temp home");

    let mut cmd = agent_command();
    let output = cmd
        .env("HOME", temp_home.path())
        .args(["--model", "mock", "--single", "run echo hi"])
        .output()
        .expect("agent output");
    assert!(output.status.success());
    let stdout = String::from_utf8(output.stdout).expect("utf8 stdout");
    assert_single_guid_session_id_line(&stdout);

    assert!(!stdout.contains("Working..."));
    assert!(!stdout.contains(" — running"));
    assert!(stdout.contains("Tool completed: hi"));
}

#[test]
fn interactive_start_does_not_replay_latest_session_without_resume() {
    let temp_home = tempfile::tempdir().expect("temp home");

    let mut initial = agent_command();
    initial
        .env("HOME", temp_home.path())
        .args(["--model", "mock", "--single", "stale output sentinel"])
        .assert()
        .success();

    for flags in [vec![], vec!["-t"], vec!["--talk"]] {
        let mut interactive = agent_command();
        let output = interactive
            .env("HOME", temp_home.path())
            .args(["--model", "mock"])
            .args(&flags)
            .output()
            .expect("interactive output");
        let stdout = String::from_utf8(output.stdout).expect("utf8 stdout");

        assert!(
            !output.status.success(),
            "non-TTY text input and mock voice should be rejected"
        );
        assert!(
            !stdout.contains("stale output sentinel"),
            "an implicit session ({flags:?}) must not replay the global latest session: {stdout}"
        );
    }
}

#[test]
fn resume_restores_saved_model_unless_explicitly_overridden() {
    let home = tempfile::tempdir().expect("home");
    agent_command()
        .env("HOME", home.path())
        .args(["--model", "mock", "--single", "hello"])
        .assert()
        .success();
    let store = SessionStore::with_root(home.path().join(".agent"));
    let id = store.load(None).expect("saved session").session_id;

    for resume in [vec!["-r"], vec!["-r", id.as_str()]] {
        agent_command()
            .env("HOME", home.path())
            .env("AGENT_MODEL", "openai:other-default")
            .args(["--single"])
            .args(resume)
            .assert()
            .success()
            .stdout(predicates::str::contains("model: mock"));
    }
    agent_command()
        .env("HOME", home.path())
        .args([
            "-r",
            &id,
            "--model",
            "mock:override",
            "--single",
            "hello again",
        ])
        .assert()
        .success()
        .stdout(predicates::str::contains("model: mock:override"));
    agent_command()
        .env("HOME", home.path())
        .args(["-r", "--single"])
        .assert()
        .success()
        .stdout(predicates::str::contains("model: mock:override"));
}

#[test]
fn allow_git_is_saved_and_restored_on_cli_resume() {
    let home = tempfile::tempdir().expect("home");
    let store = SessionStore::with_root(home.path().join(".agent"));
    agent_command()
        .env("HOME", home.path())
        .args(["--model", "mock", "--single", "/allow-git"])
        .assert()
        .success();
    let session = store.load(None).expect("saved session");
    assert!(session.allow_git_writes);

    agent_command()
        .env("HOME", home.path())
        .args(["--single", "--resume", &session.session_id, "/session"])
        .assert()
        .success()
        .stdout(predicates::str::contains("git:allowed"));

    agent_command()
        .env("HOME", home.path())
        .args(["--single", "--resume", &session.session_id, "/allow-git"])
        .assert()
        .success();
    assert!(!store.load(None).expect("disabled session").allow_git_writes);
}

#[test]
fn allow_git_flag_is_saved_before_first_turn() {
    let home = tempfile::tempdir().unwrap();
    agent_command()
        .env("HOME", home.path())
        .args(["--model", "mock", "--single", "--allow-git", "/session"])
        .assert()
        .success()
        .stdout(predicates::str::contains("git:allowed"));
    let store = SessionStore::with_root(home.path().join(".agent"));
    assert!(store.load(None).unwrap().allow_git_writes);
}

#[test]
fn resume_legacy_session_uses_last_assistant_model_or_default() {
    let home = tempfile::tempdir().expect("home");
    let store = SessionStore::with_root(home.path().join(".agent"));
    store.ensure_dirs().expect("session directory");
    for (messages, expected) in [
        (
            json!([
                {"role": "assistant", "content": "old", "tool_calls": [], "model": "openai:old"},
                {"role": "assistant", "content": "latest", "tool_calls": [], "model": "ollama:kept"},
                {"role": "user", "content": "interrupted"}
            ]),
            "ollama:kept",
        ),
        (
            json!([{"role": "user", "content": "hello"}]),
            "mock:default",
        ),
    ] {
        let mut payload = serde_json::to_value(agent_rs::session::Session::new(
            "legacy".to_string(),
            Vec::new(),
        ))
        .expect("session json");
        payload.as_object_mut().unwrap().remove("model");
        payload["messages"] = messages;
        std::fs::write(
            store.sessions_dir().join("legacy.json"),
            payload.to_string(),
        )
        .expect("legacy session");
        assert!(!store.load(Some("legacy")).unwrap().allow_git_writes);
        agent_command()
            .env("HOME", home.path())
            .env("AGENT_MODEL", "mock:default")
            .args(["-r", "legacy", "--single"])
            .assert()
            .success()
            .stdout(predicates::str::contains(format!("model: {expected}")));
    }
}

#[test]
fn model_switch_is_saved_without_another_turn_and_survives_new_session() {
    let home = tempfile::tempdir().expect("home");
    agent_command()
        .env("HOME", home.path())
        .args(["--model", "mock", "--single", "hello"])
        .assert()
        .success();
    agent_command()
        .env("HOME", home.path())
        .args(["-r", "--single", "/models mock:switched"])
        .assert()
        .success();
    for query in ["/session", "/new", "/session"] {
        agent_command()
            .env("HOME", home.path())
            .args(["-r", "--single", query])
            .assert()
            .success()
            .stdout(predicates::str::contains("model: mock:switched"));
    }
}

#[test]
fn resume_replay_matches_original_prompt_tool_and_reply() {
    let temp_home = tempfile::tempdir().expect("temp home");
    let home = temp_home.path().canonicalize().unwrap();
    let run = |args: &[&str]| {
        let output = agent_command()
            .current_dir(&home)
            .env("HOME", &home)
            .args(["--model", "mock", "--single"])
            .args(args)
            .output()
            .expect("agent output");
        assert!(output.status.success(), "{output:?}");
        String::from_utf8(output.stdout).unwrap()
    };
    let original = run(&["run echo hi\nnext line"]);
    assert!(
        original.contains("Tool completed: hi\n\nCost: "),
        "{original}"
    );
    let replay = run(&["--resume"]);
    let prompt = "\n\x1b[92m~\x1b[0m\x1b[96m: \x1b[0m\x1b[37mrun echo hi\x1b[0m\n\x1b[94m::: \x1b[0m\x1b[37mnext line\x1b[0m\n";
    let reply = "\nTool completed: hi\n";
    let transcript = |text: &str| {
        let start = text
            .find(prompt)
            .unwrap_or_else(|| panic!("missing prompt: {text}"));
        let end = text
            .find(reply)
            .unwrap_or_else(|| panic!("missing reply: {text}"));
        text[start..end + reply.len()].to_owned()
    };
    let original = transcript(&original);
    assert!(original.contains("$ echo hi"), "{original}");
    // The start clock is live-only; all durable content and spacing must match.
    let (_, metadata) = original.split_once("Shell · ").unwrap();
    let (clock, _) = metadata.split_once(" · ").unwrap();
    assert!(
        chrono::NaiveTime::parse_from_str(clock, "%H:%M:%S").is_ok(),
        "{clock}"
    );
    assert_eq!(
        transcript(&replay),
        original.replacen(&format!("Shell · {clock} · "), "Shell · ", 1)
    );
}

#[test]
fn single_slash_resume_reports_failure_to_scripts() {
    let home = tempfile::tempdir().unwrap();
    agent_command()
        .env("HOME", home.path())
        .args(["--model", "mock", "--single", "/resume missing"])
        .assert()
        .failure()
        .stderr(predicates::str::contains("Could not resume session"));
}

#[test]
fn slash_resume_replays_conversation_output() {
    let temp_home = tempfile::tempdir().expect("temp home");

    let mut initial = agent_command();
    initial
        .env("HOME", temp_home.path())
        .args(["--model", "mock", "--single", "run echo hi"])
        .assert()
        .success();

    let home = temp_home.path().canonicalize().unwrap();
    let mut resume = agent_command();
    resume
        .current_dir(&home)
        .env("HOME", &home)
        .args(["--model", "mock:other", "--single", "/resume latest"])
        .assert()
        .success()
        .stdout(predicates::str::contains("model: mock\n"))
        .stdout(predicates::str::contains(
            "\n\x1b[92m~\x1b[0m\x1b[96m: \x1b[0m\x1b[37mrun echo hi\x1b[0m\n",
        ))
        .stdout(predicates::str::contains("Tool completed: hi"));
}

#[test]
fn startup_lists_agents_files_below_session_id() {
    let home = tempfile::tempdir().unwrap();
    let project = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(home.path().join(".agent")).unwrap();
    let project_file = project.path().join("AGENTS.md");
    let user_file = home.path().join(".agent/AGENTS.md");
    std::fs::write(&project_file, "project instructions").unwrap();
    std::fs::write(&user_file, "user instructions").unwrap();

    let output = agent_command()
        .current_dir(project.path())
        .env("HOME", home.path())
        .args(["--model", "mock", "--single", "run echo hi"])
        .output()
        .unwrap();
    assert!(output.status.success());
    let stdout = String::from_utf8(output.stdout).unwrap();
    let lines = stdout.lines().collect::<Vec<_>>();
    let header = lines
        .iter()
        .position(|line| *line == "AGENTS.md files:")
        .unwrap();
    assert_eq!(
        std::path::Path::new(lines[header + 1].trim())
            .canonicalize()
            .unwrap(),
        project_file.canonicalize().unwrap()
    );
    assert_eq!(
        std::path::Path::new(lines[header + 2].trim())
            .canonicalize()
            .unwrap(),
        user_file.canonicalize().unwrap()
    );
    let first_id = stdout.find("sessionId: ").unwrap();
    let files = stdout.find("AGENTS.md files:").unwrap();
    let response = stdout.find("Tool completed: hi").unwrap();
    assert!(first_id < files && files < response, "{stdout}");
}

#[test]
fn clear_lists_freshly_loaded_agents_files_below_new_session_id() {
    let home = tempfile::tempdir().unwrap();
    let project = tempfile::tempdir().unwrap();
    let file = project.path().join("AGENTS.md");
    std::fs::write(&file, "project instructions").unwrap();
    let output = agent_command()
        .current_dir(project.path())
        .env("HOME", home.path())
        .args(["--model", "mock", "--single", "/clear"])
        .output()
        .unwrap();
    assert!(output.status.success());
    let stdout = String::from_utf8(output.stdout).unwrap();
    let clear = stdout.find("cleared\nsessionId: ").unwrap();
    let lines = stdout[clear..].lines().collect::<Vec<_>>();
    assert_eq!(lines[2], "AGENTS.md files:");
    assert_eq!(
        std::path::Path::new(lines[3].trim())
            .canonicalize()
            .unwrap(),
        file.canonicalize().unwrap()
    );
}

#[test]
fn startup_lists_imported_agents_files() {
    let home = tempfile::tempdir().unwrap();
    let project = tempfile::tempdir().unwrap();
    let imported = project.path().join("nested/AGENTS.md");
    std::fs::create_dir_all(imported.parent().unwrap()).unwrap();
    std::fs::write(project.path().join("AGENTS.md"), "@nested/AGENTS.md").unwrap();
    std::fs::write(&imported, "nested instructions").unwrap();
    let output = agent_command()
        .current_dir(project.path())
        .env("HOME", home.path())
        .args(["--model", "mock", "--single", "/help"])
        .output()
        .unwrap();
    assert!(output.status.success());
    let stdout = String::from_utf8(output.stdout).unwrap();
    let lines = stdout.lines().collect::<Vec<_>>();
    let header = lines
        .iter()
        .position(|line| *line == "AGENTS.md files:")
        .unwrap();
    assert_eq!(
        std::path::Path::new(lines[header + 2].trim())
            .canonicalize()
            .unwrap(),
        imported.canonicalize().unwrap()
    );
}

#[test]
fn startup_reports_no_agents_files_when_none_loaded() {
    let home = tempfile::tempdir().unwrap();
    let project = tempfile::tempdir().unwrap();
    let output = agent_command()
        .current_dir(project.path())
        .env("HOME", home.path())
        .args(["--model", "mock", "--single", "/help"])
        .output()
        .unwrap();
    assert!(output.status.success());
    let stdout = String::from_utf8(output.stdout).unwrap();
    assert!(stdout.contains("sessionId: "));
    assert!(stdout.contains("AGENTS.md files: none"), "{stdout}");
}

#[test]
fn new_session_loads_agents_md_memory_file() {
    let temp_home = tempfile::tempdir().expect("temp home");
    let project = tempfile::tempdir().expect("project");
    std::fs::write(
        project.path().join("AGENTS.md"),
        "project agent instructions",
    )
    .expect("write agents memory");
    std::fs::write(
        project.path().join("CLAUDE.md"),
        "stale claude instructions",
    )
    .expect("write claude memory");

    let mut cmd = agent_command();
    cmd.current_dir(project.path())
        .env("HOME", temp_home.path())
        .args(["--model", "mock", "--single", "run echo hi"])
        .assert()
        .success();

    let sessions_dir = temp_home.path().join(".agent").join("sessions");
    let entries = std::fs::read_dir(&sessions_dir)
        .expect("sessions dir")
        .collect::<Result<Vec<_>, _>>()
        .expect("session entries");
    let payload = std::fs::read_to_string(entries[0].path()).expect("session payload");
    let value: serde_json::Value = serde_json::from_str(&payload).expect("session json");
    let system_messages = value["messages"]
        .as_array()
        .expect("messages")
        .iter()
        .filter(|message| message["role"] == "system")
        .map(|message| message["content"].as_str().unwrap_or(""))
        .collect::<Vec<_>>()
        .join("\n");

    assert!(system_messages.contains("project agent instructions"));
    assert!(!system_messages.contains("stale claude instructions"));
}

#[test]
fn new_session_loads_user_agents_md_from_agent_directory() {
    let temp_home = tempfile::tempdir().expect("temp home");
    let project = tempfile::tempdir().expect("project");
    let user_memory_dir = temp_home.path().join(".agent");
    std::fs::create_dir_all(&user_memory_dir).expect("user memory dir");
    std::fs::write(
        user_memory_dir.join("AGENTS.md"),
        "user agent instructions from consolidated home",
    )
    .expect("write user agents memory");

    let mut cmd = agent_command();
    cmd.current_dir(project.path())
        .env("HOME", temp_home.path())
        .args(["--model", "mock", "--single", "run echo hi"])
        .assert()
        .success();

    let sessions_dir = temp_home.path().join(".agent").join("sessions");
    let entries = std::fs::read_dir(&sessions_dir)
        .expect("sessions dir")
        .collect::<Result<Vec<_>, _>>()
        .expect("session entries");
    let payload = std::fs::read_to_string(entries[0].path()).expect("session payload");
    let value: serde_json::Value = serde_json::from_str(&payload).expect("session json");
    let system_messages = value["messages"]
        .as_array()
        .expect("messages")
        .iter()
        .filter(|message| message["role"] == "system")
        .map(|message| message["content"].as_str().unwrap_or(""))
        .collect::<Vec<_>>()
        .join("\n");

    assert!(system_messages.contains("user agent instructions from consolidated home"));
    assert!(!temp_home.path().join(".agent-rs").exists());
}

#[test]
fn command_buffer_flag_is_single_turn_and_prints_only_final_response() {
    let temp_home = tempfile::tempdir().expect("temp home");

    let mut cmd = agent_command();
    cmd.env("HOME", temp_home.path())
        .args(["--model", "mock", "-c", "run echo hi"])
        .assert()
        .success()
        .stdout("run echo hi\n");

    assert!(!temp_home.path().join(".agent").join("sessions").exists());
}

#[test]
#[cfg(target_os = "macos")]
fn exiting_without_browser_does_not_scan_chrome_clones() {
    use std::os::unix::fs::PermissionsExt;

    let root = tempfile::tempdir().expect("isolated temporary root");
    let temp_dir = root.path().join("T");
    let clone = root
        .path()
        .join("X/com.google.Chrome.code_sign_clone/code_sign_clone.test");
    let bin = root.path().join("bin");
    std::fs::create_dir_all(&temp_dir).unwrap();
    std::fs::create_dir_all(&clone).unwrap();
    std::fs::create_dir_all(&bin).unwrap();
    let lsof_log = root.path().join("lsof.log");
    let lsof = bin.join("lsof");
    std::fs::write(
        &lsof,
        "#!/bin/sh\nprintf 'called\\n' >> \"$AGENT_LSOF_LOG\"\n",
    )
    .unwrap();
    std::fs::set_permissions(&lsof, std::fs::Permissions::from_mode(0o755)).unwrap();

    let path = format!("{}:{}", bin.display(), std::env::var("PATH").unwrap());
    for args in [vec!["--help"], vec!["--model", "mock", "--single", "/help"]] {
        agent_command()
            .env("TMPDIR", &temp_dir)
            .env("PATH", &path)
            .env("HOME", root.path())
            .env("AGENT_LSOF_LOG", &lsof_log)
            .args(args)
            .assert()
            .success();
    }
    assert!(!lsof_log.exists(), "unused browser must not trigger lsof");
    assert!(clone.exists(), "unrelated clones must not be deleted");
}

#[test]
fn command_buffer_flag_is_available_in_help() {
    let mut cmd = agent_command();
    cmd.env_remove("OPENAI_API_KEY")
        .arg("--help")
        .assert()
        .success()
        .stdout(predicates::str::contains("--command"))
        .stdout(predicates::str::contains("-c"));
}

#[test]
fn shell_completion_scripts_expose_cli_options_without_creating_a_session() {
    let home = tempfile::tempdir().expect("temp home");
    for (flag, shell, registration) in [
        ("--generate-completions", "zsh", "#compdef agent"),
        ("-g", "bash", "complete "),
        ("-g", "fish", "complete -c agent"),
    ] {
        agent_command()
            .env("HOME", home.path())
            .args([flag, shell])
            .assert()
            .success()
            .stderr(predicates::str::is_empty())
            .stdout(
                predicates::str::contains(registration)
                    .and(predicates::str::contains("generate-completions"))
                    .and(predicates::str::contains("allow-git"))
                    .and(predicates::str::contains("resume")),
            );
    }
    assert!(!home.path().join(".agent").exists());
}

#[test]
fn shell_completion_flag_is_in_help_and_rejects_unknown_shells() {
    agent_command()
        .arg("--help")
        .assert()
        .success()
        .stdout(predicates::str::contains("-g, --generate-completions"));
    agent_command()
        .args(["--generate-completions", "not-a-shell"])
        .assert()
        .failure()
        .stdout(predicates::str::is_empty())
        .stderr(predicates::str::contains("invalid value 'not-a-shell'"));
}

#[test]
fn no_completion_sound_flag_is_available_in_help() {
    let mut cmd = agent_command();
    cmd.env_remove("OPENAI_API_KEY")
        .arg("--help")
        .assert()
        .success()
        .stdout(predicates::str::contains("--no-completion-sound"))
        .stdout(predicates::str::contains(
            "Disable the sound played after a successful turn",
        ));
}

#[test]
fn no_subagent_flag_is_available_in_help() {
    let mut cmd = agent_command();
    cmd.env_remove("OPENAI_API_KEY")
        .arg("--help")
        .assert()
        .success()
        .stdout(predicates::str::contains("--no-subagent"))
        .stdout(predicates::str::contains(
            "Disable spawning subagents for this run",
        ));
}

#[test]
fn help_does_not_require_provider_configuration() {
    let mut cmd = agent_command();
    cmd.env_remove("OPENAI_API_KEY")
        .arg("--help")
        .assert()
        .success()
        .stdout(predicates::str::contains("--model"))
        .stdout(predicates::str::contains("--single"))
        .stdout(predicates::str::contains("--update-pricing"))
        .stdout(predicates::str::contains("--resume"));
}

#[tokio::test]
async fn model_listings_show_cached_token_prices_and_unknown_rates() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/api/tags"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "models": [{"name": "priced"}, {"name": "partial"}, {"name": "unknown"}]
        })))
        .mount(&server)
        .await;
    let home = tempfile::tempdir().unwrap();
    let cache = agent_rs::pricing::pricing_cache_path(&home.path().join(".agent"));
    std::fs::create_dir_all(cache.parent().unwrap()).unwrap();
    std::fs::write(
        &cache,
        json!({
            "ollama/priced": {
                "input_cost_per_token": 0.00000125,
                "cache_read_input_token_cost": 0.000000125,
                "output_cost_per_token": 0.000005
            },
            "ollama/partial": {"input_cost_per_token": 0, "cache_read_input_token_cost": 0}
        })
        .to_string(),
    )
    .unwrap();

    for args in [
        vec!["--models"],
        vec!["--list-models"],
        vec!["--model", "mock", "--single", "/models"],
    ] {
        let output = agent_command()
            .env("HOME", home.path())
            .env_remove("OPENAI_API_KEY")
            .env("OLLAMA_URL", server.uri())
            .args(&args)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{args:?}: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        let text = String::from_utf8_lossy(&output.stdout);
        assert!(text.contains("USD / 1M tokens"), "{text}");
        assert!(
            text.contains("Input") && text.contains("Cached input") && text.contains("Output"),
            "{text}"
        );
        for (model, input, cached, output) in [
            ("ollama:priced", "$1.25", "$0.125", "$5.00"),
            ("ollama:partial", "$0.00", "$0.00", "unknown"),
            ("ollama:unknown", "unknown", "unknown", "unknown"),
        ] {
            let row = text.lines().find(|line| line.contains(model)).unwrap();
            assert_eq!(
                row.split_whitespace().collect::<Vec<_>>(),
                [model, input, cached, output]
            );
        }
    }

    for payload in [None, Some("not valid json")] {
        std::fs::remove_file(&cache).unwrap();
        if let Some(payload) = payload {
            std::fs::write(&cache, payload).unwrap();
        }
        agent_command()
            .env("HOME", home.path())
            .env_remove("OPENAI_API_KEY")
            .env("OLLAMA_URL", server.uri())
            .arg("--models")
            .assert()
            .success()
            .stdout(predicates::str::contains("ollama:priced"))
            .stdout(predicates::str::contains("unknown"))
            .stdout(predicates::str::contains("--update-pricing"));
        if payload.is_none() {
            std::fs::write(&cache, "{}").unwrap();
        }
    }
}

#[tokio::test]
async fn update_pricing_flag_downloads_litellm_pricing_without_provider_configuration() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/pricing.json"))
        .respond_with(ResponseTemplate::new(200).set_body_json(pricing_payload()))
        .mount(&server)
        .await;
    let temp_home = tempfile::tempdir().expect("temp home");

    let mut cmd = agent_command();
    cmd.env("HOME", temp_home.path())
        .env(
            "AGENT_PRICING_URL",
            format!("{}/pricing.json", server.uri()),
        )
        .env_remove("OPENAI_API_KEY")
        .arg("--update-pricing")
        .assert()
        .success()
        .stdout(predicates::str::contains("Pricing updated"));

    assert!(
        temp_home
            .path()
            .join(".agent")
            .join("pricing")
            .join("model_prices_and_context_window.json")
            .exists()
    );
}

#[test]
fn single_without_query_does_not_require_provider_configuration() {
    let temp_home = tempfile::tempdir().expect("temp home");

    let mut cmd = agent_command();
    cmd.env("HOME", temp_home.path())
        .env_remove("OPENAI_API_KEY")
        .arg("--single")
        .assert()
        .success();
}

#[test]
fn single_without_model_uses_gpt_6_2_sol_default() {
    let temp_home = tempfile::tempdir().expect("temp home");

    let mut cmd = agent_command();
    cmd.env("HOME", temp_home.path())
        .env("AGENT_MODEL", "")
        .env("OLLAMA_MODEL", "")
        .env("OPENAI_MODEL", "")
        .env_remove("OPENAI_API_KEY")
        .arg("--single")
        .assert()
        .success()
        .stdout(predicates::str::contains("model: gpt-6.2-sol"));
}

#[test]
fn interactive_without_tty_returns_actionable_error() {
    let temp_home = tempfile::tempdir().expect("temp home");

    let mut cmd = agent_command();
    let failure = cmd
        .env("HOME", temp_home.path())
        .env_remove("OPENAI_API_KEY")
        .args(["--new", "--model", "mock"])
        .assert()
        .failure()
        .stderr(predicates::str::contains("interactive mode requires a TTY"));
    let output = failure.get_output();
    let stdout = String::from_utf8_lossy(&output.stdout);
    let id = assert_single_guid_session_id_line(&stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains(&format!("sessionId: {id}")), "{stderr}");
    assert!(stderr.contains(&format!("agent --resume {id}")), "{stderr}");
    let store = SessionStore::with_root(temp_home.path().join(".agent"));
    assert_eq!(store.load(Some(&id)).unwrap().session_id, id);
}

#[test]
fn slash_compact_summarizes_old_turns_and_archives_full_session() {
    use agent_rs::agent::{AgentMessage, AssistantMessage};

    let temp_home = tempfile::tempdir().expect("temp home");
    let store = SessionStore::with_root(temp_home.path().join(".agent"));
    let mut messages = vec![AgentMessage::System {
        content: "system instructions".to_string(),
    }];
    for turn in 1..=6 {
        messages.push(AgentMessage::User {
            content: format!("user turn {turn}"),
        });
        messages.push(AgentMessage::Assistant(AssistantMessage {
            content: format!("assistant turn {turn}"),
            tool_calls: Vec::new(),
            usage: None,
            model: None,
            metadata: Default::default(),
        }));
    }
    // Spent usage on removed messages must remain in the session total.
    if let AgentMessage::Assistant(assistant) = &mut messages[2] {
        assistant.usage = Some(agent_rs::agent::Usage {
            input_tokens: 100,
            output_tokens: 10,
            raw: Some(json!({"total_cost": 1.25})),
        });
        assistant.model = Some("openai:gpt-5.2".into());
    }
    if let AgentMessage::Assistant(assistant) = &mut messages[12] {
        assistant.usage = Some(agent_rs::agent::Usage {
            input_tokens: 50,
            output_tokens: 5,
            raw: Some(json!({"total_cost": 0.40})),
        });
    }
    let original = agent_rs::session::Session::new("compact-session".to_string(), messages);
    store.save(&original).expect("save session");

    let mut cmd = agent_command();
    cmd.env("HOME", temp_home.path())
        .args([
            "--model",
            "mock",
            "--single",
            "--resume",
            "compact-session",
            "/compact focus on tests",
        ])
        .assert()
        .success()
        .stdout(predicates::str::contains("Compacted context:"));

    let compacted = store
        .load(Some("compact-session"))
        .expect("load compacted session");
    assert!(compacted.messages.iter().any(|message| {
        matches!(message, AgentMessage::System { content } if content.starts_with("[COMPACTED CONTEXT]"))
    }));
    assert!(
        !compacted
            .messages
            .iter()
            .any(|message| message.content() == "user turn 1")
    );
    assert!(
        compacted
            .messages
            .iter()
            .any(|message| message.content() == "user turn 6")
    );

    let archive_dir = temp_home
        .path()
        .join(".agent")
        .join("compactions")
        .join("compact-session");
    let archives = std::fs::read_dir(archive_dir)
        .expect("compaction archive")
        .collect::<Result<Vec<_>, _>>()
        .expect("archive entries");
    assert_eq!(archives.len(), 1);
    let archived: agent_rs::session::Session =
        serde_json::from_slice(&std::fs::read(archives[0].path()).expect("archive payload"))
            .expect("archived session");
    assert_eq!(archived.messages, original.messages);
    let info = agent_command()
        .env("HOME", temp_home.path())
        .args([
            "--model",
            "mock",
            "--single",
            "--resume",
            "compact-session",
            "/session",
        ])
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    assert!(String::from_utf8(info).unwrap().contains("Cost: $1.6500"));
    assert_eq!(compacted.compacted_usages.len(), 1);
}

#[tokio::test]
async fn slash_compact_records_provider_usage_and_keeps_prior_spend_on_repeat() {
    use agent_rs::agent::{AgentMessage, AssistantMessage, Usage};
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/responses"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "output_text": "durable context",
            "usage": {"input_tokens": 20, "output_tokens": 5, "total_cost": 0.30}
        })))
        .expect(2)
        .mount(&server)
        .await;
    let home = tempfile::tempdir().unwrap();
    let store = SessionStore::with_root(home.path().join(".agent"));
    let mut messages = vec![];
    for i in 0..6 {
        messages.push(AgentMessage::User {
            content: format!("turn {i}"),
        });
        messages.push(AgentMessage::Assistant(AssistantMessage {
            content: format!("answer {i}"),
            tool_calls: vec![],
            usage: (i == 0).then_some(Usage {
                input_tokens: 100,
                output_tokens: 10,
                raw: Some(json!({"total_cost": 1.25})),
            }),
            model: Some("openai:gpt-5.2".into()),
            metadata: Default::default(),
        }));
    }
    store
        .save(&agent_rs::session::Session::new(
            "repeat-compact".into(),
            messages,
        ))
        .unwrap();
    for i in 0..2 {
        agent_command()
            .env("HOME", home.path())
            .env("OPENAI_API_KEY", "test-key")
            .env("AGENT_BASE_URL", server.uri())
            .args([
                "--model",
                "gpt-5.2",
                "--single",
                "--resume",
                "repeat-compact",
                "/compact",
            ])
            .assert()
            .success();
        let saved = store.load(Some("repeat-compact")).unwrap();
        assert_eq!(saved.compacted_usages.len(), i + 2);
        let expected = if i == 0 {
            "Cost: $1.5500"
        } else {
            "Cost: $1.8500"
        };
        let line = agent_rs::providers::format_cost_and_context_line_with_all_usages(
            &saved.messages,
            "gpt-5.2",
            false,
            &saved.name_usages,
            &saved.compacted_usages,
        );
        assert!(line.contains(expected), "{line}");
        if i == 0 {
            // More turns make the second compaction eligible.
            let mut next = saved;
            for n in 0..3 {
                next.messages.push(AgentMessage::User {
                    content: format!("new turn {n}"),
                });
                next.messages
                    .push(AgentMessage::Assistant(AssistantMessage {
                        content: "reply".into(),
                        tool_calls: vec![],
                        usage: None,
                        model: None,
                        metadata: Default::default(),
                    }));
            }
            store.save(&next).unwrap();
        }
    }
}

#[test]
fn slash_session_shows_current_session_information_without_provider_configuration() {
    let temp_home = tempfile::tempdir().expect("temp home");
    let store = SessionStore::with_root(temp_home.path().join(".agent"));
    let session = agent_rs::session::Session::new(
        "session-under-test".to_string(),
        vec![agent_rs::agent::AgentMessage::User {
            content: "hello".to_string(),
        }],
    );
    let created_at = session.created_at.to_rfc3339();
    let updated_at = session.updated_at.to_rfc3339();
    store.save(&session).expect("save session");

    let mut cmd = agent_command();
    cmd.env("HOME", temp_home.path())
        .env_remove("OPENAI_API_KEY")
        .args([
            "--model",
            "mock",
            "--resume",
            "session-under-test",
            "--single",
            "/session",
        ])
        .assert()
        .success()
        .stdout(predicates::str::contains("Session ID: session-under-test"))
        .stdout(predicates::str::contains(format!("Created: {created_at}")))
        .stdout(predicates::str::contains(format!("Updated: {updated_at}")))
        .stdout(predicates::str::contains("Messages: 1"))
        .stdout(predicates::str::contains("Model: mock"))
        .stdout(predicates::str::contains("Context"))
        .stdout(predicates::str::contains("Cost:"));
}

#[test]
fn slash_help_does_not_require_provider_configuration() {
    let temp_home = tempfile::tempdir().expect("temp home");

    let mut cmd = agent_command();
    cmd.env("HOME", temp_home.path())
        .env_remove("OPENAI_API_KEY")
        .args(["--single", "/help"])
        .assert()
        .success()
        .stdout(predicates::str::contains("/clear"))
        .stdout(predicates::str::contains("/new"))
        .stdout(predicates::str::contains("/models"))
        .stdout(predicates::str::contains("/pricing refresh"))
        .stdout(predicates::str::contains("/resume"))
        .stdout(predicates::str::contains("/session"));
}

#[test]
fn slash_find_locates_conversation_without_provider_configuration() {
    let temp_home = tempfile::tempdir().expect("temp home");
    let store = SessionStore::with_root(temp_home.path().join(".agent"));
    store
        .save(&agent_rs::session::Session::new(
            "shasta-session".to_string(),
            vec![agent_rs::agent::AgentMessage::User {
                content: "worked on shasta_private_land.py parcel filtering".to_string(),
            }],
        ))
        .expect("save session");

    let mut cmd = agent_command();
    cmd.env("HOME", temp_home.path())
        .env_remove("OPENAI_API_KEY")
        .args(["--single", "/find when we worked on shasta_private_land.py"])
        .assert()
        .success()
        .stdout(predicates::str::contains("shasta-session"))
        .stdout(predicates::str::contains("shasta_private_land.py"))
        .stdout(predicates::str::contains("/resume shasta-session"));
}

#[test]
fn slash_find_requires_a_query() {
    let temp_home = tempfile::tempdir().expect("temp home");
    let mut cmd = agent_command();
    cmd.env("HOME", temp_home.path())
        .args(["--single", "/find"])
        .assert()
        .success()
        .stdout(predicates::str::contains("Usage: /find <query>"));
}

#[test]
fn slash_new_aliases_clear_without_provider_configuration() {
    let temp_home = tempfile::tempdir().expect("temp home");

    let mut cmd = agent_command();
    cmd.env("HOME", temp_home.path())
        .env_remove("OPENAI_API_KEY")
        .args(["--single", "/new"])
        .assert()
        .success()
        .stdout(predicates::str::contains("cleared"))
        .stdout(predicates::str::contains("sessionId: "));
}

#[test]
fn user_skills_are_invocable_and_receive_arguments() {
    let temp_home = tempfile::tempdir().expect("temp home");
    let skill_dir = temp_home.path().join(".agent/skills/review");
    std::fs::create_dir_all(&skill_dir).expect("skill dir");
    std::fs::write(
        skill_dir.join("SKILL.md"),
        "---\nname: review\ndescription: Review code carefully\n---\nCheck correctness and tests.\n",
    )
    .expect("write skill");

    let mut cmd = agent_command();
    cmd.env("HOME", temp_home.path())
        .args(["--model", "mock", "--single", "/review src/main.rs"])
        .assert()
        .success();

    let sessions = temp_home.path().join(".agent/sessions");
    let path = std::fs::read_dir(sessions)
        .expect("sessions")
        .next()
        .expect("session")
        .expect("entry")
        .path();
    let payload: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path).expect("payload")).expect("json");
    let user = payload["messages"]
        .as_array()
        .expect("messages")
        .iter()
        .find(|message| message["role"] == "user")
        .expect("user message")["content"]
        .as_str()
        .expect("content");
    assert!(user.contains("Check correctness and tests."));
    assert!(user.contains("src/main.rs"));
}

#[test]
fn project_skills_override_user_skills_and_appear_in_completion() {
    let temp_home = tempfile::tempdir().expect("temp home");
    let project = tempfile::tempdir().expect("project");
    for (root, body) in [
        (temp_home.path().join(".agent/skills/deploy"), "user deploy"),
        (
            project.path().join(".agent/skills/deploy"),
            "project deploy",
        ),
    ] {
        std::fs::create_dir_all(&root).expect("skill dir");
        std::fs::write(
            root.join("SKILL.md"),
            format!("---\nname: deploy\ndescription: Deploy safely\n---\n{body}\n"),
        )
        .expect("write skill");
    }
    let store = SessionStore::with_root(temp_home.path().join(".agent"));
    let values =
        agent_rs::cli::completion_values_for_line_in_dir(&store, project.path(), "/dep", 4);
    assert_eq!(values.first(), Some(&"/deploy".to_string()));

    let mut cmd = agent_command();
    cmd.current_dir(project.path())
        .env("HOME", temp_home.path())
        .args(["--model", "mock", "--single", "/deploy production"])
        .assert()
        .success();
    let latest =
        std::fs::read_to_string(temp_home.path().join(".agent/latest_session")).expect("latest");
    let payload = std::fs::read_to_string(
        temp_home
            .path()
            .join(".agent/sessions")
            .join(format!("{}.json", latest.trim())),
    )
    .expect("payload");
    assert!(payload.contains("project deploy"));
    assert!(!payload.contains("user deploy"));
}

#[test]
fn slash_help_lists_visible_skills_with_project_precedence() {
    let temp_home = tempfile::tempdir().expect("temp home");
    let project = tempfile::tempdir().expect("project");
    for (root, contents) in [
        (
            temp_home.path().join(".agent/skills/review"),
            "---\nname: review\ndescription: User review\n---\nuser instructions\n",
        ),
        (
            project.path().join(".agent/skills/review"),
            "---\nname: review\ndescription: Project review\n---\nproject instructions\n",
        ),
        (
            temp_home.path().join(".agent/skills/deploy"),
            "---\nname: deploy\ndescription: Deploy safely\n---\ndeploy instructions\n",
        ),
    ] {
        std::fs::create_dir_all(&root).expect("skill dir");
        std::fs::write(root.join("SKILL.md"), contents).expect("write skill");
    }

    let mut cmd = agent_command();
    cmd.current_dir(project.path())
        .env("HOME", temp_home.path())
        .args(["--single", "/help"])
        .assert()
        .success()
        .stdout(predicates::str::contains("  /deploy\n      Deploy safely"))
        .stdout(predicates::str::contains(
            "\n\n  /deploy\n      Deploy safely",
        ))
        .stdout(predicates::str::contains("  /review\n      Project review"))
        .stdout(predicates::str::contains("User review").not());
}

#[test]
fn slash_help_explains_how_users_and_agents_create_skills() {
    let temp_home = tempfile::tempdir().expect("temp home");
    let mut cmd = agent_command();
    cmd.env("HOME", temp_home.path())
        .args(["--single", "/help"])
        .assert()
        .success()
        .stdout(predicates::str::contains("/allow-git"))
        .stdout(predicates::str::contains("~/.agent/skills/<name>/SKILL.md"))
        .stdout(predicates::str::contains("/<skill-name> [arguments]"));
}

#[test]
fn slash_completion_includes_models_command_and_model_ids() {
    let temp_home = tempfile::tempdir().expect("temp home");
    let store = SessionStore::with_root(temp_home.path().join(".agent"));

    let command_values = completion_values_for_line(&store, "/mod", 4);
    assert!(command_values.contains(&"/models".to_string()));
    assert!(!command_values.contains(&"/models mock".to_string()));

    let exact_command_values = completion_values_for_line(&store, "/clear", 6);
    assert_eq!(exact_command_values.first(), Some(&"/clear".to_string()));

    let new_command_values = completion_values_for_line(&store, "/new", 4);
    assert_eq!(new_command_values.first(), Some(&"/new".to_string()));

    let session_command_values = completion_values_for_line(&store, "/ses", 4);
    assert_eq!(
        session_command_values.first(),
        Some(&"/session".to_string())
    );

    let model_values = completion_values_for_line(&store, "/models ", 8);
    assert!(!model_values.contains(&"/models mock".to_string()));
    assert!(model_values.contains(&"/models gpt-6.2-sol".to_string()));
    assert!(model_values.contains(&"/models openai:gpt-6.2-sol".to_string()));

    let fuzzy_values = completion_values_for_line(&store, "/models op", 10);
    assert_eq!(
        fuzzy_values.first(),
        Some(&"/models openai:gpt-6.2-sol".to_string())
    );
}

#[test]
fn slash_resume_completions_show_most_recent_sessions_first() {
    let temp_home = tempfile::tempdir().expect("temp home");
    let store = SessionStore::with_root(temp_home.path().join(".agent"));

    store
        .save(&agent_rs::session::Session::new(
            "zz-old".to_string(),
            vec![agent_rs::agent::AgentMessage::User {
                content: "old conversation".to_string(),
            }],
        ))
        .expect("save old");
    std::thread::sleep(std::time::Duration::from_millis(20));
    store
        .save(&agent_rs::session::Session::new(
            "aa-new".to_string(),
            vec![agent_rs::agent::AgentMessage::User {
                content: "new conversation".to_string(),
            }],
        ))
        .expect("save new");

    let values = completion_values_for_line(&store, "/resume ", 8);

    assert_eq!(values[0], "/resume aa-new\tnew conversation");
    assert_eq!(values[1], "/resume zz-old\told conversation");
}

#[test]
#[cfg(unix)]
fn legacy_session_shows_input_prompt_before_delayed_title() {
    use std::io::{Read, Write};
    use std::os::fd::{AsRawFd, FromRawFd};
    use std::process::{Command as StdCommand, Stdio};
    use std::time::{Duration, Instant};

    let home = tempfile::tempdir().unwrap();
    let store = SessionStore::with_root(home.path().join(".agent"));
    let mut session = agent_rs::session::Session::new(
        "legacy-prompt".into(),
        vec![agent_rs::agent::AgentMessage::User {
            content: "old topic".into(),
        }],
    );
    session.model = Some("mock".into());
    store.save(&session).unwrap();
    let (mut master, mut slave) = (0, 0);
    // SAFETY: openpty initializes both descriptors on success.
    assert_eq!(
        unsafe {
            libc::openpty(
                &mut master,
                &mut slave,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        },
        0
    );
    // SAFETY: the descriptors returned by openpty are owned by this test.
    let mut master = unsafe { std::fs::File::from_raw_fd(master) };
    let slave = unsafe { std::fs::File::from_raw_fd(slave) };
    let mut child = StdCommand::new(assert_cmd::cargo::cargo_bin!("agent"))
        .env("HOME", home.path())
        .env("AGENT_NO_LIVE", "1")
        .env("AGENT_MOCK_TITLE_DELAY_MS", "600")
        .args([
            "--model",
            "mock",
            "--no-completion-sound",
            "--resume",
            "legacy-prompt",
        ])
        .stdin(Stdio::from(slave.try_clone().unwrap()))
        .stdout(Stdio::from(slave.try_clone().unwrap()))
        .stderr(Stdio::from(slave))
        .spawn()
        .unwrap();
    // SAFETY: master is a live PTY descriptor; nonblocking reads allow a deadline.
    unsafe { libc::fcntl(master.as_raw_fd(), libc::F_SETFL, libc::O_NONBLOCK) };
    let mut output = Vec::new();
    let deadline = Instant::now() + Duration::from_secs(5);
    while Instant::now() < deadline
        && !output
            .windows(b"\x1b[?2004h\x1b[6n".len())
            .any(|window| window == b"\x1b[?2004h\x1b[6n")
    {
        let mut buf = [0; 4096];
        if let Ok(n) = master.read(&mut buf) {
            output.extend_from_slice(&buf[..n]);
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    assert!(
        output
            .windows(b"\x1b[?2004h\x1b[6n".len())
            .any(|window| window == b"\x1b[?2004h\x1b[6n"),
        "prompt was not ready: {}",
        String::from_utf8_lossy(&output)
    );
    master.write_all(b"\x1b[1;1R").unwrap();
    while Instant::now() < deadline
        && !output
            .windows(b"\x1b]0;Mock Conversation\x07".len())
            .any(|window| window == b"\x1b]0;Mock Conversation\x07")
    {
        let mut buf = [0; 4096];
        if let Ok(n) = master.read(&mut buf) {
            output.extend_from_slice(&buf[..n]);
        }
        std::thread::sleep(Duration::from_millis(5));
    }
    let output = String::from_utf8_lossy(&output);
    let prompt_at = output.find("\x1b[?2004h\x1b[6n").unwrap();
    let title_at = output
        .find("\x1b]0;Mock Conversation\x07")
        .expect("title should arrive while prompt open");
    assert!(prompt_at < title_at, "{output}");
    master.write_all(b"\x03").unwrap();
    assert!(child.wait().unwrap().success());
    assert_eq!(
        store.load(Some("legacy-prompt")).unwrap().title.as_deref(),
        Some("Mock Conversation")
    );
}

#[test]
#[cfg(unix)]
fn old_titleless_session_is_named_when_resumed() {
    use std::io::Read;
    use std::os::fd::FromRawFd;
    use std::process::{Command as StdCommand, Stdio};
    let home = tempfile::tempdir().unwrap();
    let store = SessionStore::with_root(home.path().join(".agent"));
    let mut session = agent_rs::session::Session::new(
        "legacy".into(),
        vec![
            agent_rs::agent::AgentMessage::User {
                content: "old topic".into(),
            },
            agent_rs::agent::AgentMessage::User {
                content: "new topic".into(),
            },
        ],
    );
    session.model = Some("mock".into());
    store.save(&session).unwrap();
    let (mut master, mut slave) = (0, 0);
    // SAFETY: openpty initializes both descriptors on success.
    assert_eq!(
        unsafe {
            libc::openpty(
                &mut master,
                &mut slave,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                std::ptr::null_mut(),
            )
        },
        0
    );
    // SAFETY: the descriptors returned by openpty are owned by this test.
    let mut master = unsafe { std::fs::File::from_raw_fd(master) };
    let slave = unsafe { std::fs::File::from_raw_fd(slave) };
    let mut child = StdCommand::new(assert_cmd::cargo::cargo_bin!("agent"))
        .env("HOME", home.path())
        .env("AGENT_NO_LIVE", "1")
        .args([
            "--model",
            "mock",
            "--single",
            "--no-completion-sound",
            "--resume",
            "legacy",
        ])
        .stdin(Stdio::null())
        .stdout(Stdio::from(slave.try_clone().unwrap()))
        .stderr(Stdio::from(slave))
        .spawn()
        .unwrap();
    let reader = std::thread::spawn(move || {
        let mut output = String::new();
        master.read_to_string(&mut output).unwrap();
        output
    });
    assert!(child.wait().unwrap().success());
    let output = reader.join().unwrap();
    assert!(output.contains("\x1b]0;Recent Topic\x07"), "{output}");
    assert_eq!(
        store.load(Some("legacy")).unwrap().title.as_deref(),
        Some("Recent Topic")
    );
}

#[test]
fn slash_name_recomputes_title_from_saved_conversation() {
    let home = tempfile::tempdir().unwrap();
    let store = SessionStore::with_root(home.path().join(".agent"));
    let mut session = agent_rs::session::Session::new(
        "old-session".into(),
        vec![
            agent_rs::agent::AgentMessage::User {
                content: "first request".into(),
            },
            agent_rs::agent::AgentMessage::User {
                content: "new topic".into(),
            },
        ],
    );
    session.model = Some("mock".into());
    session.title = Some("Old Title".into());
    store.save(&session).unwrap();
    let output = agent_command()
        .env("HOME", home.path())
        .args([
            "--model",
            "mock",
            "--resume",
            "old-session",
            "--single",
            "/name",
        ])
        .output()
        .unwrap();
    assert!(output.status.success());
    assert!(String::from_utf8_lossy(&output.stdout).contains("Recent Topic"));
    let saved = store.load(Some("old-session")).unwrap();
    assert_eq!(saved.title.as_deref(), Some("Recent Topic"));
    assert_eq!(saved.name_usages.len(), 1);
    assert_eq!(saved.name_usages[0].usage.input_tokens, 42);
    assert!(
        saved
            .messages
            .iter()
            .all(|message| message.content() != "Recent Topic")
    );
}

#[test]
fn slash_name_accepts_exact_two_word_override_and_rejects_invalid_names() {
    let home = tempfile::tempdir().unwrap();
    let store = SessionStore::with_root(home.path().join(".agent"));
    let mut session = agent_rs::session::Session::new(
        "named-session".into(),
        vec![agent_rs::agent::AgentMessage::User {
            content: "new topic".into(),
        }],
    );
    session.model = Some("mock".into());
    session.title = Some("Old Title".into());
    store.save(&session).unwrap();
    let output = agent_command()
        .env("HOME", home.path())
        .args([
            "--model",
            "mock",
            "--resume",
            "named-session",
            "--single",
            "/name New Name",
        ])
        .output()
        .unwrap();
    assert!(output.status.success());
    assert!(String::from_utf8_lossy(&output.stdout).contains("Name: New Name"));
    let saved = store.load(Some("named-session")).unwrap();
    assert_eq!(saved.title.as_deref(), Some("New Name"));
    assert!(saved.name_usages.is_empty());
    assert_eq!(
        store.list_session_labels(80).unwrap(),
        vec!["named-session\tNew Name"]
    );
    for invalid in [
        "/name One",
        "/name One Two Three",
        "/name New \u{1b}]0;Hacked",
    ] {
        let output = agent_command()
            .env("HOME", home.path())
            .args([
                "--model",
                "mock",
                "--resume",
                "named-session",
                "--single",
                invalid,
            ])
            .output()
            .unwrap();
        assert!(output.status.success());
        assert!(String::from_utf8_lossy(&output.stdout).contains("Usage: /name <two words>"));
        assert_eq!(
            store.load(Some("named-session")).unwrap().title.as_deref(),
            Some("New Name")
        );
    }
}

#[test]
fn slash_resume_completion_uses_ai_title_instead_of_first_message() {
    let home = tempfile::tempdir().unwrap();
    let store = SessionStore::with_root(home.path().join(".agent"));
    let mut session = agent_rs::session::Session::new(
        "title-id".into(),
        vec![agent_rs::agent::AgentMessage::User {
            content: "A lengthy first request that is not the title".into(),
        }],
    );
    session.title = Some("Conversation Titles".into());
    store.save(&session).unwrap();
    let values = completion_values_for_line(&store, "/resume ", 8);
    assert!(values.contains(&"/resume title-id\tConversation Titles".to_string()));
    assert!(!values.iter().any(|value| value.contains("A lengthy first")));
}

#[test]
fn slash_completion_includes_dynamic_model_ids_but_not_pricing_cache_surface() {
    let temp_home = tempfile::tempdir().expect("temp home");
    let store = SessionStore::with_root(temp_home.path().join(".agent"));
    let pricing_dir = store.root().join("pricing");
    std::fs::create_dir_all(&pricing_dir).expect("pricing dir");
    std::fs::write(
        pricing_dir.join("model_prices_and_context_window.json"),
        serde_json::to_string(&json!({
            "gpt-4o": { "input_cost_per_token": 0.000001 },
            "openai/gpt-4.1": { "input_cost_per_token": 0.000001 },
            "anthropic/claude-sonnet-4": { "input_cost_per_token": 0.000001 },
            "amazon/nova-pro": { "input_cost_per_token": 0.000001 }
        }))
        .expect("pricing json"),
    )
    .expect("write pricing cache");

    let values = completion_values_for_line_with_models(
        &store,
        "/models ",
        8,
        &["openai:gpt-5.2".to_string(), "ollama:llama3.2".to_string()],
    );

    assert!(values.contains(&"/models openai:gpt-5.2".to_string()));
    assert!(values.contains(&"/models ollama:llama3.2".to_string()));
    assert!(!values.contains(&"/models gpt-4o".to_string()));
    assert!(!values.contains(&"/models openai:gpt-4o".to_string()));
    assert!(!values.contains(&"/models openai:gpt-4.1".to_string()));
    assert!(!values.contains(&"/models anthropic:claude-sonnet-4".to_string()));
    assert!(!values.contains(&"/models amazon:nova-pro".to_string()));
}

#[tokio::test]
async fn slash_pricing_refresh_downloads_litellm_pricing_without_provider_configuration() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/pricing.json"))
        .respond_with(ResponseTemplate::new(200).set_body_json(pricing_payload()))
        .mount(&server)
        .await;
    let temp_home = tempfile::tempdir().expect("temp home");

    let mut cmd = agent_command();
    cmd.env("HOME", temp_home.path())
        .env(
            "AGENT_PRICING_URL",
            format!("{}/pricing.json", server.uri()),
        )
        .env_remove("OPENAI_API_KEY")
        .args(["--single", "/pricing refresh"])
        .assert()
        .success()
        .stdout(predicates::str::contains("Pricing updated"));
}

#[tokio::test]
async fn streamed_code_is_highlighted_on_first_render_and_saved_as_markdown() {
    let server = MockServer::start().await;
    let chunks = [
        "Before\n",
        "`",
        "``py",
        "thon\n",
        "print('hello')\n",
        "``",
        "`",
    ];
    let mut body = chunks
        .iter()
        .map(|text| {
            format!(
                "data: {}\n\n",
                json!({
                    "id": "chatcmpl_test", "object": "chat.completion.chunk",
                    "created": 0, "model": "test",
                    "choices": [{"index": 0, "delta": {"content": text}}]
                })
            )
        })
        .collect::<String>();
    body.push_str("data: [DONE]\n\n");
    Mock::given(method("POST"))
        .and(path("/v1/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(body, "text/event-stream"))
        .mount(&server)
        .await;

    for no_live in ["0", "1"] {
        let home = tempfile::tempdir().expect("home");
        let output = agent_command()
            .env("HOME", home.path())
            .env("OLLAMA_URL", server.uri())
            .env("AGENT_NO_LIVE", no_live)
            .args(["--model", "ollama:test", "--single", "show code"])
            .output()
            .expect("agent output");
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8(output.stdout).expect("utf8");
        assert!(!stdout.contains("```"), "{stdout}");
        assert!(stdout.contains("\x1b[38;2;"), "{stdout}");
        let mut terminal = vt100::Parser::new(24, 120, 100);
        terminal.process(stdout.replace('\n', "\r\n").as_bytes());
        assert_eq!(
            terminal
                .screen()
                .contents()
                .matches("print('hello')")
                .count(),
            1
        );
        let entry = std::fs::read_dir(home.path().join(".agent/sessions"))
            .expect("sessions")
            .next()
            .expect("session")
            .expect("entry");
        let session: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(entry.path()).expect("session json"))
                .expect("json");
        assert_eq!(
            session["messages"]
                .as_array()
                .expect("messages")
                .last()
                .expect("assistant")["content"],
            chunks.concat()
        );
    }
}

#[tokio::test]
async fn fast_flag_requests_priority_only_when_enabled() {
    let server = MockServer::start().await;
    let completed =
        json!({"type": "response.completed", "response": {"output_text": "test answer"}});
    Mock::given(method("POST"))
        .and(path("/responses"))
        .and(wiremock::matchers::body_partial_json(
            json!({"stream": true}),
        ))
        .respond_with(ResponseTemplate::new(200).set_body_raw(
            format!("data: {completed}\n\ndata: [DONE]\n\n"),
            "text/event-stream",
        ))
        .expect(2)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/responses"))
        .and(wiremock::matchers::body_partial_json(
            json!({"service_tier": "priority"}),
        ))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(json!({"output_text": "test answer"})),
        )
        .expect(1)
        .mount(&server)
        .await;

    let home = tempfile::tempdir().unwrap();
    for args in [
        vec!["--single", "standard request"],
        vec!["-f", "--single", "priority request"],
        vec!["--fast", "--command", "priority command"],
    ] {
        agent_command()
            .env("HOME", home.path())
            .env("OPENAI_API_KEY", "test-key")
            .env("AGENT_BASE_URL", server.uri())
            .args(["--model", "openai:test"])
            .args(args)
            .assert()
            .success()
            .stdout(predicates::str::contains("test answer"));
    }
    let requests = server.received_requests().await.unwrap();
    assert_eq!(requests.len(), 3);
    let bodies: Vec<serde_json::Value> = requests
        .iter()
        .map(|request| request.body_json().unwrap())
        .collect();
    assert!(bodies[0].get("service_tier").is_none());
    assert_eq!(bodies[1]["service_tier"], "priority");
    assert_eq!(bodies[2]["service_tier"], "priority");
}

#[tokio::test]
async fn spawned_openai_agents_inherit_the_parent_sessions_fast_mode() {
    let server = MockServer::start().await;
    let response = |response| {
        let event = json!({"type": "response.completed", "response": response});
        ResponseTemplate::new(200).set_body_raw(
            format!("data: {event}\n\ndata: [DONE]\n\n"),
            "text/event-stream",
        )
    };
    let args = json!({"intent":"Check inherited mode", "agents":[
        {"task":"worker-alpha"},
        {"task":"worker-beta", "conversation_id":"worker-session"}
    ]});
    Mock::given(method("POST"))
        .and(path("/responses"))
        .and(wiremock::matchers::body_string_contains("parent-task"))
        .respond_with(response(json!({"output":[{
            "type":"function_call", "call_id":"batch", "name":"spawn", "arguments":args.to_string()
        }]})))
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/responses"))
        .and(wiremock::matchers::body_string_contains(
            "function_call_output",
        ))
        .respond_with(response(json!({"output_text":"Parent done"})))
        .with_priority(1)
        .mount(&server)
        .await;
    Mock::given(method("POST"))
        .and(path("/responses"))
        .respond_with(response(json!({"output_text":"Worker done"})))
        .with_priority(10)
        .mount(&server)
        .await;

    for (startup_fast, saved_fast) in [(false, false), (true, false), (false, true)] {
        let home = tempfile::tempdir().unwrap();
        let store = SessionStore::with_root(home.path().join(".agent"));
        let mut parent = agent_rs::session::Session::new("parent".into(), vec![]);
        parent.fast = saved_fast;
        store.save(&parent).unwrap();
        store
            .save(&agent_rs::session::Session::new(
                "worker-session".into(),
                vec![],
            ))
            .unwrap();
        let existing_requests = server.received_requests().await.unwrap().len();
        agent_command()
            .env("HOME", home.path())
            .env("OPENAI_API_KEY", "test-key")
            .env("AGENT_BASE_URL", server.uri())
            .env("AGENT_SPAWN_MODEL", "openai:worker")
            .env_remove("AGENT_SPAWN_BIN")
            .args(startup_fast.then_some("--fast"))
            .args([
                "--model",
                "openai:parent",
                "--resume",
                "parent",
                "--single",
                "parent-task",
            ])
            .assert()
            .success()
            .stdout(predicates::str::contains("Parent done"));

        let requests = server.received_requests().await.unwrap();
        let bodies = requests[existing_requests..]
            .iter()
            .map(|req| req.body_json::<serde_json::Value>().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(bodies.len(), 4, "{bodies:?}");
        for task in ["worker-alpha", "worker-beta"] {
            let request = bodies
                .iter()
                .find(|body| body["model"] == "worker" && body["input"].to_string().contains(task))
                .unwrap_or_else(|| panic!("no request for {task}: {bodies:?}"));
            assert_eq!(
                request
                    .get("service_tier")
                    .and_then(serde_json::Value::as_str),
                (startup_fast || saved_fast).then_some("priority"),
                "{task}"
            );
        }
    }
}

#[test]
fn fast_slash_command_toggles_without_contacting_the_provider() {
    let home = tempfile::tempdir().unwrap();
    for (model, flag, command, message) in [
        ("openai:test", None, "/fast", "Fast mode: on"),
        ("openai:test", Some("--fast"), "/fast", "Fast mode: off"),
        ("openai:test", None, "/fast extra", "Usage: /fast"),
        (
            "mock",
            None,
            "/fast",
            "Fast mode is only available for OpenAI text requests",
        ),
    ] {
        agent_command()
            .env("HOME", home.path())
            .env_remove("OPENAI_API_KEY")
            .args(flag)
            .args(["--model", model, "--single", command])
            .assert()
            .success()
            .stdout(predicates::str::contains(message));
    }
    let store = SessionStore::with_root(home.path().join(".agent"));
    assert!(completion_values_for_line(&store, "/fas", 4).contains(&"/fast".to_string()));
}

#[tokio::test]
async fn context_limit_error_notifies_user_without_crashing() {
    let server = MockServer::start().await;
    let body = concat!(
        "data: {\"type\":\"response.failed\",\"response\":{\"error\":{\"code\":\"context_length_exceeded\",\"message\":\"Maximum context length exceeded\"}}}\n\n",
        "data: [DONE]\n\n"
    );
    Mock::given(method("POST"))
        .and(path("/responses"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_raw(body, "text/event-stream"),
        )
        .expect(1)
        .mount(&server)
        .await;
    let temp_home = tempfile::tempdir().expect("temp home");

    let mut cmd = agent_command();
    cmd.env("HOME", temp_home.path())
        .env("OPENAI_API_KEY", "test-key")
        .env("AGENT_BASE_URL", server.uri())
        .args(["--model", "gpt-5.2", "--single", "keep the full history"])
        .assert()
        .success()
        .stderr(predicates::str::contains("Run /compact, then try again."));
}

#[tokio::test]
#[cfg(unix)]
async fn missing_final_message_returns_to_interactive_prompt() {
    use std::io::{Read, Write};
    use std::os::fd::{AsRawFd, FromRawFd};
    use std::os::unix::process::CommandExt;
    use std::process::{Command as StdCommand, Stdio};
    use std::time::{Duration, Instant};
    use wiremock::matchers::body_string_contains;

    let server = MockServer::start().await;
    let partial = json!({"type": "response.output_text.delta", "delta": "Partial answer"});
    let completed =
        json!({"type": "response.completed", "response": {"output_text": "Recovered answer"}});
    for (prompt, event, priority) in [
        ("recovery-probe-z19", completed, 1),
        ("truncated-probe-z19", partial, 2),
    ] {
        Mock::given(method("POST"))
            .and(path("/responses"))
            .and(body_string_contains(prompt))
            .respond_with(ResponseTemplate::new(200).set_body_raw(
                format!("data: {event}\n\ndata: [DONE]\n\n"),
                "text/event-stream",
            ))
            .with_priority(priority)
            .expect(1)
            .mount(&server)
            .await;
    }

    let home = tempfile::tempdir().unwrap();
    let store = SessionStore::with_root(home.path().join(".agent"));
    let mut session = agent_rs::session::Session::new("missing-final".into(), vec![]);
    session.title = Some("Recovery test".into());
    store.save(&session).unwrap();
    let (mut master, mut slave) = (0, 0);
    let mut size = libc::winsize {
        ws_row: 24,
        ws_col: 100,
        ws_xpixel: 0,
        ws_ypixel: 0,
    };
    // SAFETY: openpty initializes both descriptors using the supplied size.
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
    // SAFETY: both descriptors were just opened for this test.
    let mut master = unsafe { std::fs::File::from_raw_fd(master) };
    let slave = unsafe { std::fs::File::from_raw_fd(slave) };
    let mut command = StdCommand::new(assert_cmd::cargo::cargo_bin!("agent"));
    command
        .env("HOME", home.path())
        .env("AGENT_NO_LIVE", "0")
        .env("OPENAI_API_KEY", "local")
        .env("AGENT_BASE_URL", server.uri())
        .args([
            "--model",
            "openai:test",
            "--resume",
            &session.session_id,
            "--no-completion-sound",
            "truncated-probe-z19",
        ])
        .stdin(Stdio::from(slave.try_clone().unwrap()))
        .stdout(Stdio::from(slave.try_clone().unwrap()))
        .stderr(Stdio::from(slave));
    // SAFETY: the child only makes libc calls to attach the test PTY before exec.
    unsafe {
        command.pre_exec(|| {
            if libc::setsid() == -1 || libc::ioctl(0, libc::TIOCSCTTY as _, 0) == -1 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
    let mut child = command.spawn().unwrap();
    // SAFETY: master is a live descriptor; nonblocking reads allow a deadline.
    assert_ne!(
        unsafe { libc::fcntl(master.as_raw_fd(), libc::F_SETFL, libc::O_NONBLOCK) },
        -1
    );
    let mut terminal = vt100::Parser::new(24, 100, 100);
    let mut output = Vec::new();
    let mut prompts = 0;
    let deadline = Instant::now() + Duration::from_secs(5);
    let status = loop {
        let mut buf = [0; 4096];
        let read = master.read(&mut buf).unwrap_or(0);
        for &byte in &buf[..read] {
            terminal.process(&[byte]);
            output.push(byte);
            if output.ends_with(b"\x1b[6n") {
                let (row, col) = terminal.screen().cursor_position();
                write!(master, "\x1b[{};{}R", row + 1, col + 1).unwrap();
                if output.ends_with(b"\x1b[?2004h\x1b[6n") {
                    prompts += 1;
                    match prompts {
                        1 => master.write_all(b"recovery-probe-z19\r").unwrap(),
                        2 => master.write_all(b"\x04").unwrap(),
                        _ => {}
                    }
                }
            }
        }
        if read == 0
            && let Some(status) = child.try_wait().unwrap()
        {
            break Some(status);
        }
        if Instant::now() > deadline {
            let _ = child.kill();
            child.wait().unwrap();
            break None;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    };
    let output = String::from_utf8_lossy(&output);
    assert!(
        output.contains("provider did not produce a final message"),
        "{output}"
    );
    assert!(status.is_some_and(|status| status.success()), "{output}");
    assert_eq!(prompts, 2, "{output}");
    let screen = terminal.screen().contents();
    assert!(screen.contains("Recovered answer"), "{screen}");
    let inspect = |terminal: &mut vt100::Parser| {
        terminal.screen_mut().set_scrollback(usize::MAX);
        let oldest = terminal.screen().scrollback();
        let mut lines = Vec::new();
        let mut palettes = Vec::new();
        for offset in (0..=oldest).rev() {
            terminal.screen_mut().set_scrollback(offset);
            let screen = terminal.screen();
            let count = if offset == 0 { 24 } else { 1 };
            for (row, line) in screen.rows(0, 100).take(count).enumerate() {
                if let Some(path) = line.strip_suffix(": recovery-probe-z19") {
                    let color = |col| screen.cell(row as u16, col).unwrap().fgcolor();
                    let colon = unicode_width::UnicodeWidthStr::width(path) as u16;
                    palettes.push((color(0), color(colon), color(colon + 2)));
                }
                lines.push(line);
            }
        }
        assert_eq!(palettes.len(), 1, "{lines:?}");
        (lines, palettes[0])
    };
    let (live_rows, live_palette) = inspect(&mut terminal);
    assert!(
        live_rows
            .windows(3)
            .any(|rows| rows[0].ends_with(": truncated-probe-z19")
                && rows[1].is_empty()
                && rows[2] == "Partial answer"),
        "{live_rows:?}"
    );
    assert_eq!(live_palette.0, vt100::Color::Idx(10));
    let (index, prompt) = live_rows
        .iter()
        .enumerate()
        .find(|(_, line)| line.ends_with(": recovery-probe-z19"))
        .unwrap();
    assert!(
        prompt.starts_with(std::env::current_dir().unwrap().to_string_lossy().as_ref()),
        "{prompt}"
    );
    let exchange = &live_rows[index..index + 3];
    assert_eq!(&exchange[1..], &["", "Recovered answer"], "{live_rows:?}");

    let replay = agent_command()
        .env("HOME", home.path())
        .args(["--single", "--resume", &session.session_id])
        .output()
        .unwrap();
    assert!(replay.status.success(), "{replay:?}");
    let replay = String::from_utf8(replay.stdout).unwrap();
    let mut replay_terminal = vt100::Parser::new(24, 100, 100);
    replay_terminal.process(replay.replace('\n', "\r\n").as_bytes());
    let (replay_rows, replay_palette) = inspect(&mut replay_terminal);
    assert!(
        replay_rows.windows(3).any(|rows| rows == exchange),
        "{replay}"
    );
    assert_eq!(replay_palette, live_palette, "{replay}");

    let saved = store.load(Some(&session.session_id)).unwrap();
    let messages = saved
        .messages
        .iter()
        .filter_map(|message| match message {
            agent_rs::agent::AgentMessage::User { content } => Some(content.as_str()),
            agent_rs::agent::AgentMessage::Assistant(assistant) => Some(assistant.content.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert_eq!(
        messages,
        [
            "truncated-probe-z19",
            "recovery-probe-z19",
            "Recovered answer"
        ]
    );
}

#[tokio::test]
async fn missing_final_message_still_fails_in_single_mode() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/responses"))
        .respond_with(
            ResponseTemplate::new(200).set_body_raw("data: [DONE]\n\n", "text/event-stream"),
        )
        .expect(3)
        .mount(&server)
        .await;
    let home = tempfile::tempdir().unwrap();
    agent_command()
        .env("HOME", home.path())
        .env("OPENAI_API_KEY", "local")
        .env("AGENT_BASE_URL", server.uri())
        .args(["--model", "openai:test", "--single", "hello"])
        .timeout(std::time::Duration::from_secs(5))
        .assert()
        .failure()
        .stderr(predicates::str::contains(
            "provider did not produce a final message",
        ));
}

#[tokio::test]
async fn persistent_provider_rejection_exits_single_turn_with_original_error() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/responses"))
        .respond_with(ResponseTemplate::new(400).set_body_json(json!({
            "error": {"message": "No tool output found for function call broken_call",
                      "type": "invalid_request_error", "code": null, "param": "input"}
        })))
        .expect(2)
        .mount(&server)
        .await;
    let home = tempfile::tempdir().unwrap();
    agent_command()
        .env("HOME", home.path())
        .env("OPENAI_API_KEY", "test-key")
        .env("AGENT_BASE_URL", server.uri())
        .args(["--model", "gpt-5.2", "--single", "continue"])
        .timeout(std::time::Duration::from_secs(5))
        .assert()
        .failure()
        .stderr(predicates::str::contains("No tool output found"));
    let store = SessionStore::with_root(home.path().join(".agent"));
    let session = store.load(None).unwrap();
    assert_eq!(
        session
            .messages
            .iter()
            .filter(|m| m.content().starts_with("[HARNESS ERROR]"))
            .count(),
        1
    );
}

#[test]
fn slash_model_switch_does_not_initialize_default_provider() {
    let temp_home = tempfile::tempdir().expect("temp home");

    let mut cmd = agent_command();
    cmd.env("HOME", temp_home.path())
        .env_remove("OPENAI_API_KEY")
        .args(["--single", "/models mock"])
        .assert()
        .success()
        .stdout(predicates::str::contains("model: mock"));
}

fn assert_single_guid_session_id_line(stdout: &str) -> String {
    let session_id_line = stdout
        .lines()
        .find(|line| line.starts_with("sessionId: "))
        .expect("session id line");
    let printed_session_id = session_id_line
        .strip_prefix("sessionId: ")
        .expect("session id prefix");
    uuid::Uuid::parse_str(printed_session_id).expect("session id is a guid");
    assert!(!stdout.contains("session id: "));
    assert_eq!(stdout.matches("sessionId: ").count(), 1);
    printed_session_id.to_string()
}

fn pricing_payload() -> serde_json::Value {
    json!({
        "gpt-5.2": {
            "input_cost_per_token": 0.000001,
            "output_cost_per_token": 0.000003
        }
    })
}

#[test]
fn dragged_absolute_image_path_is_not_treated_as_a_slash_command() {
    let home = tempfile::tempdir().expect("temp home");
    let image = home.path().join("Screenshot 9.48.19\u{202f}AM.png");
    std::fs::write(&image, b"png").expect("write image");
    let escaped = image.display().to_string().replace(' ', "\\ ");

    let output = agent_command()
        .env("HOME", home.path())
        .args(["--model", "mock", "--single", &format!("{escaped}.")])
        .output()
        .expect("run agent");

    assert!(output.status.success());
    assert!(!String::from_utf8_lossy(&output.stdout).contains("Unknown command"));
    let session_path = std::fs::read_dir(home.path().join(".agent/sessions"))
        .expect("sessions")
        .next()
        .expect("session entry")
        .expect("session")
        .path();
    let session = std::fs::read_to_string(session_path).expect("session file");
    assert!(session.contains("user_with_images"));
}

#[test]
fn replayed_markdown_image_uses_a_readable_fallback_when_stdout_is_redirected() {
    use agent_rs::agent::{AgentMessage, AssistantMessage};
    use agent_rs::session::Session;
    let home = tempfile::tempdir().unwrap();
    let store = SessionStore::with_root(home.path().join(".agent"));
    let mut session = Session::new("image-reply".into(), vec![AgentMessage::Assistant(AssistantMessage {
        content: "Before\n![Chart](<./chart file.png>)\n![Remote](https://example.test/chart.png)\nAfter".into(),
        tool_calls: vec![],
        usage: None,
        model: None,
        metadata: Default::default(),
    })]);
    session.model = Some("mock".into());
    store.save(&session).unwrap();
    let output = agent_command()
        .env("HOME", home.path())
        .env("TERM_PROGRAM", "iTerm.app")
        .args(["--resume", "image-reply", "--single"])
        .output()
        .unwrap();
    assert!(output.status.success(), "{:?}", output);
    let transcript = String::from_utf8_lossy(&output.stdout);
    assert!(
        transcript.contains("Chart (./chart file.png)"),
        "{transcript}"
    );
    assert!(transcript.contains("https://example.test/chart.png"));
    assert!(!transcript.contains("\x1b]1337;"));
}

#[test]
fn image_flag_accepts_an_image_in_single_text_mode() {
    let home = tempfile::tempdir().expect("temp home");
    let image = home.path().join("pixel.png");
    std::fs::write(&image, b"\x89PNG\r\n\x1a\n").expect("write image");

    let output = agent_command()
        .env("HOME", home.path())
        .env("TERM_PROGRAM", "iTerm.app")
        .args(["--model", "mock", "--single", "--image"])
        .arg(&image)
        .arg("describe this")
        .output()
        .expect("run agent");

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let transcript = String::from_utf8_lossy(&output.stdout);
    assert!(transcript.contains(&format!("[attached image: {}]", image.display())));
    assert!(!transcript.contains("\x1b]1337;"));
    let sessions = std::fs::read_dir(home.path().join(".agent/sessions"))
        .expect("sessions directory")
        .collect::<Result<Vec<_>, _>>()
        .expect("session entries");
    let session: serde_json::Value =
        serde_json::from_slice(&std::fs::read(sessions[0].path()).expect("session file"))
            .expect("session json");
    let user = session["messages"]
        .as_array()
        .expect("messages")
        .iter()
        .find(|message| message["role"] == "user_with_images")
        .expect("multimodal user message");
    assert_eq!(user["content"], "describe this");
    assert_eq!(user["images"][0]["media_type"], "image/png");
    assert_eq!(user["images"][0]["label"], image.to_str().unwrap());
}

#[tokio::test]
async fn monitor_wakes_once_and_can_be_stopped() {
    use agent_rs::agent::{AgentMessage, ToolStatus};
    use agent_rs::tools::ToolRegistry;
    use agent_rs::tools::monitor::MonitorManager;
    use std::sync::{Arc, atomic::AtomicBool};
    let (manager, mut events) = MonitorManager::new(Arc::new(AtomicBool::new(false)));
    let registry = ToolRegistry::new().with_monitor(manager.clone());
    let start = registry.execute("start".into(), "monitor", json!({
        "intent": "wait for success", "action": "start", "cmd": "echo ready", "interval_seconds": 1, "message": "check done"
    })).await;
    assert_eq!(start.status, ToolStatus::Success);
    let event = tokio::time::timeout(std::time::Duration::from_secs(3), events.recv())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(manager.active_count(), 0);
    assert!(event.content.contains("check done"));
    assert!(event.content.contains("ready"));
    let serialized = serde_json::to_value(AgentMessage::Monitor {
        content: event.content,
    })
    .unwrap();
    assert_eq!(serialized["role"], "monitor");
    assert!(
        tokio::time::timeout(std::time::Duration::from_millis(100), events.recv())
            .await
            .is_err()
    );
    let stop = registry
        .execute(
            "stop".into(),
            "monitor",
            json!({
                "intent": "stop polling", "action": "stop", "id": "missing"
            }),
        )
        .await;
    assert_eq!(stop.status, ToolStatus::Error);
}

#[tokio::test]
async fn monitor_retries_failed_checks_and_stops_without_waking() {
    use agent_rs::agent::ToolStatus;
    use agent_rs::tools::ToolRegistry;
    use agent_rs::tools::monitor::MonitorManager;
    use std::sync::{
        Arc,
        atomic::{AtomicBool, Ordering},
    };
    let flag = Arc::new(AtomicBool::new(false));
    let (manager, mut events) = MonitorManager::new(Arc::clone(&flag));
    let registry = ToolRegistry::new().with_monitor(manager);
    let start = registry.execute("start".into(), "monitor", json!({
        "intent": "wait for a condition", "action": "start", "cmd": "exit 1", "interval_seconds": 1
    })).await;
    let id = start.content.split_whitespace().last().unwrap();
    assert_eq!(start.status, ToolStatus::Success);
    assert!(
        tokio::time::timeout(std::time::Duration::from_millis(150), events.recv())
            .await
            .is_err()
    );
    assert!(!flag.load(Ordering::SeqCst));
    let stop = registry
        .execute(
            "stop".into(),
            "monitor",
            json!({
                "intent": "stop polling", "action": "stop", "id": id
            }),
        )
        .await;
    assert_eq!(stop.status, ToolStatus::Success);
    assert!(
        tokio::time::timeout(std::time::Duration::from_millis(150), events.recv())
            .await
            .is_err()
    );
}

#[tokio::test]
async fn monitor_rejects_bad_intervals_and_unknown_actions() {
    use agent_rs::agent::ToolStatus;
    use agent_rs::tools::{ToolRegistry, monitor::MonitorManager};
    use std::sync::{Arc, atomic::AtomicBool};
    let (manager, _events) = MonitorManager::new(Arc::new(AtomicBool::new(false)));
    let registry = ToolRegistry::new().with_monitor(manager);
    for arguments in [
        json!({"action": "start", "cmd": "true", "interval_seconds": 0}),
        json!({"action": "start", "cmd": "  "}),
        json!({"action": "wrong"}),
    ] {
        assert_eq!(
            registry
                .execute("bad".into(), "monitor", arguments)
                .await
                .status,
            ToolStatus::Error
        );
    }
}

#[test]
fn slash_monitors_shows_empty_state_without_provider() {
    let home = tempfile::tempdir().unwrap();
    agent_command()
        .env("HOME", home.path())
        .env_remove("OPENAI_API_KEY")
        .args(["--single", "/monitors"])
        .assert()
        .success()
        .stdout(predicates::str::contains("No active monitors"))
        .stdout(predicates::str::contains("Unknown command").not());
}

#[tokio::test]
async fn monitor_listing_shows_active_check_and_removes_stopped_check() {
    use agent_rs::tools::{ToolRegistry, monitor::MonitorManager};
    use std::sync::{Arc, atomic::AtomicBool};
    let (manager, _events) = MonitorManager::new(Arc::new(AtomicBool::new(false)));
    let registry = ToolRegistry::new().with_monitor(manager.clone());
    assert_eq!(manager.active_count(), 0);
    let started = registry.execute("start".into(), "monitor", json!({
        "intent": "wait for build", "action": "start", "cmd": "exit 1", "interval_seconds": 7, "message": "build finished"
    })).await;
    let id = started.content.split_whitespace().last().unwrap();
    assert_eq!(manager.active_count(), 1);
    let listing = manager.list();
    assert!(listing.contains(id), "{listing}");
    assert!(listing.contains("exit 1"), "{listing}");
    assert!(listing.contains("7s"), "{listing}");
    assert!(listing.contains("build finished"), "{listing}");
    registry
        .execute(
            "stop".into(),
            "monitor",
            json!({"intent":"stop monitor", "action":"stop", "id":id}),
        )
        .await;
    assert_eq!(manager.list(), "No active monitors.");
    assert_eq!(manager.active_count(), 0);
}

#[test]
fn session_footer_shows_fast_only_for_enabled_openai_text() {
    let home = tempfile::tempdir().unwrap();
    for (model, fast, badge) in [
        ("openai:test", Some("--fast"), true),
        ("openai:test", None, false),
        ("mock", Some("--fast"), false),
    ] {
        let output = agent_command()
            .env("HOME", home.path())
            .env_remove("OPENAI_API_KEY")
            .args(fast)
            .args(["--model", model, "--allow-git", "--single", "/session"])
            .assert()
            .success()
            .get_output()
            .stdout
            .clone();
        let output = String::from_utf8(output).unwrap();
        let footer = output.lines().find(|line| line.contains("Cost:")).unwrap();
        assert!(footer.contains("git:allowed"), "{footer}");
        if badge {
            assert!(footer.ends_with("git:allowed   fast:on"), "{footer}");
        } else {
            assert!(!footer.contains("fast:on"), "{footer}");
        }
    }
}

#[test]
fn fast_setting_is_saved_and_restored_by_both_resume_paths() {
    let home = tempfile::tempdir().unwrap();
    let command = || {
        let mut cmd = agent_command();
        cmd.env("HOME", home.path()).env_remove("OPENAI_API_KEY");
        cmd
    };
    let store = SessionStore::with_root(home.path().join(".agent"));
    for enable in ["flag", "toggle"] {
        let mut start = command();
        start.args(["--model", "openai:test", "--single"]);
        if enable == "flag" {
            start.args(["--fast", "/session"]);
        } else {
            start.arg("/fast");
        }
        start.assert().success();
        let id = store.load(None).unwrap().session_id;
        command()
            .args(["--single", "--resume", &id, "/session"])
            .assert()
            .success()
            .stdout(predicates::str::contains("fast:on"));
        command()
            .args(["--model", "mock", "--single", &format!("/resume {id}")])
            .assert()
            .success()
            .stdout(predicates::str::contains("Fast mode: on"));
        command()
            .args(["--single", "--resume", &id, "/fast"])
            .assert()
            .success()
            .stdout(predicates::str::contains("Fast mode: off"));
        command()
            .args(["--single", "--resume", &id, "/session"])
            .assert()
            .success()
            .stdout(predicates::str::contains("Fast mode: off"));
    }
}

#[tokio::test]
async fn fast_cost_uses_the_served_tier_and_survives_resume() {
    let server = MockServer::start().await;
    let usage = json!({
        "input_tokens": 2000, "output_tokens": 100,
        "input_tokens_details": {"cached_tokens": 1000}
    });
    for (priority, (query, tier)) in [
        ("unreported", None),
        ("downgraded", Some("default")),
        ("fast please", Some("fast")),
    ]
    .into_iter()
    .enumerate()
    {
        let mut response = json!({"output_text": "test answer", "usage": usage});
        if let Some(tier) = tier {
            response["service_tier"] = json!(tier);
        }
        let completed = json!({"type": "response.completed", "response": response});
        Mock::given(method("POST"))
            .and(path("/responses"))
            .and(wiremock::matchers::body_string_contains(query))
            .respond_with(ResponseTemplate::new(200).set_body_raw(
                format!("data: {completed}\n\ndata: [DONE]\n\n"),
                "text/event-stream",
            ))
            .with_priority(priority as u8 + 1)
            .mount(&server)
            .await;
    }
    let home = tempfile::tempdir().unwrap();
    let cache = agent_rs::pricing::pricing_cache_path(&home.path().join(".agent"));
    std::fs::create_dir_all(cache.parent().unwrap()).unwrap();
    let standard = json!({"gpt-test": {"input_cost_per_token": 0.000002, "cache_read_input_token_cost": 0.0000001, "output_cost_per_token": 0.00001}});
    let mut rates = standard.clone();
    rates["gpt-test"]["input_cost_per_token_priority"] = json!(0.000004);
    rates["gpt-test"]["cache_read_input_token_cost_priority"] = json!(0.0000002);
    rates["gpt-test"]["output_cost_per_token_priority"] = json!(0.00002);
    std::fs::write(&cache, rates.to_string()).unwrap();

    let command = || {
        let mut cmd = agent_command();
        cmd.env("HOME", home.path())
            .env("OPENAI_API_KEY", "test-key")
            .env("AGENT_BASE_URL", server.uri())
            .env("AGENT_INPUT_COST_PER_MILLION", "1")
            .env("AGENT_OUTPUT_COST_PER_MILLION", "1")
            .args(["--model", "openai:gpt-test", "--single"]);
        cmd
    };
    for (i, (query, expected)) in [
        ("fast please", "Cost: $0.0062"),
        ("downgraded", "Cost: $0.0093"),
        ("unreported", "Cost: $0.0093 + unknown"),
    ]
    .into_iter()
    .enumerate()
    {
        // Mounts match the full conversation body, so prefer the latest request's matcher.
        let mut run = command();
        if i > 0 {
            run.arg("--resume=__LATEST__");
        } else {
            run.arg("--fast");
        }
        run.arg(query).assert().success();
        command()
            .args(["--resume=__LATEST__", "/session"])
            .assert()
            .success()
            .stdout(predicates::str::contains(format!("{expected}   Context")))
            .stdout(predicates::str::contains(
                "Model: openai:gpt-test   fast:on",
            ));
    }
    for request in server.received_requests().await.unwrap() {
        let body: serde_json::Value = request.body_json().unwrap();
        assert_eq!(body["service_tier"], "priority");
    }
    std::fs::write(&cache, standard.to_string()).unwrap();
    command()
        .args(["--resume=__LATEST__", "/session"])
        .assert()
        .success()
        .stdout(predicates::str::contains("Cost: $0.0031 + unknown"));
}

#[test]
fn child_activity_is_opt_in_and_keeps_progress_off_stdout() {
    let home = tempfile::tempdir().unwrap();
    for setting in [None, Some("0"), Some("1")] {
        let mut command = agent_command();
        command.env("HOME", home.path());
        match setting {
            Some(value) => command.env("AGENT_CHILD_ACTIVITY", value),
            None => command.env_remove("AGENT_CHILD_ACTIVITY"),
        };
        let output = command
            .args(["--model", "mock", "--single", "run echo hi"])
            .assert()
            .success();
        let stdout = String::from_utf8_lossy(&output.get_output().stdout);
        let stderr = String::from_utf8_lossy(&output.get_output().stderr);
        assert!(stdout.contains("Tool completed: hi"), "{stdout}");
        assert!(!stdout.contains("@agent-activity "), "{stdout}");
        if setting == Some("1") {
            assert_eq!(
                stderr.lines().collect::<Vec<_>>(),
                [
                    r#"@agent-activity "run the configured mock command""#,
                    r#"@agent-activity "Waiting for model""#,
                ],
            );
        } else {
            assert!(!stderr.contains("@agent-activity "), "{stderr}");
        }
    }
}

#[tokio::test]
async fn child_activity_sanitizes_and_bounds_progress_without_echoing_commands() {
    let home = tempfile::tempdir().unwrap();
    let server = MockServer::start().await;
    let response = |response| {
        let event = json!({"type": "response.completed", "response": response});
        ResponseTemplate::new(200).set_body_raw(
            format!("data: {event}\n\ndata: [DONE]\n\n"),
            "text/event-stream",
        )
    };
    Mock::given(method("POST"))
        .and(path("/responses"))
        .and(wiremock::matchers::body_string_contains(
            "function_call_output",
        ))
        .respond_with(response(json!({"output_text": "done"})))
        .with_priority(1)
        .expect(1)
        .mount(&server)
        .await;
    let shell_args = json!({
        "intent": "  Check\r\n\t\"status\"\u{7}  ",
        "cmd": "printf RAW_COMMAND_MARKER",
    });
    let progress_args = json!({
        "intent": "Send a progress update",
        "message": format!(" Progress\u{2028}\u{1b}{} ", "界".repeat(500)),
    });
    let invalid_args = json!({"intent": "é".repeat(200), "cmd": "false"});
    Mock::given(method("POST"))
        .and(path("/responses"))
        .respond_with(response(json!({"output": [
            {"type":"function_call", "call_id":"check", "name":"run_shell_command", "arguments":shell_args.to_string()},
            {"type":"function_call", "call_id":"update", "name":"communicate", "arguments":progress_args.to_string()},
            {"type":"function_call", "call_id":"invalid", "name":"run_shell_command", "arguments":invalid_args.to_string()}
        ]})))
        .expect(1)
        .mount(&server)
        .await;

    let output = agent_command()
        .env("HOME", home.path())
        .env("OPENAI_API_KEY", "local")
        .env("AGENT_BASE_URL", server.uri())
        .env("AGENT_CHILD_ACTIVITY", "1")
        .args(["--model", "openai:test", "--single", "check status"])
        .assert()
        .success();
    let stderr = String::from_utf8_lossy(&output.get_output().stderr);
    assert!(!stderr.contains("RAW_COMMAND_MARKER"), "{stderr}");
    let progress = stderr
        .lines()
        .map(|line| {
            let json = line.strip_prefix("@agent-activity ").expect(line);
            serde_json::from_str::<String>(json).expect("JSON string")
        })
        .collect::<Vec<_>>();
    assert_eq!(progress.len(), 6, "{progress:?}");
    assert_eq!(progress[0], "Check \"status\"");
    assert!(progress[2].starts_with("Progress 界"), "{}", progress[2]);
    assert!(progress[2].chars().count() <= 160);
    assert!(progress[4].starts_with('é') && progress[4].chars().count() <= 80);
    for message in &progress {
        assert!(!message.chars().any(char::is_control), "{message:?}");
    }
    for index in [1, 3, 5] {
        assert_eq!(progress[index], "Waiting for model");
    }
}

#[cfg(unix)]
#[tokio::test]
async fn subagent_cost_updates_before_spawn_finishes_and_is_not_counted_twice() {
    use std::io::{Read, Write};
    use std::os::fd::{AsRawFd, FromRawFd};
    use std::os::unix::process::CommandExt;
    use std::process::{Command as StdCommand, Stdio};
    use std::time::{Duration, Instant};

    let home = tempfile::tempdir().unwrap();
    let server = MockServer::start().await;
    let mount = |prompt, response| {
        let event = json!({"type": "response.completed", "response": response});
        Mock::given(method("POST"))
            .and(path("/responses"))
            .and(wiremock::matchers::body_string_contains(prompt))
            .respond_with(ResponseTemplate::new(200).set_body_raw(
                format!("data: {event}\n\ndata: [DONE]\n\n"),
                "text/event-stream",
            ))
    };
    let tool = |name, args: serde_json::Value| json!({"type":"function_call", "call_id":name, "name":name, "arguments":args.to_string()});
    let release = home.path().join("release");
    let shell = tool(
        "run_shell_command",
        json!({
            "intent":"Wait for release",
            "cmd":format!("for i in $(seq 1 80); do if [ -f '{}' ]; then exit 0; fi; sleep .02; done; exit 1", release.display())
        }),
    );
    mount(
        "worker-slow",
        json!({"output":[shell], "usage":{"input_tokens":10,"output_tokens":1,"total_cost":0.0200}}),
    )
    .with_priority(2)
    .expect(1)
    .mount(&server)
    .await;
    mount(
        "worker-fast",
        json!({"output_text":"Worker done", "usage":{"input_tokens":10,"output_tokens":1,"total_cost":0.0300}}),
    )
    .with_priority(3)
    .expect(1)
    .mount(&server)
    .await;
    mount("function_call_output", json!({"output_text":"Finished"}))
        .with_priority(1)
        .expect(2)
        .mount(&server)
        .await;
    let spawn = tool(
        "spawn",
        json!({"intent":"Run two workers","agents":[{"task":"worker-slow"},{"task":"worker-fast"}]}),
    );
    mount(
        "parent-task",
        json!({"output":[spawn], "usage":{"input_tokens":10,"output_tokens":1,"total_cost":0.0100}}),
    )
    .with_priority(4)
    .expect(1)
    .mount(&server)
    .await;

    let store = SessionStore::with_root(home.path().join(".agent"));
    let mut session = agent_rs::session::Session::new("parent".into(), vec![]);
    session.title = Some("Parent task".into());
    store.save(&session).unwrap();
    let (mut master, mut slave) = (0, 0);
    let mut size = libc::winsize {
        ws_row: 24,
        ws_col: 100,
        ws_xpixel: 0,
        ws_ypixel: 0,
    };
    // SAFETY: openpty fills the two descriptors on success and reads the supplied size.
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
    // SAFETY: both descriptors were just opened and are owned by this test.
    let mut master = unsafe { std::fs::File::from_raw_fd(master) };
    let slave = unsafe { std::fs::File::from_raw_fd(slave) };
    let mut command = StdCommand::new(assert_cmd::cargo::cargo_bin!("agent"));
    command
        .env("HOME", home.path())
        .env("AGENT_NO_LIVE", "0")
        .env("OPENAI_API_KEY", "local")
        .env("AGENT_BASE_URL", server.uri())
        .env("AGENT_SPAWN_MODEL", "openai:test")
        .env_remove("AGENT_SPAWN_BIN")
        .args([
            "--model",
            "openai:test",
            "--resume",
            "parent",
            "--single",
            "--no-completion-sound",
            "parent-task",
        ])
        .stdin(Stdio::from(slave.try_clone().unwrap()))
        .stdout(Stdio::from(slave.try_clone().unwrap()))
        .stderr(Stdio::from(slave));
    // SAFETY: the child only makes libc calls before exec. Attach its PTY so
    // crossterm measures this test terminal, not the developer's /dev/tty.
    unsafe {
        command.pre_exec(|| {
            if libc::setsid() == -1 || libc::ioctl(0, libc::TIOCSCTTY as _, 0) == -1 {
                return Err(std::io::Error::last_os_error());
            }
            Ok(())
        });
    }
    let mut child = command.spawn().unwrap();
    // SAFETY: master is a live PTY descriptor.
    assert_ne!(
        unsafe { libc::fcntl(master.as_raw_fd(), libc::F_SETFL, libc::O_NONBLOCK) },
        -1
    );
    let mut terminal = vt100::Parser::new(24, 100, 100);
    let mut recent = [0; 8];
    let mut live_total_seen = false;
    let mut settled_total_seen = false;
    let mut double_counted = false;
    let deadline = Instant::now() + Duration::from_secs(5);
    let status = loop {
        let mut buf = [0; 8192];
        let read = master.read(&mut buf).unwrap_or(0);
        if read != 0 {
            for &byte in &buf[..read] {
                terminal.process(&[byte]);
                recent.rotate_left(1);
                recent[7] = byte;
                if recent.ends_with(b"\x1b[6n") {
                    let (row, col) = terminal.screen().cursor_position();
                    write!(master, "\x1b[{};{}R", row + 1, col + 1).unwrap();
                }
                if recent.ends_with(b"\x1b[?2026l") {
                    let screen = terminal.screen().contents();
                    if !live_total_seen
                        && screen.contains("Cost: $0.0600")
                        && screen.contains("Wait for release")
                    {
                        live_total_seen = true;
                        std::fs::write(&release, "").unwrap();
                    }
                    settled_total_seen |= live_total_seen
                        && screen.contains("Cost: $0.0600")
                        && screen.contains("Spawn: 2 done")
                        && !screen.contains(" — running");
                    double_counted |= screen.contains("Cost: $0.1100");
                }
            }
        }
        if read == 0
            && let Some(status) = child.try_wait().unwrap()
        {
            break Some(status);
        }
        if Instant::now() > deadline {
            child.kill().unwrap();
            child.wait().unwrap();
            break None;
        }
        tokio::time::sleep(Duration::from_millis(5)).await;
    };
    let screen = terminal.screen().contents();
    assert!(status.is_some_and(|status| status.success()), "{screen}");
    assert!(
        live_total_seen,
        "expected $0.0600 before releasing the slow child: {screen}"
    );
    assert!(
        settled_total_seen,
        "expected $0.0600 after the batch: {screen}"
    );
    assert!(!double_counted, "{screen}");
    let saved = store.load(Some("parent")).unwrap();
    let total = agent_rs::providers::total_session_cost_usd(&saved.messages, "openai:test");
    assert!((total - 0.0600).abs() < 1e-9, "cost was {total}");
}

#[tokio::test]
async fn incomplete_responses_save_billed_usage_once_without_running_partial_tools() {
    for streamed_text in ["", "A partial answer"] {
        let server = MockServer::start().await;
        let home = tempfile::tempdir().unwrap();
        let mut body = String::new();
        if !streamed_text.is_empty() {
            let delta = json!({"type":"response.output_text.delta", "delta":streamed_text});
            body.push_str(&format!("data: {delta}\n\n"));
        }
        let terminal = json!({"type":"response.incomplete", "response": {
            "status":"incomplete", "service_tier":"priority",
            "incomplete_details":{"reason":"max_output_tokens"},
            "usage":{"input_tokens":120, "output_tokens":30},
            "output":[{"type":"function_call", "name":"run_shell_command", "call_id":"unfinished",
                       "arguments":"{\"cmd\":"}]
        }});
        body.push_str(&format!("data: {terminal}\n\ndata: [DONE]\n\n"));
        Mock::given(method("POST"))
            .and(path("/responses"))
            .respond_with(ResponseTemplate::new(200).set_body_raw(body, "text/event-stream"))
            .expect(1)
            .mount(&server)
            .await;

        let root = home.path().join(".agent");
        let cache = agent_rs::pricing::pricing_cache_path(&root);
        std::fs::create_dir_all(cache.parent().unwrap()).unwrap();
        std::fs::write(cache, r#"{"test":{"input_cost_per_token_priority":0.0001,"output_cost_per_token_priority":0.0002}}"#).unwrap();
        agent_command()
            .env("HOME", home.path())
            .env("OPENAI_API_KEY", "local")
            .env("AGENT_BASE_URL", server.uri())
            .args(["--model", "openai:test", "--fast", "--single", "hello"])
            .assert()
            .failure()
            .stderr(predicates::str::contains("max_output_tokens"));
        let session = SessionStore::with_root(root).load(None).unwrap();
        let assistant = session
            .messages
            .iter()
            .filter_map(|m| match m {
                agent_rs::agent::AgentMessage::Assistant(a) => Some(a),
                _ => None,
            })
            .collect::<Vec<_>>();
        assert_eq!(assistant.len(), 1);
        assert_eq!(assistant[0].content, streamed_text);
        assert!(assistant[0].tool_calls.is_empty());
        assert_eq!(assistant[0].usage.as_ref().unwrap().output_tokens, 30);
        agent_command()
            .env("HOME", home.path())
            .args(["--resume=__LATEST__", "--single", "/session"])
            .assert()
            .success()
            .stdout(predicates::str::contains("Cost: $0.0180"));
    }
}

#[test]
fn context_trimming_restores_on_startup_resume_and_can_be_toggled_off() {
    let home = tempfile::tempdir().unwrap();
    let store = SessionStore::with_root(home.path().join(".agent"));
    agent_command()
        .env("HOME", home.path())
        .args(["--model", "mock", "--single", "-e", "run echo hi"])
        .assert()
        .success();
    let session = store.load(None).unwrap();
    assert!(session.trim_context);
    let resume = || {
        let mut cmd = agent_command();
        cmd.env("HOME", home.path())
            .args(["--single", "--resume", &session.session_id]);
        cmd
    };
    resume()
        .arg("/session")
        .assert()
        .success()
        .stdout(predicates::str::contains("trim:on"));
    resume()
        .arg("/trim-context")
        .assert()
        .success()
        .stdout(predicates::str::contains("Context trimming: off"));
    assert!(!store.load(Some(&session.session_id)).unwrap().trim_context);
}

#[test]
fn replay_shows_full_numbered_communicate_message() {
    let home = tempfile::tempdir().unwrap();
    let store = SessionStore::with_root(home.path().join(".agent"));
    let mut session = agent_rs::session::Session::new("progress-display".into(), vec![]);
    session.trim_context = true;
    let message = format!(
        "First progress line\n{}Last progress line",
        "More details\n".repeat(85)
    );
    session.messages.push(
        serde_json::from_value(json!({
            "role": "tool", "name": "communicate", "status": "success",
            "tool_call_id": "progress", "content": message
        }))
        .unwrap(),
    );
    store.save(&session).unwrap();
    agent_command()
        .env("HOME", home.path())
        .args([
            "--model",
            "mock",
            "--single",
            "--resume",
            "progress-display",
            "/session",
        ])
        .assert()
        .success()
        .stdout(predicates::str::contains(message))
        .stdout(predicates::str::contains("Tool output #1"))
        .stdout(predicates::str::contains("Open full output").not());
}

#[test]
fn replay_shows_compact_trim_panels_and_preserves_context_accounting() {
    let home = tempfile::tempdir().unwrap();
    let store = SessionStore::with_root(home.path().join(".agent"));
    let mut session: agent_rs::session::Session = serde_json::from_value(json!({
        "schema_version": 1,
        "session_id": "context-display-test",
        "created_at": "2026-01-01T00:00:00Z",
        "updated_at": "2026-01-01T00:00:00Z",
        "model": "mock",
        "trim_context": true,
        "messages": [
            {"role": "tool", "name": "run_shell_command", "status": "success", "tool_call_id": "log",
             "content": format!("original log\n{}error: missing semicolon\n", "discarded noise\n".repeat(80))},
            {"role": "tool", "name": "manage_tool_output", "status": "success", "tool_call_id": "edit",
             "content": "Trimmed tool output #1 in working context.",
             "context_edit": {"messages_back": 1, "kept_text": "error: missing semicolon"}},
            {"role": "assistant", "content": "", "usage": {"input_tokens": 10, "output_tokens": 2, "raw": {"total_cost": 0.0123}}}
        ]
    })).unwrap();
    store.save(&session).unwrap();
    let run = |query| {
        agent_command()
            .env("HOME", home.path())
            .args(["--single", "--resume", "context-display-test", query])
            .assert()
            .success()
    };
    let trimmed = run("/session").stdout(
        predicates::str::contains("Kept 1 / Discarded 81 lines")
            .and(predicates::str::contains("Context saved: ~"))
            .and(predicates::str::contains("View kept"))
            .and(predicates::str::contains("View discarded"))
            .and(predicates::str::contains("Tool output #1"))
            .and(predicates::str::contains("Tool context"))
            .and(predicates::str::contains("error: missing semicolon").not()),
    );
    let update = |action: &str, messages_back, kept_text| {
        serde_json::from_value(json!({
            "role": "tool", "name": "manage_tool_output", "status": "success",
            "tool_call_id": action, "content": action,
            "context_edit": {"messages_back": messages_back, "kept_text": kept_text}
        }))
        .unwrap()
    };
    session.messages.push(update("drop", 3, json!("")));
    store.save(&session).unwrap();
    run("/session").stdout(predicates::str::contains("Kept 0 / Discarded 82"));
    session
        .messages
        .push(update("restore", 4, serde_json::Value::Null));
    store.save(&session).unwrap();
    run("/session").stdout(predicates::str::contains("Original restored to context"));
    session.messages.truncate(3);
    store.save(&session).unwrap();
    run("/trim-context");
    let untrimmed =
        run("/session").stdout(predicates::str::contains("Kept 1 / Discarded 81 lines"));
    let used = |run: &assert_cmd::assert::Assert| {
        let output = String::from_utf8_lossy(&run.get_output().stdout);
        assert!(output.contains("Cost: $0.0123"), "{output}");
        output
            .split_once(" C/")
            .unwrap()
            .1
            .split_once(" I/")
            .unwrap()
            .0
            .replace(',', "")
            .parse::<usize>()
            .unwrap()
    };
    assert!(used(&trimmed) < used(&untrimmed));
}

#[tokio::test]
async fn single_run_prints_final_cost_after_answer_including_tool_rounds() {
    let server = MockServer::start().await;
    let home = tempfile::tempdir().unwrap();
    for (response, priority) in [
        (
            json!({"output": [{"type": "function_call", "name": "run_shell_command",
            "call_id": "cost-check", "arguments": "{\"cmd\":\"echo checked\"}"}],
            "usage": {"input_tokens": 10, "output_tokens": 2, "total_cost": 0.0123}}),
            2,
        ),
        (
            json!({"output_text": "Final answer", "usage": {
            "input_tokens": 20, "output_tokens": 3, "total_cost": 0.0042}}),
            1,
        ),
    ] {
        let event = json!({"type": "response.completed", "response": response});
        let mut mock = Mock::given(method("POST")).and(path("/responses"));
        if priority == 1 {
            mock = mock.and(wiremock::matchers::body_string_contains(
                "function_call_output",
            ));
        }
        mock.respond_with(ResponseTemplate::new(200).set_body_raw(
            format!("data: {event}\n\ndata: [DONE]\n\n"),
            "text/event-stream",
        ))
        .with_priority(priority)
        .expect(1)
        .mount(&server)
        .await;
    }
    let output = agent_command()
        .env("HOME", home.path())
        .env("OPENAI_API_KEY", "test-key")
        .env("AGENT_BASE_URL", server.uri())
        .args(["--model", "openai:test", "-s", "-e", "Run the check"])
        .assert()
        .success()
        .get_output()
        .stdout
        .clone();
    let stdout = String::from_utf8(output).unwrap();
    let (answer, footer) = stdout.split_once("Cost: ").expect("final cost footer");
    assert!(answer.contains("Final answer"), "{stdout}");
    assert!(
        footer.starts_with("$0.0165") && footer.contains("trim:on"),
        "{stdout}"
    );
    assert_eq!(stdout.matches("Cost: ").count(), 1);
}
