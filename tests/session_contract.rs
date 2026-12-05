use agent_rs::agent::{AgentMessage, AssistantMessage, ToolCall, ToolResult, ToolStatus, Usage};
use agent_rs::pricing::{context_window_from_cache_at, pricing_cache_path};
use agent_rs::providers::format_cost_and_context_line;
use agent_rs::session::{Session, SessionStore};
use serde_json::json;

#[test]
fn naming_usage_is_saved_and_included_in_cost_but_not_context() {
    let temp = tempfile::tempdir().unwrap();
    let store = SessionStore::with_root(temp.path().join(".agent"));
    let mut session = Session::new(
        "name-cost".into(),
        vec![AgentMessage::User {
            content: "topic".into(),
        }],
    );
    let before =
        agent_rs::providers::format_cost_and_context_line(&session.messages, "mock", false);
    session.name_usages.push(agent_rs::agent::SubagentUsage {
        model: "mock".into(),
        usage: Usage {
            input_tokens: 42,
            output_tokens: 2,
            raw: Some(json!({"total_cost": 0.0123})),
        },
    });
    store.save(&session).unwrap();
    let loaded = store.load(Some("name-cost")).unwrap();
    let after = agent_rs::providers::format_cost_and_context_line_with_usages(
        &loaded.messages,
        "mock",
        false,
        &loaded.name_usages,
    );
    assert!(after.contains("Cost: $0.0123"), "{after}");
    assert_eq!(
        before.split("Context ").nth(1),
        after.split("Context ").nth(1)
    );
}

#[test]
fn session_schema_v1_round_trip() {
    let temp = tempfile::tempdir().expect("temp dir");
    let store = SessionStore::with_root(temp.path().join(".agent"));
    let mut session = Session::new(
        "s1".to_string(),
        vec![
            AgentMessage::System {
                content: "system".to_string(),
            },
            AgentMessage::User {
                content: "hello".to_string(),
            },
            AgentMessage::Assistant(AssistantMessage {
                content: String::new(),
                tool_calls: vec![ToolCall {
                    id: "call_1".to_string(),
                    name: "run_shell_command".to_string(),
                    arguments: json!({"cmd": "echo hi", "timeout": 30}),
                }],
                usage: Some(Usage {
                    input_tokens: 100,
                    output_tokens: 12,
                    raw: None,
                }),
                model: None,
                metadata: Default::default(),
            }),
            AgentMessage::Tool(ToolResult {
                tool_call_id: "call_1".to_string(),
                name: "run_shell_command".to_string(),
                status: ToolStatus::Success,
                content: "hi\n".to_string(),
                elapsed_ms: Some(7),
                subagent_usages: Vec::new(),
                context_edit: None,
                images: Vec::new(),
            }),
        ],
    );

    session.title = Some("Session Summary".into());
    session.allow_git_writes = true;
    store.save(&session).expect("save");
    let loaded = store.load(Some("s1")).expect("load");
    assert!(loaded.allow_git_writes);
    assert_eq!(loaded.title.as_deref(), Some("Session Summary"));
    assert_eq!(loaded.schema_version, 1);
    assert_eq!(loaded.session_id, "s1");
    assert_eq!(loaded.messages, session.messages);
    assert_eq!(
        std::fs::read_to_string(store.latest_session_path()).expect("latest"),
        "s1\n"
    );
}

#[test]
fn concurrent_session_saves_do_not_share_a_temporary_latest_pointer() {
    let temp = tempfile::tempdir().expect("temp dir");
    let root = temp.path().join(".agent");
    let workers = (0..5)
        .map(|index| {
            let root = root.clone();
            std::thread::spawn(move || {
                let store = SessionStore::with_root(root);
                store
                    .save(&Session::new(
                        format!("session-{index}"),
                        vec![AgentMessage::User {
                            content: "parallel save".to_string(),
                        }],
                    ))
                    .expect("concurrent save");
            })
        })
        .collect::<Vec<_>>();
    for worker in workers {
        worker.join().expect("worker should not panic");
    }

    let store = SessionStore::with_root(root);
    assert_eq!(store.list_session_ids().expect("list sessions").len(), 5);
}

#[test]
fn session_labels_are_ordered_by_recently_saved_first() {
    let temp = tempfile::tempdir().expect("temp dir");
    let store = SessionStore::with_root(temp.path().join(".agent"));

    store
        .save(&Session::new(
            "zz-old".to_string(),
            vec![AgentMessage::User {
                content: "old conversation".to_string(),
            }],
        ))
        .expect("save old");
    std::thread::sleep(std::time::Duration::from_millis(20));
    store
        .save(&Session::new(
            "aa-new".to_string(),
            vec![AgentMessage::User {
                content: "new conversation".to_string(),
            }],
        ))
        .expect("save new");

    let labels = store.list_session_labels(80).expect("labels");

    assert_eq!(labels[0], "aa-new\tnew conversation");
    assert_eq!(labels[1], "zz-old\told conversation");
}

#[test]
fn resume_labels_use_saved_two_word_title_and_keep_id_for_selection() {
    let temp = tempfile::tempdir().unwrap();
    let store = SessionStore::with_root(temp.path().join(".agent"));
    let mut session = Session::new(
        "specific-id".into(),
        vec![AgentMessage::User {
            content: "Can you change the terminal title for this conversation?".into(),
        }],
    );
    session.title = Some("Terminal Titles".into());
    store.save(&session).unwrap();
    assert_eq!(
        store.list_session_labels(80).unwrap(),
        vec!["specific-id\tTerminal Titles"]
    );
}

#[test]
fn session_search_finds_subject_across_conversation_history() {
    let temp = tempfile::tempdir().expect("temp dir");
    let store = SessionStore::with_root(temp.path().join(".agent"));

    store
        .save(&Session::new(
            "unrelated".to_string(),
            vec![AgentMessage::User {
                content: "discuss database migrations".to_string(),
            }],
        ))
        .expect("save unrelated");
    store
        .save(&Session::new(
            "shasta-session".to_string(),
            vec![
                AgentMessage::User {
                    content: "Please update the private land data importer".to_string(),
                },
                AgentMessage::Assistant(AssistantMessage {
                    content: "Updated shasta_private_land.py and added coverage".to_string(),
                    tool_calls: Vec::new(),
                    usage: None,
                    model: None,
                    metadata: Default::default(),
                }),
            ],
        ))
        .expect("save matching");

    let matches = store
        .find_sessions("when we worked on shasta_private_land.py", 80)
        .expect("search sessions");

    assert_eq!(matches.len(), 1);
    assert_eq!(matches[0].session_id, "shasta-session");
    assert!(matches[0].excerpt.contains("shasta_private_land.py"));
}

#[test]
fn session_search_matches_filename_components_in_conversation_text() {
    let temp = tempfile::tempdir().expect("temp dir");
    let store = SessionStore::with_root(temp.path().join(".agent"));
    store
        .save(&Session::new(
            "shasta-map".to_string(),
            vec![AgentMessage::User {
                content: "map private land parcels around Shasta".to_string(),
            }],
        ))
        .expect("save relevant");
    store
        .save(&Session::new(
            "shasta-only".to_string(),
            vec![AgentMessage::User {
                content: "visit Mount Shasta".to_string(),
            }],
        ))
        .expect("save weak match");

    let matches = store
        .find_sessions("working on shasta_private_land.py", 80)
        .expect("search sessions");

    assert_eq!(matches.len(), 2);
    assert_eq!(matches[0].session_id, "shasta-map");
    assert_eq!(matches[1].session_id, "shasta-only");
}

#[test]
fn session_search_ignores_tool_output_and_weak_generic_matches() {
    let temp = tempfile::tempdir().expect("temp dir");
    let store = SessionStore::with_root(temp.path().join(".agent"));
    store
        .save(&Session::new(
            "tool-noise".to_string(),
            vec![AgentMessage::Tool(ToolResult {
                tool_call_id: "call-1".to_string(),
                name: "read_file".to_string(),
                status: ToolStatus::Success,
                content: "source mentions shasta_private_land.py".to_string(),
                elapsed_ms: None,
                subagent_usages: Vec::new(),
                context_edit: None,
                images: Vec::new(),
            })],
        ))
        .expect("save tool noise");
    store
        .save(&Session::new(
            "generic".to_string(),
            vec![AgentMessage::User {
                content: "working on an unrelated project".to_string(),
            }],
        ))
        .expect("save generic");
    store
        .save(&Session::new(
            "relevant".to_string(),
            vec![AgentMessage::User {
                content: "fix shasta_private_land.py parcel boundaries".to_string(),
            }],
        ))
        .expect("save relevant");

    let matches = store
        .find_sessions_excluding(
            "working on shasta_private_land.py",
            80,
            Some("current-session"),
            10,
        )
        .expect("search sessions");

    assert_eq!(
        matches
            .iter()
            .map(|found| found.session_id.as_str())
            .collect::<Vec<_>>(),
        vec!["relevant"]
    );
}

#[test]
fn session_search_excludes_current_session_and_limits_results() {
    let temp = tempfile::tempdir().expect("temp dir");
    let store = SessionStore::with_root(temp.path().join(".agent"));
    for id in ["current", "one", "two", "three"] {
        store
            .save(&Session::new(
                id.to_string(),
                vec![AgentMessage::User {
                    content: "discuss needle".to_string(),
                }],
            ))
            .expect("save session");
    }

    let matches = store
        .find_sessions_excluding("needle", 80, Some("current"), 2)
        .expect("search sessions");

    assert_eq!(matches.len(), 2);
    assert!(matches.iter().all(|found| found.session_id != "current"));
}

#[test]
fn session_search_truncates_unicode_excerpts_safely() {
    let temp = tempfile::tempdir().expect("temp dir");
    let store = SessionStore::with_root(temp.path().join(".agent"));
    let content = format!("needle {}é tail", "a".repeat(71));
    store
        .save(&Session::new(
            "unicode-session".to_string(),
            vec![AgentMessage::User { content }],
        ))
        .expect("save session");

    let matches = store.find_sessions("needle", 80).expect("search sessions");

    assert_eq!(matches.len(), 1);
    assert!(matches[0].excerpt.ends_with("..."));
    assert!(
        matches[0]
            .excerpt
            .is_char_boundary(matches[0].excerpt.len())
    );
}

#[test]
fn session_search_ranks_coverage_then_same_message_matches_before_recency() {
    let temp = tempfile::tempdir().expect("temp dir");
    let store = SessionStore::with_root(temp.path().join(".agent"));
    // Save the strongest result first so relevance must beat recency.
    for (index, (id, contents)) in [
        ("together", vec!["browser playwright timeout"]),
        ("across-turns", vec!["browser", "playwright timeout"]),
        (
            "partial",
            vec!["playwright timeout", "timeout timeout timeout"],
        ),
        ("weak", vec!["browser"]),
    ]
    .into_iter()
    .enumerate()
    {
        store
            .save(&Session::new(
                id.to_string(),
                contents
                    .into_iter()
                    .map(|content| AgentMessage::User {
                        content: content.to_string(),
                    })
                    .collect(),
            ))
            .expect("save");
        std::fs::File::open(store.sessions_dir().join(format!("{id}.json")))
            .expect("session file")
            .set_modified(std::time::UNIX_EPOCH + std::time::Duration::from_secs(index as u64))
            .expect("set recency");
    }
    assert_eq!(store.list_session_ids().expect("list")[0], "weak");
    let tied = store.find_sessions("browser browser", 80).expect("search");
    assert_eq!(
        tied.iter()
            .map(|m| m.session_id.as_str())
            .collect::<Vec<_>>(),
        vec!["weak", "across-turns", "together"]
    );
    let matches = store
        .find_sessions_excluding("browser playwright timeout hanging", 80, None, 3)
        .expect("search");
    assert_eq!(
        matches
            .iter()
            .map(|m| m.session_id.as_str())
            .collect::<Vec<_>>(),
        vec!["together", "across-turns", "partial"]
    );
    assert_eq!(matches[1].excerpt, "playwright timeout");
}

#[test]
fn session_search_centers_excerpt_on_late_exact_unicode_match() {
    let temp = tempfile::tempdir().expect("temp dir");
    let store = SessionStore::with_root(temp.path().join(".agent"));
    store
        .save(&Session::new(
            "late-match".to_string(),
            vec![AgentMessage::User {
                content: format!(
                    "needless {} Fixed SHASTA_private_land.py near café. {}",
                    "前文 ".repeat(100),
                    "後文 ".repeat(100)
                ),
            }],
        ))
        .expect("save");
    let matches = store.find_sessions("shasta", 80).expect("search");
    let excerpt = &matches[0].excerpt;
    assert!(excerpt.contains("SHASTA_private_land.py"), "{excerpt}");
    assert!(
        excerpt.starts_with("...") && excerpt.ends_with("..."),
        "{excerpt}"
    );
    assert!(excerpt.chars().count() <= 80);
    assert!(
        store
            .find_sessions("needle", 80)
            .expect("search")
            .is_empty()
    );
    for limit in 0..8 {
        let matches = store.find_sessions("shasta", limit).expect("search");
        assert!(matches[0].excerpt.chars().count() <= limit);
    }
}

#[test]
fn session_search_ignores_system_messages_and_stopword_only_queries() {
    let temp = tempfile::tempdir().expect("temp dir");
    let store = SessionStore::with_root(temp.path().join(".agent"));
    store
        .save(&Session::new(
            "system-only".to_string(),
            vec![
                AgentMessage::System {
                    content: "[COMPACTED CONTEXT] secret needle".to_string(),
                },
                AgentMessage::User {
                    content: "working on a project".to_string(),
                },
            ],
        ))
        .expect("save");
    for query in ["needle", "working on the", "", "..."] {
        assert!(store.find_sessions(query, 80).expect("search").is_empty());
    }
    assert!(
        store
            .find_sessions_excluding("project", 80, None, 0)
            .expect("search")
            .is_empty()
    );
}

#[test]
fn new_session_ids_are_guids() {
    let temp = tempfile::tempdir().expect("temp dir");
    let store = SessionStore::with_root(temp.path().join(".agent"));

    let first = store.new_session_id();
    let second = store.new_session_id();

    uuid::Uuid::parse_str(&first).expect("first session id is a guid");
    uuid::Uuid::parse_str(&second).expect("second session id is a guid");
    assert_ne!(first, second);
}

#[test]
fn prompt_metadata_includes_subagent_response_costs() {
    let messages = vec![AgentMessage::Tool(ToolResult {
        tool_call_id: "call_spawn".to_string(),
        name: "spawn".to_string(),
        status: ToolStatus::Success,
        content: "subagent complete".to_string(),
        elapsed_ms: Some(7),
        subagent_usages: vec![agent_rs::agent::SubagentUsage {
            usage: Usage {
                input_tokens: 100,
                output_tokens: 12,
                raw: Some(json!({"total_cost": 1.2345})),
            },
            model: "openai:gpt-5.2".to_string(),
        }],
        context_edit: None,
        images: Vec::new(),
    })];

    let line = format_cost_and_context_line(&messages, "mock", false);

    assert!(line.contains("Cost: $1.2345"));
}

#[test]
fn prompt_metadata_uses_each_response_model_for_mixed_model_costs() {
    let assistant = |model: &str, input_tokens| {
        AgentMessage::Assistant(AssistantMessage {
            content: String::new(),
            tool_calls: Vec::new(),
            usage: Some(Usage {
                input_tokens,
                output_tokens: 0,
                raw: None,
            }),
            model: Some(model.to_string()),
            metadata: Default::default(),
        })
    };
    let messages = vec![
        assistant("openai:gpt-5.6-sol", 50),
        assistant("openai:gpt-5.6-terra", 25),
    ];

    let costs = agent_rs::providers::total_session_cost_usd_with(
        &messages,
        "openai:gpt-5.6-terra",
        |usage, model| match model {
            "openai:gpt-5.6-sol" => usage.input_tokens as f64,
            "openai:gpt-5.6-terra" => usage.input_tokens as f64 / 2.0,
            _ => 0.0,
        },
    );

    assert_eq!(costs, 62.5);
}

#[test]
fn prompt_metadata_reports_cached_input_tokens() {
    let messages = vec![AgentMessage::Assistant(AssistantMessage {
        content: String::new(),
        tool_calls: Vec::new(),
        usage: Some(Usage {
            input_tokens: 2_000,
            output_tokens: 20,
            raw: Some(json!({"input_tokens_details":{"cached_tokens":1024}})),
        }),
        model: None,
        metadata: Default::default(),
    })];
    let line = format_cost_and_context_line(&messages, "mock", false);
    let used = agent_rs::agent::count_tokens(&messages, "mock");
    assert!(
        line.contains(&format!(
            "Context {}% (1,024 C/{used} I/16,384 T)",
            (16_384usize.saturating_sub(used) * 100) / 16_384
        )),
        "{line}"
    );
    assert!(!line.contains("Cached input:"), "{line}");
}

#[test]
fn prompt_metadata_recomputes_cost_and_context_from_session_messages() {
    let messages = vec![AgentMessage::Assistant(AssistantMessage {
        content: String::new(),
        tool_calls: Vec::new(),
        usage: Some(Usage {
            input_tokens: 100,
            output_tokens: 12,
            raw: Some(json!({"total_cost": 1.2345})),
        }),
        model: None,
        metadata: Default::default(),
    })];

    let line = format_cost_and_context_line(&messages, "openai:gpt-5.2", true);

    assert!(line.contains("Cost: $1.2345"));
    assert!(line.contains("/400,000 T)"));
    assert!(line.contains("Model: openai:gpt-5.2   git:allowed"));
}

#[test]
fn prompt_metadata_does_not_exhaust_gpt_6_context_at_33k_tokens() {
    let messages = vec![AgentMessage::User {
        content: "word ".repeat(33_000),
    }];
    let line = format_cost_and_context_line(&messages, "openai:gpt-6-sol", false);

    assert!(!line.contains("Context 0%"), "{line}");
    assert!(line.contains("/1,050,000 T)"), "{line}");
}

#[test]
fn cached_model_context_uses_input_and_output_limits() {
    let temp = tempfile::tempdir().expect("temp dir");
    let root = temp.path().join(".agent");
    let path = pricing_cache_path(&root);
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    std::fs::write(
        &path,
        r#"{"gpt-6-sol":{"max_input_tokens":922000,"max_output_tokens":128000,"max_tokens":128000,"aliases":["gpt-6-sol-latest"]},"unknown":{"input_cost_per_token":0.01}}"#,
    )
    .unwrap();
    assert_eq!(
        context_window_from_cache_at(&root, "openai:gpt-6-sol"),
        Some(1_050_000)
    );
    assert_eq!(
        context_window_from_cache_at(&root, "gpt-6-sol-latest"),
        Some(1_050_000)
    );
    assert_eq!(context_window_from_cache_at(&root, "unknown"), None);
}

#[test]
fn prompt_metadata_omits_git_indicator_when_writes_are_disallowed() {
    let line = format_cost_and_context_line(&[], "mock", false);

    let used = agent_rs::agent::count_tokens(&[], "mock");
    assert!(
        line.contains(&format!(
            "Context {}% (0 C/{used} I/16,384 T)",
            (16_384usize.saturating_sub(used) * 100) / 16_384
        )),
        "{line}"
    );
    assert!(!line.contains("git:allowed"));
}

#[test]
fn prompt_metadata_does_not_render_negative_zero_cost() {
    let line = format_cost_and_context_line(&[], "mock", false);

    assert!(line.contains("Cost: $0.0000"));
    assert!(!line.contains("Cost: $-0.0000"));
}

#[test]
fn session_store_rejects_path_like_ids_and_mismatched_embedded_ids() {
    let temp = tempfile::tempdir().expect("temp dir");
    let store = SessionStore::with_root(temp.path().join(".agent"));
    let bad = Session::new("../../outside".to_string(), Vec::new());
    assert!(store.save(&bad).is_err());
    store.ensure_dirs().expect("dirs");
    std::fs::write(
        store
            .sessions_dir()
            .join("550e8400-e29b-41d4-a716-446655440000.json"),
        serde_json::to_string(&Session::new("../../outside".to_string(), Vec::new())).unwrap(),
    )
    .unwrap();
    assert!(
        store
            .load(Some("550e8400-e29b-41d4-a716-446655440000"))
            .is_err()
    );
    assert!(store.load(Some("../safe")).is_err());
}
