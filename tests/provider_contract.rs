use agent_rs::agent::{
    AgentLoop, AgentLoopConfig, AgentMessage, AssistantMessage, CancellationToken, ProviderEvent,
    ToolCall,
};
use agent_rs::providers::{
    OpenAiCompatibleProvider, Provider, ProviderConfig, ProviderError, ProviderFlavor,
};
use agent_rs::tools::ToolRegistry;
use async_trait::async_trait;
use serde_json::json;
use wiremock::matchers::{method, path};
use wiremock::{Mock, MockServer, ResponseTemplate};

#[tokio::test]
async fn chat_provider_parses_tool_calls() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "run_shell_command",
                                    "arguments": "{\"cmd\":\"echo hi\",\"timeout\":30}"
                                }
                            }
                        ]
                    }
                }
            ],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 4
            }
        })))
        .mount(&server)
        .await;

    let provider = OpenAiCompatibleProvider::new(ProviderConfig {
        provider: "ollama".to_string(),
        model: "test-model".to_string(),
        base_url: server.uri(),
        api_key: "test-key".to_string(),
        flavor: ProviderFlavor::OpenAiChat,
    });

    let response = provider
        .complete(
            &[AgentMessage::User {
                content: "run echo hi".to_string(),
            }],
            ToolRegistry::new().definitions(),
        )
        .await
        .expect("provider response");

    assert_eq!(response.tool_calls.len(), 1);
    assert_eq!(response.tool_calls[0].name, "run_shell_command");
    assert_eq!(response.tool_calls[0].arguments["cmd"], "echo hi");
    assert_eq!(response.usage.expect("usage").input_tokens, 10);
}

#[tokio::test]
async fn chat_provider_streams_events() {
    let server = MockServer::start().await;
    let body = sse_body(vec![
        json!({
            "id": "chatcmpl_1",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "test-model",
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": "hel"}
                }
            ]
        }),
        json!({
            "id": "chatcmpl_1",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "test-model",
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": "lo"}
                }
            ]
        }),
        json!({
            "id": "chatcmpl_1",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "test-model",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": "call_1",
                                "type": "function",
                                "function": {
                                    "name": "run_shell_command",
                                    "arguments": "{\"cmd\""
                                }
                            }
                        ]
                    }
                }
            ]
        }),
        json!({
            "id": "chatcmpl_1",
            "object": "chat.completion.chunk",
            "created": 0,
            "model": "test-model",
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "function": {
                                    "arguments": ":\"echo hi\",\"timeout\":30}"
                                }
                            }
                        ]
                    }
                }
            ],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 5
            }
        }),
    ]);
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(body),
        )
        .mount(&server)
        .await;

    let provider = OpenAiCompatibleProvider::new(ProviderConfig {
        provider: "ollama".to_string(),
        model: "test-model".to_string(),
        base_url: server.uri(),
        api_key: "test-key".to_string(),
        flavor: ProviderFlavor::OpenAiChat,
    });

    let events = provider
        .events(
            &[AgentMessage::User {
                content: "run echo hi".to_string(),
            }],
            ToolRegistry::new().definitions(),
        )
        .await
        .expect("provider events");

    assert!(matches!(
        &events[0],
        ProviderEvent::TextDelta { text } if text == "hel"
    ));
    let final_message = events
        .iter()
        .find_map(|event| match event {
            ProviderEvent::FinalMessage { message } => Some(message),
            _ => None,
        })
        .expect("final message");
    assert_eq!(final_message.content, "hello");
    assert_eq!(final_message.tool_calls[0].name, "run_shell_command");
    assert_eq!(final_message.tool_calls[0].arguments["cmd"], "echo hi");
    assert_eq!(
        final_message.usage.as_ref().expect("usage").output_tokens,
        5
    );
}

#[tokio::test]
async fn chat_provider_does_not_send_responses_text_verbosity_for_ollama() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": "ok"
                    }
                }
            ],
            "usage": {
                "prompt_tokens": 1,
                "completion_tokens": 1
            }
        })))
        .mount(&server)
        .await;

    let provider = OpenAiCompatibleProvider::new(ProviderConfig {
        provider: "ollama".to_string(),
        model: "test-model".to_string(),
        base_url: server.uri(),
        api_key: "test-key".to_string(),
        flavor: ProviderFlavor::OpenAiChat,
    });

    let response = provider
        .complete(
            &[AgentMessage::User {
                content: "be brief".to_string(),
            }],
            ToolRegistry::new().definitions(),
        )
        .await
        .expect("provider response");

    assert_eq!(response.content, "ok");
    let requests = server.received_requests().await.expect("requests");
    let body: serde_json::Value = serde_json::from_slice(&requests[0].body).expect("json body");
    assert!(body.get("text").is_none());
}

#[tokio::test]
async fn responses_provider_requests_low_text_verbosity() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/responses"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "output_text": "ok",
            "usage": {
                "input_tokens": 1,
                "output_tokens": 1
            }
        })))
        .mount(&server)
        .await;

    let provider = OpenAiCompatibleProvider::new(ProviderConfig {
        provider: "openai".to_string(),
        model: "gpt-test".to_string(),
        base_url: server.uri(),
        api_key: "test-key".to_string(),
        flavor: ProviderFlavor::OpenAiResponses,
    });

    provider
        .complete(
            &[AgentMessage::User {
                content: "be brief".to_string(),
            }],
            ToolRegistry::new().definitions(),
        )
        .await
        .expect("provider response");

    let requests = server.received_requests().await.expect("requests");
    let body: serde_json::Value = serde_json::from_slice(&requests[0].body).expect("json body");
    assert_eq!(body["text"]["verbosity"], "low");
}

#[tokio::test]
async fn responses_provider_parses_final_text_and_tool_calls() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/responses"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "output": [
                {
                    "type": "message",
                    "content": [
                        {
                            "type": "output_text",
                            "text": "hello"
                        }
                    ]
                },
                {
                    "type": "function_call",
                    "call_id": "call_2",
                    "name": "read_file",
                    "arguments": "{\"path\":\"./README.md\"}"
                }
            ],
            "usage": {
                "input_tokens": 7,
                "output_tokens": 3
            }
        })))
        .mount(&server)
        .await;

    let provider = OpenAiCompatibleProvider::new(ProviderConfig {
        provider: "openai".to_string(),
        model: "gpt-test".to_string(),
        base_url: server.uri(),
        api_key: "test-key".to_string(),
        flavor: ProviderFlavor::OpenAiResponses,
    });

    let response = provider
        .complete(
            &[AgentMessage::User {
                content: "read".to_string(),
            }],
            ToolRegistry::new().definitions(),
        )
        .await
        .expect("provider response");

    assert_eq!(response.content, "hello");
    assert_eq!(response.tool_calls.len(), 1);
    assert_eq!(response.tool_calls[0].name, "read_file");
    assert_eq!(response.tool_calls[0].arguments["path"], "./README.md");
    assert_eq!(response.usage.expect("usage").output_tokens, 3);
}

#[tokio::test]
async fn responses_provider_streams_events() {
    let server = MockServer::start().await;
    let body = sse_body(vec![
        json!({
            "type": "response.output_text.delta",
            "delta": "hi"
        }),
        json!({
            "type": "response.completed",
            "response": {
                "output": [
                    {
                        "type": "message",
                        "content": [
                            {
                                "type": "output_text",
                                "text": "hi"
                            }
                        ]
                    },
                    {
                        "type": "function_call",
                        "call_id": "call_2",
                        "name": "read_file",
                        "arguments": "{\"path\":\"./README.md\"}"
                    }
                ],
                "usage": {
                    "input_tokens": 7,
                    "output_tokens": 3
                }
            }
        }),
    ]);
    Mock::given(method("POST"))
        .and(path("/responses"))
        .respond_with(
            ResponseTemplate::new(200)
                .insert_header("content-type", "text/event-stream")
                .set_body_string(body),
        )
        .mount(&server)
        .await;

    let provider = OpenAiCompatibleProvider::new(ProviderConfig {
        provider: "openai".to_string(),
        model: "gpt-test".to_string(),
        base_url: server.uri(),
        api_key: "test-key".to_string(),
        flavor: ProviderFlavor::OpenAiResponses,
    });

    let events = provider
        .events(
            &[AgentMessage::User {
                content: "read".to_string(),
            }],
            ToolRegistry::new().definitions(),
        )
        .await
        .expect("provider events");

    assert!(matches!(
        &events[0],
        ProviderEvent::TextDelta { text } if text == "hi"
    ));
    let final_message = events
        .iter()
        .find_map(|event| match event {
            ProviderEvent::FinalMessage { message } => Some(message),
            _ => None,
        })
        .expect("final message");
    assert_eq!(final_message.content, "hi");
    assert_eq!(final_message.tool_calls[0].name, "read_file");
    assert_eq!(final_message.tool_calls[0].arguments["path"], "./README.md");
    assert_eq!(final_message.usage.as_ref().expect("usage").input_tokens, 7);
}

fn sse_body(chunks: Vec<serde_json::Value>) -> String {
    let mut body = String::new();
    for chunk in chunks {
        body.push_str("data: ");
        body.push_str(&chunk.to_string());
        body.push_str("\n\n");
    }
    body.push_str("data: [DONE]\n\n");
    body
}

#[tokio::test]
async fn agent_loop_observes_text_deltas_before_the_final_message() {
    #[derive(Clone, Debug)]
    struct StreamingProvider;

    #[async_trait]
    impl Provider for StreamingProvider {
        async fn complete(
            &self,
            _messages: &[AgentMessage],
            _tools: &[agent_rs::tools::ToolDefinition],
        ) -> Result<AssistantMessage, ProviderError> {
            unreachable!("the loop must use stream_events")
        }

        async fn stream_events(
            &self,
            _messages: &[AgentMessage],
            _tools: &[agent_rs::tools::ToolDefinition],
            on_event: &mut (dyn FnMut(ProviderEvent) + Send),
        ) -> Result<(), ProviderError> {
            on_event(ProviderEvent::TextDelta {
                text: "hel".to_string(),
            });
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
            on_event(ProviderEvent::TextDelta {
                text: "lo".to_string(),
            });
            on_event(ProviderEvent::FinalMessage {
                message: AssistantMessage {
                    content: "hello".to_string(),
                    tool_calls: Vec::new(),
                    usage: None,
                    model: None,
                    metadata: Default::default(),
                },
            });
            Ok(())
        }
    }

    let loop_runner = AgentLoop::new(
        StreamingProvider,
        ToolRegistry::new(),
        AgentLoopConfig {
            max_turns: 1,
            model: "mock".to_string(),
        },
    );
    let mut observed_events = Vec::new();
    let mut observed_messages = Vec::new();
    let result = loop_runner
        .run_turn_cancellable_with_event_observer(
            &[AgentMessage::User {
                content: "stream".to_string(),
            }],
            &CancellationToken::new(),
            |event| observed_events.push(event.clone()),
            |message| observed_messages.push(message.clone()),
            |_| {},
        )
        .await
        .expect("turn succeeds");

    assert!(matches!(&observed_events[0], ProviderEvent::TextDelta { text } if text == "hel"));
    assert!(matches!(&observed_events[1], ProviderEvent::TextDelta { text } if text == "lo"));
    assert!(matches!(
        observed_events[2],
        ProviderEvent::FinalMessage { .. }
    ));
    assert_eq!(result.final_text, "hello");
    assert_eq!(result.new_messages, observed_messages);
}

#[tokio::test]
async fn steering_note_submitted_while_streaming_reaches_next_request() {
    use std::sync::{Arc, Mutex};
    let (sender, receiver) = std::sync::mpsc::channel();
    #[derive(Clone)]
    struct SteeringProvider {
        sender: std::sync::mpsc::Sender<String>,
        requests: Arc<Mutex<Vec<Vec<AgentMessage>>>>,
    }
    #[async_trait]
    impl Provider for SteeringProvider {
        async fn complete(
            &self,
            messages: &[AgentMessage],
            _tools: &[agent_rs::tools::ToolDefinition],
        ) -> Result<AssistantMessage, ProviderError> {
            let request_number = {
                let mut requests = self.requests.lock().unwrap();
                requests.push(messages.to_vec());
                requests.len()
            };
            if request_number == 1 {
                self.sender.send("please adjust".into()).unwrap();
            }
            Ok(AssistantMessage {
                content: format!("response {request_number}"),
                tool_calls: vec![],
                usage: None,
                model: None,
                metadata: Default::default(),
            })
        }
    }
    let requests = Arc::new(Mutex::new(Vec::new()));
    let runner = AgentLoop::new(
        SteeringProvider {
            sender,
            requests: requests.clone(),
        },
        ToolRegistry::new(),
        AgentLoopConfig {
            max_turns: 3,
            model: "mock".into(),
        },
    );
    let mut observed = Vec::new();
    let result = runner
        .run_turn_cancellable_with_steering(
            &[AgentMessage::User {
                content: "start".into(),
            }],
            &CancellationToken::new(),
            &receiver,
            |_| {},
            |message| observed.push(message.clone()),
            |_| {},
        )
        .await
        .unwrap();
    assert_eq!(result.new_messages, observed);
    assert_eq!(result.final_text, "response 2");
    assert_eq!(result.new_messages.len(), 3);
    assert_eq!(
        result.new_messages[1],
        AgentMessage::User {
            content: "please adjust".into()
        }
    );
    assert_eq!(
        requests.lock().unwrap()[1].last(),
        Some(&result.new_messages[1])
    );
}

#[tokio::test]
async fn steering_notes_arriving_during_tools_keep_provider_history_valid() {
    // Notes sent before the request must be included even when the prior response had no tools.
    let (sender, receiver) = std::sync::mpsc::channel();
    sender.send("one".to_string()).unwrap();
    sender.send("two".to_string()).unwrap();
    let runner = AgentLoop::new(
        agent_rs::providers::MockProvider::default(),
        ToolRegistry::new(),
        AgentLoopConfig {
            max_turns: 3,
            model: "mock".into(),
        },
    );
    let result = runner
        .run_turn_cancellable_with_steering(
            &[AgentMessage::User {
                content: "hello".into(),
            }],
            &CancellationToken::new(),
            &receiver,
            |_| {},
            |_| {},
            |_| {},
        )
        .await
        .unwrap();
    assert_eq!(
        result.new_messages[..2],
        [
            AgentMessage::User {
                content: "one".into()
            },
            AgentMessage::User {
                content: "two".into()
            },
        ]
    );
}

#[tokio::test]
async fn agent_loop_records_model_on_assistant_responses() {
    #[derive(Clone, Debug)]
    struct FinalProvider;

    #[async_trait]
    impl Provider for FinalProvider {
        async fn complete(
            &self,
            _messages: &[AgentMessage],
            _tools: &[agent_rs::tools::ToolDefinition],
        ) -> Result<AssistantMessage, ProviderError> {
            Ok(AssistantMessage {
                content: "done".to_string(),
                tool_calls: Vec::new(),
                usage: None,
                model: None,
                metadata: Default::default(),
            })
        }
    }

    let loop_runner = AgentLoop::new(
        FinalProvider,
        ToolRegistry::new(),
        AgentLoopConfig {
            max_turns: 1,
            model: "openai:gpt-5.6-sol".to_string(),
        },
    );
    let result = loop_runner
        .run_turn(&[AgentMessage::User {
            content: "finish".to_string(),
        }])
        .await
        .expect("turn succeeds");

    let AgentMessage::Assistant(assistant) = &result.new_messages[0] else {
        panic!("expected assistant message");
    };
    assert_eq!(assistant.model.as_deref(), Some("openai:gpt-5.6-sol"));
}

#[tokio::test]
async fn agent_loop_sends_full_history_without_silent_trimming() {
    #[derive(Clone, Debug)]
    struct InspectingProvider;

    #[async_trait]
    impl Provider for InspectingProvider {
        async fn complete(
            &self,
            messages: &[AgentMessage],
            _tools: &[agent_rs::tools::ToolDefinition],
        ) -> Result<AssistantMessage, ProviderError> {
            assert!(messages.iter().any(|message| {
                matches!(message, AgentMessage::User { content } if content == "original ask")
            }));
            assert!(messages.iter().any(|message| {
                matches!(message, AgentMessage::User { content } if content == "latest ask")
            }));
            Ok(AssistantMessage {
                content: "done".to_string(),
                tool_calls: Vec::new(),
                usage: None,
                model: None,
                metadata: Default::default(),
            })
        }
    }

    let loop_runner = AgentLoop::new(
        InspectingProvider,
        ToolRegistry::new(),
        AgentLoopConfig {
            max_turns: 1,
            model: "mock".to_string(),
        },
    );
    let result = loop_runner
        .run_turn(&[
            AgentMessage::User {
                content: "original ask".to_string(),
            },
            AgentMessage::Assistant(AssistantMessage {
                content: "large response ".repeat(10_000),
                tool_calls: Vec::new(),
                usage: None,
                model: None,
                metadata: Default::default(),
            }),
            AgentMessage::User {
                content: "latest ask".to_string(),
            },
        ])
        .await
        .expect("turn succeeds with full history");

    assert_eq!(result.final_text, "done");
}

#[tokio::test]
async fn agent_loop_returns_context_limit_error_without_retrying() {
    #[derive(Clone, Debug)]
    struct FullContextProvider {
        attempts: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    }

    #[async_trait]
    impl Provider for FullContextProvider {
        async fn complete(
            &self,
            _messages: &[AgentMessage],
            _tools: &[agent_rs::tools::ToolDefinition],
        ) -> Result<AssistantMessage, ProviderError> {
            self.attempts
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Err(ProviderError::request(
                "maximum context length exceeded".to_string(),
            ))
        }
    }

    let attempts = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let loop_runner = AgentLoop::new(
        FullContextProvider {
            attempts: attempts.clone(),
        },
        ToolRegistry::new(),
        AgentLoopConfig {
            max_turns: 2,
            model: "mock".to_string(),
        },
    );
    let err = loop_runner
        .run_turn(&[AgentMessage::User {
            content: "continue".to_string(),
        }])
        .await
        .expect_err("context overflow should be returned to the CLI");

    assert!(matches!(err, ProviderError::ContextLengthExceeded(_)));
    assert_eq!(attempts.load(std::sync::atomic::Ordering::SeqCst), 1);
}

#[tokio::test]
async fn agent_loop_bounces_non_context_provider_request_error_back_to_agent() {
    #[derive(Clone, Debug)]
    struct RecoveringProvider {
        attempts: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    }

    #[async_trait]
    impl Provider for RecoveringProvider {
        async fn complete(
            &self,
            messages: &[AgentMessage],
            _tools: &[agent_rs::tools::ToolDefinition],
        ) -> Result<AssistantMessage, ProviderError> {
            let attempt = self
                .attempts
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if attempt == 0 {
                return Err(ProviderError::Request(
                    "400 malformed tool history".to_string(),
                ));
            }
            assert!(messages.iter().any(|message| {
                matches!(message, AgentMessage::System { content } if content.contains("400 malformed tool history"))
            }));
            Ok(AssistantMessage {
                content: "recovered".to_string(),
                tool_calls: Vec::new(),
                usage: None,
                model: None,
                metadata: Default::default(),
            })
        }
    }

    let loop_runner = AgentLoop::new(
        RecoveringProvider {
            attempts: Default::default(),
        },
        ToolRegistry::new(),
        AgentLoopConfig {
            max_turns: 2,
            model: "mock".to_string(),
        },
    );
    let mut observed = Vec::new();
    let result = loop_runner
        .run_turn_cancellable_with_observer(
            &[AgentMessage::User {
                content: "continue".to_string(),
            }],
            &CancellationToken::new(),
            |message| observed.push(message.clone()),
            |_| {},
        )
        .await
        .expect("turn recovers");

    assert_eq!(result.final_text, "recovered");
    assert!(matches!(observed[0], AgentMessage::System { .. }));
    assert_eq!(result.new_messages, observed);
}

#[tokio::test]
async fn agent_loop_retries_transport_failure_without_modifying_history_or_turn_budget() {
    #[derive(Clone)]
    struct FlakyProvider(std::sync::Arc<std::sync::atomic::AtomicUsize>);

    #[async_trait]
    impl Provider for FlakyProvider {
        async fn complete(
            &self,
            messages: &[AgentMessage],
            _tools: &[agent_rs::tools::ToolDefinition],
        ) -> Result<AssistantMessage, ProviderError> {
            assert_eq!(messages.len(), 1, "retry must use unchanged history");
            let attempt = self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if attempt < 2 {
                return Err(ProviderError::Request(
                    "http error: error sending request for url (https://example.com)".into(),
                ));
            }
            Ok(AssistantMessage {
                content: "connected".into(),
                tool_calls: Vec::new(),
                usage: None,
                model: None,
                metadata: Default::default(),
            })
        }
    }

    let attempts = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let runner = AgentLoop::new(
        FlakyProvider(attempts.clone()),
        ToolRegistry::new(),
        AgentLoopConfig {
            max_turns: 1,
            model: "mock".into(),
        },
    );
    let result = runner
        .run_turn(&[AgentMessage::User {
            content: "continue".into(),
        }])
        .await
        .expect("transport should recover on third attempt");
    assert_eq!(result.final_text, "connected");
    assert_eq!(result.new_messages.len(), 1);
    assert_eq!(attempts.load(std::sync::atomic::Ordering::SeqCst), 3);
}

#[tokio::test]
async fn agent_loop_stops_after_three_transport_attempts() {
    #[derive(Clone)]
    struct OfflineProvider(std::sync::Arc<std::sync::atomic::AtomicUsize>);

    #[async_trait]
    impl Provider for OfflineProvider {
        async fn complete(
            &self,
            messages: &[AgentMessage],
            _tools: &[agent_rs::tools::ToolDefinition],
        ) -> Result<AssistantMessage, ProviderError> {
            assert_eq!(messages.len(), 1, "retry must not add a recovery message");
            self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Err(ProviderError::Request(
                "http error: error sending request for url (https://example.com)".into(),
            ))
        }
    }

    let attempts = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let runner = AgentLoop::new(
        OfflineProvider(attempts.clone()),
        ToolRegistry::new(),
        AgentLoopConfig::default(),
    );
    let error = runner
        .run_turn(&[AgentMessage::User {
            content: "continue".into(),
        }])
        .await
        .expect_err("offline provider should surface the original error");
    assert!(
        matches!(error, ProviderError::Request(message) if message.contains("error sending request for url"))
    );
    assert_eq!(attempts.load(std::sync::atomic::Ordering::SeqCst), 3);
}

#[tokio::test]
async fn providers_report_empty_sse_stream_as_incomplete() {
    for flavor in [ProviderFlavor::OpenAiChat, ProviderFlavor::OpenAiResponses] {
        let server = MockServer::start().await;
        let endpoint = if flavor == ProviderFlavor::OpenAiChat {
            "/chat/completions"
        } else {
            "/responses"
        };
        Mock::given(method("POST"))
            .and(path(endpoint))
            .respond_with(
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(""),
            )
            .mount(&server)
            .await;
        let provider = OpenAiCompatibleProvider::new(ProviderConfig {
            provider: "test".into(),
            model: "test-model".into(),
            base_url: server.uri(),
            api_key: "test-key".into(),
            flavor,
        });
        let error = provider
            .events(
                &[AgentMessage::User {
                    content: "hi".into(),
                }],
                &[],
            )
            .await
            .expect_err("empty stream must not count as a final message");
        assert!(
            matches!(error, ProviderError::InvalidResponse(message) if message == "provider did not produce a final message")
        );
    }
}

#[tokio::test]
async fn agent_loop_retries_incomplete_empty_stream_without_using_tool_turns() {
    #[derive(Clone)]
    struct IncompleteProvider(std::sync::Arc<std::sync::atomic::AtomicUsize>);

    #[async_trait]
    impl Provider for IncompleteProvider {
        async fn complete(
            &self,
            _messages: &[AgentMessage],
            _tools: &[agent_rs::tools::ToolDefinition],
        ) -> Result<AssistantMessage, ProviderError> {
            unreachable!("must stream")
        }

        async fn stream_events(
            &self,
            messages: &[AgentMessage],
            _tools: &[agent_rs::tools::ToolDefinition],
            on_event: &mut (dyn FnMut(ProviderEvent) + Send),
        ) -> Result<(), ProviderError> {
            assert_eq!(messages.len(), 1, "retry must keep history unchanged");
            let attempt = self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if attempt == 2 {
                on_event(ProviderEvent::FinalMessage {
                    message: AssistantMessage {
                        content: "recovered".into(),
                        tool_calls: Vec::new(),
                        usage: None,
                        model: None,
                        metadata: Default::default(),
                    },
                });
            }
            Ok(())
        }
    }

    let attempts = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let runner = AgentLoop::new(
        IncompleteProvider(attempts.clone()),
        ToolRegistry::new(),
        AgentLoopConfig {
            max_turns: 1,
            model: "mock".into(),
        },
    );
    let result = runner
        .run_turn(&[AgentMessage::User {
            content: "continue".into(),
        }])
        .await
        .expect("third silent attempt completes");
    assert_eq!(result.final_text, "recovered");
    assert_eq!(result.new_messages.len(), 1);
    assert_eq!(attempts.load(std::sync::atomic::Ordering::SeqCst), 3);
}

#[tokio::test]
async fn agent_loop_stops_after_three_incomplete_empty_streams() {
    #[derive(Clone)]
    struct EmptyProvider(std::sync::Arc<std::sync::atomic::AtomicUsize>);

    #[async_trait]
    impl Provider for EmptyProvider {
        async fn complete(
            &self,
            _messages: &[AgentMessage],
            _tools: &[agent_rs::tools::ToolDefinition],
        ) -> Result<AssistantMessage, ProviderError> {
            self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Err(ProviderError::InvalidResponse(
                "provider did not produce a final message".into(),
            ))
        }
    }

    let attempts = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let runner = AgentLoop::new(
        EmptyProvider(attempts.clone()),
        ToolRegistry::new(),
        AgentLoopConfig::default(),
    );
    let error = runner
        .run_turn(&[AgentMessage::User {
            content: "continue".into(),
        }])
        .await
        .expect_err("incomplete response should surface after three tries");
    assert!(
        matches!(error, ProviderError::InvalidResponse(message) if message.contains("did not produce a final message"))
    );
    assert_eq!(attempts.load(std::sync::atomic::Ordering::SeqCst), 3);
}

#[tokio::test]
async fn agent_loop_does_not_retry_incomplete_stream_after_text_was_emitted() {
    #[derive(Clone)]
    struct PartialProvider(std::sync::Arc<std::sync::atomic::AtomicUsize>);

    #[async_trait]
    impl Provider for PartialProvider {
        async fn complete(
            &self,
            _messages: &[AgentMessage],
            _tools: &[agent_rs::tools::ToolDefinition],
        ) -> Result<AssistantMessage, ProviderError> {
            unreachable!("must stream")
        }

        async fn stream_events(
            &self,
            _messages: &[AgentMessage],
            _tools: &[agent_rs::tools::ToolDefinition],
            on_event: &mut (dyn FnMut(ProviderEvent) + Send),
        ) -> Result<(), ProviderError> {
            self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            on_event(ProviderEvent::TextDelta {
                text: "partial".into(),
            });
            Ok(())
        }
    }

    let attempts = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let runner = AgentLoop::new(
        PartialProvider(attempts.clone()),
        ToolRegistry::new(),
        AgentLoopConfig::default(),
    );
    let error = runner
        .run_turn(&[AgentMessage::User {
            content: "continue".into(),
        }])
        .await
        .expect_err("partial output must not be replayed");
    assert!(matches!(error, ProviderError::InvalidResponse(_)));
    assert_eq!(attempts.load(std::sync::atomic::Ordering::SeqCst), 1);
}

#[tokio::test]
async fn agent_loop_does_not_retry_other_invalid_responses() {
    #[derive(Clone)]
    struct InvalidProvider(std::sync::Arc<std::sync::atomic::AtomicUsize>);

    #[async_trait]
    impl Provider for InvalidProvider {
        async fn complete(
            &self,
            _messages: &[AgentMessage],
            _tools: &[agent_rs::tools::ToolDefinition],
        ) -> Result<AssistantMessage, ProviderError> {
            self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Err(ProviderError::InvalidResponse("malformed tool call".into()))
        }
    }

    let attempts = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let runner = AgentLoop::new(
        InvalidProvider(attempts.clone()),
        ToolRegistry::new(),
        AgentLoopConfig::default(),
    );
    let error = runner
        .run_turn(&[AgentMessage::User {
            content: "continue".into(),
        }])
        .await
        .expect_err("malformed response must surface without retrying");
    assert!(
        matches!(error, ProviderError::InvalidResponse(message) if message == "malformed tool call")
    );
    assert_eq!(attempts.load(std::sync::atomic::Ordering::SeqCst), 1);
}

#[tokio::test]
async fn agent_loop_stops_repeated_request_errors() {
    #[derive(Clone)]
    struct RejectingProvider(std::sync::Arc<std::sync::atomic::AtomicUsize>);

    #[async_trait]
    impl Provider for RejectingProvider {
        async fn complete(
            &self,
            _messages: &[AgentMessage],
            _tools: &[agent_rs::tools::ToolDefinition],
        ) -> Result<AssistantMessage, ProviderError> {
            self.0.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Err(ProviderError::Request("400 missing tool output".into()))
        }
    }

    let attempts = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let runner = AgentLoop::new(
        RejectingProvider(attempts.clone()),
        ToolRegistry::new(),
        AgentLoopConfig::default(),
    );
    let error = runner
        .run_turn(&[AgentMessage::User {
            content: "continue".into(),
        }])
        .await
        .expect_err("persistent rejection must surface");
    assert!(
        matches!(error, ProviderError::Request(message) if message.contains("missing tool output"))
    );
    assert_eq!(attempts.load(std::sync::atomic::Ordering::SeqCst), 2);
}

#[tokio::test]
async fn provider_repairs_interrupted_tool_history_without_reexecuting_calls() {
    for flavor in [ProviderFlavor::OpenAiChat, ProviderFlavor::OpenAiResponses] {
        for streaming in [false, true] {
            let server = MockServer::start().await;
            let chat = flavor == ProviderFlavor::OpenAiChat;
            let response = if streaming {
                let event = if chat {
                    json!({"choices": [{"delta": {"content": "recovered"}}]})
                } else {
                    json!({"type": "response.completed", "response": {"output": []}})
                };
                ResponseTemplate::new(200)
                    .insert_header("content-type", "text/event-stream")
                    .set_body_string(sse_body(vec![event]))
            } else {
                ResponseTemplate::new(200).set_body_json(if chat {
                    json!({"choices": [{"message": {"content": "recovered"}}]})
                } else {
                    json!({"output": []})
                })
            };
            Mock::given(method("POST"))
                .respond_with(response)
                .expect(1)
                .mount(&server)
                .await;
            let provider = OpenAiCompatibleProvider::new(ProviderConfig {
                provider: "test".into(),
                model: "test".into(),
                base_url: server.uri(),
                api_key: "test".into(),
                flavor: flavor.clone(),
            });
            let mut messages = vec![AgentMessage::User {
                content: "old ask".into(),
            }];
            // One partially completed batch, one entirely interrupted batch, and
            // a fully completed batch. Old recovery messages must not hide gaps.
            for (batch, completed) in [(0, 1), (1, 0), (2, 2)] {
                messages.push(AgentMessage::Assistant(AssistantMessage {
                    content: String::new(),
                    tool_calls: (0..2)
                        .map(|i| ToolCall {
                            id: format!("call_{batch}_{i}"),
                            name: "run_shell_command".into(),
                            arguments: json!({"cmd": "must never execute"}),
                        })
                        .collect(),
                    usage: None,
                    model: None,
                    metadata: Default::default(),
                }));
                for i in 0..completed {
                    messages.push(AgentMessage::Tool(agent_rs::agent::ToolResult {
                        tool_call_id: format!("call_{batch}_{i}"),
                        name: "run_shell_command".into(),
                        status: agent_rs::agent::ToolStatus::Success,
                        content: "real output".into(),
                        elapsed_ms: None,
                        subagent_usages: Vec::new(),
                        context_edit: None,
                        images: Vec::new(),
                    }));
                }
                messages.push(AgentMessage::System {
                    content: "[HARNESS ERROR] old rejection".into(),
                });
                messages.push(AgentMessage::User {
                    content: "continue".into(),
                });
            }
            let original = messages.clone();
            if streaming {
                provider.events(&messages, &[]).await.expect("stream");
            } else {
                provider.complete(&messages, &[]).await.expect("complete");
            }
            assert_eq!(
                messages, original,
                "serialization must not rewrite saved history"
            );
            let requests = server.received_requests().await.unwrap();
            let body: serde_json::Value = requests[0].body_json().unwrap();
            let input = body[if chat { "messages" } else { "input" }]
                .as_array()
                .unwrap();
            let outputs: Vec<_> = input
                .iter()
                .filter(|item| {
                    if chat {
                        item["role"] == "tool"
                    } else {
                        item["type"] == "function_call_output"
                    }
                })
                .collect();
            assert_eq!(outputs.len(), 6, "every call needs exactly one output");
            for batch in 0..3 {
                for i in 0..2 {
                    let id = format!("call_{batch}_{i}");
                    let output = outputs
                        .iter()
                        .find(|o| o[if chat { "tool_call_id" } else { "call_id" }] == id)
                        .unwrap();
                    let text = output[if chat { "content" } else { "output" }]
                        .as_str()
                        .unwrap();
                    if batch == 2 || (batch == 0 && i == 0) {
                        assert_eq!(text, "real output");
                    } else {
                        assert!(
                            text.contains("interrupted") && text.contains("unknown"),
                            "{text}"
                        );
                    }
                }
            }
            // All tool results must precede the next system/user message.
            for (index, item) in input.iter().enumerate() {
                if chat && item.get("tool_calls").is_some() {
                    assert_eq!(input[index + 1]["role"], "tool");
                    assert_eq!(input[index + 2]["role"], "tool");
                }
            }
        }
    }
}

#[tokio::test]
async fn agent_loop_default_allows_more_than_legacy_turn_limit() {
    #[derive(Clone, Debug)]
    struct ManyToolCallsProvider {
        requests: std::sync::Arc<std::sync::atomic::AtomicUsize>,
    }

    #[async_trait]
    impl Provider for ManyToolCallsProvider {
        async fn complete(
            &self,
            _messages: &[AgentMessage],
            _tools: &[agent_rs::tools::ToolDefinition],
        ) -> Result<AssistantMessage, ProviderError> {
            let request = self
                .requests
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            if request < 200 {
                return Ok(AssistantMessage {
                    content: String::new(),
                    tool_calls: vec![ToolCall {
                        id: format!("call_{request}"),
                        name: "communicate".to_string(),
                        arguments: json!({
                            "intent": "continue the long-running task",
                            "message": "working"
                        }),
                    }],
                    usage: None,
                    model: None,
                    metadata: Default::default(),
                });
            }

            Ok(AssistantMessage {
                content: "completed after a long run".to_string(),
                tool_calls: Vec::new(),
                usage: None,
                model: None,
                metadata: Default::default(),
            })
        }
    }

    let loop_runner = AgentLoop::new(
        ManyToolCallsProvider {
            requests: Default::default(),
        },
        ToolRegistry::new(),
        AgentLoopConfig::default(),
    );

    let result = loop_runner
        .run_turn(&[AgentMessage::User {
            content: "keep working".to_string(),
        }])
        .await
        .expect("default limit should not cut off a run after 200 tool turns");

    assert_eq!(result.final_text, "completed after a long run");
}

#[tokio::test]
async fn agent_loop_errors_on_max_turn_exhaustion() {
    #[derive(Clone, Debug)]
    struct LoopingProvider;

    #[async_trait]
    impl Provider for LoopingProvider {
        async fn complete(
            &self,
            _messages: &[AgentMessage],
            _tools: &[agent_rs::tools::ToolDefinition],
        ) -> Result<AssistantMessage, ProviderError> {
            Ok(AssistantMessage {
                content: String::new(),
                tool_calls: vec![ToolCall {
                    id: "call_1".to_string(),
                    name: "communicate".to_string(),
                    arguments: json!({"intent": "keep user updated", "message": "still working"}),
                }],
                usage: None,
                model: None,
                metadata: Default::default(),
            })
        }
    }

    let loop_runner = AgentLoop::new(
        LoopingProvider,
        ToolRegistry::new(),
        AgentLoopConfig {
            max_turns: 1,
            model: "mock".to_string(),
        },
    );

    let err = loop_runner
        .run_turn(&[AgentMessage::User {
            content: "loop forever".to_string(),
        }])
        .await
        .expect_err("max-turn exhaustion should fail");

    assert!(matches!(err, ProviderError::MaxTurnsExceeded(1)));
}

#[tokio::test]
async fn agent_loop_respects_pre_cancelled_token() {
    let token = CancellationToken::new();
    token.cancel();
    let loop_runner = AgentLoop::new(
        agent_rs::providers::MockProvider::default(),
        ToolRegistry::new(),
        AgentLoopConfig {
            max_turns: 1,
            model: "mock".to_string(),
        },
    );

    let err = loop_runner
        .run_turn_cancellable(
            &[AgentMessage::User {
                content: "run echo hi".to_string(),
            }],
            &token,
        )
        .await
        .expect_err("cancelled turn should fail");

    assert!(matches!(err, ProviderError::Cancelled));
}

#[tokio::test]
async fn agent_loop_aborts_in_flight_shell_tool_when_token_is_cancelled() {
    #[derive(Clone, Debug)]
    struct ShellToolProvider;

    #[async_trait]
    impl Provider for ShellToolProvider {
        async fn complete(
            &self,
            messages: &[AgentMessage],
            _tools: &[agent_rs::tools::ToolDefinition],
        ) -> Result<AssistantMessage, ProviderError> {
            let has_tool_result = messages
                .iter()
                .any(|message| matches!(message, AgentMessage::Tool(_)));
            Ok(AssistantMessage {
                content: if has_tool_result {
                    "too late".to_string()
                } else {
                    String::new()
                },
                tool_calls: if has_tool_result {
                    Vec::new()
                } else {
                    vec![ToolCall {
                        id: "call_sleep".to_string(),
                        name: "run_shell_command".to_string(),
                        arguments: json!({
                            "intent": "simulate a long running command",
                            "cmd": "/bin/sleep 60",
                            "timeout": 120,
                        }),
                    }]
                },
                usage: None,
                model: None,
                metadata: Default::default(),
            })
        }
    }

    let token = CancellationToken::new();
    let loop_runner = AgentLoop::new(
        ShellToolProvider,
        ToolRegistry::new(),
        AgentLoopConfig {
            max_turns: 2,
            model: "mock".to_string(),
        },
    );

    let messages = [AgentMessage::User {
        content: "sleep".to_string(),
    }];
    let turn = loop_runner.run_turn_cancellable(&messages, &token);
    tokio::pin!(turn);

    tokio::time::sleep(std::time::Duration::from_millis(100)).await;
    token.cancel();

    let err = tokio::time::timeout(std::time::Duration::from_secs(1), turn)
        .await
        .expect("turn should abort promptly")
        .expect_err("cancelled turn should fail");

    assert!(matches!(err, ProviderError::Cancelled));
}

#[tokio::test]
async fn agent_loop_aborts_in_flight_provider_request_when_token_is_cancelled() {
    #[derive(Clone, Debug)]
    struct SlowProvider;

    #[async_trait]
    impl Provider for SlowProvider {
        async fn complete(
            &self,
            _messages: &[AgentMessage],
            _tools: &[agent_rs::tools::ToolDefinition],
        ) -> Result<AssistantMessage, ProviderError> {
            tokio::time::sleep(std::time::Duration::from_secs(60)).await;
            Ok(AssistantMessage {
                content: "too late".to_string(),
                tool_calls: Vec::new(),
                usage: None,
                model: None,
                metadata: Default::default(),
            })
        }
    }

    let token = CancellationToken::new();
    let loop_runner = AgentLoop::new(
        SlowProvider,
        ToolRegistry::new(),
        AgentLoopConfig {
            max_turns: 1,
            model: "mock".to_string(),
        },
    );

    let messages = [AgentMessage::User {
        content: "wait".to_string(),
    }];
    let turn = loop_runner.run_turn_cancellable(&messages, &token);
    tokio::pin!(turn);

    tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    token.cancel();

    let err = tokio::time::timeout(std::time::Duration::from_secs(1), turn)
        .await
        .expect("turn should abort promptly")
        .expect_err("cancelled turn should fail");

    assert!(matches!(err, ProviderError::Cancelled));
}

#[tokio::test]
async fn chat_provider_sends_images_as_openai_compatible_content_parts() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "choices": [{"message": {"role": "assistant", "content": "a cat"}}]
        })))
        .mount(&server)
        .await;
    let provider = OpenAiCompatibleProvider::new(ProviderConfig {
        provider: "ollama".to_string(),
        model: "llava".to_string(),
        base_url: server.uri(),
        api_key: "test-key".to_string(),
        flavor: ProviderFlavor::OpenAiChat,
    });

    provider
        .complete(
            &[AgentMessage::UserWithImages {
                content: "What is this?".to_string(),
                images: vec![agent_rs::agent::ImageAttachment {
                    label: None,
                    media_type: "image/png".to_string(),
                    data: "aGVsbG8=".to_string(),
                }],
            }],
            &[],
        )
        .await
        .expect("provider response");

    let requests = server.received_requests().await.expect("requests");
    let body: serde_json::Value = serde_json::from_slice(&requests[0].body).expect("json body");
    assert_eq!(
        body["messages"][0]["content"][0],
        json!({
            "type": "text", "text": "What is this?"
        })
    );
    assert_eq!(
        body["messages"][0]["content"][1],
        json!({
            "type": "image_url",
            "image_url": {"url": "data:image/png;base64,aGVsbG8="}
        })
    );
}

#[tokio::test]
async fn chat_provider_sends_screenshot_tool_image_to_vision_model() {
    use agent_rs::agent::{ImageAttachment, ToolResult, ToolStatus};
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "choices": [{"message": {"role": "assistant", "content": "ok"}}]
        })))
        .mount(&server)
        .await;
    let provider = OpenAiCompatibleProvider::new(ProviderConfig {
        provider: "openai".into(),
        model: "gpt-test".into(),
        base_url: server.uri(),
        api_key: "test-key".into(),
        flavor: ProviderFlavor::OpenAiChat,
    });
    provider
        .complete(
            &[
                AgentMessage::Assistant(AssistantMessage {
                    content: String::new(),
                    tool_calls: vec![ToolCall {
                        id: "call_1".into(),
                        name: "browser".into(),
                        arguments: json!({"action":"screenshot"}),
                    }],
                    usage: None,
                    model: None,
                    metadata: Default::default(),
                }),
                AgentMessage::Tool(ToolResult {
                    tool_call_id: "call_1".into(),
                    name: "browser".into(),
                    status: ToolStatus::Success,
                    content: "Screenshot of https://example.org/".into(),
                    elapsed_ms: None,
                    subagent_usages: Vec::new(),
                    context_edit: None,
                    images: vec![ImageAttachment {
                        label: None,
                        media_type: "image/png".into(),
                        data: "aGVsbG8=".into(),
                    }],
                }),
            ],
            &[],
        )
        .await
        .expect("response");
    let requests = server.received_requests().await.expect("requests");
    let body: serde_json::Value = serde_json::from_slice(&requests[0].body).unwrap();
    assert_eq!(body["messages"][1]["role"], "tool");
    assert_eq!(
        body["messages"][2]["content"][1]["image_url"]["url"],
        "data:image/png;base64,aGVsbG8="
    );
}

#[tokio::test]
async fn responses_provider_sends_images_as_input_image_parts() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/responses"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"output_text": "ok"})))
        .mount(&server)
        .await;
    let provider = OpenAiCompatibleProvider::new(ProviderConfig {
        provider: "openai".to_string(),
        model: "gpt-test".to_string(),
        base_url: server.uri(),
        api_key: "test-key".to_string(),
        flavor: ProviderFlavor::OpenAiResponses,
    });

    provider
        .complete(
            &[AgentMessage::UserWithImages {
                content: "Read this".to_string(),
                images: vec![agent_rs::agent::ImageAttachment {
                    label: None,
                    media_type: "image/jpeg".to_string(),
                    data: "/9j/".to_string(),
                }],
            }],
            &[],
        )
        .await
        .expect("provider response");

    let requests = server.received_requests().await.expect("requests");
    let body: serde_json::Value = serde_json::from_slice(&requests[0].body).expect("json body");
    assert_eq!(
        body["input"][0]["content"][0],
        json!({
            "type": "input_text", "text": "Read this"
        })
    );
    assert_eq!(
        body["input"][0]["content"][1],
        json!({
            "type": "input_image", "image_url": "data:image/jpeg;base64,/9j/"
        })
    );
}

#[tokio::test]
async fn providers_send_only_model_facing_images_without_mutating_history() {
    use agent_rs::agent::{ImageAttachment, ToolResult, ToolStatus};
    let image = |data: &str| ImageAttachment {
        label: None,
        media_type: "image/png".into(),
        data: data.into(),
    };
    let mut history = vec![AgentMessage::UserWithImages {
        content: "user-image".into(),
        images: vec![image("dXNlcg==")],
    }];
    for (id, name, data) in [
        ("old-frame", "computer", "b2xk"),
        ("browser-frame", "browser", "YnJvd3Nlcg=="),
        ("new-frame", "computer", "bmV3"),
        ("no-image", "computer", ""),
        ("local-preview", "display_image", "cHJldmlldw=="),
        ("generated-preview", "gen_image", "Z2VuZXJhdGVk"),
    ] {
        history.push(AgentMessage::Assistant(AssistantMessage {
            content: String::new(),
            tool_calls: vec![ToolCall {
                id: id.into(),
                name: name.into(),
                arguments: json!({"action":"screenshot"}),
            }],
            usage: None,
            model: None,
            metadata: Default::default(),
        }));
        history.push(AgentMessage::Tool(ToolResult {
            tool_call_id: id.into(),
            name: name.into(),
            content: format!("metadata for {id}"),
            status: if data.is_empty() {
                ToolStatus::Error
            } else {
                ToolStatus::Success
            },
            elapsed_ms: None,
            subagent_usages: vec![],
            context_edit: None,
            images: if data.is_empty() {
                vec![]
            } else {
                vec![image(data)]
            },
        }));
    }
    let original = history.clone();
    for (flavor, endpoint, reply) in [
        (
            ProviderFlavor::OpenAiChat,
            "/chat/completions",
            json!({"choices":[{"message":{"content":"ok"}}]}),
        ),
        (
            ProviderFlavor::OpenAiResponses,
            "/responses",
            json!({"output_text":"ok"}),
        ),
    ] {
        let server = MockServer::start().await;
        Mock::given(method("POST"))
            .and(path(endpoint))
            .respond_with(ResponseTemplate::new(200).set_body_json(reply))
            .mount(&server)
            .await;
        let provider = OpenAiCompatibleProvider::new(ProviderConfig {
            provider: "test".into(),
            model: "test".into(),
            base_url: server.uri(),
            api_key: "test-key".into(),
            flavor,
        });
        provider.complete(&history, &[]).await.unwrap();
        let requests = server.received_requests().await.unwrap();
        let body = std::str::from_utf8(&requests[0].body).unwrap();
        for excluded in ["b2xk", "cHJldmlldw==", "Z2VuZXJhdGVk"] {
            assert!(!body.contains(&format!("base64,{excluded}")));
        }
        assert!(body.contains("metadata for local-preview"));
        assert!(body.contains("metadata for generated-preview"));
        for data in ["bmV3", "dXNlcg==", "YnJvd3Nlcg=="] {
            assert_eq!(body.matches(&format!("base64,{data}")).count(), 1);
        }
        assert!(body.contains("metadata for old-frame"));
        assert!(body.contains("metadata for no-image"));
    }
    assert_eq!(history, original);
}

#[tokio::test]
async fn responses_provider_sends_screenshot_tool_image_to_vision_model() {
    use agent_rs::agent::{ImageAttachment, ToolResult, ToolStatus};
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/responses"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({"output_text":"ok"})))
        .mount(&server)
        .await;
    let provider = OpenAiCompatibleProvider::new(ProviderConfig {
        provider: "openai".into(),
        model: "gpt-test".into(),
        base_url: server.uri(),
        api_key: "test-key".into(),
        flavor: ProviderFlavor::OpenAiResponses,
    });
    provider
        .complete(
            &[
                AgentMessage::Assistant(AssistantMessage {
                    content: String::new(),
                    tool_calls: vec![ToolCall {
                        id: "call_1".into(),
                        name: "browser".into(),
                        arguments: json!({"action":"screenshot"}),
                    }],
                    usage: None,
                    model: None,
                    metadata: Default::default(),
                }),
                AgentMessage::Tool(ToolResult {
                    tool_call_id: "call_1".into(),
                    name: "browser".into(),
                    status: ToolStatus::Success,
                    content: "Screenshot".into(),
                    elapsed_ms: None,
                    subagent_usages: Vec::new(),
                    context_edit: None,
                    images: vec![ImageAttachment {
                        label: None,
                        media_type: "image/png".into(),
                        data: "aGVsbG8=".into(),
                    }],
                }),
            ],
            &[],
        )
        .await
        .expect("response");
    let requests = server.received_requests().await.expect("requests");
    let body: serde_json::Value = serde_json::from_slice(&requests[0].body).unwrap();
    assert_eq!(body["input"][1]["type"], "function_call_output");
    assert_eq!(
        body["input"][2]["content"][1]["image_url"],
        "data:image/png;base64,aGVsbG8="
    );
}

#[tokio::test]
async fn monitor_event_is_sent_to_chat_provider_as_labeled_non_user_input() {
    use wiremock::matchers::body_partial_json;
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .and(body_partial_json(json!({"messages": [
            {"role":"user", "content":"[AUTOMATED MONITOR EVENT — not a user message]\n[Monitor triggered] ready"}
        ]})))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "choices": [{"message": {"role": "assistant", "content": "acknowledged"}}]
        })))
        .mount(&server).await;
    let provider = OpenAiCompatibleProvider::new(ProviderConfig {
        provider: "ollama".into(),
        model: "test".into(),
        base_url: server.uri(),
        api_key: "test".into(),
        flavor: ProviderFlavor::OpenAiChat,
    });
    let response = provider
        .complete(
            &[AgentMessage::Monitor {
                content: "[Monitor triggered] ready".into(),
            }],
            &[],
        )
        .await
        .unwrap();
    assert_eq!(response.content, "acknowledged");
}

#[tokio::test]
async fn trimming_batches_with_the_next_action_and_can_restore_the_saved_result() {
    use agent_rs::agent::ToolStatus;
    use agent_rs::tools::ToolDefinition;
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct TrimProvider(std::sync::Arc<AtomicUsize>);

    fn call(id: &str, name: &str, arguments: serde_json::Value) -> ToolCall {
        ToolCall {
            id: id.into(),
            name: name.into(),
            arguments,
        }
    }

    #[async_trait]
    impl Provider for TrimProvider {
        async fn complete(
            &self,
            messages: &[AgentMessage],
            tools: &[ToolDefinition],
        ) -> Result<AssistantMessage, ProviderError> {
            assert!(tools.iter().any(|tool| tool.name == "manage_tool_output"));
            let requests = self.0.fetch_add(1, Ordering::Relaxed);
            let tool_calls = match requests {
                0 => vec![call(
                    "call_0",
                    "run_shell_command",
                    json!({
                        "intent": "simulate a failing build",
                        "cmd": "printf '%2048s\\n' STALE_LOG; echo 'error: missing semicolon'; exit 1",
                        "timeout": 5,
                    }),
                )],
                1 => {
                    assert!(messages[2].content().contains("STALE_LOG"));
                    assert!(messages[2].content().contains("[Tool output #3]"));
                    vec![
                        call(
                            "trim",
                            "manage_tool_output",
                            json!({"result": 3, "action": "trim", "keep": ["error: missing semicolon", "(exit code: 1)"]}),
                        ),
                        // A provider may reuse call IDs in a later batch.
                        call(
                            "call_0",
                            "run_shell_command",
                            json!({"intent": "continue the task", "cmd": "echo next-action", "timeout": 5}),
                        ),
                    ]
                }
                2 | 3 => {
                    let AgentMessage::Tool(result) = &messages[2] else {
                        panic!("lost tool result")
                    };
                    assert_eq!(result.tool_call_id, "call_0");
                    assert_eq!(result.status, ToolStatus::Success);
                    assert!(result.content.contains("(exit code: 1)"));
                    assert!(result.content.contains("error: missing semicolon"));
                    assert!(!result.content.contains("STALE_LOG"));
                    assert!(messages[4].content().contains("Trimmed"));
                    assert!(messages[5].content().contains("next-action"));
                    if requests == 2 {
                        Vec::new()
                    } else {
                        vec![call(
                            "restore",
                            "manage_tool_output",
                            json!({"result": 3, "action": "restore"}),
                        )]
                    }
                }
                4 => {
                    assert!(messages[2].content().contains("STALE_LOG"));
                    assert!(messages.last().unwrap().content().contains("Restored"));
                    Vec::new()
                }
                _ => panic!("unexpected extra provider request"),
            };
            Ok(AssistantMessage {
                content: if tool_calls.is_empty() {
                    "Done".into()
                } else {
                    String::new()
                },
                tool_calls,
                usage: None,
                model: None,
                metadata: Default::default(),
            })
        }
    }

    let requests = std::sync::Arc::new(AtomicUsize::new(0));
    let provider = TrimProvider(requests.clone());
    let runner = AgentLoop::new(
        provider,
        ToolRegistry::new().with_context_trimming(true),
        AgentLoopConfig::default(),
    );
    let mut history = vec![AgentMessage::User {
        content: "Fix the build".into(),
    }];
    history.extend(runner.run_turn(&history).await.unwrap().new_messages);
    assert_eq!(requests.load(Ordering::Relaxed), 3);
    assert!(history[2].content().contains("STALE_LOG"));
    assert!(!history[2].content().contains("[Tool output #3]"));
    let home = tempfile::tempdir().unwrap();
    let store = agent_rs::session::SessionStore::with_root(home.path().to_path_buf());
    let session = agent_rs::session::Session::new("trim-test".into(), history);
    store.save(&session).unwrap();
    let mut history = store.load(Some("trim-test")).unwrap().messages;
    history.push(AgentMessage::User {
        content: "Check the original log".into(),
    });
    runner.run_turn(&history).await.unwrap();
    assert_eq!(requests.load(Ordering::Relaxed), 5);
}
