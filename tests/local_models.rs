//! Local-model endpoint parity: Ollama's native `/api/chat` NDJSON and the
//! OpenAI-compatible `/v1/chat/completions` surface exposed by local
//! runtimes (Ollama, LM Studio, oMLX, …).
//!
//! These tests drive the profile-bound adapters through the same scripted
//! transport as the cloud suites, so a local endpoint is checked against
//! the same canonical `StreamEvent` and `Error` semantics: reasoning
//! deltas, usage accounting, terminal-event ordering and the streaming
//! capability negotiation (`stream_options.include_usage`).

mod common;

use std::collections::BTreeMap;

use a4mp::*;
use common::{MockTransport, Response, body_json, collect};
use serde_json::json;

/// A `Client` over local endpoints: no credential material is resolved.
fn local_client(transport: MockTransport) -> Client {
    Client::new(
        Catalog::default(),
        std::sync::Arc::new(transport),
        std::sync::Arc::new(NoCredentials),
    )
}

fn endpoint_vars(endpoint: &'static str) -> BTreeMap<&'static str, &'static str> {
    BTreeMap::from([("endpoint", endpoint)])
}

fn assert_usage_precedes_terminal(events: &[StreamEvent]) {
    let usage = events
        .iter()
        .position(|e| matches!(e, StreamEvent::Usage(_)))
        .expect("stream reports usage");
    let finished = events
        .iter()
        .position(|e| matches!(e, StreamEvent::Finished { .. }))
        .expect("stream reports a terminal event");
    assert!(usage < finished, "usage must precede Finished: {events:?}");
    assert_eq!(
        finished,
        events.len() - 1,
        "Finished must be the terminal event: {events:?}"
    );
}

#[tokio::test]
async fn local_openai_compatible_stream_keeps_reasoning_usage_negotiation() {
    // The OpenAI streaming shape a local OpenAI-compatible server emits
    // when `stream_options.include_usage` is requested: finish_reason in
    // one chunk, usage in a later empty-choices chunk.
    const SSE: &str = concat!(
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n",
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"local \"},\"finish_reason\":null}]}\n\n",
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"thinking\"},\"finish_reason\":null}]}\n\n",
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"pong\"},\"finish_reason\":null}]}\n\n",
        "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
        "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":12,\"completion_tokens\":4,\"total_tokens\":16,\"prompt_tokens_details\":{\"cached_tokens\":3},\"completion_tokens_details\":{\"reasoning_tokens\":2}}}\n\n",
        "data: [DONE]\n\n"
    );
    let transport = MockTransport::new();
    transport.push(Response::Sse(vec![SSE]));
    let client = local_client(transport.clone());
    let adapter = client
        .bind_provider_with(
            "ollama",
            Some(Protocol::OpenAiChatCompletions),
            None,
            AuthKind::None,
            &endpoint_vars("http://127.0.0.1:11434"),
        )
        .unwrap();
    assert_eq!(adapter.target().base_url.path(), "/v1");

    let mut req = ChatRequest {
        model: "qwen3".into(),
        ..Default::default()
    };
    // `think` is the native reasoning switch; it must reach the wire
    // untouched while the adapter negotiates usage itself.
    req.extensions.insert("think".into(), json!(true));
    let events = collect(
        adapter
            .chat_stream(req, &RequestControl::default())
            .await
            .unwrap(),
    )
    .await
    .unwrap();

    let recorded = &transport.recorded()[0];
    assert_eq!(recorded.url.path(), "/v1/chat/completions");
    let body = body_json(recorded);
    assert_eq!(body["stream"], true);
    assert_eq!(body["stream_options"]["include_usage"], true);
    assert_eq!(body["think"], true);

    let reasoning: String = events
        .iter()
        .filter_map(|e| match e {
            StreamEvent::ReasoningDelta { text, .. } => Some(text.as_str()),
            _ => None,
        })
        .collect();
    let text: String = events
        .iter()
        .filter_map(|e| match e {
            StreamEvent::TextDelta { text, .. } => Some(text.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(reasoning, "local thinking");
    assert_eq!(text, "pong");

    let usage = events
        .iter()
        .find_map(|e| match e {
            StreamEvent::Usage(u) => Some(u),
            _ => None,
        })
        .expect("usage event");
    assert_eq!(usage.input_tokens, Some(12));
    assert_eq!(usage.output_tokens, Some(4));
    assert_eq!(
        usage.extensions["prompt_tokens_details"],
        json!({"cached_tokens": 3})
    );
    assert_eq!(
        usage.extensions["completion_tokens_details"],
        json!({"reasoning_tokens": 2})
    );

    assert_usage_precedes_terminal(&events);
    assert!(matches!(
        events.last(),
        Some(StreamEvent::Finished {
            stop: Some(StopReason::Complete)
        })
    ));
}

#[tokio::test]
async fn local_openai_compatible_caller_controls_usage_negotiation() {
    // A caller that knows its local server rejects `stream_options` can
    // opt out; the adapter's default must not override the explicit
    // extension. No usage chunk then arrives.
    const SSE: &str = concat!(
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},\"finish_reason\":null}]}\n\n",
        "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
        "data: [DONE]\n\n"
    );
    let transport = MockTransport::new();
    transport.push(Response::Sse(vec![SSE]));
    let client = local_client(transport.clone());
    let adapter = client
        .bind_provider_with(
            "lmstudio",
            Some(Protocol::OpenAiChatCompletions),
            None,
            AuthKind::None,
            &endpoint_vars("http://127.0.0.1:1234"),
        )
        .unwrap();

    let mut req = ChatRequest {
        model: "local-model".into(),
        ..Default::default()
    };
    req.extensions
        .insert("stream_options".into(), json!({"include_usage": false}));
    let events = collect(
        adapter
            .chat_stream(req, &RequestControl::default())
            .await
            .unwrap(),
    )
    .await
    .unwrap();

    let body = body_json(&transport.recorded()[0]);
    assert_eq!(body["stream_options"]["include_usage"], false);
    assert!(
        !events.iter().any(|e| matches!(e, StreamEvent::Usage(_))),
        "no usage was negotiated: {events:?}"
    );
    assert!(matches!(
        events.last(),
        Some(StreamEvent::Finished {
            stop: Some(StopReason::Complete)
        })
    ));
}

#[tokio::test]
async fn native_ollama_stream_matches_canonical_reasoning_and_usage() {
    const BODY: &str = concat!(
        "{\"model\":\"qwen3\",\"created_at\":\"t0\",\"message\":{\"role\":\"assistant\",\"thinking\":\"think \"},\"done\":false}\n",
        "{\"model\":\"qwen3\",\"created_at\":\"t1\",\"message\":{\"role\":\"assistant\",\"content\":\"pong\"},\"done\":false}\n",
        "{\"model\":\"qwen3\",\"created_at\":\"t2\",\"message\":{\"role\":\"assistant\",\"content\":\"\"},\"done\":true,\"done_reason\":\"stop\",\"prompt_eval_count\":9,\"eval_count\":3,\"total_duration\":42}\n",
    );
    let transport = MockTransport::new();
    transport.push(Response::Sse(vec![BODY]));
    let client = local_client(transport.clone());
    let adapter = client
        .bind_provider_with(
            "ollama",
            Some(Protocol::Other("ollama".into())),
            None,
            AuthKind::None,
            &endpoint_vars("http://127.0.0.1:11434"),
        )
        .unwrap();
    assert_eq!(adapter.target().base_url.path(), "/");

    let events = collect(
        adapter
            .chat_stream(
                ChatRequest {
                    model: "qwen3".into(),
                    ..Default::default()
                },
                &RequestControl::default(),
            )
            .await
            .unwrap(),
    )
    .await
    .unwrap();

    let recorded = &transport.recorded()[0];
    assert_eq!(recorded.url.path(), "/api/chat");
    assert_eq!(body_json(recorded)["stream"], true);

    assert!(events.iter().any(|e| matches!(
        e,
        StreamEvent::PartStarted {
            kind: PartKind::Reasoning,
            ..
        }
    )));
    assert!(events.iter().any(|e| matches!(
        e,
        StreamEvent::ReasoningDelta { text, .. } if text == "think "
    )));
    let usage = events
        .iter()
        .find_map(|e| match e {
            StreamEvent::Usage(u) => Some(u),
            _ => None,
        })
        .expect("usage event");
    assert_eq!(usage.input_tokens, Some(9));
    assert_eq!(usage.output_tokens, Some(3));
    assert_eq!(usage.extensions["total_duration"], 42);
    assert_usage_precedes_terminal(&events);
}

#[tokio::test]
async fn native_ollama_mid_stream_error_is_unsafe_to_replay() {
    const BODY: &str = concat!(
        "{\"model\":\"qwen3\",\"message\":{\"role\":\"assistant\",\"content\":\"partial\"},\"done\":false}\n",
        "{\"error\":\"model runner crashed\"}\n",
    );
    let transport = MockTransport::new();
    transport.push(Response::Sse(vec![BODY]));
    let client = local_client(transport);
    let adapter = client
        .bind_provider_with(
            "ollama",
            Some(Protocol::Other("ollama".into())),
            None,
            AuthKind::None,
            &endpoint_vars("http://127.0.0.1:11434"),
        )
        .unwrap();

    let err = collect(
        adapter
            .chat_stream(
                ChatRequest {
                    model: "qwen3".into(),
                    ..Default::default()
                },
                &RequestControl::default(),
            )
            .await
            .unwrap(),
    )
    .await
    .expect_err("mid-stream error must surface");
    match err {
        Error::Provider {
            status,
            message,
            retry,
            ..
        } => {
            assert_eq!(status, None);
            assert!(message.contains("model runner crashed"), "{message}");
            // Generation already started: replaying would rebill it.
            assert_eq!(retry, RetrySafety::Unsafe);
        }
        other => panic!("expected provider error, got {other:?}"),
    }
}

#[tokio::test]
async fn local_stream_without_finish_reason_reports_eof_interruption() {
    // Some local servers close the body after the last content chunk
    // instead of sending `finish_reason` or `[DONE]`. The adapter must
    // close delivered text parts and terminate with an explicit
    // interruption, not pretend the answer completed.
    const SSE: &str = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"tail\"}}]}\n\n";
    let transport = MockTransport::new();
    transport.push(Response::Sse(vec![SSE]));
    let client = local_client(transport);
    let adapter = client
        .bind_provider_with(
            "mlx-serve",
            Some(Protocol::OpenAiChatCompletions),
            None,
            AuthKind::None,
            &endpoint_vars("http://127.0.0.1:8080"),
        )
        .unwrap();

    let events = collect(
        adapter
            .chat_stream(ChatRequest::default(), &RequestControl::default())
            .await
            .unwrap(),
    )
    .await
    .unwrap();

    assert!(
        events
            .iter()
            .any(|e| matches!(e, StreamEvent::PartFinished { index: 0 }))
    );
    assert!(matches!(
        events.last(),
        Some(StreamEvent::Interrupted {
            cause: InterruptCause::UnexpectedEof,
            incomplete_tool_calls: false,
        })
    ));
}

#[tokio::test]
async fn local_profile_rejects_unimplemented_family_before_dispatch() {
    let transport = MockTransport::new();
    let client = local_client(transport.clone());
    let adapter = client
        .bind_provider_with(
            "lmstudio",
            Some(Protocol::OpenAiChatCompletions),
            None,
            AuthKind::None,
            &endpoint_vars("http://127.0.0.1:1234"),
        )
        .unwrap();

    let err = adapter
        .rerank(
            RerankRequest {
                model: "local-model".into(),
                query: "q".into(),
                documents: vec!["d".into()],
                top_n: None,
                extensions: Default::default(),
            },
            &RequestControl::default(),
        )
        .await
        .expect_err("rerank has no local chat surface");
    assert!(matches!(err, Error::Unsupported(_)), "{err:?}");
    assert!(transport.recorded().is_empty());
}
