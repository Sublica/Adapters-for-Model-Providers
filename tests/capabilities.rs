//! T2.6: native capability matrices, untrimmed parameter passthrough,
//! extensible metadata slots and normalized stream interruption.
//!
//! These tests are cross-vendor on purpose: one assertion shape drives
//! OpenAI Chat/Responses, Anthropic, Gemini, Bedrock, Cohere and Ollama so
//! a regression in any adapter cannot hide behind a provider-specific
//! fixture.

mod common;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use a4mp::*;
use common::{MockTransport, Response, body_json, collect};
use serde_json::{Value, json};

fn bind(
    provider: &str,
    protocol: Protocol,
    vars: &BTreeMap<&'static str, &'static str>,
) -> (Arc<dyn Adapter>, MockTransport) {
    let transport = MockTransport::new();
    let client = Client::new(
        Catalog::default(),
        Arc::new(transport.clone()),
        Arc::new(NoCredentials),
    );
    let adapter = client
        .bind_provider_with(provider, Some(protocol), None, AuthKind::None, vars)
        .unwrap();
    (adapter, transport)
}

fn no_vars() -> BTreeMap<&'static str, &'static str> {
    BTreeMap::new()
}

fn local_vars(endpoint: &'static str) -> BTreeMap<&'static str, &'static str> {
    BTreeMap::from([("endpoint", endpoint)])
}

fn at<'a>(value: &'a Value, path: &str) -> &'a Value {
    path.split('.').fold(value, |node, key| &node[key])
}

fn leak(text: String) -> &'static str {
    Box::leak(text.into_boxed_str())
}

/// One provider's native parameters and the wire paths that must carry
/// them unchanged. Parameter names use the matrix's dotted convention.
struct NativeCase {
    provider: &'static str,
    protocol: Protocol,
    vars: fn() -> BTreeMap<&'static str, &'static str>,
    /// (matrix parameter name, request-extension key, value, wire path)
    native: Vec<(&'static str, &'static str, Value, &'static str)>,
}

fn native_cases() -> Vec<NativeCase> {
    vec![
        NativeCase {
            provider: "openai",
            protocol: Protocol::OpenAiChatCompletions,
            vars: no_vars,
            native: vec![
                (
                    "reasoning_effort",
                    "reasoning_effort",
                    json!("high"),
                    "reasoning_effort",
                ),
                ("seed", "seed", json!(7), "seed"),
                (
                    "response_format",
                    "response_format",
                    json!({"type": "json_object"}),
                    "response_format",
                ),
            ],
        },
        NativeCase {
            provider: "openai",
            protocol: Protocol::OpenAiResponses,
            vars: no_vars,
            native: vec![
                (
                    "reasoning",
                    "reasoning",
                    json!({"effort": "high", "summary": "auto"}),
                    "reasoning",
                ),
                (
                    "include",
                    "include",
                    json!(["reasoning.encrypted_content"]),
                    "include",
                ),
                ("truncation", "truncation", json!("auto"), "truncation"),
            ],
        },
        NativeCase {
            provider: "anthropic",
            protocol: Protocol::AnthropicMessages,
            vars: no_vars,
            native: vec![
                (
                    "thinking",
                    "thinking",
                    json!({"type": "enabled", "budget_tokens": 2048}),
                    "thinking",
                ),
                ("top_k", "top_k", json!(40), "top_k"),
                (
                    "metadata",
                    "metadata",
                    json!({"user_id": "route-7"}),
                    "metadata",
                ),
            ],
        },
        NativeCase {
            provider: "google",
            protocol: Protocol::GeminiGenerateContent,
            vars: no_vars,
            native: vec![
                (
                    "generationConfig",
                    "generationConfig",
                    json!({
                        "topK": 32,
                        "thinkingConfig": {"thinkingBudget": 512},
                        "candidateCount": 2,
                    }),
                    "generationConfig",
                ),
                (
                    "generationConfig.topK",
                    "generationConfig",
                    json!(32),
                    "generationConfig.topK",
                ),
                (
                    "safetySettings",
                    "safetySettings",
                    json!([{"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"}]),
                    "safetySettings",
                ),
            ],
        },
        NativeCase {
            provider: "bedrock",
            protocol: Protocol::BedrockConverse,
            vars: no_vars,
            native: vec![
                (
                    "inferenceConfig",
                    "inferenceConfig",
                    json!({"topK": 12}),
                    "inferenceConfig",
                ),
                (
                    "inferenceConfig.topK",
                    "inferenceConfig",
                    json!(12),
                    "inferenceConfig.topK",
                ),
                (
                    "additionalModelRequestFields",
                    "additionalModelRequestFields",
                    json!({"thinking": {"type": "enabled", "budget_tokens": 1024}}),
                    "additionalModelRequestFields",
                ),
            ],
        },
        NativeCase {
            provider: "cohere",
            protocol: Protocol::Other("cohere".into()),
            vars: no_vars,
            native: vec![
                ("seed", "seed", json!(11), "seed"),
                (
                    "documents",
                    "documents",
                    json!([{"title": "doc", "snippet": "body"}]),
                    "documents",
                ),
                (
                    "citation_options",
                    "citation_options",
                    json!({"mode": "accurate"}),
                    "citation_options",
                ),
            ],
        },
        NativeCase {
            provider: "ollama",
            protocol: Protocol::Other("ollama".into()),
            vars: || local_vars("http://127.0.0.1:11434"),
            native: vec![
                ("think", "think", json!(true), "think"),
                ("keep_alive", "keep_alive", json!("10m"), "keep_alive"),
                (
                    "options",
                    "options",
                    json!({"top_k": 64, "seed": 3}),
                    "options",
                ),
                ("options.top_k", "options", json!(64), "options.top_k"),
            ],
        },
    ]
}

#[test]
fn capability_matrix_exposes_each_protocols_native_surface() {
    for case in native_cases() {
        let (adapter, _) = bind(case.provider, case.protocol.clone(), &(case.vars)());
        let matrix = adapter.capabilities();

        assert_eq!(
            matrix.protocol, case.protocol,
            "{} matrix protocol",
            case.provider
        );
        assert!(
            matrix.supports_operation(OperationKind::Chat),
            "{} supports chat",
            case.provider
        );
        assert!(
            !matrix.input_modalities.is_empty() && !matrix.output_modalities.is_empty(),
            "{} declares modalities",
            case.provider
        );

        for (parameter, _, _, _) in &case.native {
            assert!(
                matrix.accepts_parameter(parameter),
                "{} matrix must declare native parameter {parameter:?}: {:?}",
                case.provider,
                matrix.parameters.keys().collect::<Vec<_>>()
            );
        }
    }

    // Protocol-family-authentic details are declared, not trimmed to a
    // smallest common denominator.
    let (openai, _) = bind("openai", Protocol::OpenAiChatCompletions, &no_vars());
    let m = openai.capabilities();
    assert_eq!(m.tool_calls.format, ToolCallFormat::OpenAiFunctionCall);
    assert!(m.thinking.streaming_deltas && m.thinking.opaque_state);
    assert!(m.cache.usage_reporting);
    assert!(m.input_modalities.contains(&Modality::Image));

    let (anthropic, _) = bind("anthropic", Protocol::AnthropicMessages, &no_vars());
    let m = anthropic.capabilities();
    assert_eq!(m.tool_calls.format, ToolCallFormat::AnthropicToolUse);
    assert!(m.cache.request_breakpoints && m.cache.ttl_control);
    assert_eq!(m.thinking.control_parameter.as_deref(), Some("thinking"));

    let (gemini, _) = bind("google", Protocol::GeminiGenerateContent, &no_vars());
    let m = gemini.capabilities();
    assert!(m.input_modalities.contains(&Modality::Video));
    assert!(m.output_modalities.contains(&Modality::Image));
    assert_eq!(m.tool_calls.format, ToolCallFormat::GeminiFunctionCall);
    assert!(!m.tool_calls.streaming_arguments);

    let (ollama, _) = bind(
        "ollama",
        Protocol::Other("ollama".into()),
        &local_vars("http://127.0.0.1:11434"),
    );
    let m = ollama.capabilities();
    assert!(m.input_modalities.contains(&Modality::Image));
    assert_eq!(m.thinking.control_parameter.as_deref(), Some("think"));

    // The Cohere chat encoder rejects media and has no typed top-k:
    // the matrix must not advertise either.
    let (cohere, _) = bind("cohere", Protocol::Other("cohere".into()), &no_vars());
    let m = cohere.capabilities();
    assert!(!m.input_modalities.contains(&Modality::Image));
    assert_eq!(m.parameter("k"), Some(ParameterSurface::Extension));
}

#[test]
fn asynchronous_operations_are_advertised_on_the_job_surface() {
    // Gemini video has no synchronous entry point: `video()` returns
    // Unsupported and Veo runs as a long-running job through
    // `submit_job`/`job_state`. The family belongs on the job surface
    // only, so a gateway selects the runnable entry point instead of
    // calling a synchronous method that refuses.
    let (gemini, _) = bind("google", Protocol::GeminiGenerateContent, &no_vars());
    let m = gemini.capabilities();
    assert!(!m.supports_operation(OperationKind::Video));
    assert!(m.supports_job_operation(OperationKind::Video));
    assert!(!m.supports_operation(OperationKind::Batch));
    assert!(!m.supports_job_operation(OperationKind::Batch));

    // OpenAI's batch surface runs chat and embed through `submit_job`:
    // both families keep their synchronous entry point and are
    // advertised on the job surface too — distinct lists name distinct
    // entry points.
    for protocol in [Protocol::OpenAiChatCompletions, Protocol::OpenAiResponses] {
        let (openai, _) = bind("openai", protocol, &no_vars());
        let m = openai.capabilities();
        assert!(m.supports_operation(OperationKind::Chat));
        assert!(m.supports_job_operation(OperationKind::Chat));
        assert!(m.supports_job_operation(OperationKind::Embed));
        assert!(!m.supports_job_operation(OperationKind::Image));
    }
}

#[test]
fn embedding_input_modalities_are_operation_specific() {
    // The embeddings encoders reject media inputs: an adapter-wide
    // modality set that includes them is the chat shape, not the
    // encoder's. The per-operation lookup must report text only.
    for (provider, protocol, vars) in [
        ("openai", Protocol::OpenAiChatCompletions, no_vars()),
        ("openai", Protocol::OpenAiResponses, no_vars()),
        (
            "ollama",
            Protocol::Other("ollama".into()),
            local_vars("http://127.0.0.1:11434"),
        ),
    ] {
        let (adapter, _) = bind(provider, protocol.clone(), &vars);
        let m = adapter.capabilities();
        assert_eq!(
            m.input_modalities_for(OperationKind::Embed),
            &BTreeSet::from([Modality::Text]),
            "{provider} embed accepts text only"
        );
        assert!(
            m.input_modalities_for(OperationKind::Chat)
                .contains(&Modality::Image),
            "{provider} chat still accepts images"
        );
    }

    // Cohere's embedding surface does accept images — the positive
    // control that the lookup is really per-operation.
    let (cohere, _) = bind("cohere", Protocol::Other("cohere".into()), &no_vars());
    assert_eq!(
        cohere
            .capabilities()
            .input_modalities_for(OperationKind::Embed),
        &BTreeSet::from([Modality::Text, Modality::Image])
    );
}

#[tokio::test]
async fn native_parameters_reach_every_vendor_wire_untrimmed() {
    for case in native_cases() {
        let (adapter, transport) = bind(case.provider, case.protocol.clone(), &(case.vars)());
        let mut req = ChatRequest {
            model: "native-model".into(),
            ..Default::default()
        };
        for (_, key, value, _) in &case.native {
            req.extensions
                .entry((*key).to_owned())
                .or_insert_with(|| value.clone());
        }

        // The mock transport records the request before failing it; the
        // response shape is irrelevant to parameter passthrough.
        let _ = adapter.chat(req, &RequestControl::default()).await;
        let recorded = transport.recorded();
        assert_eq!(
            recorded.len(),
            1,
            "{} dispatched one request",
            case.provider
        );
        let body = body_json(&recorded[0]);

        for (parameter, key, value, wire_path) in &case.native {
            assert_eq!(
                at(&body, wire_path),
                value,
                "{} parameter {parameter:?} (extension {key:?}) was trimmed on the wire: {body}",
                case.provider
            );
        }
    }
}

#[test]
fn metadata_extension_slots_survive_a_gateway_round_trip() {
    let (adapter, _) = bind("openai", Protocol::OpenAiChatCompletions, &no_vars());
    let matrix = adapter
        .capabilities()
        .with_label(LATENCY_LABEL, "low")
        .with_label(COST_LABEL, "premium")
        .with_extension("regionLabel", json!({"primary": "us-east-1"}));

    assert_eq!(matrix.latency_label(), Some("low"));
    assert_eq!(matrix.cost_label(), Some("premium"));
    assert_eq!(
        matrix.extension("regionLabel"),
        Some(&json!({"primary": "us-east-1"}))
    );

    let encoded = serde_json::to_value(&matrix).unwrap();
    assert_eq!(encoded["extensions"][LATENCY_LABEL], json!("low"));
    assert_eq!(encoded["extensions"][COST_LABEL], json!("premium"));
    assert_eq!(
        encoded["extensions"]["regionLabel"]["primary"],
        json!("us-east-1")
    );

    let decoded: CapabilityMatrix = serde_json::from_value(encoded).unwrap();
    assert_eq!(decoded, matrix);
    assert_eq!(decoded.latency_label(), Some("low"));
    assert_eq!(decoded.cost_label(), Some("premium"));

    // ModelInfo is the same open contract: unknown provider fields flatten
    // into the object and survive decode.
    let mut info = ModelInfo {
        id: "provider/model-1".into(),
        owned_by: Some("provider".into()),
        ..Default::default()
    };
    info.set_extension("contextWindow", json!(1_000_000));
    info.set_extension(LATENCY_LABEL, json!("low"));
    info.set_extension("deployment", json!({"revision": "r7"}));

    let encoded = serde_json::to_value(&info).unwrap();
    assert_eq!(encoded["id"], json!("provider/model-1"));
    assert_eq!(encoded["ownedBy"], json!("provider"));
    assert_eq!(encoded["contextWindow"], json!(1_000_000));
    assert_eq!(encoded["latencyLabel"], json!("low"));
    assert_eq!(encoded["deployment"]["revision"], json!("r7"));

    let decoded: ModelInfo = serde_json::from_value(encoded).unwrap();
    assert_eq!(decoded.extension("contextWindow"), Some(&json!(1_000_000)));
    assert_eq!(
        decoded.extension("deployment"),
        Some(&json!({"revision": "r7"}))
    );
    assert_eq!(decoded.owned_by.as_deref(), Some("provider"));
}

#[test]
fn model_info_extensions_cannot_shadow_canonical_fields() {
    let mut info = ModelInfo {
        id: "provider/model-1".into(),
        owned_by: Some("provider".into()),
        ..Default::default()
    };
    // Reserved keys are refused by `set_extension`.
    info.set_extension("id", json!("spoofed"));
    info.set_extension("ownedBy", json!("spoofed"));
    info.set_extension("contextWindow", json!(1_000_000));
    assert_eq!(info.id, "provider/model-1");
    assert_eq!(info.owned_by.as_deref(), Some("provider"));
    assert!(info.extension("id").is_none());
    assert!(info.extension("ownedBy").is_none());

    // An extension map arriving from provider code may still carry a
    // colliding key; serialization drops it rather than emitting a
    // duplicate field that would shadow the canonical value.
    info.extensions.insert("id".into(), json!("spoofed"));
    info.extensions.insert("ownedBy".into(), json!("spoofed"));
    let text = serde_json::to_string(&info).unwrap();
    assert_eq!(text.matches("\"id\"").count(), 1, "{text}");
    assert_eq!(text.matches("\"ownedBy\"").count(), 1, "{text}");
    let decoded: ModelInfo = serde_json::from_str(&text).unwrap();
    assert_eq!(decoded.id, "provider/model-1");
    assert_eq!(decoded.owned_by.as_deref(), Some("provider"));
    assert_eq!(decoded.extension("contextWindow"), Some(&json!(1_000_000)));
}

/// One adapter over a scripted chunk list.
async fn stream_from_chunks(
    provider: &'static str,
    protocol: Protocol,
    vars: BTreeMap<&'static str, &'static str>,
    chunks: Vec<String>,
) -> Result<Vec<StreamEvent>, Error> {
    let transport = MockTransport::new();
    transport.push(Response::Sse(chunks.into_iter().map(leak).collect()));
    let client = Client::new(
        Catalog::default(),
        Arc::new(transport),
        Arc::new(NoCredentials),
    );
    let adapter = client
        .bind_provider_with(provider, Some(protocol), None, AuthKind::None, &vars)
        .unwrap();
    collect(
        adapter
            .chat_stream(
                ChatRequest {
                    model: "native-model".into(),
                    ..Default::default()
                },
                &RequestControl::default(),
            )
            .await
            .unwrap(),
    )
    .await
}

/// One scripted stream case: provider, protocol, endpoint vars and the
/// byte chunks the transport delivers before closing.
type StreamCase = (
    &'static str,
    Protocol,
    BTreeMap<&'static str, &'static str>,
    Vec<String>,
);

#[tokio::test]
async fn abrupt_end_of_stream_is_one_canonical_interruption_per_vendor() {
    let cases: Vec<StreamCase> = vec![
        (
            "openai",
            Protocol::OpenAiChatCompletions,
            no_vars(),
            vec![
                "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":null}]}\n\n".into(),
            ],
        ),
        (
            "openai",
            Protocol::OpenAiResponses,
            no_vars(),
            vec![
                "event: response.output_item.added\ndata: {\"output_index\":0,\"item\":{\"type\":\"message\",\"id\":\"msg_1\"}}\n\n".into(),
                "event: response.output_text.delta\ndata: {\"output_index\":0,\"delta\":\"hi\"}\n\n".into(),
            ],
        ),
        (
            "anthropic",
            Protocol::AnthropicMessages,
            no_vars(),
            vec![
                "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"usage\":{\"input_tokens\":1}}}\n\n".into(),
                "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n".into(),
                "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"hi\"}}\n\n".into(),
            ],
        ),
        (
            "google",
            Protocol::GeminiGenerateContent,
            no_vars(),
            vec![
                "data: {\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"hi\"}]}}]}\n\n".into(),
            ],
        ),
        (
            "cohere",
            Protocol::Other("cohere".into()),
            no_vars(),
            vec![
                "data: {\"id\":\"r1\",\"type\":\"message-start\"}\n\n".into(),
                "data: {\"id\":\"r1\",\"type\":\"content-start\",\"index\":0,\"delta\":{\"message\":{\"content\":{\"type\":\"text\",\"text\":\"\"}}}}\n\n".into(),
                "data: {\"id\":\"r1\",\"type\":\"content-delta\",\"index\":0,\"delta\":{\"message\":{\"content\":{\"text\":\"hi\"}}}}\n\n".into(),
            ],
        ),
        (
            "ollama",
            Protocol::Other("ollama".into()),
            local_vars("http://127.0.0.1:11434"),
            vec![
                "{\"model\":\"qwen3\",\"message\":{\"role\":\"assistant\",\"content\":\"hi\"},\"done\":false}\n".into(),
            ],
        ),
    ];

    for (provider, protocol, vars, chunks) in cases {
        let events = stream_from_chunks(provider, protocol, vars, chunks)
            .await
            .unwrap();
        assert!(events.len() >= 2, "{provider} delivered partial output");
        assert!(
            matches!(
                events.last(),
                Some(StreamEvent::Interrupted {
                    cause: InterruptCause::UnexpectedEof,
                    incomplete_tool_calls: false,
                })
            ),
            "{provider}: {events:?}"
        );
        assert_eq!(
            events.iter().filter(|e| e.is_terminal()).count(),
            1,
            "{provider} has exactly one terminal event: {events:?}"
        );
    }
}

#[tokio::test]
async fn truncated_tool_calls_are_reported_incomplete() {
    // OpenAI Chat: arguments are cut mid-JSON.
    let openai = vec![
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"function\":{\"name\":\"lookup\",\"arguments\":\"{\\\"city\\\":\"}}]},\"finish_reason\":null}]}\n\n".into(),
    ];
    let events = stream_from_chunks("openai", Protocol::OpenAiChatCompletions, no_vars(), openai)
        .await
        .unwrap();
    assert!(events.iter().any(|e| matches!(
        e,
        StreamEvent::ToolCallDelta { index: 0, arguments } if arguments == "{\"city\":"
    )));
    assert!(matches!(
        events.last(),
        Some(StreamEvent::Interrupted {
            cause: InterruptCause::UnexpectedEof,
            incomplete_tool_calls: true,
        })
    ));

    // Anthropic: `tool_use` input_json_delta cut mid-JSON.
    let anthropic = vec![
        "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\"}}\n\n".into(),
        "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"tool_use\",\"id\":\"toolu_1\",\"name\":\"lookup\",\"input\":{}}}\n\n".into(),
        "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\"{\\\"city\\\":\"}}\n\n".into(),
    ];
    let events = stream_from_chunks(
        "anthropic",
        Protocol::AnthropicMessages,
        no_vars(),
        anthropic,
    )
    .await
    .unwrap();
    assert!(matches!(
        events.last(),
        Some(StreamEvent::Interrupted {
            cause: InterruptCause::UnexpectedEof,
            incomplete_tool_calls: true,
        })
    ));
}

#[tokio::test]
async fn a_completed_stream_still_ends_finished_not_interrupted() {
    let chunks = vec![
        "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":null}]}\n\n".into(),
        "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n".into(),
        "data: [DONE]\n\n".into(),
    ];
    let events = stream_from_chunks("openai", Protocol::OpenAiChatCompletions, no_vars(), chunks)
        .await
        .unwrap();
    assert!(matches!(
        events.last(),
        Some(StreamEvent::Finished {
            stop: Some(StopReason::Complete)
        })
    ));
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, StreamEvent::Interrupted { .. }))
    );
}

#[tokio::test]
async fn in_band_rate_limits_are_retry_metadata_across_vendors() {
    let cases: Vec<StreamCase> = vec![
        (
            "openai",
            Protocol::OpenAiChatCompletions,
            no_vars(),
            vec![
                "data: {\"error\":{\"message\":\"rate limit exceeded\",\"type\":\"rate_limit_error\"}}\n\n".into(),
            ],
        ),
        (
            "anthropic",
            Protocol::AnthropicMessages,
            no_vars(),
            vec![
                "event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"rate_limit_error\",\"message\":\"rate limit exceeded\"}}\n\n".into(),
            ],
        ),
        (
            "google",
            Protocol::GeminiGenerateContent,
            no_vars(),
            vec![
                "data: {\"error\":{\"code\":429,\"message\":\"rate limit exceeded\",\"status\":\"RESOURCE_EXHAUSTED\"}}\n\n".into(),
            ],
        ),
        (
            "cohere",
            Protocol::Other("cohere".into()),
            no_vars(),
            vec![
                "data: {\"error\":{\"type\":\"rate_limit_error\",\"message\":\"rate limit exceeded\"}}\n\n".into(),
            ],
        ),
        (
            "ollama",
            Protocol::Other("ollama".into()),
            local_vars("http://127.0.0.1:11434"),
            vec!["{\"error\":\"rate limit exceeded, retry later\"}\n".into()],
        ),
    ];

    for (provider, protocol, vars, chunks) in cases {
        let error = stream_from_chunks(provider, protocol, vars, chunks)
            .await
            .unwrap_err();

        assert_eq!(
            error.failure_class(),
            Some(FailureClass::RateLimited),
            "{provider}: {error:?}"
        );
        assert_eq!(
            error.retry_safety(),
            RetrySafety::Unsafe,
            "{provider} accepted the stream before the error"
        );
        assert!(
            error.retry_metadata().is_some(),
            "{provider} exposes gateway retry metadata"
        );
        assert_eq!(
            error.interrupt_cause(),
            Some(InterruptCause::ProviderError),
            "{provider} normalizes the error as a stream interruption"
        );
    }
}
