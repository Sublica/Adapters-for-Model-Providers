//! Golden, fixture-driven regression tests for the streaming codecs of the
//! four provider surfaces the project supports most often: OpenAI Chat
//! Completions, Anthropic Messages, Gemini generateContent and the
//! OpenAI-compatible DeepSeek adapter.
//!
//! The `.sse` files are hand-authored from the published wire contracts;
//! the `.expected.json` files are the canonical event sequence the codec
//! must produce, not a recording of whatever the codec currently emits.
//! Keeping the expectation beside the fixture makes a changed wire shape
//! show up as a reviewable diff instead of a rewritten assertion.
//!
//! Coverage: reasoning/thinking deltas and signatures, prompt-cache
//! accounting (`cached_tokens`, `cache_read_input_tokens`,
//! `prompt_cache_hit_tokens`, `cachedContentTokenCount`) and the remaining
//! provider-native usage fields carried through `Usage::extensions`.

mod common;

use std::sync::Arc;

use a4mp::protocols::anthropic_messages as am;
use a4mp::wire::*;
use a4mp::*;
use common::{MockTransport, Response, body_json, collect};
use serde_json::{Value, json};

const OPENAI_SSE: &str =
    include_str!("fixtures/codec_golden/openai_chat_reasoning_cache_usage.sse");
const OPENAI_EXPECTED: &str =
    include_str!("fixtures/codec_golden/openai_chat_reasoning_cache_usage.expected.json");
const DEEPSEEK_SSE: &str = include_str!("fixtures/codec_golden/deepseek_reasoning_cache_usage.sse");
const DEEPSEEK_EXPECTED: &str =
    include_str!("fixtures/codec_golden/deepseek_reasoning_cache_usage.expected.json");
const ANTHROPIC_SSE: &str =
    include_str!("fixtures/codec_golden/anthropic_thinking_cache_usage.sse");
const ANTHROPIC_EXPECTED: &str =
    include_str!("fixtures/codec_golden/anthropic_thinking_cache_usage.expected.json");
const GEMINI_SSE: &str = include_str!("fixtures/codec_golden/gemini_thought_cache_usage.sse");
const GEMINI_EXPECTED: &str =
    include_str!("fixtures/codec_golden/gemini_thought_cache_usage.expected.json");
const ANTHROPIC_CACHE_REQUEST: &str =
    include_str!("fixtures/codec_golden/anthropic_cache_breakpoints.request.json");
const ANTHROPIC_CACHE_EXPECTED: &str =
    include_str!("fixtures/codec_golden/anthropic_cache_breakpoints.expected.json");

fn openai_adapter(transport: MockTransport, provider: &'static str, base: &str) -> OpenAiAdapter {
    let target = ServiceTarget::new(
        provider,
        Protocol::OpenAiChatCompletions,
        url::Url::parse(base).unwrap(),
    );
    OpenAiAdapter::new(
        target,
        AuthKind::ApiKey,
        Arc::new(transport),
        Arc::new(StaticCredential(Credential::ApiKey(Secret::new(
            common::run_token("golden-openai-key"),
        )))),
    )
    .unwrap()
}

fn anthropic_adapter(transport: MockTransport) -> AnthropicAdapter {
    let target = ServiceTarget::new(
        "anthropic",
        Protocol::AnthropicMessages,
        url::Url::parse("https://api.anthropic.com").unwrap(),
    );
    AnthropicAdapter::new(
        target,
        AuthKind::ApiKey,
        Arc::new(transport),
        Arc::new(StaticCredential(Credential::ApiKey(Secret::new(
            common::run_token("golden-anthropic-key"),
        )))),
    )
    .unwrap()
}

fn gemini_adapter(transport: MockTransport) -> GeminiAdapter {
    let target = ServiceTarget::new(
        "google",
        Protocol::GeminiGenerateContent,
        url::Url::parse("https://generativelanguage.googleapis.com").unwrap(),
    );
    GeminiAdapter::new(
        target,
        AuthKind::ApiKey,
        Arc::new(transport),
        Arc::new(StaticCredential(Credential::ApiKey(Secret::new(
            common::run_token("golden-gemini-key"),
        )))),
    )
    .unwrap()
}

fn golden(payload: &'static str) -> MockTransport {
    let transport = MockTransport::new();
    transport.push(Response::Sse(vec![payload]));
    transport
}

fn part_name(kind: PartKind) -> &'static str {
    match kind {
        PartKind::Text => "text",
        PartKind::ToolCall => "tool_call",
        PartKind::Reasoning => "reasoning",
        PartKind::Media => "media",
        _ => "other",
    }
}

fn stop_name(stop: Option<&StopReason>) -> Value {
    match stop {
        None => Value::Null,
        Some(StopReason::Complete) => json!("complete"),
        Some(StopReason::Length) => json!("length"),
        Some(StopReason::ToolUse) => json!("tool_use"),
        Some(StopReason::Filtered) => json!("filtered"),
        Some(StopReason::Paused) => json!("paused"),
        Some(StopReason::Other(reason)) => json!(format!("other:{reason}")),
        Some(_) => json!("unknown"),
    }
}

/// Render one canonical event as stable JSON. The shape is deliberately
/// explicit so a new `StreamEvent` variant fails the test instead of being
/// silently ignored.
fn event_json(event: &StreamEvent) -> Value {
    match event {
        StreamEvent::PartStarted { index, kind } => json!({
            "event": "part_started",
            "index": index,
            "kind": part_name(*kind),
        }),
        StreamEvent::TextDelta { index, text } => json!({
            "event": "text_delta",
            "index": index,
            "text": text,
        }),
        StreamEvent::ToolCallStarted { index, id, name } => json!({
            "event": "tool_call_started",
            "index": index,
            "id": id,
            "name": name,
        }),
        StreamEvent::ToolCallDelta { index, arguments } => json!({
            "event": "tool_call_delta",
            "index": index,
            "arguments": arguments,
        }),
        StreamEvent::ReasoningDelta { index, text } => json!({
            "event": "reasoning_delta",
            "index": index,
            "text": text,
        }),
        StreamEvent::MediaDelta {
            index,
            data,
            media_type,
        } => json!({
            "event": "media_delta",
            "index": index,
            "bytes": data.len(),
            "media_type": media_type,
        }),
        StreamEvent::PartFinished { index } => json!({
            "event": "part_finished",
            "index": index,
        }),
        StreamEvent::Native { part_index, value } => json!({
            "event": "native",
            "part_index": part_index,
            "value": value,
        }),
        StreamEvent::Usage(usage) => json!({
            "event": "usage",
            "input_tokens": usage.input_tokens,
            "output_tokens": usage.output_tokens,
            "extensions": &usage.extensions,
        }),
        StreamEvent::Finished { stop } => json!({
            "event": "finished",
            "stop": stop_name(stop.as_ref()),
        }),
        other => panic!("golden harness has no rendering for {other:?}"),
    }
}

fn assert_golden(actual: &[StreamEvent], expected: &str) {
    let expected: Value = serde_json::from_str(expected).expect("fixture is valid JSON");
    let actual = Value::Array(actual.iter().map(event_json).collect());
    assert_eq!(
        actual,
        expected,
        "\nactual events:\n{}\nexpected events:\n{}\n",
        serde_json::to_string_pretty(&actual).unwrap(),
        serde_json::to_string_pretty(&expected).unwrap(),
    );
}

#[tokio::test]
async fn openai_chat_reasoning_cache_and_usage_match_the_golden_stream() {
    let transport = golden(OPENAI_SSE);
    let adapter = openai_adapter(transport.clone(), "openai", "https://api.openai.com/v1");
    let request = ChatRequest {
        model: "gpt-5.1".into(),
        ..Default::default()
    };

    let events = collect(
        adapter
            .chat_stream(request, &RequestControl::default())
            .await
            .unwrap(),
    )
    .await
    .unwrap();

    assert_golden(&events, OPENAI_EXPECTED);
    let recorded = &transport.recorded()[0];
    assert_eq!(recorded.url.path(), "/v1/chat/completions");
    let body = body_json(recorded);
    assert_eq!(body["stream"], true);
    assert_eq!(body["stream_options"]["include_usage"], true);
    assert_eq!(body["model"], "gpt-5.1");
}

#[tokio::test]
async fn deepseek_reasoning_cache_and_usage_match_the_golden_stream() {
    let transport = golden(DEEPSEEK_SSE);
    let adapter = openai_adapter(transport.clone(), "deepseek", "https://api.deepseek.com");
    let request = ChatRequest {
        model: "deepseek-reasoner".into(),
        ..Default::default()
    };

    let events = collect(
        adapter
            .chat_stream(request, &RequestControl::default())
            .await
            .unwrap(),
    )
    .await
    .unwrap();

    assert_golden(&events, DEEPSEEK_EXPECTED);
    let recorded = &transport.recorded()[0];
    assert_eq!(recorded.url.path(), "/chat/completions");
    let body = body_json(recorded);
    assert_eq!(body["stream"], true);
    assert_eq!(body["stream_options"]["include_usage"], true);
    assert_eq!(body["model"], "deepseek-reasoner");
}

#[tokio::test]
async fn anthropic_thinking_signature_cache_and_usage_match_the_golden_stream() {
    let transport = golden(ANTHROPIC_SSE);
    let adapter = anthropic_adapter(transport.clone());
    let request = ChatRequest {
        model: "claude-sonnet-4-5".into(),
        ..Default::default()
    };

    let events = collect(
        adapter
            .chat_stream(request, &RequestControl::default())
            .await
            .unwrap(),
    )
    .await
    .unwrap();

    assert_golden(&events, ANTHROPIC_EXPECTED);
    let recorded = &transport.recorded()[0];
    assert_eq!(recorded.url.path(), "/v1/messages");
    let body = body_json(recorded);
    assert_eq!(body["stream"], true);
    assert_eq!(body["model"], "claude-sonnet-4-5");
}

#[tokio::test]
async fn gemini_thought_signature_cache_and_usage_match_the_golden_stream() {
    let transport = golden(GEMINI_SSE);
    let adapter = gemini_adapter(transport.clone());
    let request = ChatRequest {
        model: "gemini-test-1".into(),
        ..Default::default()
    };

    let events = collect(
        adapter
            .chat_stream(request, &RequestControl::default())
            .await
            .unwrap(),
    )
    .await
    .unwrap();

    assert_golden(&events, GEMINI_EXPECTED);
    let recorded = &transport.recorded()[0];
    assert_eq!(
        recorded.url.path(),
        "/v1beta/models/gemini-test-1:streamGenerateContent"
    );
    assert_eq!(recorded.url.query(), Some("alt=sse"));
}

#[test]
fn anthropic_cache_breakpoints_are_preserved_or_reported_not_silently_dropped() {
    let expected: Value = serde_json::from_str(ANTHROPIC_CACHE_EXPECTED).unwrap();
    let (request, report) = decode_chat_request(
        WireDialect::AnthropicMessages,
        ANTHROPIC_CACHE_REQUEST.as_bytes(),
    )
    .expect("cache-breakpoint request decodes");

    let losses: Vec<&str> = report.losses.iter().map(|l| l.path.as_str()).collect();
    let expected_losses: Vec<&str> = expected["losses"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert_eq!(losses, expected_losses);

    // The system string/block array lands as one leading system message.
    let system_texts: Vec<&str> = request.messages[0]
        .content
        .iter()
        .filter_map(|part| match part {
            ContentPart::Text { text } => Some(text.as_str()),
            _ => None,
        })
        .collect();
    let expected_system: Vec<&str> = expected["system_parts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert_eq!(system_texts, expected_system);

    let user_texts: Vec<&str> = request.messages[1]
        .content
        .iter()
        .filter_map(|part| match part {
            ContentPart::Text { text } => Some(text.as_str()),
            _ => None,
        })
        .collect();
    let expected_user: Vec<&str> = expected["user_parts"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_str().unwrap())
        .collect();
    assert_eq!(user_texts, expected_user);
    assert_eq!(request.tools[0].name, expected["tool_names"][0]);

    // A thinking block keeps the whole provider-native block, including its
    // cache breakpoint, so same-dialect replay survives the round trip.
    let assistant = &request.messages[2].content;
    match &assistant[0] {
        ContentPart::Reasoning(block) => {
            assert_eq!(block.summary.as_deref(), Some("memo"));
            assert_eq!(
                block.opaque["cache_control"],
                expected["assistant_parts"][0]["cache_control"]
            );
        }
        other => panic!("expected preserved thinking block, got {other:?}"),
    }
    match &assistant[1] {
        ContentPart::Text { text } => {
            assert_eq!(
                text,
                expected["assistant_parts"][1]["text"].as_str().unwrap()
            );
        }
        other => panic!("expected assistant text block, got {other:?}"),
    }

    let encoded = am::build_request(&request).expect("decoded request re-encodes");
    // System content is hoisted to the top-level field, so the assistant
    // message is the last entry.
    let assistant = &encoded["messages"][1]["content"];
    assert_eq!(assistant[0]["type"], "thinking");
    assert_eq!(
        assistant[0]["cache_control"],
        json!({"type": "ephemeral"}),
        "thinking-block cache breakpoint must replay verbatim"
    );
    // Text/tool breakpoints have no canonical slot yet: they are reported
    // as dialect-bound losses above and are not silently re-emitted.
    assert!(
        encoded["messages"][0]["content"][0]
            .get("cache_control")
            .is_none()
    );
    assert!(encoded["tools"][0].get("cache_control").is_none());
}
