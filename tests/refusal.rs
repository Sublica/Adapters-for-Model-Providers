//! Provider 429/529 response parsing: `Retry-After` headers and the four
//! A4AA refusal classes must reach the canonical `Error` unchanged.
//!
//! The protocol-level cases cover each mainstream wire family; the
//! adapter-level cases prove the real transport response headers are not
//! dropped before the error is built.

mod common;

use std::sync::Arc;

use a4mp::protocols::{
    anthropic_messages, bedrock_converse, cohere, gemini_generate, ollama, openai_chat,
};
use a4mp::*;
use common::{MockTransport, Response};
use serde_json::json;

fn headers(pairs: &[(&str, &str)]) -> http::HeaderMap {
    let mut map = http::HeaderMap::new();
    for (name, value) in pairs {
        map.insert(
            http::HeaderName::from_bytes(name.as_bytes()).unwrap(),
            http::HeaderValue::from_str(value).unwrap(),
        );
    }
    map
}

fn body(value: serde_json::Value) -> Vec<u8> {
    serde_json::to_vec(&value).unwrap()
}

fn assert_refusal(error: &Error, class: FailureClass, retry_after_ms: Option<u64>) {
    assert_eq!(error.failure_class(), Some(class), "{error:?}");
    assert_eq!(error.retry_after_ms(), retry_after_ms, "{error:?}");
    let metadata = error.refusal().expect("refusal metadata");
    assert_eq!(metadata.failure_class, Some(class));
    assert_eq!(metadata.retry_after_ms, retry_after_ms);
}

fn openai_adapter(transport: MockTransport, provider: &str) -> OpenAiAdapter {
    let target = ServiceTarget::new(
        provider,
        Protocol::OpenAiChatCompletions,
        url::Url::parse("https://api.openai.com/v1").unwrap(),
    );
    OpenAiAdapter::new(
        target,
        AuthKind::Bearer,
        Arc::new(transport),
        Arc::new(StaticCredential(Credential::Bearer {
            token: Secret::new(common::run_token("openai-key")),
            expires_at: None,
        })),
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
            common::run_token("anthropic-key"),
        )))),
    )
    .unwrap()
}

#[test]
fn openai_429_parses_retry_after_milliseconds_and_rate_limit_class() {
    let error = openai_chat::http_error_with_headers(
        429,
        &headers(&[("retry-after-ms", "750"), ("retry-after", "30")]),
        &body(json!({
            "error": {"message": "rate limited", "type": "rate_limit_error"}
        })),
    );
    assert_refusal(&error, FailureClass::RateLimited, Some(750));
}

#[test]
fn openai_429_insufficient_quota_beats_the_generic_429_class() {
    let error = openai_chat::http_error_with_headers(
        429,
        &headers(&[("retry-after", "12")]),
        &body(json!({
            "error": {
                "message": "You exceeded your current quota, please check your plan and billing details",
                "type": "insufficient_quota"
            }
        })),
    );
    assert_refusal(&error, FailureClass::QuotaExhausted, Some(12_000));
}

#[test]
fn openai_429_quota_code_beats_a_generic_error_type() {
    // The selected `type` is generic; the sibling structured `code`
    // still carries the explicit refusal and must win.
    let error = openai_chat::http_error_with_headers(
        429,
        &headers(&[("retry-after", "30")]),
        &body(json!({
            "error": {
                "message": "You exceeded your current quota, please check your plan and billing details",
                "type": "server_error",
                "code": "insufficient_quota"
            }
        })),
    );
    assert_refusal(&error, FailureClass::QuotaExhausted, Some(30_000));
}

#[test]
fn openai_429_quota_code_beats_a_rate_limit_type() {
    // `type` carries the generic transient class; the sibling `code`
    // names the definitive refusal and must win.
    let error = openai_chat::http_error_with_headers(
        429,
        &headers(&[]),
        &body(json!({
            "error": {
                "message": "You exceeded your current quota",
                "type": "rate_limit_error",
                "code": "PaymentRequired"
            }
        })),
    );
    assert_refusal(&error, FailureClass::QuotaExhausted, None);
}

#[test]
fn openai_quota_code_beats_an_overload_error_type() {
    // `type` maps to the other transient class; a definitive quota
    // `code` still wins — failover must not replay an account that
    // cannot recover by waiting.
    let error = openai_chat::http_error_with_headers(
        503,
        &headers(&[]),
        &body(json!({
            "error": {
                "message": "account billing limit reached",
                "type": "service_unavailable",
                "code": "PaymentRequired"
            }
        })),
    );
    assert_refusal(&error, FailureClass::QuotaExhausted, None);
}

#[test]
fn openai_401_beats_a_transient_error_type() {
    // A transient body `type` must not mask the definitive HTTP auth
    // status: failover cannot fix expired credentials.
    let error = openai_chat::http_error_with_headers(
        401,
        &headers(&[]),
        &body(json!({
            "error": {"message": "invalid api key", "type": "service_unavailable"}
        })),
    );
    assert_refusal(&error, FailureClass::AuthExpired, None);
}

#[test]
fn openai_429_reset_headers_are_a_retry_after_fallback() {
    let error = openai_chat::http_error_with_headers(
        429,
        &headers(&[
            ("x-ratelimit-remaining-requests", "0"),
            ("x-ratelimit-reset-requests", "6m0s"),
            ("x-ratelimit-remaining-tokens", "1000"),
            ("x-ratelimit-reset-tokens", "1s"),
        ]),
        &body(json!({"error": {"message": "rate limited", "type": "rate_limit_error"}})),
    );
    assert_refusal(&error, FailureClass::RateLimited, Some(360_000));
}

#[tokio::test]
async fn openai_compatible_deepseek_adapter_keeps_response_headers() {
    let t = MockTransport::new();
    t.push(Response::JsonWithHeaders(
        429,
        headers(&[("retry-after", "7")]),
        json!({
            "error": {
                "message": "Rate limit reached for requests",
                "type": "rate_limit_error"
            }
        }),
    ));
    let error = openai_adapter(t, "deepseek")
        .chat(ChatRequest::default(), &RequestControl::default())
        .await
        .unwrap_err();
    assert_refusal(&error, FailureClass::RateLimited, Some(7_000));
}

#[tokio::test]
async fn openai_stream_status_error_keeps_response_headers() {
    let t = MockTransport::new();
    t.push(Response::TextWithHeaders(
        429,
        headers(&[("retry-after", "7")]),
        r#"{"error":{"message":"rate limited","type":"rate_limit_error"}}"#,
    ));
    let error = match openai_adapter(t, "openai")
        .chat_stream(ChatRequest::default(), &RequestControl::default())
        .await
    {
        Err(error) => error,
        Ok(_) => panic!("expected a provider error"),
    };
    assert_refusal(&error, FailureClass::RateLimited, Some(7_000));
}

#[tokio::test]
async fn openai_stream_error_body_failure_keeps_response_metadata() {
    // A mid-body transport error while draining a rejected response
    // must not discard the already-known status and headers.
    let t = MockTransport::new();
    t.push(Response::StreamFail(
        429,
        headers(&[("retry-after", "9")]),
        vec![r#"{"error":{"type":"rate_lim"#],
        Error::Transport(TransportError::Io("body truncated".into())),
    ));
    let error = match openai_adapter(t, "openai")
        .chat_stream(ChatRequest::default(), &RequestControl::default())
        .await
    {
        Err(error) => error,
        Ok(_) => panic!("expected a provider error"),
    };
    assert_refusal(&error, FailureClass::RateLimited, Some(9_000));
}

#[tokio::test]
async fn anthropic_stream_error_body_failure_keeps_response_metadata() {
    let t = MockTransport::new();
    t.push(Response::StreamFail(
        429,
        headers(&[("retry-after", "4")]),
        vec![r#"{"error":{"type":"rate_lim"#],
        Error::Transport(TransportError::Io("body truncated".into())),
    ));
    let error = match anthropic_adapter(t)
        .chat_stream(ChatRequest::default(), &RequestControl::default())
        .await
    {
        Err(error) => error,
        Ok(_) => panic!("expected a provider error"),
    };
    assert_refusal(&error, FailureClass::RateLimited, Some(4_000));
}

#[test]
fn anthropic_529_parses_retry_after_and_overload_class() {
    let error = anthropic_messages::http_error_with_headers(
        529,
        &headers(&[("retry-after", "12")]),
        &body(json!({
            "type": "error",
            "error": {"type": "overloaded_error", "message": "Overloaded"}
        })),
    );
    assert_refusal(&error, FailureClass::ModelOverloaded, Some(12_000));
}

#[test]
fn anthropic_429_parses_reset_timestamp_when_retry_after_is_absent() {
    // The parser compares the timestamp with the wall clock; use a
    // far-future reset so the test asserts a positive delay without
    // pinning an environment-dependent millisecond count.
    let error = anthropic_messages::http_error_with_headers(
        429,
        &headers(&[
            ("anthropic-ratelimit-requests-remaining", "0"),
            ("anthropic-ratelimit-requests-reset", "2999-01-01T00:00:00Z"),
        ]),
        &body(json!({
            "type": "error",
            "error": {"type": "rate_limit_error", "message": "slow down"}
        })),
    );
    assert_eq!(error.failure_class(), Some(FailureClass::RateLimited));
    assert!(error.retry_after_ms().is_some(), "{error:?}");
}

#[tokio::test]
async fn anthropic_stream_529_keeps_response_headers() {
    let t = MockTransport::new();
    t.push(Response::TextWithHeaders(
        529,
        headers(&[("retry-after", "12")]),
        "service overloaded",
    ));
    let error = match anthropic_adapter(t)
        .chat_stream(ChatRequest::default(), &RequestControl::default())
        .await
    {
        Err(error) => error,
        Ok(_) => panic!("expected a provider error"),
    };
    assert_refusal(&error, FailureClass::ModelOverloaded, Some(12_000));
}

#[test]
fn gemini_429_parses_retry_after_and_retry_info() {
    let error = gemini_generate::http_error_with_headers(
        429,
        &headers(&[("retry-after", "30")]),
        &body(json!({
            "error": {
                "code": 429,
                "message": "rate limited",
                "status": "RESOURCE_EXHAUSTED"
            }
        })),
    );
    assert_refusal(&error, FailureClass::RateLimited, Some(30_000));

    let error = gemini_generate::http_error_with_headers(
        429,
        &headers(&[]),
        &body(json!({
            "error": {
                "code": 429,
                "message": "rate limited",
                "status": "RESOURCE_EXHAUSTED",
                "details": [{
                    "@type": "type.googleapis.com/google.rpc.RetryInfo",
                    "retryDelay": "34.5s"
                }]
            }
        })),
    );
    assert_refusal(&error, FailureClass::RateLimited, Some(34_500));
}

#[test]
fn cohere_429_parses_retry_after() {
    let error = cohere::http_error_with_headers(
        429,
        &headers(&[("retry-after", "3")]),
        &body(json!({"message": "you are being rate limited"})),
    );
    assert_refusal(&error, FailureClass::RateLimited, Some(3_000));
}

#[test]
fn bedrock_429_parses_retry_after_and_throttling_exception() {
    let error = bedrock_converse::http_error_with_headers(
        429,
        &headers(&[("retry-after", "2")]),
        &body(json!({
            "__type": "com.amazonaws.bedrock#ThrottlingException:1.0",
            "message": "too many requests"
        })),
    );
    assert_refusal(&error, FailureClass::RateLimited, Some(2_000));
}

#[test]
fn ollama_429_parses_retry_after() {
    let error = ollama::http_error_with_headers(
        429,
        &headers(&[("retry-after", "1")]),
        &body(json!({"error": "too many requests"})),
    );
    assert_refusal(&error, FailureClass::RateLimited, Some(1_000));
}

#[test]
fn non_provider_errors_have_no_refusal_metadata() {
    let error = Error::Unsupported("embed".into());
    assert_eq!(error.failure_class(), None);
    assert_eq!(error.retry_after_ms(), None);
    assert!(error.refusal().is_none());
}
