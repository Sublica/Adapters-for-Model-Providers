//! Gateway boundary for the unified retry/failover metadata.
//!
//! A gateway cannot inspect Rust enum variants across a process boundary, so
//! these tests serialize the exported shape, deserialize it as an independent
//! consumer would, and derive a route decision from the fields alone. The
//! 429/503/529 cases pin the status semantics the router relies on.

mod common;

use a4mp::protocols::{anthropic_messages, openai_chat};
use a4mp::*;
use serde::Deserialize;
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

/// The exact wire view a gateway deserializes. `deny_unknown_fields` keeps
/// the boundary honest: if A4MP renames or adds a field the router does not
/// know, this consumer refuses instead of silently guessing.
#[derive(Debug, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct GatewayRetryView {
    #[serde(default)]
    failure_class: Option<FailureClass>,
    #[serde(default)]
    retry_after_ms: Option<u64>,
    retryable: bool,
    retry_safety: RetrySafety,
    #[serde(default)]
    backoff_ms: Option<u64>,
}

#[derive(Debug, PartialEq, Eq)]
enum RouteAction {
    Retry,
    Failover,
    Stop,
}

/// One deterministic gateway policy over the metadata alone: a transient
/// failure with a safe replay backs off and retries; a transient failure that
/// may already have billed fails over; everything else stops.
fn route_action(view: &GatewayRetryView) -> RouteAction {
    if !view.retryable {
        RouteAction::Stop
    } else if view.retry_safety == RetrySafety::Safe {
        RouteAction::Retry
    } else {
        RouteAction::Failover
    }
}

fn metadata(error: &Error) -> RetryMetadata {
    error.retry_metadata().expect("provider retry metadata")
}

fn view(metadata: RetryMetadata) -> GatewayRetryView {
    let wire = serde_json::to_value(metadata).expect("serialize retry metadata");
    serde_json::from_value(wire).expect("gateway deserializes retry metadata")
}

#[test]
fn gateway_consumes_429_as_backoff_then_retry() {
    let error = openai_chat::http_error_with_headers(
        429,
        &headers(&[("retry-after", "30")]),
        &body(json!({
            "error": {"message": "rate limited", "type": "rate_limit_error"}
        })),
    );
    let metadata = metadata(&error);
    assert_eq!(metadata.failure_class, Some(FailureClass::RateLimited));
    assert!(metadata.retryable);
    assert!(metadata.should_retry());
    assert!(metadata.failover_eligible());

    let wire = serde_json::to_value(metadata).unwrap();
    assert_eq!(
        wire,
        json!({
            "failureClass": "rate_limited",
            "retryAfterMs": 30_000,
            "retryable": true,
            "retrySafety": "safe",
            "backoffMs": 30_000
        })
    );

    let view = view(metadata);
    assert_eq!(view.retry_after_ms, Some(30_000));
    assert_eq!(view.backoff_ms, Some(30_000));
    assert_eq!(route_action(&view), RouteAction::Retry);
}

#[test]
fn gateway_consumes_503_and_529_with_the_same_overload_semantics() {
    let unavailable = anthropic_messages::http_error_with_headers(
        503,
        &headers(&[]),
        &body(json!({
            "type": "error",
            "error": {"type": "service_unavailable", "message": "unavailable"}
        })),
    );
    let overloaded = anthropic_messages::http_error_with_headers(
        529,
        &headers(&[("retry-after", "12")]),
        &body(json!({
            "type": "error",
            "error": {"type": "overloaded_error", "message": "Overloaded"}
        })),
    );

    let unavailable = metadata(&unavailable);
    let overloaded = metadata(&overloaded);
    assert_eq!(
        unavailable.failure_class,
        Some(FailureClass::ModelOverloaded)
    );
    assert_eq!(
        overloaded.failure_class,
        Some(FailureClass::ModelOverloaded)
    );
    assert_eq!(unavailable.retryable, overloaded.retryable);
    assert_eq!(unavailable.retry_safety, overloaded.retry_safety);
    assert!(unavailable.retryable && overloaded.retryable);
    assert_eq!(unavailable.retry_safety, RetrySafety::Unsafe);

    // No advertised delay: the class default is the effective backoff.
    assert_eq!(unavailable.retry_after_ms, None);
    assert_eq!(unavailable.backoff_ms, Some(MODEL_OVERLOADED_BACKOFF_MS));
    // An advertised delay wins over the default.
    assert_eq!(overloaded.retry_after_ms, Some(12_000));
    assert_eq!(overloaded.backoff_ms, Some(12_000));

    let view = view(overloaded);
    assert_eq!(view.failure_class, Some(FailureClass::ModelOverloaded));
    assert_eq!(route_action(&view), RouteAction::Failover);

    let wire = serde_json::to_value(unavailable).unwrap();
    assert_eq!(
        wire,
        json!({
            "failureClass": "model_overloaded",
            "retryable": true,
            "retrySafety": "unsafe",
            "backoffMs": MODEL_OVERLOADED_BACKOFF_MS
        })
    );
}

#[test]
fn quota_and_auth_are_classified_but_never_retryable() {
    let quota = openai_chat::http_error_with_headers(
        429,
        &headers(&[("retry-after", "12")]),
        &body(json!({
            "error": {
                "message": "You exceeded your current quota",
                "type": "insufficient_quota"
            }
        })),
    );
    let quota = metadata(&quota);
    assert_eq!(quota.failure_class, Some(FailureClass::QuotaExhausted));
    assert!(!quota.retryable);
    assert!(!quota.should_retry());
    assert!(!quota.failover_eligible());
    // The provider still told us when its bucket resets; surface it even
    // though this class cannot recover by waiting.
    assert_eq!(quota.retry_after_ms, Some(12_000));
    assert_eq!(quota.backoff_ms, None);
    assert_eq!(route_action(&view(quota)), RouteAction::Stop);

    let auth = anthropic_messages::http_error_with_headers(
        401,
        &headers(&[]),
        &body(json!({
            "type": "error",
            "error": {"type": "authentication_error", "message": "invalid x-api-key"}
        })),
    );
    let auth = metadata(&auth);
    assert_eq!(auth.failure_class, Some(FailureClass::AuthExpired));
    assert!(!auth.retryable);
    assert_eq!(auth.backoff_ms, None);
    assert_eq!(route_action(&view(auth)), RouteAction::Stop);
}

#[test]
fn an_unclassified_provider_status_is_not_retryable() {
    let error = openai_chat::http_error_with_headers(
        500,
        &headers(&[]),
        &body(json!({"error": {"message": "internal error"}})),
    );
    let metadata = metadata(&error);
    assert_eq!(metadata.failure_class, None);
    assert!(!metadata.retryable);
    assert!(!metadata.should_retry());
    assert_eq!(metadata.backoff_ms, None);
    assert_eq!(metadata.retry_safety, RetrySafety::Unsafe);
    assert_eq!(route_action(&view(metadata)), RouteAction::Stop);
}

#[test]
fn zero_delay_and_the_largest_header_value_survive_the_boundary() {
    let zero = openai_chat::http_error_with_headers(
        429,
        &headers(&[("retry-after-ms", "0")]),
        &body(json!({"error": {"message": "rate limited", "type": "rate_limit_error"}})),
    );
    let zero = metadata(&zero);
    assert_eq!(zero.retry_after_ms, Some(0));
    assert_eq!(zero.backoff_ms, Some(0));

    let max = openai_chat::http_error_with_headers(
        429,
        &headers(&[("retry-after-ms", "18446744073709551615")]),
        &body(json!({"error": {"message": "rate limited", "type": "rate_limit_error"}})),
    );
    let max = metadata(&max);
    assert_eq!(max.retry_after_ms, Some(u64::MAX));
    assert_eq!(max.backoff_ms, Some(u64::MAX));
    // Round-tripping the extreme value must not narrow or truncate it.
    assert_eq!(view(max).backoff_ms, Some(u64::MAX));
}

#[test]
fn missing_optional_fields_deserialize_to_absent_metadata() {
    let view: GatewayRetryView =
        serde_json::from_value(json!({"retryable": false, "retrySafety": "unsafe"}))
            .expect("optional fields are optional");
    assert_eq!(
        view,
        GatewayRetryView {
            failure_class: None,
            retry_after_ms: None,
            retryable: false,
            retry_safety: RetrySafety::Unsafe,
            backoff_ms: None,
        }
    );

    // The metadata itself round-trips through its own wire form.
    let metadata = RetryMetadata::new(
        Some(FailureClass::RateLimited),
        Some(250),
        RetrySafety::Safe,
    );
    let wire = serde_json::to_value(metadata).unwrap();
    let decoded: RetryMetadata = serde_json::from_value(wire).unwrap();
    assert_eq!(decoded, metadata);
}

#[test]
fn non_provider_failures_have_no_provider_retry_metadata() {
    for error in [
        Error::Unsupported("no image surface".into()),
        Error::Protocol("bad request".into()),
        Error::UpstreamProtocol("bad response".into()),
        Error::Credential("missing".into()),
        Error::Cancelled,
    ] {
        assert!(
            error.retry_metadata().is_none(),
            "unexpected provider metadata for {error:?}"
        );
    }
}

#[test]
fn every_failure_class_has_one_wire_spelling_and_retry_policy() {
    for (class, wire, retryable) in [
        (FailureClass::QuotaExhausted, "quota_exhausted", false),
        (FailureClass::RateLimited, "rate_limited", true),
        (FailureClass::ModelOverloaded, "model_overloaded", true),
        (FailureClass::AuthExpired, "auth_expired", false),
    ] {
        assert_eq!(serde_json::to_value(class).unwrap(), json!(wire));
        assert_eq!(class.is_retryable(), retryable);
        assert_eq!(class.default_backoff_ms().is_some(), retryable);
    }
}
