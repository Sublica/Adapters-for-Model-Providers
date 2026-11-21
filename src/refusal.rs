//! Structured provider refusals: the four A4AA failure classes plus the
//! retry delay a provider advertised.
//!
//! The vocabulary is deliberately the same one A4AA exposes through its
//! `failureClass` / `retryAfterMs` error data, so a host that consumes
//! both libraries can route failover and backoff without matching vendor
//! wording. A4MP can add provider-specific detection (HTTP status,
//! structured error codes, reset headers) because it sees the wire
//! response, but the emitted class names stay identical.

use std::fmt;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::api::RetrySafety;

/// The structured reason a provider refused a request.
///
/// This is the A4AA cross-vendor vocabulary: quota exhaustion, a
/// short-term rate limit, model/service overload, and stale credentials.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FailureClass {
    /// The account or plan has no quota left (usage, spend or billing cap).
    QuotaExhausted,
    /// A short-term request limit is in force (HTTP 429, throttling).
    RateLimited,
    /// The model or service is overloaded or unavailable (HTTP 503/529).
    ModelOverloaded,
    /// Credentials are missing, invalid or expired (HTTP 401).
    AuthExpired,
}

impl FailureClass {
    /// The wire spelling shared with A4AA's `failureClass` field.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::QuotaExhausted => "quota_exhausted",
            Self::RateLimited => "rate_limited",
            Self::ModelOverloaded => "model_overloaded",
            Self::AuthExpired => "auth_expired",
        }
    }

    /// Whether the class is transient: another attempt, possibly on a
    /// different route, can succeed without an operator changing the
    /// account or credentials.
    ///
    /// This is a statement about the failure cause, not about billing. A
    /// 503/529 overload is transient even though replaying a request that
    /// may already have run is [`RetrySafety::Unsafe`].
    pub fn is_retryable(self) -> bool {
        matches!(self, Self::RateLimited | Self::ModelOverloaded)
    }

    /// The fallback backoff A4MP reports when a transient refusal did not
    /// advertise its own retry delay.
    ///
    /// The values are deliberately short and class-based: one second for a
    /// short-term rate limit, two seconds for an overloaded model. A host
    /// that owns a longer policy can use this as the floor, never as a
    /// promise that a single retry is enough.
    pub fn default_backoff_ms(self) -> Option<u64> {
        match self {
            Self::RateLimited => Some(RATE_LIMITED_BACKOFF_MS),
            Self::ModelOverloaded => Some(MODEL_OVERLOADED_BACKOFF_MS),
            Self::QuotaExhausted | Self::AuthExpired => None,
        }
    }
}

/// Fallback backoff for a short-term rate limit that advertised no delay.
pub const RATE_LIMITED_BACKOFF_MS: u64 = 1_000;

/// Fallback backoff for an overloaded model that advertised no delay.
pub const MODEL_OVERLOADED_BACKOFF_MS: u64 = 2_000;

impl fmt::Display for FailureClass {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Structured refusal metadata carried by a provider error.
///
/// Serializes with the same `failureClass` / `retryAfterMs` field names
/// as A4AA's `a4aa.v1` error data, so a gateway can forward one shape.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RefusalMetadata {
    /// The A4AA failure class, when the response identifies one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure_class: Option<FailureClass>,
    /// The delay the provider asked the caller to wait, in milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retry_after_ms: Option<u64>,
}

impl RefusalMetadata {
    /// Whether the provider supplied either refusal field.
    pub fn is_present(self) -> bool {
        self.failure_class.is_some() || self.retry_after_ms.is_some()
    }
}

/// A gateway-facing retry decision for a provider rejection.
///
/// It extends [`RefusalMetadata`] with the two facts a router needs before it
/// retries the same route or fails over to another one:
///
/// - `retryable` says the failure class is transient (rate limit or model
///   overload). It is independent of billing safety: a 503/529 is retryable
///   even when the same request must not be replayed blindly.
/// - `retry_safety` is A4MP's billing boundary. `safe` means the provider did
///   not accept or bill the work; `unsafe` means it may have.
/// - `backoff_ms` is the delay to apply before the next attempt: the delay the
///   provider advertised, or a class default when it advertised none. It is
///   absent when no retry or failover is indicated.
///
/// The A4AA field names stay unchanged (`failureClass`, `retryAfterMs`), so a
/// host already reading a refusal can adopt this shape without a second
/// parser. Serialization is camelCase and the enum values are lowercase
/// snake_case, making every field unambiguous on the wire.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct RetryMetadata {
    /// The A4AA failure class, when the response identifies one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub failure_class: Option<FailureClass>,
    /// The delay the provider advertised, in milliseconds, even when the
    /// class is not retryable (a quota response may still say when it resets).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub retry_after_ms: Option<u64>,
    /// Whether the failure is transient and another attempt can succeed.
    pub retryable: bool,
    /// Whether an automatic replay could repeat billed work.
    pub retry_safety: RetrySafety,
    /// The effective backoff before another attempt, in milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backoff_ms: Option<u64>,
}

impl RetryMetadata {
    /// Build the metadata from one provider rejection.
    pub fn new(
        failure_class: Option<FailureClass>,
        retry_after_ms: Option<u64>,
        retry_safety: RetrySafety,
    ) -> Self {
        let retryable = failure_class.is_some_and(FailureClass::is_retryable);
        let backoff_ms = if retryable {
            Some(
                retry_after_ms
                    .or_else(|| failure_class.and_then(FailureClass::default_backoff_ms))
                    .unwrap_or(0),
            )
        } else {
            None
        };
        Self {
            failure_class,
            retry_after_ms,
            retryable,
            retry_safety,
            backoff_ms,
        }
    }

    /// Whether the same request may be retried after `backoff_ms` without
    /// risking a repeated charge: transient and replay-safe.
    pub fn should_retry(&self) -> bool {
        self.retryable && self.retry_safety == RetrySafety::Safe
    }

    /// Whether another route is worth trying for this transient failure.
    ///
    /// This does not by itself prove replay safety; a gateway that bills the
    /// caller for upstream work should also consult [`Self::retry_safety`].
    pub fn failover_eligible(&self) -> bool {
        self.retryable
    }
}

/// Classify provider, CLI or protocol error text into the four structured
/// refusal classes, extracting a printed `Retry-After` delay when present.
///
/// This is the same text matcher A4AA uses (needle order: quota, rate
/// limit, model overload, auth), so an agent refusal parsed by one crate
/// and a provider refusal parsed by the other land in the same class. A
/// refusal is failover-eligible but not a proven non-effect — text
/// matching cannot tell whether billable work ran — so callers still use
/// `RetrySafety` for replay decisions.
pub fn classify_refusal(text: &str) -> Option<(FailureClass, Option<u64>)> {
    let text = text.to_lowercase();
    let failure_class = if has_any(&text, QUOTA_NEEDLES) {
        FailureClass::QuotaExhausted
    } else if has_any(&text, RATE_LIMIT_NEEDLES) || has_status_token(&text, "429") {
        FailureClass::RateLimited
    } else if has_any(&text, MODEL_OVERLOADED_NEEDLES)
        || has_status_token(&text, "503")
        || has_status_token(&text, "529")
    {
        FailureClass::ModelOverloaded
    } else if has_any(&text, AUTH_EXPIRED_NEEDLES) || has_status_token(&text, "401") {
        FailureClass::AuthExpired
    } else {
        return None;
    };
    Some((failure_class, retry_after_ms_from_text(&text)))
}

/// Quota, usage and billing exhaustions: the account has no allowance
/// left rather than a transient per-request limit.
const QUOTA_NEEDLES: &[&str] = &[
    "insufficient_quota",
    "insufficient quota",
    "quota",
    "usage limit",
    "usage_limit",
    "spend limit",
    "spend_limit",
    "resource_exhausted",
    "resource exhausted",
    "billing",
    "credit balance",
    "out of credits",
    "credits exhausted",
    "payment required",
];

/// Short-term request limits: the same request may succeed later.
const RATE_LIMIT_NEEDLES: &[&str] = &[
    "rate limit",
    "rate_limit",
    "ratelimit",
    "rate-limit",
    "too many requests",
    "too_many_requests",
    "throttl",
    "slow down",
];

/// Model or service availability failures.
const MODEL_OVERLOADED_NEEDLES: &[&str] = &[
    "overloaded",
    "at capacity",
    "capacity exceeded",
    "capacity exhausted",
    "capacity_exceeded",
    "capacity_exhausted",
    "model unavailable",
    "model_unavailable",
    "model not found",
    "model_not_found",
    "model-not-found",
    "no such model",
    "model does not exist",
    "unsupported model",
    "service unavailable",
    "temporarily unavailable",
    "server busy",
];

/// Missing, invalid or expired credentials.
const AUTH_EXPIRED_NEEDLES: &[&str] = &[
    "unauthorized",
    "unauthorised",
    "invalid api key",
    "invalid_api_key",
    "invalid api-key",
    "invalid-api-key",
    "api key invalid",
    "api key expired",
    "invalid token",
    "invalid_token",
    "authentication failed",
    "authentication_failed",
    "authentication required",
    "auth failed",
    "auth_failed",
    "auth required",
    "token expired",
    "token_expired",
    "expired token",
    "auth expired",
    "auth_expired",
    "key has expired",
    "token has expired",
    "not authenticated",
    "unauthenticated",
    "login required",
    "not logged in",
];

fn has_any(text: &str, needles: &[&str]) -> bool {
    needles.iter().any(|needle| text.contains(needle))
}

/// Match an HTTP status as a whole token. Substring matching would treat a
/// token count or a byte offset containing `429` as a rate-limit status.
fn has_status_token(text: &str, status: &str) -> bool {
    text.split(|c: char| !c.is_ascii_alphanumeric())
        .any(|token| token == status)
}

/// Markers that introduce a retry delay, ordered so millisecond forms win
/// over their second-denominated prefixes (`retry-after-ms` before
/// `retry-after`). The value is the multiplier when the text prints no
/// unit: millisecond markers default to milliseconds, every other marker
/// to seconds (the HTTP `Retry-After` contract).
const RETRY_AFTER_MARKERS: &[(&str, u64)] = &[
    ("retry-after-ms", 1),
    ("retry-after_ms", 1),
    ("retry_after_ms", 1),
    ("retryafterms", 1),
    ("retry after ms", 1),
    ("retry-after", 1_000),
    ("retry_after", 1_000),
    ("retryafter", 1_000),
    ("retry after", 1_000),
    ("retry in", 1_000),
    ("try again in", 1_000),
];

/// Extract a `Retry-After` delay from prose as milliseconds. Supports the
/// header form (`retry-after: 30`), explicit millisecond fields
/// (`retry_after_ms: 2500`), prose (`retry after 1.5 seconds`, `try again
/// in 20s`) and minute/hour units.
fn retry_after_ms_from_text(text: &str) -> Option<u64> {
    for &(marker, default_multiplier) in RETRY_AFTER_MARKERS {
        if let Some((amount, unit)) = amount_after(text, marker) {
            let multiplier = unit_multiplier(unit).unwrap_or(default_multiplier);
            return ms_from_f64(amount * multiplier as f64);
        }
    }
    None
}

/// The number and trailing unit directly after `marker`. At most twelve
/// characters of separators may sit between the marker and the numeral, so
/// an unrelated number later in the sentence is not read as a delay.
fn amount_after<'a>(text: &'a str, marker: &str) -> Option<(f64, &'a str)> {
    for (position, _) in text.match_indices(marker) {
        let rest = &text[position + marker.len()..];
        let Some(digits) = rest.find(|c: char| c.is_ascii_digit()) else {
            continue;
        };
        if digits > 12
            || !rest[..digits]
                .chars()
                .all(|c| c.is_whitespace() || matches!(c, ':' | '=' | '-' | '"' | '\'' | ','))
        {
            continue;
        }
        let tail = &rest[digits..];
        let mut end = 0;
        let mut dot = false;
        for (index, c) in tail.char_indices() {
            if c.is_ascii_digit() {
                end = index + 1;
            } else if c == '.' && !dot {
                dot = true;
                end = index + 1;
            } else {
                break;
            }
        }
        let Ok(amount) = tail[..end].parse::<f64>() else {
            continue;
        };
        return Some((amount, &tail[end..]));
    }
    None
}

fn unit_multiplier(unit: &str) -> Option<u64> {
    let unit = unit.trim_start_matches(|c: char| c.is_whitespace() || c == '"' || c == '\'');
    if unit.starts_with("ms") || unit.starts_with("msec") || unit.starts_with("millisecond") {
        Some(1)
    } else if unit.starts_with('m') {
        Some(60_000)
    } else if unit.starts_with('h') {
        Some(3_600_000)
    } else if unit.starts_with('s') {
        Some(1_000)
    } else {
        None
    }
}

/// Extract the retry delay advertised by a provider response header, in
/// milliseconds.
///
/// Precedence:
/// 1. `retry-after-ms` / `x-ms-retry-after-ms` (explicit milliseconds)
/// 2. `retry-after` (delta seconds or an HTTP-date)
/// 3. OpenAI-style `x-ratelimit-reset-requests` / `-tokens` durations
/// 4. Anthropic-style `anthropic-ratelimit-*-reset` timestamps
/// 5. a generic `x-ratelimit-reset`
///
/// Within a provider's rate-limit buckets, a bucket whose remaining count
/// is zero is preferred; otherwise the longest advertised reset wins.
pub fn retry_after_ms_from_headers(headers: &http::HeaderMap) -> Option<u64> {
    retry_after_ms_from_headers_at(headers, SystemTime::now())
}

fn retry_after_ms_from_headers_at(headers: &http::HeaderMap, now: SystemTime) -> Option<u64> {
    for name in ["retry-after-ms", "x-ms-retry-after-ms"] {
        if let Some(ms) = header_str(headers, name).and_then(parse_milliseconds) {
            return Some(ms);
        }
    }
    if let Some(ms) =
        header_str(headers, "retry-after").and_then(|value| parse_retry_after(value, now))
    {
        return Some(ms);
    }
    if let Some(ms) = bucket_reset_ms(headers, OPENAI_BUCKETS, now) {
        return Some(ms);
    }
    if let Some(ms) = bucket_reset_ms(headers, ANTHROPIC_BUCKETS, now) {
        return Some(ms);
    }
    header_str(headers, "x-ratelimit-reset").and_then(|value| parse_reset_value(value, now))
}

/// OpenAI exposes both a request bucket and a token bucket.
const OPENAI_BUCKETS: &[(&str, &str)] = &[
    (
        "x-ratelimit-remaining-requests",
        "x-ratelimit-reset-requests",
    ),
    ("x-ratelimit-remaining-tokens", "x-ratelimit-reset-tokens"),
];

/// Anthropic exposes request, token and per-direction token buckets.
const ANTHROPIC_BUCKETS: &[(&str, &str)] = &[
    (
        "anthropic-ratelimit-requests-remaining",
        "anthropic-ratelimit-requests-reset",
    ),
    (
        "anthropic-ratelimit-tokens-remaining",
        "anthropic-ratelimit-tokens-reset",
    ),
    (
        "anthropic-ratelimit-input-tokens-remaining",
        "anthropic-ratelimit-input-tokens-reset",
    ),
    (
        "anthropic-ratelimit-output-tokens-remaining",
        "anthropic-ratelimit-output-tokens-reset",
    ),
];

fn bucket_reset_ms(
    headers: &http::HeaderMap,
    buckets: &[(&str, &str)],
    now: SystemTime,
) -> Option<u64> {
    let mut advertised = Vec::new();
    let mut exhausted = Vec::new();
    for &(remaining_header, reset_header) in buckets {
        let Some(value) = header_str(headers, reset_header) else {
            continue;
        };
        let Some(ms) = parse_reset_value(value, now) else {
            continue;
        };
        advertised.push(ms);
        if header_str(headers, remaining_header).and_then(parse_count) == Some(0) {
            exhausted.push(ms);
        }
    }
    if exhausted.is_empty() {
        advertised.into_iter().max()
    } else {
        exhausted.into_iter().max()
    }
}

fn header_str<'a>(headers: &'a http::HeaderMap, name: &str) -> Option<&'a str> {
    headers
        .get(name)
        .and_then(|value| value.to_str().ok())
        .map(str::trim)
        .map(|value| value.trim_matches('"'))
        .filter(|value| !value.is_empty())
}

fn parse_count(value: &str) -> Option<u64> {
    value.trim().trim_matches('"').parse().ok()
}

fn parse_milliseconds(value: &str) -> Option<u64> {
    ms_from_f64(value.trim().trim_matches('"').parse::<f64>().ok()?)
}

fn ms_from_f64(millis: f64) -> Option<u64> {
    if millis.is_finite() && millis >= 0.0 {
        Some(millis.round() as u64)
    } else {
        None
    }
}

fn parse_retry_after(value: &str, now: SystemTime) -> Option<u64> {
    let value = value.trim().trim_matches('"');
    if let Ok(seconds) = value.parse::<f64>() {
        return ms_from_f64(seconds * 1_000.0);
    }
    let date = httpdate::parse_http_date(value).ok()?;
    Some(duration_ms(date.duration_since(now).unwrap_or_default()))
}

fn parse_reset_value(value: &str, now: SystemTime) -> Option<u64> {
    let value = value.trim().trim_matches('"');
    if value.contains('-') || value.contains('T') || value.contains('t') {
        if let Some(timestamp_ms) = parse_rfc3339_millis(value) {
            let remaining = timestamp_ms.saturating_sub(unix_millis(now));
            return Some(remaining.max(0) as u64);
        }
    }
    if let Ok(number) = value.parse::<f64>() {
        // Unix-epoch seconds are >= 1e9; smaller values are delta seconds.
        if number >= 1_000_000_000.0 {
            let remaining = number * 1_000.0 - unix_millis(now) as f64;
            return ms_from_f64(remaining.max(0.0));
        }
    }
    parse_duration_ms(value, 1_000)
}

/// Extract a retry delay from a provider error body when the response
/// headers did not advertise one.
///
/// Recognises OpenAI/Anthropic-style `retry_after_ms` / `retry_after`
/// fields, Google RPC `RetryInfo.retryDelay` details, and snake/camel-case
/// variants nested under `error` or `response.error`.
pub fn retry_after_ms_from_body(body: &Value) -> Option<u64> {
    direct_retry_ms(body)
        .or_else(|| body.get("error").and_then(direct_retry_ms))
        .or_else(|| body.pointer("/response/error").and_then(direct_retry_ms))
        .or_else(|| retry_info_ms(body.pointer("/error/details")))
        .or_else(|| retry_info_ms(body.get("details")))
}

fn direct_retry_ms(value: &Value) -> Option<u64> {
    let object = value.as_object()?;
    for (key, default_unit_ms) in [
        ("retry_after_ms", 1_u64),
        ("retryAfterMs", 1),
        ("retry_after", 1_000),
        ("retryAfter", 1_000),
        ("retry_delay", 1_000),
    ] {
        let Some(field) = object.get(key) else {
            continue;
        };
        let parsed = match field {
            Value::Number(number) => number
                .as_f64()
                .and_then(|number| ms_from_f64(number * default_unit_ms as f64)),
            Value::String(text) => parse_duration_ms(text, default_unit_ms),
            _ => None,
        };
        if parsed.is_some() {
            return parsed;
        }
    }
    None
}

fn retry_info_ms(details: Option<&Value>) -> Option<u64> {
    for detail in details?.as_array()? {
        if let Some(ms) = detail.get("retry_after_ms").and_then(Value::as_u64) {
            return Some(ms);
        }
        let Some(delay) = detail.get("retryDelay") else {
            continue;
        };
        let parsed = match delay {
            Value::String(text) => parse_duration_ms(text, 1),
            Value::Number(number) => number
                .as_f64()
                .and_then(|number| ms_from_f64(number * 1_000.0)),
            _ => None,
        };
        if parsed.is_some() {
            return parsed;
        }
    }
    None
}

/// Parse a duration string into milliseconds.
///
/// Handles protobuf/Go duration spellings (`34s`, `1.5s`, `500ms`,
/// `6m0s`, `1h0m0s`) and prose units (`1.5 seconds`, `2 minutes`). A bare
/// number is interpreted with `default_unit_ms`.
fn parse_duration_ms(value: &str, default_unit_ms: u64) -> Option<u64> {
    let value = value.trim().trim_matches('"');
    if value.is_empty() {
        return None;
    }
    if let Ok(number) = value.parse::<f64>() {
        return ms_from_f64(number * default_unit_ms as f64);
    }
    let mut rest = value;
    let mut total = 0.0;
    let mut parsed_any = false;
    while !rest.is_empty() {
        let number_len = rest
            .find(|c: char| !(c.is_ascii_digit() || c == '.'))
            .unwrap_or(rest.len());
        if number_len == 0 {
            return None;
        }
        let number: f64 = rest[..number_len].parse().ok()?;
        rest = rest[number_len..].trim_start();
        if rest.is_empty() {
            return None;
        }
        let unit_len = rest
            .find(|c: char| c.is_ascii_digit() || c == '.')
            .unwrap_or(rest.len());
        let unit = rest[..unit_len].trim();
        rest = rest[unit_len..].trim_start();
        let multiplier = match unit {
            "ns" => 1e-6,
            "us" | "µs" | "μs" => 1e-3,
            "ms" => 1.0,
            "s" | "sec" | "secs" | "second" | "seconds" => 1_000.0,
            "m" | "min" | "mins" | "minute" | "minutes" => 60_000.0,
            "h" | "hr" | "hrs" | "hour" | "hours" => 3_600_000.0,
            _ => return None,
        };
        total += number * multiplier;
        parsed_any = true;
    }
    if parsed_any { ms_from_f64(total) } else { None }
}

/// Classify a provider response into the A4AA vocabulary and attach any
/// advertised retry delay. Used by `Error::provider`; the structured code
/// is consulted before the HTTP status so `insufficient_quota` is not
/// erased by the generic 429 mapping.
pub(crate) fn classify_provider_failure(
    status: Option<u16>,
    code: Option<&str>,
    message: &str,
    raw: Option<&Value>,
    headers: Option<&http::HeaderMap>,
) -> (Option<FailureClass>, Option<u64>) {
    let mut text = String::new();
    if let Some(code) = code {
        text.push_str(code);
        text.push(' ');
    }
    // A structured error body can carry both a generic `type` and a
    // specific `code`; the display selection keeps one of them, so
    // classification and the quota-hint upgrade consult the other too.
    if let Some(err) = raw.map(|v| v.get("error").unwrap_or(v)) {
        for key in ["code", "type"] {
            if let Some(extra) = err.get(key).and_then(Value::as_str) {
                if Some(extra) != code {
                    text.push_str(extra);
                    text.push(' ');
                }
            }
        }
    }
    text.push_str(message);

    // Classify every structured field the body carries: the display
    // selection keeps only one of `code`/`type`, and a transient class
    // (`RateLimited`/`ModelOverloaded`) must not mask a definitive
    // refusal like `insufficient_quota` or `PaymentRequired` on the
    // sibling field.
    let mut candidates: Vec<&str> = Vec::new();
    if let Some(code) = code {
        candidates.push(code);
    }
    if let Some(err) = raw.map(|v| v.get("error").unwrap_or(v)) {
        for key in ["code", "type"] {
            if let Some(extra) = err.get(key).and_then(Value::as_str) {
                if !candidates.contains(&extra) {
                    candidates.push(extra);
                }
            }
        }
    }
    let classes: Vec<FailureClass> = candidates.iter().filter_map(|c| classify_code(c)).collect();
    // Definitive structured classes win first; a definitive HTTP status
    // (401/402) still beats a transient body class like
    // `service_unavailable`, which otherwise masks an auth or payment
    // refusal as failover-eligible.
    let mut failure_class = classes
        .iter()
        .copied()
        .find(|c| !c.is_retryable())
        .or_else(|| {
            status
                .and_then(classify_status)
                .filter(|c| !c.is_retryable())
        })
        .or_else(|| classes.first().copied())
        .or_else(|| status.and_then(classify_status))
        .or_else(|| classify_refusal(&text).map(|(class, _)| class));

    // A transient-shaped result defaults to its status class, but an
    // explicit quota or billing signal must win: the account cannot
    // recover by waiting.
    if matches!(
        failure_class,
        Some(FailureClass::RateLimited | FailureClass::ModelOverloaded)
    ) && has_strong_quota_hint(&text)
    {
        failure_class = Some(FailureClass::QuotaExhausted);
    }

    let retry_after_ms = headers
        .and_then(retry_after_ms_from_headers)
        .or_else(|| raw.and_then(retry_after_ms_from_body))
        .or_else(|| classify_refusal(&text).and_then(|(_, ms)| ms));

    (failure_class, retry_after_ms)
}

fn classify_status(status: u16) -> Option<FailureClass> {
    match status {
        401 => Some(FailureClass::AuthExpired),
        402 => Some(FailureClass::QuotaExhausted),
        429 => Some(FailureClass::RateLimited),
        503 | 529 => Some(FailureClass::ModelOverloaded),
        _ => None,
    }
}

fn classify_code(code: &str) -> Option<FailureClass> {
    let code = code.trim().to_ascii_lowercase();
    if code.is_empty() {
        return None;
    }
    let compact: String = code
        .chars()
        .filter(|character| character.is_ascii_alphanumeric())
        .collect();

    let matches = |needles: &[&str]| {
        needles.iter().any(|needle| {
            code.contains(needle)
                || compact.contains(
                    &needle
                        .chars()
                        .filter(|character| character.is_ascii_alphanumeric())
                        .collect::<String>(),
                )
        })
    };

    if matches(&[
        "insufficient_quota",
        "quota_exceeded",
        "quota_exhausted",
        "billing",
        "credit_balance",
        "credits_exhausted",
        "spend_limit",
        "usage_limit",
        "service_quota_exceeded",
        "payment_required",
    ]) {
        return Some(FailureClass::QuotaExhausted);
    }
    if matches(&[
        "rate_limit",
        "ratelimit",
        "too_many_requests",
        "throttl",
        "resource_exhausted",
        "request_limit",
        "requests_per_minute",
        "concurrent_requests",
    ]) {
        return Some(FailureClass::RateLimited);
    }
    if matches(&[
        "overloaded",
        "model_overloaded",
        "engine_overloaded",
        "service_unavailable",
        "unavailable",
        "capacity_exceeded",
        "capacity_exhausted",
        "model_not_found",
        "model_not_available",
        "model_not_ready",
        "server_busy",
    ]) {
        return Some(FailureClass::ModelOverloaded);
    }
    if matches(&[
        "authentication",
        "unauthorized",
        "unauthenticated",
        "invalid_api_key",
        "invalid_token",
        "token_expired",
        "expired_token",
        "auth_expired",
        "unrecognized_client",
        "invalid_client_token",
        "invalid_signature",
        "not_authenticated",
        "login_required",
    ]) {
        return Some(FailureClass::AuthExpired);
    }
    None
}

fn has_strong_quota_hint(text: &str) -> bool {
    let text = text.to_lowercase();
    [
        "insufficient_quota",
        "insufficient quota",
        "quota_exceeded",
        "quota exceeded",
        "quota_exhausted",
        "quota exhausted",
        "usage limit",
        "usage_limit",
        "spend limit",
        "spend_limit",
        "billing",
        "credit balance",
        "out of credits",
        "credits exhausted",
        "payment required",
        "service quota",
    ]
    .iter()
    .any(|hint| text.contains(hint))
}

fn unix_millis(time: SystemTime) -> i64 {
    time.duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis().min(i64::MAX as u128) as i64)
        .unwrap_or(0)
}

fn duration_ms(duration: Duration) -> u64 {
    duration.as_millis().min(u64::MAX as u128) as u64
}

/// Parse an RFC 3339 timestamp (`YYYY-MM-DDTHH:MM:SS[.fraction](Z|±HH:MM)`)
/// into Unix milliseconds.
fn parse_rfc3339_millis(value: &str) -> Option<i64> {
    let bytes = value.as_bytes();
    if bytes.len() < 20 {
        return None;
    }
    let year = decimal(bytes, 0, 4)?;
    expect_byte(bytes, 4, b'-')?;
    let month = decimal(bytes, 5, 2)?;
    expect_byte(bytes, 7, b'-')?;
    let day = decimal(bytes, 8, 2)?;
    match *bytes.get(10)? {
        b'T' | b't' | b' ' => {}
        _ => return None,
    }
    let hour = decimal(bytes, 11, 2)?;
    expect_byte(bytes, 13, b':')?;
    let minute = decimal(bytes, 14, 2)?;
    expect_byte(bytes, 16, b':')?;
    let second = decimal(bytes, 17, 2)?;

    let mut index = 19;
    let mut millis = 0_i64;
    if bytes.get(index) == Some(&b'.') {
        index += 1;
        let start = index;
        while bytes.get(index).is_some_and(u8::is_ascii_digit) {
            index += 1;
        }
        if index == start {
            return None;
        }
        for offset in 0..3 {
            let digit = bytes
                .get(start + offset)
                .and_then(|byte| (*byte as char).to_digit(10))
                .unwrap_or(0);
            millis = millis * 10 + i64::from(digit);
        }
    }

    let offset_seconds = match *bytes.get(index)? {
        b'Z' | b'z' => {
            index += 1;
            0
        }
        sign @ (b'+' | b'-') => {
            let offset_hour = decimal(bytes, index + 1, 2)?;
            expect_byte(bytes, index + 3, b':')?;
            let offset_minute = decimal(bytes, index + 4, 2)?;
            if offset_hour > 23 || offset_minute > 59 {
                return None;
            }
            index += 6;
            let magnitude = offset_hour * 3_600 + offset_minute * 60;
            if sign == b'-' { -magnitude } else { magnitude }
        }
        _ => return None,
    };
    if index != bytes.len() {
        return None;
    }
    if !(1..=12).contains(&month)
        || !(1..=31).contains(&day)
        || hour > 23
        || minute > 59
        || second > 60
    {
        return None;
    }

    let days = days_from_civil(year, month, day);
    let seconds = days * 86_400 + hour * 3_600 + minute * 60 + second - offset_seconds;
    Some(seconds * 1_000 + millis)
}

fn decimal(bytes: &[u8], start: usize, len: usize) -> Option<i64> {
    let end = start.checked_add(len)?;
    let slice = bytes.get(start..end)?;
    if !slice.iter().all(u8::is_ascii_digit) {
        return None;
    }
    std::str::from_utf8(slice).ok()?.parse().ok()
}

fn expect_byte(bytes: &[u8], index: usize, expected: u8) -> Option<()> {
    (bytes.get(index) == Some(&expected)).then_some(())
}

/// Days since 1970-01-01 for a proleptic Gregorian civil date (Howard
/// Hinnant's `days_from_civil`).
fn days_from_civil(year: i64, month: i64, day: i64) -> i64 {
    let year = if month <= 2 { year - 1 } else { year };
    let era = if year >= 0 { year } else { year - 399 } / 400;
    let year_of_era = year - era * 400;
    let month_prime = (month + 9) % 12;
    let day_of_year = (153 * month_prime + 2) / 5 + day - 1;
    let day_of_era = year_of_era * 365 + year_of_era / 4 - year_of_era / 100 + day_of_year;
    era * 146_097 + day_of_era - 719_468
}

#[cfg(test)]
mod tests {
    use super::*;
    use http::HeaderValue;

    fn headers(pairs: &[(&str, &str)]) -> http::HeaderMap {
        let mut map = http::HeaderMap::new();
        for (name, value) in pairs {
            map.insert(
                http::HeaderName::from_bytes(name.as_bytes()).unwrap(),
                HeaderValue::from_str(value).unwrap(),
            );
        }
        map
    }

    fn at(seconds: u64) -> SystemTime {
        UNIX_EPOCH + Duration::from_secs(seconds)
    }

    #[test]
    fn failure_class_uses_the_a4aa_wire_spellings() {
        assert_eq!(FailureClass::QuotaExhausted.as_str(), "quota_exhausted");
        assert_eq!(FailureClass::RateLimited.as_str(), "rate_limited");
        assert_eq!(FailureClass::ModelOverloaded.as_str(), "model_overloaded");
        assert_eq!(FailureClass::AuthExpired.as_str(), "auth_expired");
    }

    #[test]
    fn refusal_metadata_serializes_to_stable_names() {
        let metadata = RefusalMetadata {
            failure_class: Some(FailureClass::QuotaExhausted),
            retry_after_ms: Some(12_000),
        };
        assert_eq!(
            serde_json::to_value(metadata).unwrap(),
            serde_json::json!({"failureClass":"quota_exhausted","retryAfterMs":12000})
        );
    }

    #[test]
    fn classify_refusal_matches_a4aa_vocabulary() {
        assert_eq!(
            classify_refusal("insufficient_quota: check your plan"),
            Some((FailureClass::QuotaExhausted, None))
        );
        assert_eq!(
            classify_refusal("429 Too Many Requests; retry-after: 30"),
            Some((FailureClass::RateLimited, Some(30_000)))
        );
        assert_eq!(
            classify_refusal("rate_limit_exceeded retry_after_ms=2500"),
            Some((FailureClass::RateLimited, Some(2_500)))
        );
        assert_eq!(
            classify_refusal("overloaded_error: retry after 1.5 seconds"),
            Some((FailureClass::ModelOverloaded, Some(1_500)))
        );
        assert_eq!(
            classify_refusal("401 unauthorized"),
            Some((FailureClass::AuthExpired, None))
        );
        assert_eq!(
            classify_refusal("529 service is overloaded"),
            Some((FailureClass::ModelOverloaded, None))
        );
        assert_eq!(classify_refusal("model produced a normal answer"), None);
        // Status matching is token-based: a token count is not an HTTP 429.
        assert_eq!(classify_refusal("used 1429 tokens"), None);
    }

    #[test]
    fn standard_retry_after_headers_are_milliseconds() {
        assert_eq!(
            retry_after_ms_from_headers(&headers(&[("retry-after", "30")])),
            Some(30_000)
        );
        assert_eq!(
            retry_after_ms_from_headers(&headers(&[("retry-after", "1.5")])),
            Some(1_500)
        );
        assert_eq!(
            retry_after_ms_from_headers(&headers(&[("retry-after-ms", "750")])),
            Some(750)
        );
        assert_eq!(
            retry_after_ms_from_headers(&headers(&[("x-ms-retry-after-ms", "1250")])),
            Some(1_250)
        );
    }

    #[test]
    fn retry_after_http_date_is_relative_to_now() {
        let now = at(1_700_000_000);
        let date = httpdate::fmt_http_date(now + Duration::from_secs(20));
        assert_eq!(
            retry_after_ms_from_headers_at(&headers(&[("retry-after", &date)]), now),
            Some(20_000)
        );
    }

    #[test]
    fn openai_reset_headers_prefer_the_exhausted_bucket() {
        // Request bucket exhausted: its reset wins over a later token reset.
        let map = headers(&[
            ("x-ratelimit-remaining-requests", "0"),
            ("x-ratelimit-reset-requests", "1s"),
            ("x-ratelimit-remaining-tokens", "0"),
            ("x-ratelimit-reset-tokens", "6m0s"),
        ]);
        assert_eq!(retry_after_ms_from_headers(&map), Some(360_000));

        // Only the request bucket is exhausted; the token reset is ignored.
        let map = headers(&[
            ("x-ratelimit-remaining-requests", "0"),
            ("x-ratelimit-reset-requests", "2s"),
            ("x-ratelimit-remaining-tokens", "5000"),
            ("x-ratelimit-reset-tokens", "6m0s"),
        ]);
        assert_eq!(retry_after_ms_from_headers(&map), Some(2_000));
    }

    #[test]
    fn anthropic_reset_timestamps_are_relative_to_now() {
        // 2023-11-14T22:13:20Z is Unix 1_700_000_000.
        let now = at(1_699_999_970);
        let map = headers(&[
            ("anthropic-ratelimit-requests-remaining", "0"),
            ("anthropic-ratelimit-requests-reset", "2023-11-14T22:13:20Z"),
        ]);
        assert_eq!(retry_after_ms_from_headers_at(&map, now), Some(30_000));
    }

    #[test]
    fn rfc3339_offsets_normalize_to_utc() {
        assert_eq!(parse_rfc3339_millis("1970-01-01T00:00:30Z"), Some(30_000));
        assert_eq!(
            parse_rfc3339_millis("1970-01-01T08:00:30+08:00"),
            Some(30_000)
        );
        assert_eq!(
            parse_rfc3339_millis("2023-11-14T22:13:20.250Z"),
            Some(1_700_000_000_250)
        );
        assert_eq!(parse_rfc3339_millis("not a timestamp"), None);
    }

    #[test]
    fn google_retry_info_details_are_parsed() {
        let body = serde_json::json!({
            "error": {
                "code": 429,
                "status": "RESOURCE_EXHAUSTED",
                "details": [{
                    "@type": "type.googleapis.com/google.rpc.RetryInfo",
                    "retryDelay": "34.5s"
                }]
            }
        });
        assert_eq!(retry_after_ms_from_body(&body), Some(34_500));
        assert_eq!(
            retry_after_ms_from_body(&serde_json::json!({"error":{"retry_after_ms":2500}})),
            Some(2_500)
        );
    }

    #[test]
    fn provider_classification_prefers_structured_codes() {
        let (class, ms) = classify_provider_failure(
            Some(429),
            Some("insufficient_quota"),
            "You exceeded your current quota",
            None,
            Some(&headers(&[("retry-after", "12")])),
        );
        assert_eq!(class, Some(FailureClass::QuotaExhausted));
        assert_eq!(ms, Some(12_000));

        let (class, _) =
            classify_provider_failure(Some(429), Some("rate_limit_error"), "slow down", None, None);
        assert_eq!(class, Some(FailureClass::RateLimited));

        let (class, _) = classify_provider_failure(None, None, "overloaded", None, None);
        assert_eq!(class, Some(FailureClass::ModelOverloaded));

        let (class, _) = classify_provider_failure(Some(529), None, "Overloaded", None, None);
        assert_eq!(class, Some(FailureClass::ModelOverloaded));
    }
}
