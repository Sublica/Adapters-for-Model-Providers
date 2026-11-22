# A4MP — Adapters For Model Providers

Type-safe Rust SDK and wire dialect codecs for connecting to model providers through their native access modes.

Each application normally pays the cost of reverse-engineering endpoints, auth flows, stream framing, tool-call shapes, and refusal semantics on its own. A4MP packages those protocol adapters into one independently versioned library with ~240 catalog profiles and pluggable host ports (`Transport`, `CredentialResolver`, `EffectHost`).

```toml
[dependencies]
a4mp = { version = "0.4", features = ["reqwest-transport"] }
```

## Key Capabilities

- **Canonical Rust SDK.** Unified request/output types and a first-class `Adapter` trait across chat, streaming chat, model discovery, embeddings, rerank, classification, moderation, images, audio, video, async jobs, and realtime sessions.
- **Explicit operation support.** Unsupported operations return `Error::Unsupported`, and `ConversionReport` records lossy mappings.
- **Native access modes.** API keys, bearer tokens, OAuth (PKCE authorization-code and device flows), AWS SigV4 cloud identity, and host-spawned external client subscriptions behind one API.
- **Provider catalog.** Declarative endpoints, aliases, regional variants, and templated per-resource URLs (Azure, Cloudflare, OCI). Hosts can register protocol adapters or bind explicit endpoints with `bind_target`.
- **Optional inbound wire conversion (`WireBridge`).** Accept OpenAI Chat Completions, OpenAI Responses, or Anthropic Messages requests, route them through any backend adapter, and encode replies back into the caller's dialect.

## Architecture & Host Ports

```text
your application ── canonical API ──> Adapter (per provider protocol)
                                        │  codecs: openai_chat, openai_responses,
                                        │  anthropic_messages, gemini_generate,
                                        │  bedrock_converse, cohere, ollama,
                                        │  openai_data, openai_media, openai_realtime
                                        │
                                        ▼
                            host ports: Transport (buffered + streaming),
                            DuplexChannel (realtime), CredentialResolver,
                            EffectHost (resources, processes, OAuth, timers)
```

A4MP runs in-process. Your application owns routing policy, listener sockets, and credential storage. `CredentialResolver` supplies credentials, and `Transport` sends upstream requests. The default `reqwest-transport` feature provides HTTP. The `realtime-ws` feature enables a `tokio-tungstenite` duplex channel. See [docs/integration-modes.md](docs/integration-modes.md) for codec layering details.

## Quickstart

```rust,no_run
use std::sync::Arc;
use a4mp::{api::*, auth::*, catalog::*, effects::EffectHost, transport::ReqwestTransport};

# async fn example() -> Result<(), a4mp::api::Error> {
# let resolver = Arc::new(NoCredentials);
# struct HostEffects;
# impl EffectHost for HostEffects {}
# let effects = Arc::new(HostEffects);
let client = Client::new(
    Catalog::with_builtin_adapters(),
    Arc::new(ReqwestTransport::new()),
    resolver,          // your CredentialResolver impl
)
.with_effects(effects); // your EffectHost impl

// Any catalog provider, alias, or explicit target.
let adapter = client.bind_provider(
    "anthropic",                      // or "deepseek", "kimi", "kilo", …
    None,                             // profile's preferred protocol
    None,                             // region
    AuthKind::ApiKey,
)?;

let output = adapter.chat(
    ChatRequest {
        model: "claude-sonnet-4-5".into(),
        messages: vec![Message::text(Role::User, "Hello")],
        ..Default::default()
    },
    &RequestControl::default(),
).await?;
# Ok(())
# }
```

Templated and local profiles (`azure`, `ollama`, `lmstudio`, `omlx`,
privatemode's `local-proxy` region, …) declare `{name}`/`{endpoint}`
placeholders instead of fixed addresses; bind them through
`client.bind_provider_with(provider, protocol, region, auth, &vars)`
with a vars map carrying the runtime `endpoint` URL and any
per-resource atoms. `http` binds only toward private or loopback
authorities (`localhost`, a loopback/private/link-local IP, or an
`.internal` name resolved by the machine's own DNS); every endpoint —
templated or literal — is refused in cleartext to a public host.

Streaming, media, jobs and realtime follow the same pattern — see
`src/api.rs` for the canonical types and each adapter's documented
coverage.

## Refusals and retry delays

A provider rejection is more than an error string. `Error::Provider`
carries the A4AA-aligned `failure_class` (`quota_exhausted`,
`rate_limited`, `model_overloaded` or `auth_expired`) and, when the
response advertised one, a `retry_after_ms` delay:

```rust,no_run
# use a4mp::*;
# async fn example(adapter: &dyn Adapter) -> Result<(), Error> {
# let req = ChatRequest::default();
# let ctrl = RequestControl::default();
match adapter.chat(req, &ctrl).await {
    Err(error) => {
        if let Some(class) = error.failure_class() {
            // Pick a recovery policy without matching vendor wording.
            eprintln!("refused: {class}");
        }
        if let Some(delay_ms) = error.retry_after_ms() {
            // Back off for the provider's advertised window.
            eprintln!("retry in {delay_ms} ms");
        }
    }
    Ok(_output) => { /* … */ }
}
# Ok(())
# }
```

Parsing covers the standard `Retry-After` forms (delta seconds and
HTTP-date), explicit millisecond headers, OpenAI/Anthropic rate-limit
reset headers and Google's `RetryInfo.retryDelay` body detail. The
`refusal` module exposes the same parsers directly for hosts that keep
their own transport loop.

### One retry decision for a gateway

`Error::retry_metadata()` turns a provider rejection into the shape a
router can consume without re-deriving policy from status codes:

```json
{
  "failureClass": "rate_limited",
  "retryAfterMs": 30000,
  "retryable": true,
  "retrySafety": "safe",
  "backoffMs": 30000
}
```

`failureClass` and `retryAfterMs` keep the A4AA spellings. `retryable`
means the class is transient (`rate_limited` or `model_overloaded`), so
another attempt or route can succeed. `retrySafety` is the billing
boundary: `safe` means the provider did not accept or bill the work;
`unsafe` means it may have. `backoffMs` is the delay to apply before the
next attempt — the advertised delay, or a class default (1 s for a rate
limit, 2 s for an overload). It is absent when the class is not
retryable, even if the provider advertised a reset time.

429 maps to `rate_limited`; 503 and 529 both map to `model_overloaded`
with identical retry fields, so a router never has to special-case two
overload statuses. `RetryMetadata::should_retry()` is true only when the
failure is transient *and* replay-safe; `failover_eligible()` reports
the transient half alone, leaving the route decision with the host.

## Cached model discovery

`Adapter::models` reports live account state. A host that keeps a model
directory can store it in `catalog::ModelCatalogCache`: reading a snapshot
is a local lookup that never starts or waits on a request, so a cold start
returns `Empty` immediately. Discovery stays caller-driven and
single-flight, and readers keep the previous snapshot (marked stale) for
the whole refresh:

```rust,no_run
# use std::time::{Duration, SystemTime};
# use a4mp::*;
# async fn example(adapter: &dyn Adapter, ctrl: &RequestControl) -> Result<(), Error> {
let cache = a4mp::catalog::ModelCatalogCache::new(Duration::from_secs(300));

// Cold start: a local read, no network request.
let snapshot = cache.snapshot(SystemTime::now());
if snapshot.needs_refresh() {
    if let Some(claim) = cache.try_claim_refresh(SystemTime::now()) {
        match adapter.models(ctrl).await {
            Ok(models) => {
                claim.complete(models, SystemTime::now());
            }
            Err(_) => {
                // Keep the stale (or empty) snapshot; the slot is freed.
                claim.abandon();
            }
        }
    }
}
# Ok(())
# }
```

A snapshot expires at exactly `fetched_at + ttl` (a zero TTL expires
immediately). A successful discovery that returns no models is still a
fresh snapshot; only a cache with no completed discovery is `Empty`.
Dropping a claim releases the refresh slot without replacing the previous
directory, so a failed or cancelled discovery cannot erase known models.

## Native capability matrices

`Adapter::capabilities` describes the bound target's native surface instead
of a lowest-common-denominator feature list: declared parameters (typed or
extension-carried), input/output modalities, thinking and cache behavior,
and the wire tool-call shape. Parameters without a typed field remain
reachable through request `extensions`; nothing is removed to satisfy a
cross-vendor intersection.

```rust,no_run
# use a4mp::*;
# async fn example(adapter: &dyn Adapter) -> Result<(), Error> {
let matrix = adapter.capabilities();
let _effort = matrix.thinking.control_parameter.as_deref();
let _native = matrix.accepts_parameter("reasoning_effort");
let _tools = &matrix.tool_calls.format;

// Latency and cost labels are open extension slots, not a closed enum.
let routed = matrix
    .with_label(LATENCY_LABEL, "low")
    .with_label(COST_LABEL, "premium");
let _wire = serde_json::to_value(&routed).unwrap();
# Ok(())
# }
```

`ModelInfo` uses the same open contract: `id` and `ownedBy` are canonical and
every provider-native field is preserved in `extensions` (flattened when
serialized). A gateway can forward or store model metadata without a schema
change.

A canonical chat stream always ends with exactly one terminal event:
`Finished` when the provider's terminator arrived, or `Interrupted` when the
body ended first. `Interrupted` carries a normalized `InterruptCause` and
`incomplete_tool_calls`, so a truncated tool call is never mistaken for a
complete one; an in-band rate-limit error stays an `Error::Provider` with
`retry_metadata()`. The host still decides whether to stay, retry or fail
over.

## Coverage & Verification

Provider profiles declare documented access surfaces; operation coverage varies by provider and returns `Error::Unsupported` where a surface does not exist. Per-provider details live in `src/catalog/profiles/`.

The workspace test suite verifies codecs, framing, signing, and adapter behavior against deterministic offline fixtures.

## License

Apache-2.0. See [LICENSE](LICENSE).
