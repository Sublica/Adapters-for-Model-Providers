# A4MP — Adapters For Model Providers

One Rust foundation for talking to model providers — all of them, through
every access mode they actually offer, without re-deriving each provider's
wire quirks inside every application that wants to use them.

Provider compatibility is a one-time cost that keeps being paid again and
again: each application reverse-engineers endpoints, auth flows, stream
framing, tool-call shapes and error semantics on its own. A4MP collects
that work into a single, independently versioned library. Applications
depend on a released version; routine application changes stop being a
risk to provider integrations.

```toml
[dependencies]
a4mp = { version = "0.4", features = ["reqwest-transport"] }
```

## What it is

- **A native Rust SDK.** Canonical request/output types and a first-class
  `Adapter` trait per operation family — chat, streaming chat, model
  discovery, embeddings, rerank, classification, moderation, images,
  audio, video, asynchronous jobs and realtime sessions.
- **An explicit-unsupported policy.** When a provider has no surface for
  an operation, the adapter returns `Error::Unsupported`. Nothing is
  silently emulated through chat, and representable-but-lossy mappings
  are surfaced through `ConversionReport` rather than swallowed.
- **Every access mode.** API keys, bearer tokens, OAuth (PKCE
  authorization-code and device flows), cloud identity (AWS SigV4 today),
  and external client/plugin-backed subscriptions that run through
  host-spawned processes — all behind the same canonical API.
- **A provider catalog.** ~240 declarative profiles with official
  endpoints, aliases, auth modes and provenance — including regional
  variants and per-resource templated endpoints (Azure resource names,
  Cloudflare account IDs, OCI regions). Provider identity is open-ended;
  any `Protocol`-registered family and any `bind_target` endpoint works.
- **Optional inbound wire conversion.** Gateway consumers can accept
  client requests already shaped like OpenAI Chat Completions, OpenAI
  Responses or Anthropic Messages, run them through *any* backend
  adapter, and answer in the dialect the client spoke — via
  `WireBridge`.

## What it is not

- Not a gateway server. It listens on no port, manages no local service,
  and picks no provider for you.
- Not a credential vault. `CredentialResolver` is a host port; the
  library never stores, logs, or silently reads another application's
  login state.
- Not a port of any existing project. The implementation is written
  against provider documentation and protocol behavior; reference
  projects informed the coverage map only.

## Architecture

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

Everything side-effecting is a host port. The default `reqwest-transport`
feature provides HTTP; `realtime-ws` adds a tokio-tungstenite duplex
channel. Swap in your own to control pooling, proxies, or runtimes.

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

## Coverage status

Provider profiles are declarative data with documented endpoints; binding
one asserts a supported access surface, not live availability. Operation
coverage varies by provider surface — every adapter documents what it
implements and returns `Error::Unsupported` for the rest. Per-provider
details live in `src/catalog/profiles/`; per-adapter decisions are in the
module docs of each provider file.

The test suite verifies codecs, framing, signing and adapter behavior
against deterministic fixtures — it does not spend money calling live
services. Live verification is a separate, explicitly authorized step.

## License

Apache-2.0. See [LICENSE](LICENSE).
