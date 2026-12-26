# Changelog

All notable changes to `a4mp` are recorded here. Versions follow
[Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added

- Provider rejections now carry the A4AA-aligned refusal vocabulary:
  `FailureClass::{QuotaExhausted, RateLimited, ModelOverloaded,
  AuthExpired}` with the wire spellings `quota_exhausted`,
  `rate_limited`, `model_overloaded` and `auth_expired`. `Error` exposes
  `failure_class()`, `retry_after_ms()` and `refusal()`.
- `Error::retry_metadata()` and `refusal::RetryMetadata` expose one
  gateway-facing retry/failover decision: the A4AA `failureClass` /
  `retryAfterMs` pair, a `retryable` flag for the transient classes
  (`rate_limited`, `model_overloaded`), the `retrySafety` billing
  boundary, and an effective `backoffMs` (the advertised delay or a
  class default). 429 maps to `rate_limited`; 503 and 529 both map to
  `model_overloaded` with identical retry fields. `RetryMetadata::should_retry()`
  requires transient plus replay-safe, while `failover_eligible()` reports
  the transient half alone. The shape serializes camelCase with
  `safe`/`unsafe` enum values.
- `refusal` module: `classify_refusal` (the same text matcher as A4AA),
  `retry_after_ms_from_headers` and `retry_after_ms_from_body`. Header
  parsing covers `Retry-After` delta seconds and HTTP-dates,
  `Retry-After-MS` / `x-ms-retry-after-ms`, OpenAI
  `x-ratelimit-reset-requests` / `-tokens`, Anthropic
  `anthropic-ratelimit-*-reset` timestamps, and generic
  `x-ratelimit-reset`; body parsing covers Google RPC
  `RetryInfo.retryDelay` and explicit `retry_after(_ms)` fields.
- Every provider adapter now passes the real response headers into its
  status-error path, so 429/529 responses retain the advertised retry
  delay instead of dropping it with the response.
- `catalog::ModelCatalogCache` caches `Adapter::models` results with
  TTL-based `CatalogFreshness::{Empty, Fresh, Stale}` expiry and
  caller-driven, single-flight refresh. Snapshot reads are local and never
  start or await discovery, so cold start cannot block on a provider;
  readers keep the previous snapshot while a refresh is in flight.
- Golden streaming codec fixtures (`tests/codec_golden.rs` and
  `tests/fixtures/codec_golden/`) for OpenAI Chat Completions, Anthropic
  Messages, Gemini generateContent and DeepSeek's OpenAI-compatible
  surface. The suite pins reasoning/thinking deltas and signatures,
  prompt-cache breakpoints and accounting (`cached_tokens`,
  `cache_read_input_tokens`, `prompt_cache_hit_tokens`,
  `cachedContentTokenCount`) and provider-native usage extensions.
- `capabilities::CapabilityMatrix` and `Adapter::capabilities()` expose each
  protocol's native capability surface: typed and extension-carried
  parameters, input/output modalities, thinking and prompt-cache behavior,
  and the tool-call wire shape. `LATENCY_LABEL` / `COST_LABEL` and arbitrary
  extension slots are open provider/host vocabulary, and the matrix
  serializes for gateway consumption. Nothing is trimmed to a cross-vendor
  intersection.
- `ModelInfo` is the extensible model-metadata contract: `id`/`ownedBy` are
  canonical, every provider-native field rides `extensions`, and
  serialization flattens unknown keys so they survive a gateway round trip.
  `ModelInfo::extension`/`set_extension` query the slots directly.
- Canonical chat streams now end with exactly one terminal event:
  `StreamEvent::Finished` when the provider terminator arrived, or
  `StreamEvent::Interrupted { cause, incomplete_tool_calls }` when the body
  ended first. `InterruptCause` normalizes SSE, NDJSON and event-stream
  endings; `Error::interrupt_cause()` gives the same vocabulary to an `Err`
  item. A tool call still streaming arguments is reported as incomplete,
  and the wire bridge forwards an interrupted stream as a dialect error
  frame rather than a completed answer.

### Changed

- **Breaking:** `Error::Provider` gained `failure_class` and
  `retry_after_ms` fields. Callers that construct the variant literally
  must set them (`None` when synthesizing an error); pattern matches can
  keep using `..`.

### Fixed

- Anthropic Messages request decoding now reports `cache_control` and
  other per-block hints on top-level `system` text blocks as
  dialect-bound losses instead of dropping them without a report.
- OpenAI Chat Completions streaming now emits `Usage` before the terminal
  `Finished` event even when the provider sends usage in a later
  empty-choices chunk, and flushes one terminal event when a local server
  closes without `finish_reason`/`[DONE]`. This matches the Ollama,
  Anthropic, Gemini and Responses decoders.
- `SseDecoder::feed` drains complete frames before applying the 8 MiB
  frame cap, so one large transport chunk of many small frames decodes
  normally. The cap now binds each individual event: both a residual
  unterminated frame and one complete frame above the cap are
  `Error::UpstreamProtocol` (retry-unsafe) rather than a retry-safe local
  protocol error or an accepted multi-megabyte event.
- `Error`'s manual `Debug` projection redacts the provider `code`,
  `message` and raw response body; the code is copied verbatim from the
  upstream `error.type`/`error.code` field, so it is not trusted to be a
  bounded enum. Callers that need them match on `Error::Provider` or use
  `Display`.
- The default `EffectHost::present_url` error no longer interpolates the
  authorization URL, so `state`, PKCE values and device user codes cannot
  reach displayed or logged errors.
- `ReqwestTransport` strips the request URL from `reqwest` errors before
  converting them, so a credential in a caller URL query is not echoed by
  `TransportError`.
- The catalog ships one OCI authority: the `oci-generativeai`/`oci-genai`
  aliases now resolve to the single `oci` profile whose
  `OpenAiChatCompletions` target is the literal `/openai/v1` endpoint.
  The conflicting `/20231130` profile is removed.

### Tests

- `tests/loopback_http.rs` exercises the OpenAI, Anthropic and Gemini
  provider adapters through real loopback HTTP sockets rather than the
  in-memory transport. The suite covers byte-chunked SSE streams, chunked
  tool-call arguments, stop-sequence termination, upstream 429/401/529/503
  rejection metadata, credential redaction and pre-dispatch unsupported
  capability failures without external network access.

## [0.4.0] - 2026-11-07

### Changed

- **Breaking:** `Catalog::new` now returns `Result<Catalog, Error>`.
  Registration is fail-closed: a duplicated canonical id, an alias
  claimed by two profiles, or an alias spelling another profile's
  canonical id is an `Error::Protocol` collision instead of a silent
  overwrite.
- **Breaking:** `OAuthClient` has a new public field, `endpoint_headers`,
  carrying provider-required headers on device and token endpoint posts.
  Struct literals must set it (`http::HeaderMap::new()` when none are
  needed); `broker::copilot_oauth_client` uses it for GitHub's
  `Accept: application/json` negotiation instead of a private form-post
  variant.
- **Breaking:** `SseDecoder::feed` now returns
  `Result<Vec<SseEvent>, Error>` and refuses a buffered frame larger than
  8 MiB with `Error::Protocol`; `SseStream` surfaces that error and ends.
  Separator scanning resumes where the previous feed stopped instead of
  rescanning the buffer.
- **Breaking:** `WireBridge::chat_stream` now returns `BridgeEventStream`,
  a stream of `Result<SseEvent, Error>` whose `report()` and
  `drain_losses()` expose request-decode and frame-time encode losses.
- `JobHandle::check_binding` and `JobHandle::check_path_id` let adapters
  refuse a handle minted for another provider or protocol, or an `id`
  that is not a safe path segment, before it reaches a request path.
- `Transport::open_channel`'s default now reports the new
  `TransportError::Unsupported`, which is `RetrySafety::Safe` because
  nothing was dispatched.
- **Behavior change:** the builtin local-server profiles — `omlx`,
  `mlx-serve`, `atomic-chat`, `ollama` (native and OpenAI-compatible
  targets) and `lmstudio` — plus privatemode's `local-proxy` region no
  longer carry compiled-in addresses. Their base URLs are
  `{endpoint}`/`{endpoint}/v1` templates, so they bind through
  `bind_provider_with` with an `endpoint` variable holding the runtime
  URL; `bind_provider` on them now fails with `Error::Protocol` naming
  `{endpoint}`.

### Fixed

- A process-backed external adapter stream now registers its
  cancellation waker on every poll, so cancelling a request whose
  process output is already pending wakes the stream, terminates the
  process and ends with `Error::Cancelled`.
- One endpoint policy now covers every materialization path — literal
  base URLs, `{name}` atoms and leading `{endpoint}` URLs alike:
  `https` binds anywhere, `http` binds only toward private or loopback
  authorities, and cleartext to a public host is refused with a
  distinct message naming the accepted classes. A leading `{name}`
  variable's value is validated by `check_endpoint_var` rather than
  re-parsed inline, so the two value classes share one check.
- Caller-supplied `http` endpoints are confined to private and loopback
  hosts — loopback, RFC1918, link-local, CGNAT `100.64/10`,
  `localhost`, `.localhost` and `.internal` — so credential-bearing
  traffic cannot go cleartext to a public address; named private hosts
  are trusted to the operator's own resolver, while spoofable classes
  (mDNS `.local`, search-domain single labels, arbitrary `.lan` zones)
  are not accepted. `https` endpoints bind anywhere and embedded
  credentials remain refused. A credential-bearing `http` bind (every
  `AuthKind` but `None`) is further confined to literal authorities —
  a private/loopback IP literal or `localhost`/`*.localhost` — because
  a named private host resolves through the operator's DNS and can
  answer a public address; named hosts bind over `http` only without
  credentials. Variables a target's template does not
  name stay inert, so one shared vars map can feed several targets, and
  trailing slashes on an `endpoint` value no longer yield `//v1` paths.

- `WireBridge::chat_stream` now creates one stream encoder and uses it for
  both the preamble and the rest of the stream. Responses streams therefore
  announce the same response id in `response.created`, `response.in_progress`
  and `response.completed`.
- `AnthropicStreamEncoder` closes every still-open content block and defers
  `message_stop` to `finish()`, so a canonical stream that ends at `Finished`
  (or without one) produces balanced block frames and any post-`Finished`
  usage is emitted before the terminator.
- `DeviceGrant`, `HttpRequest`, `HttpResponse` and `ProcessSpec` now have
  manual `Debug` implementations. Device/user codes, the raw
  device-authorization response, credential-bearing headers, request and
  response bodies, process argument values and environment values are
  redacted; non-secret metadata stays visible for diagnostics.
  `ProcessSpec`'s `Debug` also shows only the program's file name and
  redacts the working directory, so a host that logs a spec does not reveal
  the local account or workspace layout through absolute paths.
- The `Credential::Cloud` redaction test uses a non-PEM private-key marker as
  its synthetic secret, so the deterministic privacy scan no longer mistakes
  the test fixture for a real private key.

### Tests

- Bridge-level Responses coverage asserts one response id across the preamble
  and terminal frame.
- Anthropic stream coverage asserts balanced `content_block_start` /
  `content_block_stop` frames when a part is open at `Finished` or at stream
  end, and asserts `message_stop` stays last when usage follows `Finished`.
  A bridge-level test relays an OpenAI Chat-shaped canonical stream (no
  `PartFinished`) to an Anthropic client and checks block balancing.
- Endpoint-template coverage parametrizes a `bind_provider_with` pass
  over every converted local profile — `/v1` paths on chat surfaces,
  the bare endpoint on Ollama's native dialect, privatemode's
  region-selected `local-proxy` — plus trailing-slash normalization,
  public-IP `http` refusal (TEST-NET-3), private-host `http`
  acceptance, and shared vars maps carrying keys for sibling targets.
  Literal `base_url` paths are covered by the same policy — a private
  IP literal binds, a `{name}` atom expanding onto `.internal`
  materializes, and a public IP literal fails with the cleartext
  message — and credential-bearing `http` binds are refused toward
  spoofable named hosts (`.internal`) while literal IPs, `localhost`
  and any `https` endpoint still bind under every credential kind.

## [0.3.2] - 2026-10-25

### Fixed

- Gemini provider errors decoded from a 2xx response body or stream frame now
  report `RetrySafety::Unsafe`, including 429-shaped error envelopes and
  blocked prompts. Retrying such a response can resend the prompt and re-bill
  work the provider already accepted. Non-2xx `http_error` responses keep their
  status-based classification because the HTTP status itself proves rejection
  before acceptance.
- `Credential` now has a manual `Debug` implementation. Cloud-identity context
  fields whose names denote secrets (`session_token`, `secret_access_key`,
  `secretAccessKey`, `private_key`, …) are redacted recursively, so a host that
  logs a resolved or rejected credential cannot leak an AWS STS session token.
  Non-secret mechanism metadata such as `region` and `service` stays visible.

### Tests

- Post-2xx Gemini error envelopes are covered on chat, streaming, image and
  long-running-operation submit paths, while real non-2xx rejections remain
  `Safe`.
- `Credential::Cloud` debug output is tested for redaction at nested depth,
  including camelCase and snake_case secret keys.

## [0.3.1] - 2026-10-25

### Fixed

- `Error::Cancelled`, the new `Error::UpstreamProtocol`, and
  `TransportError::Cancelled` now report `RetrySafety::Unsafe`. These
  failures can surface after a request reached the provider, so an automatic
  retry could repeat billed input and output work.
- Post-dispatch response, stream, OAuth-token, broker and batch-status
  protocol violations now use `Error::UpstreamProtocol`. Local pre-dispatch
  validation (`Error::Protocol`, conversion, credentials, unsupported
  operations) and explicit provider rejections remain `Safe`.
- `RetrySafety` and error documentation now describe the boundary in billing
  terms: `Safe` means the provider did not accept or bill the work.

### Tests

- Contract coverage for cancelled transport errors, `Error::Cancelled`,
  local `Error::Protocol` (including a real wire-decoder failure) and
  `Error::UpstreamProtocol`, plus a real-socket transport test that cancels
  after the request has been dispatched.
- The README quickstart now uses the current `Client`, `Catalog`,
  `ChatRequest` and `RequestControl` APIs, and is compiled as a doctest so
  it cannot drift again.

## [0.3.0] - 2026-10-25

### Changed

- **Breaking:** `oauth::pkce()` now returns
  `Result<(Secret, String), Error>` instead of a bare tuple. Callers must
  handle entropy failure:

  ```rust
  let (verifier, challenge) = a4mp::oauth::pkce()?;
  ```

  `oauth::code_flow` keeps its signature and propagates the failure itself.

### Fixed

- OAuth PKCE and `state` generation no longer panic when the OS entropy
  source fails. `oauth::code_flow` returns `Error::Credential` before
  presenting an authorization URL, so a failed entropy read cannot yield a
  weak verifier or state value.

## [0.2.2] - 2026-10-25

### Fixed

- Responses stream decoding backfills text, reasoning, refusal and tool
  arguments from terminal `.done` or item payloads when no non-empty delta
  was observed; empty leading deltas no longer suppress the backfill.

### Documentation

- Stream examples emit the preamble and finish frames, and name the
  transport + auth layer correctly.

## [0.2.1] - 2026-10-25

### Fixed

- Responses stream decoding backfills text, reasoning and tool arguments
  when a provider sends only `.done` payloads, and synthesizes tool
  identity from the terminal `function_call` item.
- The Responses `stop` field reports one conversion loss instead of two.
- Shared one data-URI media parser between the Chat and Responses wire
  dialects.

### Documentation

- Corrected SDK and integration samples (tuple decode, model argument,
  event vector, 0.2 pins).

### Tests

- Added done-only stream coverage, a duplicate-loss regression and a real
  trailing-SSE-frame assertion in place of a tautological one.

## [0.2.0] - 2026-10-25

### Added

- Canonical `ChatRequest::parallel_tool_calls`, emitted by the Chat,
  Responses and Anthropic request builders and decoded by the Chat and
  Anthropic inbound codecs.
- OpenAI Responses inbound wire dialect: request items, response objects
  and `response.*` stream frames through canonical types.

### Changed

- Upgraded `rand` from 0.8 to 0.9, using `TryRngCore` for `OsRng` fills.

## [0.1.0] - 2026-10-25

### Added

- First public release: typed provider adapters, the provider catalog,
  OAuth/PKCE/device and SigV4 authentication, and optional wire codecs.
