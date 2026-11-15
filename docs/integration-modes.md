# Integration modes

One way to consume this crate: **SDK — embed it**. `a4mp` is a codec and
transport library — canonical request/response types, per-provider wire
decoders/encoders, transports and credential resolution. It has no daemon
surface, so there is no sidecar mode.

## SDK — embed the crate

```toml
[dependencies]
a4mp = "0.4"               # default-features = false drops the reqwest transport
```

```rust
// Canonical middle: decode the client's dialect, build the upstream's.
let (request, decode_report) = a4mp::wire::decode_chat_request(dialect, &body)?;
let upstream_body = a4mp::protocols::anthropic_messages::build_request(&request)?;
let output = a4mp::protocols::anthropic_messages::decode_response(&resp_body)?;
let (client_body, encode_report) =
    a4mp::wire::encode_chat_output(dialect, &output, &request.model);

// Streaming: upstream decoder → canonical StreamEvent → client encoder.
let events: Vec<a4mp::StreamEvent> = upstream_decoder.decode(&sse_event)?;
let mut client_encoder = a4mp::wire::stream_encoder(dialect, &request.model);
let mut frames = client_encoder.preamble();
for event in &events {
    frames.extend(client_encoder.encode(event));   // → client SSE frames
}
frames.extend(client_encoder.finish());            // terminator frame(s)
```

Layers, top to bottom (depend only on what you use):

- `wire` — client-facing dialect codecs (OpenAI-Chat, OpenAI Responses,
  Anthropic); `default-features = false` drops the HTTP client, while
  `RequestControl` still links tokio-util's cancellation token.
- `protocols` — upstream provider request builders + response/stream
  decoders for Chat, Responses and Anthropic.
- `transport` + `auth` — optional async adapter layer (`Adapter`,
  `Transport`, `CredentialResolver`) for hosts that don't bring their own.

A gateway that routes around a refusal should read
`Error::retry_metadata()` rather than match HTTP statuses. The exported
`RetryMetadata` keeps the A4AA `failureClass` / `retryAfterMs` pair and adds
`retryable`, `retrySafety` and `backoffMs`; 429 is `rate_limited`, while 503
and 529 are both `model_overloaded`. Use `should_retry()` for a same-route
replay and `failover_eligible()` for the transient half when choosing a
different route.

### Capability facts and interruption outcomes

`Adapter::capabilities()` returns a serializable native matrix (declared
parameters, modalities, thinking, cache, tool-call shape, plus open
`extensions` slots including `LATENCY_LABEL` / `COST_LABEL`). It is
descriptive, not restrictive: provider-native parameters without a typed
field travel through request `extensions`, so routing policy can compare
capabilities instead of assuming a common minimum.

Streaming relay should treat `StreamEvent::Interrupted` as a real outcome,
not as a terminator equivalent to `Finished`. It carries an
`InterruptCause` and an `incomplete_tool_calls` flag; a truncated tool call
must not be replayed as complete. In-band rate limits stay
`Error::Provider`, so `retry_metadata()` remains the routing input.

## Skills

- `skills/sdk/` — embedding guidance (canonical types, codec layering,
  stream relay, feature flags).
