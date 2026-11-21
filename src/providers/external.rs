//! The external-client access lane: reach provider models through a
//! host-spawned client process.
//!
//! Some subscriptions are reachable only through a provider's own CLI or
//! agent binary — editor/agent CLIs, ACP-style servers, plugin shims.
//! This module is the adapter for that lane: `AuthKind::External`
//! declares the dependency, [`EffectHost::spawn`] runs the process under
//! host control, and a [`ClientProtocol`] describes the client's IPC.
//!
//! The custody boundary is deliberate: the client binary carries its own
//! login. The library never extracts, refreshes or relays that credential
//! — it encodes a request, feeds it to the process and decodes the
//! output. `Credential::None` is the only material the resolver may
//! return for these targets; anything else is refused because there is
//! no honest channel to attach it to a spawned process.
//!
//! Layer split: the foundation (this module) owns byte framing, part
//! lifecycle and process lifecycle; each client protocol owns only its
//! IPC semantics. [`JsonLinesProtocol`] covers the dominant shape —
//! newline-delimited JSON requests in, newline-delimited JSON events out
//! (the ACP/Copilot-CLI family). One process serves one operation.

use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};

use base64::{Engine, engine::general_purpose::STANDARD as BASE64};
use futures_core::Stream;
use serde_json::{Value, json};
use tokio_util::sync::{CancellationToken, WaitForCancellationFutureOwned};

use crate::api::*;
use crate::auth::{AuthKind, Credential, CredentialResolver, CredentialScope};
use crate::effects::{EffectHost, Process, ProcessSpec, ProcessTerminator, ResourceRef};
use crate::transport::Transport;

/// Bytes of diagnostic process output the session retains for error
/// reporting (the merged stdout/stderr tail — `Process` cannot separate
/// the two pipes, so the tail is the raw output tail).
const DIAGNOSTIC_TAIL: usize = 4096;
/// How much of the tail surfaces in a `Provider` error message.
const TAIL_SNIPPET: usize = 512;

/// How the foundation splits process output before handing frames to
/// [`ClientProtocol::decode`]. The mechanism lives here so a protocol
/// implementation only maps complete frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ClientFraming {
    /// Newline-delimited frames (JSONL/NDJSON — the ACP/Copilot-CLI
    /// shape). Lines may split across arbitrary chunk boundaries;
    /// `\r\n` is accepted; empty lines are skipped.
    Lines,
    /// The entire process output is one frame, delivered once at
    /// end-of-stream — for one-shot clients that take the request via
    /// argv or a single stdin write and print one result.
    Whole,
}

/// The per-client IPC contract for an external client process.
///
/// Implementations describe how the client is launched, how a
/// `ChatRequest` becomes stdin bytes, and how a complete output frame
/// becomes canonical events. `decode` and `finish` take `&self` on
/// purpose: all incremental state (partial frames, part indices, output
/// tail) is the foundation's per-process session state, so one protocol
/// object is safe under concurrent requests.
pub trait ClientProtocol: Send + Sync {
    /// The declared protocol-family name. `ServiceTarget::protocol` must
    /// be `Protocol::Other(name)` with this name for the adapter to
    /// bind — the gate tying the target's wire family to this client.
    fn name(&self) -> &str;

    /// How to launch the client for `model`: requirement string the
    /// host checks (e.g. `"cursor-agent >= 1.2"`), program and argv.
    fn spec(&self, model: &str) -> ProcessSpec;

    /// The stdin frames to write after spawn. Empty for clients that
    /// take the request via argv or environment only. Frames are sent
    /// in order before output is drained.
    fn encode(&self, req: &ChatRequest) -> Result<Vec<bytes::Bytes>, Error>;

    /// Map one complete output frame (per `framing()`) into canonical
    /// events appended to `out`. Implementations tolerate client
    /// diagnostics on the merged stream by skipping or surfacing them
    /// as `StreamEvent::Native`; they must not require mutable session
    /// state.
    fn decode(&self, chunk: &[u8], out: &mut Vec<StreamEvent>) -> Result<(), Error>;

    /// End-of-process handling. A nonzero exit is a `Error::Provider`;
    /// the adapter enriches it with the captured output tail.
    fn finish(&self, exit_code: i32, out: &mut Vec<StreamEvent>) -> Result<(), Error>;

    /// The framing the foundation applies before `decode`.
    fn framing(&self) -> ClientFraming {
        ClientFraming::Lines
    }
}

// ---------------------------------------------------------------------------
// JsonLinesProtocol
// ---------------------------------------------------------------------------

/// The dominant external-client shape: one JSON-RPC-style request line
/// in, newline-delimited JSON event objects out.
///
/// Outbound, `encode` writes a single line
/// `{"jsonrpc":"2.0","id":1,"method":<method>,"params":{model, messages,
/// tools, sampling, …}}` where `params` carries canonical field names
/// verbatim plus request `extensions` merged last.
///
/// Inbound, each line is classified generically:
///
/// * JSON-RPC error responses (`{"id", "error":{code,message}}`) and
///   `{"type":"error"}` events → `Error::Provider`;
/// * JSON-RPC results (`{"id", "result":{…}}`) and terminal events
///   (`type` ∈ `result|done|finished|complete(d)|end`, or `done:true`) →
///   optional trailing text delta, `Usage` (camelCase or snake_case
///   token fields), then `Finished{stop}` from
///   `stopReason|stop_reason|finishReason|finish_reason|stop|reason`;
/// * tool events (`type` contains `tool`) → `ToolCallStarted` from
///   `id|toolCallId|tool_call_id|callId` + `name|toolName|tool_name|title`,
///   then `ToolCallDelta` carrying `arguments|args|input` as JSON text;
/// * reasoning (`type` contains `thought|reasoning|thinking`) →
///   `ReasoningDelta`;
/// * `usage`/`tokens` events → `Usage`;
/// * everything else → a text delta when a text payload is found at
///   `text|delta`, `content` (string, `.text`, or text-block array),
///   `data.content|data.text`, `message` (string or `.content` blocks),
///   else the event passes through verbatim as `StreamEvent::Native`.
///
/// Notifications `{"method", "params":{…}}` decode their `params.update`
/// (or `params`) as the event object, so ACP `session/update` shapes map
/// through the same layer. Non-JSON lines are tolerated as diagnostics —
/// the session's output tail preserves them for error reporting.
/// Part indices come from `index|partIndex|part|part_index`, default 0.
pub struct JsonLinesProtocol {
    /// Protocol-family name for the `Protocol::Other` gate.
    name: String,
    /// Requirement string forwarded to `ProcessSpec::requirement`.
    requirement: String,
    program: String,
    /// Argv template; `{model}` is substituted per request.
    args: Vec<String>,
    env: Vec<(String, String)>,
    cwd: Option<String>,
    /// JSON-RPC method name for the request line.
    method: String,
    /// Client-specific params merged under request fields and
    /// extensions (lowest precedence).
    params: Extensions,
}

impl JsonLinesProtocol {
    /// A JSONL client: declared protocol name, runtime requirement and
    /// program. Defaults: no args, method `"session/prompt"`.
    pub fn new(name: &str, requirement: &str, program: &str) -> Self {
        Self {
            name: name.to_owned(),
            requirement: requirement.to_owned(),
            program: program.to_owned(),
            args: Vec::new(),
            env: Vec::new(),
            cwd: None,
            method: "session/prompt".to_owned(),
            params: Extensions::new(),
        }
    }

    pub fn with_args(mut self, args: Vec<String>) -> Self {
        self.args = args;
        self
    }

    pub fn with_env(mut self, env: Vec<(String, String)>) -> Self {
        self.env = env;
        self
    }

    pub fn with_cwd(mut self, cwd: String) -> Self {
        self.cwd = Some(cwd);
        self
    }

    /// Override the request method (e.g. `"chat"`, `"session/prompt"`).
    pub fn with_method(mut self, method: &str) -> Self {
        self.method = method.to_owned();
        self
    }

    /// Extra params merged into the request object below request fields.
    pub fn with_params(mut self, params: Extensions) -> Self {
        self.params = params;
        self
    }

    fn terminal(&self, ev: &Value, out: &mut Vec<StreamEvent>) -> Result<(), Error> {
        // A bare string payload is the whole answer text.
        if let Value::String(t) = ev {
            if !t.is_empty() {
                out.push(StreamEvent::TextDelta {
                    index: 0,
                    text: t.clone(),
                });
            }
        }
        if let Some(t) = first_str(ev, &["result", "text", "content", "delta"]) {
            if !t.is_empty() {
                out.push(StreamEvent::TextDelta {
                    index: 0,
                    text: t.to_owned(),
                });
            }
        }
        if let Some(u) = ev
            .get("usage")
            .or_else(|| ev.get("meta").and_then(|m| m.get("usage")))
            .and_then(usage_from)
        {
            out.push(StreamEvent::Usage(u));
        }
        let stop = first_str(
            ev,
            &[
                "stopReason",
                "stop_reason",
                "finishReason",
                "finish_reason",
                "stop",
                "reason",
            ],
        )
        .map(stop_reason);
        // Unclaimed fields stay visible verbatim.
        let rest = unclaimed(
            ev,
            &[
                "result",
                "text",
                "content",
                "delta",
                "usage",
                "meta",
                "stopReason",
                "stop_reason",
                "finishReason",
                "finish_reason",
                "stop",
                "reason",
                "id",
                "jsonrpc",
            ],
        );
        if !rest.is_empty() {
            out.push(StreamEvent::Native {
                part_index: None,
                value: Value::Object(rest),
            });
        }
        out.push(StreamEvent::Finished { stop });
        Ok(())
    }

    fn map_event(&self, ev: &Value, out: &mut Vec<StreamEvent>) -> Result<(), Error> {
        if !ev.is_object() {
            out.push(StreamEvent::Native {
                part_index: None,
                value: ev.clone(),
            });
            return Ok(());
        }
        let kind = first_str(ev, &["type", "sessionUpdate", "event", "kind"])
            .map(|s| s.to_ascii_lowercase());
        let index = first_u64(ev, &["index", "partIndex", "part", "part_index"])
            .map(|i| i as u32)
            .unwrap_or(0);
        let kind_str = kind.as_deref().unwrap_or("");
        // Error events, in either envelope.
        if kind_str.contains("error")
            || kind_str == "failed"
            || ev
                .get("error")
                .is_some_and(|e| e.is_object() || e.is_string())
        {
            return Err(event_error(ev.get("error").unwrap_or(ev)));
        }
        // Terminal events.
        if ev.get("done").and_then(Value::as_bool) == Some(true) || is_terminal(kind_str) {
            return self.terminal(ev, out);
        }
        // Usage events.
        if kind_str == "usage" || kind_str == "tokens" || kind_str.contains("usage") {
            match usage_from(ev.get("usage").unwrap_or(ev)) {
                Some(u) => out.push(StreamEvent::Usage(u)),
                None => out.push(StreamEvent::Native {
                    part_index: None,
                    value: ev.clone(),
                }),
            }
            return Ok(());
        }
        // Tool-call events.
        if kind_str.contains("tool") {
            let id = first_str(
                ev,
                &["id", "toolCallId", "tool_call_id", "callId", "call_id"],
            )
            .unwrap_or_default();
            let name =
                first_str(ev, &["name", "toolName", "tool_name", "title"]).unwrap_or_default();
            out.push(StreamEvent::ToolCallStarted {
                index,
                id: id.to_owned(),
                name: name.to_owned(),
            });
            if let Some(args) = ev
                .get("arguments")
                .or_else(|| ev.get("args"))
                .or_else(|| ev.get("input"))
            {
                let text = match args {
                    Value::String(s) => s.clone(),
                    other => other.to_string(),
                };
                if !text.is_empty() && text != "{}" {
                    out.push(StreamEvent::ToolCallDelta {
                        index,
                        arguments: text,
                    });
                }
            }
            return Ok(());
        }
        // Reasoning events.
        if kind_str.contains("thought")
            || kind_str.contains("reasoning")
            || kind_str.contains("thinking")
        {
            match first_str(ev, &["text", "delta", "thought", "reasoning", "thinking"])
                .map(str::to_owned)
                .or_else(|| text_probe(ev))
            {
                Some(t) if !t.is_empty() => {
                    out.push(StreamEvent::ReasoningDelta { index, text: t });
                }
                _ => out.push(StreamEvent::Native {
                    part_index: None,
                    value: ev.clone(),
                }),
            }
            return Ok(());
        }
        // Text-bearing events of any kind, then lossless passthrough.
        if let Some(t) = text_probe(ev) {
            if !t.is_empty() {
                out.push(StreamEvent::TextDelta { index, text: t });
                return Ok(());
            }
        }
        out.push(StreamEvent::Native {
            part_index: None,
            value: ev.clone(),
        });
        Ok(())
    }
}

impl ClientProtocol for JsonLinesProtocol {
    fn name(&self) -> &str {
        &self.name
    }

    fn spec(&self, model: &str) -> ProcessSpec {
        ProcessSpec {
            requirement: self.requirement.clone(),
            program: self.program.clone(),
            args: self
                .args
                .iter()
                .map(|a| a.replace("{model}", model))
                .collect(),
            env: self.env.clone(),
            cwd: self.cwd.clone(),
        }
    }

    /// One request line: `{"jsonrpc":"2.0","id":1,"method":…,"params":…}`.
    fn encode(&self, req: &ChatRequest) -> Result<Vec<bytes::Bytes>, Error> {
        let mut params = self.params.clone();
        params.insert("model".into(), req.model.clone().into());
        params.insert("messages".into(), encode_messages(&req.messages)?);
        if !req.tools.is_empty() {
            params.insert("tools".into(), encode_tools(&req.tools));
        }
        if let Some(choice) = &req.tool_choice {
            params.insert("tool_choice".into(), encode_tool_choice(choice));
        }
        let s = &req.sampling;
        if let Some(t) = s.temperature {
            params.insert("temperature".into(), t.into());
        }
        if let Some(p) = s.top_p {
            params.insert("top_p".into(), p.into());
        }
        if let Some(m) = s.max_output_tokens {
            params.insert("max_output_tokens".into(), m.into());
        }
        if !s.stop.is_empty() {
            params.insert("stop".into(), s.stop.clone().into());
        }
        for (k, v) in &req.extensions {
            params.insert(k.clone(), v.clone());
        }
        let body = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": self.method,
            "params": params,
        });
        let mut line = serde_json::to_vec(&body)
            .map_err(|e| Error::Protocol(format!("request encode: {e}")))?;
        line.push(b'\n');
        Ok(vec![line.into()])
    }

    /// One complete line → canonical events. Non-JSON lines are skipped
    /// as client diagnostics (retained in the session's output tail);
    /// a line that starts as JSON but fails to parse is a violation.
    fn decode(&self, chunk: &[u8], out: &mut Vec<StreamEvent>) -> Result<(), Error> {
        let trimmed: &[u8] = {
            let mut t = chunk;
            while let Some((&b, rest)) = t.split_first() {
                if b == b' ' || b == b'\t' || b == b'\r' || b == b'\n' {
                    t = rest;
                } else {
                    break;
                }
            }
            t
        };
        if trimmed.is_empty() {
            return Ok(());
        }
        let v: Value = match serde_json::from_slice(trimmed) {
            Ok(v) => v,
            Err(e) => {
                if trimmed[0] == b'{' || trimmed[0] == b'[' {
                    return Err(Error::UpstreamProtocol(format!("malformed JSON line: {e}")));
                }
                return Ok(());
            }
        };
        // A JSON-RPC response: id (or the version marker), a
        // result/error member and no event discriminator.
        let is_response = (v.get("id").is_some() || v.get("jsonrpc").is_some())
            && v.get("method").is_none()
            && v.get("type").is_none()
            && v.get("sessionUpdate").is_none()
            && (v.get("result").is_some() || v.get("error").is_some());
        if is_response {
            if let Some(err) = v.get("error") {
                return Err(event_error(err));
            }
            return self.terminal(v.get("result").unwrap_or(&Value::Null), out);
        }
        // A notification or bare event: `params.update` (ACP
        // `session/update`) else `params`, else the object itself.
        let ev = if v.get("method").is_some() {
            let params = &v["params"];
            params.get("update").unwrap_or(params)
        } else {
            &v
        };
        self.map_event(ev, out)
    }

    fn finish(&self, exit_code: i32, _out: &mut Vec<StreamEvent>) -> Result<(), Error> {
        if exit_code == 0 {
            return Ok(());
        }
        Err(Error::provider(
            None,
            Some(format!("exit:{exit_code}")),
            format!(
                "external client {:?} exited with status {exit_code}",
                self.program
            ),
            // Acceptance is uncertain once a process ran partway.
            RetrySafety::Unsafe,
            None,
            None,
        ))
    }
}

// ---------------------------------------------------------------------------
// Request encoding helpers (canonical → neutral JSON params)
// ---------------------------------------------------------------------------

#[allow(unreachable_patterns)] // reachable only to downstream crates (non_exhaustive enums)
fn encode_messages(messages: &[Message]) -> Result<Value, Error> {
    let mut out = Vec::new();
    for m in messages {
        let role = match &m.role {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
            Role::Other(r) => r.as_str(),
            other => {
                return Err(Error::Unsupported(format!(
                    "role {other:?} is not representable for an external client"
                )));
            }
        };
        let structured = m
            .content
            .iter()
            .any(|p| !matches!(p, ContentPart::Text { .. }));
        let content = if structured {
            let blocks: Result<Vec<Value>, Error> = m.content.iter().map(encode_part).collect();
            Value::Array(blocks?)
        } else {
            let mut text = String::new();
            for p in &m.content {
                if let ContentPart::Text { text: t } = p {
                    text.push_str(t);
                }
            }
            text.into()
        };
        out.push(json!({"role": role, "content": content}));
    }
    Ok(out.into())
}

/// One canonical part → a neutral `{"type":…}` block. `Resource` media
/// must already be resolved by the adapter's effect port.
#[allow(unreachable_patterns)] // reachable only to downstream crates (non_exhaustive enums)
fn encode_part(part: &ContentPart) -> Result<Value, Error> {
    match part {
        ContentPart::Text { text } => Ok(json!({"type": "text", "text": text})),
        ContentPart::Media {
            kind,
            source,
            detail,
        } => {
            let mut block = Extensions::new();
            let t = match kind {
                MediaKind::Image => "image",
                MediaKind::Audio => "audio",
                MediaKind::Video => "video",
                MediaKind::File => "file",
                _ => "file",
            };
            block.insert("type".into(), t.into());
            match source {
                MediaSource::Inline { media_type, data } => {
                    block.insert("mimeType".into(), media_type.clone().into());
                    block.insert("data".into(), BASE64.encode(data).into());
                }
                MediaSource::Url(u) => {
                    block.insert("url".into(), u.clone().into());
                }
                MediaSource::Resource(id) => {
                    return Err(Error::Unsupported(format!(
                        "unresolved resource {id:?}; the adapter resolves resources first"
                    )));
                }
                other => {
                    return Err(Error::Unsupported(format!(
                        "media source {other:?} is not representable for an external client"
                    )));
                }
            }
            if let Some(d) = detail {
                block.insert("detail".into(), d.clone().into());
            }
            Ok(block.into())
        }
        ContentPart::ToolCall(tc) => Ok(json!({
            "type": "toolCall",
            "id": tc.id,
            "name": tc.name,
            "arguments": tc.arguments,
        })),
        ContentPart::ToolResult(tr) => {
            let content: Result<Vec<Value>, Error> = tr.content.iter().map(encode_part).collect();
            Ok(json!({
                "type": "toolResult",
                "callId": tr.call_id,
                "content": content?,
                "isError": tr.is_error,
            }))
        }
        // Reasoning state replays verbatim; the client decides what to
        // do with a foreign opaque payload.
        ContentPart::Reasoning(rb) => {
            let mut block = Extensions::new();
            block.insert("type".into(), "reasoning".into());
            block.insert("data".into(), rb.opaque.clone());
            if let Some(s) = &rb.summary {
                block.insert("summary".into(), s.clone().into());
            }
            Ok(block.into())
        }
        other => Err(Error::Unsupported(format!(
            "content part {other:?} is not representable for an external client"
        ))),
    }
}

fn encode_tools(tools: &[ToolDef]) -> Value {
    tools
        .iter()
        .map(|t| {
            json!({
                "name": t.name,
                "description": t.description,
                "parameters": t.parameters,
                "strict": t.strict,
            })
        })
        .collect()
}

#[allow(unreachable_patterns)] // reachable only to downstream crates (non_exhaustive enums)
fn encode_tool_choice(choice: &ToolChoice) -> Value {
    match choice {
        ToolChoice::Auto => "auto".into(),
        ToolChoice::None => "none".into(),
        ToolChoice::Required => "required".into(),
        ToolChoice::Named(n) => json!({"type": "named", "name": n}),
        other => json!({ "unsupported": format!("{other:?}") }),
    }
}

// ---------------------------------------------------------------------------
// Event-decoding helpers (JSON object → canonical events)
// ---------------------------------------------------------------------------

fn first_str<'a>(v: &'a Value, keys: &[&str]) -> Option<&'a str> {
    keys.iter().find_map(|k| v.get(*k).and_then(Value::as_str))
}

fn first_u64(v: &Value, keys: &[&str]) -> Option<u64> {
    keys.iter().find_map(|k| {
        v.get(*k)
            .and_then(|x| x.as_u64().or_else(|| x.as_i64().map(|i| i as u64)))
    })
}

fn is_terminal(kind: &str) -> bool {
    matches!(
        kind,
        "result" | "done" | "finished" | "finish" | "end" | "complete" | "completed" | "end_turn"
    )
}

fn stop_reason(s: &str) -> StopReason {
    match s {
        "stop" | "end_turn" | "complete" | "completed" | "finished" | "done" => {
            StopReason::Complete
        }
        "length" | "max_tokens" | "max_output_tokens" | "truncated" => StopReason::Length,
        "tool_use" | "tool_calls" | "function_call" => StopReason::ToolUse,
        "filtered" | "content_filter" | "refusal" => StopReason::Filtered,
        "pause" | "paused" => StopReason::Paused,
        other => StopReason::Other(other.to_owned()),
    }
}

/// Token counters under the common camelCase and snake_case spellings;
/// unclaimed fields ride `extensions` verbatim.
fn usage_from(u: &Value) -> Option<Usage> {
    let input = first_u64(
        u,
        &[
            "inputTokens",
            "input_tokens",
            "promptTokens",
            "prompt_tokens",
        ],
    );
    let output = first_u64(
        u,
        &[
            "outputTokens",
            "output_tokens",
            "completionTokens",
            "completion_tokens",
        ],
    );
    let extensions = unclaimed(
        u,
        &[
            "inputTokens",
            "input_tokens",
            "promptTokens",
            "prompt_tokens",
            "outputTokens",
            "output_tokens",
            "completionTokens",
            "completion_tokens",
        ],
    );
    if input.is_none() && output.is_none() && extensions.is_empty() {
        return None;
    }
    Some(Usage {
        input_tokens: input,
        output_tokens: output,
        extensions,
    })
}

/// The object minus the keys a mapping already consumed.
fn unclaimed(v: &Value, claimed: &[&str]) -> Extensions {
    let mut rest = Extensions::new();
    if let Some(obj) = v.as_object() {
        for (k, val) in obj {
            if !claimed.contains(&k.as_str()) {
                rest.insert(k.clone(), val.clone());
            }
        }
    }
    rest
}

/// A client error object (`{"code","message"}`) or bare string →
/// `Error::Provider`. JSON-RPC reserved codes (parse, invalid request,
/// method/params, internal) mean the request was rejected before work —
/// `Safe`; anything else is `Unsafe`.
fn event_error(src: &Value) -> Error {
    let code = match src.get("code") {
        Some(Value::Number(n)) => Some(n.to_string()),
        Some(Value::String(s)) => Some(s.clone()),
        _ => None,
    };
    let message = src
        .get("message")
        .and_then(Value::as_str)
        .or_else(|| src.as_str())
        .unwrap_or("external client error")
        .to_owned();
    // JSON-RPC reserved codes for pre-work rejections are Safe; -32603
    // (internal error) and -32000.. server errors already ran work.
    let retry = match code.as_deref().and_then(|c| c.parse::<i64>().ok()) {
        Some(-32700 | -32600 | -32601 | -32602) => RetrySafety::Safe,
        _ => RetrySafety::Unsafe,
    };
    Error::provider(None, code, message, retry, Some(src.clone()), None)
}

/// Probe the common text-payload shapes: `text`/`delta` strings, a
/// `content` string / `{text}` object / text-block array, `data.text` /
/// `data.content`, and `message` string or `.content` blocks.
fn text_probe(ev: &Value) -> Option<String> {
    for k in ["text", "delta"] {
        if let Some(t) = ev.get(k).and_then(Value::as_str) {
            return Some(t.to_owned());
        }
    }
    if let Some(t) = ev["content"].as_str() {
        return Some(t.to_owned());
    }
    if let Some(t) = ev["content"].get("text").and_then(Value::as_str) {
        return Some(t.to_owned());
    }
    if let Some(arr) = ev["content"].as_array() {
        if let Some(t) = join_text_blocks(arr) {
            return Some(t);
        }
    }
    if let Some(t) = ev["data"].get("text").and_then(Value::as_str) {
        return Some(t.to_owned());
    }
    if let Some(t) = ev["data"].get("content").and_then(Value::as_str) {
        return Some(t.to_owned());
    }
    if let Some(t) = ev["message"].as_str() {
        return Some(t.to_owned());
    }
    if let Some(arr) = ev["message"].get("content").and_then(Value::as_array) {
        if let Some(t) = join_text_blocks(arr) {
            return Some(t);
        }
    }
    None
}

fn join_text_blocks(arr: &[Value]) -> Option<String> {
    let mut s = String::new();
    for b in arr {
        if let Some(t) = b.get("text").and_then(Value::as_str) {
            s.push_str(t);
        } else if let Some(t) = b.as_str() {
            s.push_str(t);
        }
    }
    if s.is_empty() { None } else { Some(s) }
}

// ---------------------------------------------------------------------------
// ExternalAdapter
// ---------------------------------------------------------------------------

/// Adapter for the external-client lane: spawns the client process per
/// operation through the host effect port and drives a `ClientProtocol`.
///
/// `transport` is retained for signature parity with the other adapters
/// (external clients make no HTTP calls through this crate) and for
/// future multiplexed transports. Every operation family except
/// `chat`/`chat_stream` reports `Unsupported` — external CLIs generally
/// expose no listing, embedding or job surfaces.
pub struct ExternalAdapter {
    target: ServiceTarget,
    /// Declared client identity from `AuthKind::External` (diagnostics).
    client: String,
    #[allow(dead_code)] // parity field; external lane never sends HTTP
    transport: Arc<dyn Transport>,
    resolver: Arc<dyn CredentialResolver>,
    effects: Arc<dyn EffectHost>,
    protocol: Arc<dyn ClientProtocol>,
}

impl ExternalAdapter {
    /// Bind an external client. Requires `auth` to be
    /// `AuthKind::External` and `target.protocol` to be
    /// `Protocol::Other(protocol.name())` — the client declares its wire
    /// family; the target must speak it.
    pub fn new(
        target: ServiceTarget,
        auth: AuthKind,
        transport: Arc<dyn Transport>,
        resolver: Arc<dyn CredentialResolver>,
        effects: Arc<dyn EffectHost>,
        protocol: Arc<dyn ClientProtocol>,
    ) -> Result<Self, Error> {
        let client = match &auth {
            AuthKind::External { client } => client.clone(),
            other => {
                return Err(Error::Unsupported(format!(
                    "ExternalAdapter requires AuthKind::External, got {other:?}"
                )));
            }
        };
        match &target.protocol {
            Protocol::Other(name) if name == protocol.name() => {}
            other => {
                return Err(Error::Unsupported(format!(
                    "ExternalAdapter cannot serve protocol {other:?} (client declares {:?})",
                    protocol.name()
                )));
            }
        }
        Ok(Self {
            target,
            client,
            transport,
            resolver,
            effects,
            protocol,
        })
    }

    /// The resolver must yield `Credential::None`: the client binary
    /// carries its own login and there is no channel to attach material
    /// to a spawned process without leaking it.
    #[allow(unreachable_patterns)] // reachable only to downstream crates (non_exhaustive enums)
    async fn check_credential(&self) -> Result<(), Error> {
        let scope = CredentialScope {
            target: &self.target,
            auth: &AuthKind::External {
                client: self.client.clone(),
            },
        };
        match self.resolver.resolve(scope).await? {
            Credential::None => Ok(()),
            Credential::ApiKey(_) => Err(Error::Credential(
                "external client processes carry their own auth; API-key material cannot attach"
                    .into(),
            )),
            Credential::Bearer { .. } => Err(Error::Credential(
                "external client processes carry their own auth; bearer material cannot attach"
                    .into(),
            )),
            Credential::Cloud { .. } => Err(Error::Credential(
                "external client processes carry their own auth; cloud identity cannot attach"
                    .into(),
            )),
            other => Err(Error::Credential(format!(
                "credential kind {other:?} cannot attach to an external client process"
            ))),
        }
    }

    /// Resolve `MediaSource::Resource` parts into inline data through
    /// the host effect port before the request enters `encode`.
    async fn resolve_media(
        &self,
        req: &mut ChatRequest,
        ctrl: &RequestControl,
    ) -> Result<(), Error> {
        for m in &mut req.messages {
            for part in &mut m.content {
                if let ContentPart::Media {
                    kind: _, source, ..
                } = part
                {
                    if let MediaSource::Resource(id) = source {
                        let mut rr = ResourceRef {
                            id: id.clone(),
                            media_type: None,
                        };
                        let data = self.effects.read_resource(&mut rr, ctrl).await?;
                        *source = MediaSource::Inline {
                            media_type: rr
                                .media_type
                                .unwrap_or_else(|| "application/octet-stream".into()),
                            data,
                        };
                    }
                }
            }
        }
        Ok(())
    }

    /// Credential check → spec → spawn → write the encoded stdin frames.
    /// Any failure after spawn terminates and reaps the process.
    async fn open_session(
        &self,
        req: &ChatRequest,
        ctrl: &RequestControl,
    ) -> Result<ProcessSession, Error> {
        if ctrl.cancel.is_cancelled() {
            return Err(Error::Cancelled);
        }
        self.check_credential().await?;
        let spec = self.protocol.spec(&req.model);
        let frames = self.protocol.encode(req)?;
        // The session parks a reaper job on the detached backlog at
        // exit: the scheduler must own a live thread before the child
        // exists, and the wait has to stay cancellable — a spawned
        // process held across a blocking warm-up could not be observed
        // or cancelled while thread creation kept refusing.
        crate::detached::warm(&ctrl.cancel).await?;
        let process = self.effects.spawn(&spec, ctrl).await?;
        let mut session = ProcessSession::new(process, self.protocol.clone(), ctrl.cancel.clone());
        for frame in frames {
            let written = session
                .process
                .as_ref()
                .expect("a fresh session owns its process")
                .lock()
                .expect("process lock poisoned")
                .send_input(frame);
            if let Err(e) = written {
                session.abort();
                return Err(e);
            }
        }
        Ok(session)
    }
}

#[async_trait::async_trait]
impl Adapter for ExternalAdapter {
    fn target(&self) -> &ServiceTarget {
        &self.target
    }

    /// Spawn → write frames → drain → assemble the canonical `Output`.
    /// The drain goes through the same normalization as `chat_stream`,
    /// so a client that exits without a terminal event ends the call
    /// as an interruption rather than a successful `Output`.
    async fn chat(&self, mut req: ChatRequest, ctrl: &RequestControl) -> Result<Output, Error> {
        self.resolve_media(&mut req, ctrl).await?;
        let session = self.open_session(&req, ctrl).await?;
        let mut stream = crate::transport::normalize_stream(Box::pin(session));
        let mut events = Vec::new();
        while let Some(item) = std::future::poll_fn(|cx| stream.as_mut().poll_next(cx)).await {
            events.push(item?);
        }
        assemble_output(&events, self.protocol.name())
    }

    /// The returned stream owns the process: drop or termination always
    /// runs `terminate`/`wait`, and cancellation surfaces as a terminal
    /// `Error::Cancelled` item after any already-decoded events.
    async fn chat_stream(
        &self,
        mut req: ChatRequest,
        ctrl: &RequestControl,
    ) -> Result<DynStream<'static, StreamEvent>, Error> {
        self.resolve_media(&mut req, ctrl).await?;
        let session = self.open_session(&req, ctrl).await?;
        Ok(crate::transport::normalize_stream(Box::pin(session)))
    }
}

// ---------------------------------------------------------------------------
// Process session: framing + part lifecycle + process lifecycle
// ---------------------------------------------------------------------------

/// Incremental newline framing owned by the foundation. Lines may split
/// across arbitrary chunk boundaries; `\r\n` is accepted.
struct LineFramer {
    buf: Vec<u8>,
}

impl LineFramer {
    fn new() -> Self {
        Self { buf: Vec::new() }
    }

    /// Feed bytes; returns every complete non-empty line now decodable.
    fn feed(&mut self, bytes: &[u8]) -> Vec<Vec<u8>> {
        self.buf.extend_from_slice(bytes);
        let mut out = Vec::new();
        while let Some(pos) = self.buf.iter().position(|b| *b == b'\n') {
            let mut line: Vec<u8> = self.buf.drain(..pos).collect();
            self.buf.drain(..1);
            if line.last() == Some(&b'\r') {
                line.pop();
            }
            if !line.is_empty() {
                out.push(line);
            }
        }
        out
    }

    /// End of stream: a trailing unterminated line still counts.
    fn finish(&mut self) -> Option<Vec<u8>> {
        let mut line = std::mem::take(&mut self.buf);
        if line.last() == Some(&b'\r') {
            line.pop();
        }
        if line.is_empty() { None } else { Some(line) }
    }
}

/// One running client process decoded into canonical events.
///
/// Owns the process for the session's life: every exit path —
/// end-of-stream, decode failure, cancellation or `Drop` — runs
/// `terminate` then `wait` exactly once. `output()` is re-polled each
/// cycle, so host implementations must return a stream that resumes the
/// process's merged output rather than a competing reader.
/// What an incoming event's `index` means on the wire. Client protocols
/// emit wire-scoped indices that may collide across part kinds (a
/// wire with no index field defaults everything to 0); the session owns
/// canonical index allocation so distinct logical parts never merge.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
enum PartKey {
    /// A bare delta stream keyed by (kind, wire index).
    Delta(u8, u32),
    /// A tool call identified by its call id.
    ToolId(String),
    /// A tool call identified only by its wire index.
    ToolWire(u32),
}

#[allow(unreachable_patterns)] // reachable only to downstream crates (non_exhaustive enums)
fn kind_code(kind: PartKind) -> u8 {
    match kind {
        PartKind::Text => 0,
        PartKind::Reasoning => 1,
        PartKind::Media => 2,
        PartKind::ToolCall => 3,
        PartKind::Other => 4,
        _ => 5,
    }
}

/// The client process behind a shared lock. `Process::wait` is a
/// blocking host call, so exit collection runs on a detached thread;
/// forced shutdown goes through the [`ProcessTerminator`] handle
/// instead of this lock, so a still-running child cannot pin the
/// `wait` that is already in flight.
type SharedProcess = Arc<std::sync::Mutex<Box<dyn Process>>>;

/// A `Process::wait` running on a detached thread: the channel
/// resolves the child's exit status and the shared waker re-arms the
/// session's poller, so a blocking host call never stalls `poll_next`.
struct ExitWait {
    status: std::sync::mpsc::Receiver<Result<i32, Error>>,
    waker: Arc<std::sync::Mutex<Option<std::task::Waker>>>,
}

/// Spawn the detached exit wait on a thread of its own (not the
/// shared cleanup worker): whether it started decides if a status
/// can be collected at all, so the spawn result is reported back.
fn spawn_exit_wait(job: impl FnOnce() + Send + 'static) -> std::io::Result<()> {
    #[cfg(test)]
    if tests::take_exit_spawn_disabled() {
        return Err(std::io::Error::other("exit wait spawn refused by test"));
    }
    std::thread::Builder::new()
        .name("a4mp-process-exit".into())
        .spawn(job)
        .map(|_| ())
}

struct ProcessSession {
    process: Option<SharedProcess>,
    /// Signals the child without the lock a detached `wait` holds —
    /// the only way to stop a child whose exit status is still being
    /// collected.
    terminator: Option<Arc<dyn ProcessTerminator>>,
    protocol: Arc<dyn ClientProtocol>,
    framing: ClientFraming,
    cancel: Pin<Box<WaitForCancellationFutureOwned>>,
    framer: LineFramer,
    /// Accumulated output under `ClientFraming::Whole`.
    whole: Vec<u8>,
    pending: VecDeque<StreamEvent>,
    /// Semantic key → canonical index for currently open parts.
    slots: BTreeMap<PartKey, u32>,
    /// Wire index → canonical index for currently open parts.
    by_wire: BTreeMap<u32, u32>,
    /// Canonical index → kind for currently open parts.
    open: BTreeMap<u32, PartKind>,
    /// Canonical index → accumulated argument text for open tool calls.
    /// Closing a call validates the text as complete JSON: a call that
    /// never formed valid arguments is truncated, not finished.
    tool_args: BTreeMap<u32, String>,
    /// The protocol emitted its own terminal event (`Finished` or
    /// `Interrupted`): open parts close out normally at EOF.
    terminated: bool,
    /// Terminal event queued by the trailing EOF frame, held until the
    /// exit status is collected. A `Finished` emitted before `wait`
    /// would report a failed child as successful if `finish` rejects
    /// its nonzero exit, so the event is released only after the hook
    /// accepts the code.
    deferred_terminal: Option<StreamEvent>,
    next_index: u32,
    /// Bounded tail of raw output for error diagnostics.
    tail: Vec<u8>,
    eof: bool,
    /// Detached exit wait started at output EOF: resolves to the
    /// child's natural exit status without blocking the poll path.
    exit: Option<ExitWait>,
    /// The exit status was collected: the child already exited and
    /// `wait` reaped it — forced shutdown must not run again.
    exited: bool,
    waited: bool,
    done: bool,
    /// Terminal error to yield once pending events drain.
    terminal: Option<Error>,
}

impl ProcessSession {
    fn new(
        process: Box<dyn Process>,
        protocol: Arc<dyn ClientProtocol>,
        cancel: CancellationToken,
    ) -> Self {
        let terminator = process.terminator();
        // The session will park a reaper job on the detached backlog at
        // exit — `open_session` already awaited the scheduler's live
        // report before the spawn, so this is only a non-blocking kick.
        crate::detached::prewarm();
        Self {
            framing: protocol.framing(),
            process: Some(Arc::new(std::sync::Mutex::new(process))),
            terminator: Some(terminator),
            protocol,
            cancel: Box::pin(cancel.cancelled_owned()),
            framer: LineFramer::new(),
            whole: Vec::new(),
            pending: VecDeque::new(),
            slots: BTreeMap::new(),
            by_wire: BTreeMap::new(),
            open: BTreeMap::new(),
            tool_args: BTreeMap::new(),
            terminated: false,
            deferred_terminal: None,
            next_index: 0,
            tail: Vec::new(),
            eof: false,
            exit: None,
            exited: false,
            waited: false,
            done: false,
            terminal: None,
        }
    }

    /// Terminate and reap the process, tolerating repeated calls.
    /// Termination goes through the [`ProcessTerminator`] handle —
    /// the prompt part of forced shutdown, which never needs the lock
    /// a detached `wait` holds — while the potentially-blocking `wait`
    /// collects off the caller's thread so a slow child cannot stall
    /// the caller.
    fn abort(&mut self) {
        let Some(process) = self.process.take() else {
            self.waited = true;
            return;
        };
        self.waited = true;
        if self.exited {
            // The detached wait already reaped the child; dropping the
            // handle finishes any leftover cleanup.
            return;
        }
        // The handle is safe to call while the exit worker's `wait`
        // is blocked, and terminating releases that `wait` so the
        // worker reaps the child — exactly once.
        if let Some(terminator) = self.terminator.take() {
            let _ = terminator.terminate();
        }
        if self.exit.take().is_some() {
            // The in-flight wait collects the child's status when it
            // resolves; that `wait` is the single reap.
            return;
        }
        // No exit wait is in flight: `wait` collects on the detached
        // cleanup worker so a slow reap cannot stall the caller.
        Self::spawn_reaper(process);
    }

    /// `lock` → `wait`; termination was already signalled through the
    /// session's handle, so this is the child's only reap.
    fn reap(process: &SharedProcess) {
        let _ = process.lock().expect("process lock poisoned").wait();
    }

    /// Reap on the shared detached worker. If no worker can start the
    /// job waits parked for the next one — the blocking `wait` never
    /// runs on the caller's thread.
    fn spawn_reaper(process: SharedProcess) {
        crate::detached::run_detached(move || Self::reap(&process));
    }

    fn push_tail(&mut self, chunk: &[u8]) {
        self.tail.extend_from_slice(chunk);
        if self.tail.len() > DIAGNOSTIC_TAIL {
            let excess = self.tail.len() - DIAGNOSTIC_TAIL;
            self.tail.drain(..excess);
        }
    }

    /// Append the diagnostic tail to a provider error's message.
    fn with_tail(&self, e: Error) -> Error {
        if self.tail.is_empty() {
            return e;
        }
        let text = String::from_utf8_lossy(&self.tail);
        let tail: String = text
            .trim()
            .chars()
            .rev()
            .take(TAIL_SNIPPET)
            .collect::<String>()
            .chars()
            .rev()
            .collect();
        if tail.is_empty() {
            return e;
        }
        match e {
            Error::Provider {
                status,
                code,
                message,
                retry,
                raw,
                failure_class,
                retry_after_ms,
            } => Error::Provider {
                status,
                code,
                message: format!("{message}\nprocess output tail: {tail}"),
                retry,
                raw,
                failure_class,
                retry_after_ms,
            },
            other => other,
        }
    }

    /// Split a chunk into frames per the protocol's framing and decode
    /// each through the client protocol.
    #[allow(unreachable_patterns)] // reachable only to downstream crates (non_exhaustive enums)
    fn ingest(&mut self, chunk: &[u8]) {
        self.push_tail(chunk);
        if self.terminal.is_some() || self.terminated {
            // Bytes after the terminal outcome are pipe drain, not
            // events: consuming them lets a child still writing empty
            // its pipe and exit, while decode is already closed.
            return;
        }
        let frames = match self.framing {
            ClientFraming::Lines => self.framer.feed(chunk),
            ClientFraming::Whole => {
                self.whole.extend_from_slice(chunk);
                Vec::new()
            }
            _ => Vec::new(),
        };
        for frame in frames {
            self.decode_frame(&frame);
            if self.terminal.is_some() || self.terminated {
                return;
            }
        }
    }

    fn decode_frame(&mut self, frame: &[u8]) {
        let mut raw = Vec::new();
        match self.protocol.decode(frame, &mut raw) {
            Ok(()) => {
                for ev in raw {
                    // Events a protocol emits after its own terminal
                    // are dropped: the first terminal outcome ends
                    // event delivery.
                    if self.terminated {
                        break;
                    }
                    self.track(ev);
                }
                // A terminal the protocol just emitted is held until
                // the child's exit status is collected — wherever the
                // frame arrived on the wire. `finish` may still reject
                // the exit, and a refused exit must not be preceded by
                // a successful `Finished`. The terminal is always the
                // last queued event: `track` pushes it after the part
                // closes it emits.
                if self.terminated && self.pending.back().is_some_and(StreamEvent::is_terminal) {
                    self.deferred_terminal = self.pending.pop_back();
                }
            }
            Err(e) => {
                // Partial progress survives: decoded events stay queued;
                // the error ends the stream after them.
                self.abort();
                self.eof = true;
                if self.terminal.is_none() {
                    self.terminal = Some(e);
                }
            }
        }
    }

    /// Part lifecycle owned by the foundation. Canonical indices are
    /// allocated here — one open part per semantic key — so client
    /// protocols may emit bare deltas with wire indices that collide
    /// across kinds (everything defaults to 0) and still produce a
    /// well-formed, non-merging canonical event order. A repeated
    /// `ToolCallStarted` for a call already open is an update: the start
    /// collapses and the wire index is re-pointed so the same line's
    /// deltas reach the existing part.
    #[allow(unreachable_patterns)] // reachable only to downstream crates (non_exhaustive enums)
    fn track(&mut self, ev: StreamEvent) {
        match ev {
            StreamEvent::PartStarted { index, kind } => {
                // The protocol's explicit open maps onto canonical
                // allocation; `open_part` emits `PartStarted` itself.
                self.delta_index(index, kind);
            }
            StreamEvent::ToolCallStarted { index, id, name } => {
                let key = if id.is_empty() {
                    PartKey::ToolWire(index)
                } else {
                    PartKey::ToolId(id.clone())
                };
                if let Some(&canon) = self.slots.get(&key).filter(|c| self.open.contains_key(*c)) {
                    // Update event for a call still open: no second
                    // start; re-point the wire index so this line's
                    // deltas reach the existing part.
                    self.by_wire.insert(index, canon);
                    return;
                }
                let canon = self.alloc(key, index, PartKind::ToolCall);
                self.pending.push_back(StreamEvent::ToolCallStarted {
                    index: canon,
                    id,
                    name,
                });
            }
            StreamEvent::PartFinished { index } => match self.by_wire.remove(&index) {
                Some(canon) => {
                    let kind = self.open.remove(&canon);
                    self.slots.retain(|_, c| *c != canon);
                    if kind == Some(PartKind::ToolCall) && !self.tool_args_valid(canon) {
                        // A call closed with unparseable arguments is
                        // truncated: the part stays uncompleted and the
                        // turn reports Interrupted.
                        self.tool_args.remove(&canon);
                        self.terminated = true;
                        self.pending.push_back(StreamEvent::Interrupted {
                            cause: InterruptCause::TruncatedFrame,
                            incomplete_tool_calls: true,
                        });
                        return;
                    }
                    self.tool_args.remove(&canon);
                    self.pending
                        .push_back(StreamEvent::PartFinished { index: canon });
                }
                None => self.pending.push_back(StreamEvent::PartFinished { index }),
            },
            StreamEvent::TextDelta { index, text } => {
                let canon = self.delta_index(index, PartKind::Text);
                self.pending
                    .push_back(StreamEvent::TextDelta { index: canon, text });
            }
            StreamEvent::ReasoningDelta { index, text } => {
                let canon = self.delta_index(index, PartKind::Reasoning);
                self.pending
                    .push_back(StreamEvent::ReasoningDelta { index: canon, text });
            }
            StreamEvent::MediaDelta {
                index,
                data,
                media_type,
            } => {
                let canon = self.delta_index(index, PartKind::Media);
                self.pending.push_back(StreamEvent::MediaDelta {
                    index: canon,
                    data,
                    media_type,
                });
            }
            StreamEvent::ToolCallDelta { index, arguments } => {
                let key = PartKey::ToolWire(index);
                let canon = match self
                    .by_wire
                    .get(&index)
                    .filter(|c| self.open.get(*c) == Some(&PartKind::ToolCall))
                {
                    Some(&c) => c,
                    None => match self.slots.get(&key) {
                        Some(&c) if self.open.contains_key(&c) => c,
                        _ => self.alloc(key, index, PartKind::ToolCall),
                    },
                };
                self.tool_args
                    .entry(canon)
                    .or_default()
                    .push_str(&arguments);
                self.pending.push_back(StreamEvent::ToolCallDelta {
                    index: canon,
                    arguments,
                });
            }
            other => {
                if other.is_terminal() {
                    let mut terminal = other;
                    if matches!(terminal, StreamEvent::Finished { .. }) {
                        // A clean close still must not complete a call
                        // whose arguments never formed valid JSON:
                        // `done` after a fragment is truncation, so
                        // the turn reports `Interrupted` instead.
                        let mut malformed = false;
                        for (index, kind) in std::mem::take(&mut self.open) {
                            if kind == PartKind::ToolCall && !self.tool_args_valid(index) {
                                malformed = true;
                            } else {
                                self.pending.push_back(StreamEvent::PartFinished { index });
                            }
                        }
                        self.by_wire.clear();
                        self.slots.clear();
                        self.tool_args.clear();
                        if malformed {
                            terminal = StreamEvent::Interrupted {
                                cause: InterruptCause::TruncatedFrame,
                                incomplete_tool_calls: true,
                            };
                        }
                    } else {
                        // `Interrupted` leaves tool calls open — a
                        // truncated call is not a finished part.
                        self.close_parts(false);
                    }
                    self.terminated = true;
                    self.pending.push_back(terminal);
                } else {
                    self.pending.push_back(other);
                }
            }
        }
    }

    /// Open a canonical part for `key` if none is open; emits
    /// `PartStarted` itself and returns the canonical index.
    fn open_part(&mut self, key: PartKey, wire: u32, kind: PartKind) -> u32 {
        match self.slots.get(&key) {
            Some(&c) if self.open.contains_key(&c) => c,
            _ => {
                let canon = self.alloc(key, wire, kind);
                self.pending
                    .push_back(StreamEvent::PartStarted { index: canon, kind });
                canon
            }
        }
    }

    fn delta_index(&mut self, wire: u32, kind: PartKind) -> u32 {
        self.open_part(PartKey::Delta(kind_code(kind), wire), wire, kind)
    }

    /// Emit `PartFinished` for still-open parts, in index order. With
    /// `all` unset, tool calls stay open: an interrupted turn must not
    /// present a call with truncated arguments as finished.
    fn close_parts(&mut self, all: bool) {
        for (index, kind) in std::mem::take(&mut self.open) {
            if all || kind != PartKind::ToolCall {
                self.pending.push_back(StreamEvent::PartFinished { index });
            }
        }
        self.by_wire.clear();
        self.slots.clear();
        self.tool_args.clear();
    }

    /// Whether the accumulated argument text for `index` parses as
    /// complete JSON. Absent or empty arguments are a valid empty
    /// object; anything else that fails to parse is truncation.
    fn tool_args_valid(&self, index: u32) -> bool {
        match self.tool_args.get(&index) {
            None => true,
            Some(args) => args.trim().is_empty() || serde_json::from_str::<Value>(args).is_ok(),
        }
    }

    /// Allocate a fresh canonical index for a new part.
    fn alloc(&mut self, key: PartKey, wire: u32, kind: PartKind) -> u32 {
        let canon = self.next_index;
        self.next_index += 1;
        self.slots.insert(key, canon);
        self.by_wire.insert(wire, canon);
        self.open.insert(canon, kind);
        canon
    }

    /// Output ended: flush the trailing frame, hold its terminal event,
    /// then start the detached exit wait. `wait` is a blocking host
    /// call and a child that closed its pipes may still be shutting
    /// down, so the status resolves through [`Self::complete_exit`]
    /// on a later poll rather than inside `poll_next`.
    #[allow(unreachable_patterns)] // reachable only to downstream crates (non_exhaustive enums)
    fn on_eof(&mut self) {
        self.eof = true;
        if !self.terminated && self.terminal.is_none() {
            // A held terminal already ended decode: bytes the framer
            // retained past it are pipe drain, not a trailing frame —
            // decoding a post-terminal fragment would fail and abort a
            // child that already succeeded.
            match self.framing {
                ClientFraming::Lines => {
                    if let Some(frame) = self.framer.finish() {
                        self.decode_frame(&frame);
                    }
                }
                ClientFraming::Whole => {
                    let whole = std::mem::take(&mut self.whole);
                    if !whole.is_empty() {
                        self.decode_frame(&whole);
                    }
                }
                _ => {}
            }
        }
        self.start_exit_wait();
    }

    /// Collect the child's natural exit status on a detached thread:
    /// `wait` is a blocking host call, so the status resolves through
    /// [`Self::complete_exit`] on a later poll rather than inside
    /// `poll_next`. Terminating first would overwrite the code with a
    /// signal, and the protocol's finish hook needs the real code —
    /// forced shutdown is reserved for cancellation and abandonment.
    /// Idempotent: a wait already started or a process already reaped
    /// is left alone.
    fn start_exit_wait(&mut self) {
        if self.waited || self.exit.is_some() {
            return;
        }
        self.waited = true;
        let Some(process) = self.process.as_ref().cloned() else {
            return;
        };
        let (tx, status) = std::sync::mpsc::channel();
        let waker: Arc<std::sync::Mutex<Option<std::task::Waker>>> =
            Arc::new(std::sync::Mutex::new(None));
        let wake_on_exit = waker.clone();
        match spawn_exit_wait(move || {
            let code = process.lock().expect("process lock poisoned").wait();
            let _ = tx.send(code);
            if let Some(waker) = wake_on_exit.lock().expect("exit waker poisoned").take() {
                waker.wake();
            }
        }) {
            Ok(()) => self.exit = Some(ExitWait { status, waker }),
            Err(e) => self.exit_wait_failed(e),
        }
    }

    /// The exit worker could not start, so the exit status can never
    /// be collected: releasing the held terminal would report the
    /// child as successful unchecked. Surface the failure, suppress
    /// the deferred terminal, and terminate the still-living child.
    fn exit_wait_failed(&mut self, e: std::io::Error) {
        self.abort();
        let error = self.with_tail(Error::provider(
            None,
            Some("exit-unavailable".into()),
            format!("external client exit status could not be collected: {e}"),
            RetrySafety::Unsafe,
            None,
            None,
        ));
        self.complete_exit(Err(error));
    }

    /// The detached exit wait resolved: run the finish hook, close
    /// open parts, then release the held terminal — unless the hook
    /// refused the status, in which case the held `Finished` is
    /// suppressed and the error ends the stream instead.
    fn complete_exit(&mut self, status: Result<i32, Error>) {
        self.exited = status.is_ok();
        match status {
            Ok(code) => {
                let mut raw = Vec::new();
                match self.protocol.finish(code, &mut raw) {
                    Ok(()) => {
                        for ev in raw {
                            // A terminal emitted mid-batch ends
                            // delivery; later events are dropped.
                            if self.terminated {
                                break;
                            }
                            self.track(ev);
                        }
                    }
                    Err(e) => {
                        if self.terminal.is_none() {
                            self.terminal = Some(self.with_tail(e));
                        }
                    }
                }
            }
            Err(e) => {
                if self.terminal.is_none() {
                    self.terminal = Some(e);
                }
            }
        }
        if self.terminal.is_some() {
            // The exit was refused: the held terminal — a `Finished`
            // that would misreport the failed child as successful —
            // is dropped and the error ends the stream instead.
            self.deferred_terminal = None;
            self.terminated = false;
        } else if let Some(terminal) = self.deferred_terminal.take() {
            self.pending.push_back(terminal);
        }
        // A process that exited without a protocol terminator leaves
        // tool calls unfinished: keep them open so the interruption can
        // report incomplete arguments. Text and other delivered parts
        // are final and still close.
        self.close_parts(self.terminated);
    }

    /// Cancel path: terminate + reap, then surface `Error::Cancelled`
    /// after the already-decoded events.
    fn cancelled(&mut self) {
        self.abort();
        self.eof = true;
        if self.terminal.is_none() {
            self.terminal = Some(Error::Cancelled);
        }
    }
}

impl Stream for ProcessSession {
    type Item = Result<StreamEvent, Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        loop {
            if let Some(ev) = self.pending.pop_front() {
                return Poll::Ready(Some(Ok(ev)));
            }
            if let Some(e) = self.terminal.take() {
                self.done = true;
                return Poll::Ready(Some(Err(e)));
            }
            if self.terminated && self.exit.is_none() {
                if self.deferred_terminal.is_some() {
                    if self.waited {
                        // No exit status is coming — the process is
                        // already gone — so the held terminal is
                        // released now.
                        let terminal = self
                            .deferred_terminal
                            .take()
                            .expect("deferred terminal checked above");
                        self.pending.push_back(terminal);
                        continue;
                    }
                    // A terminal decoded before output ended: the exit
                    // status is collected only after the remaining
                    // output drains. A detached `wait` holds the
                    // process lock across a blocking host call —
                    // starting it now would deadlock a child whose
                    // pipe is still full (it cannot exit until the
                    // drain it blocks) and would freeze the cancel
                    // path inside the same lock. The terminal stays
                    // held and the loop falls through to the output
                    // poll; `on_eof` starts the wait.
                } else {
                    // The protocol terminal already ended the turn: no
                    // later frame is delivered. Reap the client rather
                    // than poll for output that can no longer change
                    // the outcome.
                    self.done = true;
                    self.abort();
                    return Poll::Ready(None);
                }
            }
            if self.done {
                return Poll::Ready(None);
            }
            // A detached exit wait resolves the child's status without
            // blocking the poll path; the child can still be
            // terminated if cancellation lands first.
            if let Some(wait) = self.exit.as_ref() {
                // Register the waker before checking the channel: a
                // status sent between the check and the registration
                // would otherwise go unnoticed until another wake.
                *wait.waker.lock().expect("exit waker poisoned") = Some(cx.waker().clone());
                match wait.status.try_recv() {
                    Ok(status) => {
                        self.exit = None;
                        self.complete_exit(status);
                        continue;
                    }
                    Err(std::sync::mpsc::TryRecvError::Empty) => {}
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                        self.exit = None;
                        self.complete_exit(Err(Error::UpstreamProtocol(
                            "process exit status was not collected".into(),
                        )));
                        continue;
                    }
                }
            }
            // Register the cancel token's waker so cancellation
            // wakes the drain while process output — or the detached
            // exit wait — pends.
            if self.cancel.as_mut().poll(cx).is_ready() {
                self.cancelled();
                continue;
            }
            if self.eof {
                if self.exit.is_some() {
                    return Poll::Pending;
                }
                self.done = true;
                return Poll::Ready(None);
            }
            let polled = {
                // The borrow ends before `wait`/`terminate` need the
                // process; `output()` must resume the merged stream.
                let Some(process) = self.process.as_mut() else {
                    self.done = true;
                    return Poll::Ready(None);
                };
                let mut guard = process.lock().expect("process lock poisoned");
                let mut out = guard.output();
                out.as_mut().poll_next(cx)
            };
            match polled {
                Poll::Ready(Some(Ok(chunk))) => {
                    self.ingest(&chunk);
                }
                Poll::Ready(Some(Err(e))) => {
                    self.abort();
                    self.eof = true;
                    if self.terminal.is_none() {
                        self.terminal = Some(e);
                    }
                }
                Poll::Ready(None) => {
                    self.on_eof();
                }
                Poll::Pending => return Poll::Pending,
            }
        }
    }
}

impl Drop for ProcessSession {
    /// Dropping a live stream always terminates the client process —
    /// the same forced-shutdown path as `abort`.
    fn drop(&mut self) {
        self.abort();
    }
}

/// Assemble a canonical `Output` from a completed event sequence.
/// Parts emit in index order; usage and stop take the last reported
/// values; `Native` payloads collect under `native_events`. An
/// `Interrupted` stream is not a successful `Output`: the call fails
/// with the interruption as the error, and a tool call whose part never
/// finished is never assembled into an executable `ToolCall`.
#[allow(unreachable_patterns)] // reachable only to downstream crates (non_exhaustive enums)
fn assemble_output(events: &[StreamEvent], protocol_name: &str) -> Result<Output, Error> {
    #[derive(Default)]
    struct Slot {
        tool: Option<(String, String, String)>, // id, name, arguments
        text: String,
        reasoning: String,
        media: Vec<u8>,
        media_type: Option<String>,
    }
    let mut slots: BTreeMap<u32, Slot> = BTreeMap::new();
    let mut closed: BTreeSet<u32> = BTreeSet::new();
    let mut usage = None;
    let mut stop = None;
    let mut native = Vec::new();
    for ev in events {
        match ev {
            StreamEvent::TextDelta { index, text } => {
                slots.entry(*index).or_default().text.push_str(text);
            }
            StreamEvent::ReasoningDelta { index, text } => {
                slots.entry(*index).or_default().reasoning.push_str(text);
            }
            StreamEvent::ToolCallStarted { index, id, name } => {
                slots.entry(*index).or_default().tool =
                    Some((id.clone(), name.clone(), String::new()));
            }
            StreamEvent::ToolCallDelta { index, arguments } => {
                let slot = slots.entry(*index).or_default();
                match &mut slot.tool {
                    Some((_, _, args)) => args.push_str(arguments),
                    None => slot.tool = Some((String::new(), String::new(), arguments.clone())),
                }
            }
            StreamEvent::MediaDelta {
                index,
                data,
                media_type,
            } => {
                let slot = slots.entry(*index).or_default();
                slot.media.extend_from_slice(data);
                if slot.media_type.is_none() {
                    slot.media_type = media_type.clone();
                }
            }
            StreamEvent::PartFinished { index } => {
                closed.insert(*index);
            }
            StreamEvent::Usage(u) => usage = Some(u.clone()),
            StreamEvent::Finished { stop: s } => stop = s.clone(),
            StreamEvent::Interrupted {
                cause,
                incomplete_tool_calls,
            } => {
                let mut message = format!("external client stream interrupted: {cause:?}");
                if *incomplete_tool_calls {
                    message.push_str("; tool-call arguments are incomplete");
                }
                return Err(Error::UpstreamProtocol(message));
            }
            StreamEvent::Native { value, .. } => native.push(value.clone()),
            _ => {}
        }
    }
    let mut parts = Vec::new();
    for (index, slot) in slots {
        if let Some((id, name, args)) = slot.tool {
            // An unfinished call's arguments are truncated: emitting a
            // `ToolCall` would let a caller replay partial JSON as a
            // complete invocation.
            if !closed.contains(&index) {
                continue;
            }
            // A finished call still must not publish malformed
            // arguments: a fragment that `done` happened to follow is
            // truncation, not a valid invocation.
            let arguments = serde_json::from_str(if args.trim().is_empty() { "{}" } else { &args })
                .map_err(|e| {
                    Error::UpstreamProtocol(format!(
                        "external client finished tool call '{name}' with malformed arguments: {e}"
                    ))
                })?;
            parts.push(ContentPart::ToolCall(ToolCall {
                id,
                name,
                arguments,
            }));
        } else if !slot.reasoning.is_empty() {
            parts.push(ContentPart::Reasoning(ReasoningBlock {
                protocol: Protocol::Other(protocol_name.to_owned()),
                opaque: json!({"text": slot.reasoning}),
                summary: Some(slot.reasoning),
            }));
        } else if !slot.media.is_empty() {
            parts.push(ContentPart::Media {
                kind: MediaKind::File,
                source: MediaSource::Inline {
                    media_type: slot
                        .media_type
                        .unwrap_or_else(|| "application/octet-stream".into()),
                    data: slot.media.into(),
                },
                detail: None,
            });
        } else {
            parts.push(ContentPart::Text { text: slot.text });
        }
    }
    let mut extensions = Extensions::new();
    if !native.is_empty() {
        extensions.insert("native_events".into(), native.into());
    }
    Ok(Output {
        parts,
        stop,
        usage,
        extensions,
    })
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;
    use std::pin::Pin;
    use std::sync::{Arc, Mutex};
    use std::task::{Context, Poll};

    use futures_core::Stream;

    use super::*;

    thread_local! {
        /// One-shot refusal of the next exit-worker spawn — per
        /// polling thread, so a refusal armed by one test can never be
        /// consumed by a parallel test's session.
        static EXIT_SPAWN_DISABLED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    /// Arm the refusal on the calling thread.
    fn arm_exit_spawn_disabled() {
        EXIT_SPAWN_DISABLED.with(|c| c.set(true));
    }

    /// Consume the armed refusal, if any, on the calling thread.
    pub(super) fn take_exit_spawn_disabled() -> bool {
        EXIT_SPAWN_DISABLED.with(|c| c.replace(false))
    }

    /// Shared counters for the stub process lifecycle.
    #[derive(Default)]
    struct StubHandle {
        terminates: Mutex<u32>,
        waits: Mutex<u32>,
    }

    /// The stub's stop signal; releasing the blocked `wait` is not
    /// needed here (the stub's `wait` returns immediately).
    struct StubTerminator {
        handle: Arc<StubHandle>,
    }

    impl ProcessTerminator for StubTerminator {
        fn terminate(&self) -> Result<(), Error> {
            *self.handle.terminates.lock().unwrap() += 1;
            Ok(())
        }
    }

    /// A stub `Process`: scripted output chunks then EOF, a scripted
    /// exit code, and lifecycle counters.
    struct StubProcess {
        handle: Arc<StubHandle>,
        chunks: VecDeque<bytes::Bytes>,
        exit: i32,
    }

    /// The resumable per-poll output view.
    struct StubOut<'a>(&'a mut StubProcess);

    impl Stream for StubOut<'_> {
        type Item = Result<bytes::Bytes, Error>;

        fn poll_next(mut self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
            Poll::Ready(self.0.chunks.pop_front().map(Ok))
        }
    }

    impl Process for StubProcess {
        fn output(&mut self) -> DynStream<'_, bytes::Bytes> {
            Box::pin(StubOut(self))
        }

        fn send_input(&mut self, _data: bytes::Bytes) -> Result<(), Error> {
            Ok(())
        }

        fn terminator(&self) -> Arc<dyn ProcessTerminator> {
            Arc::new(StubTerminator {
                handle: self.handle.clone(),
            })
        }

        fn wait(&mut self) -> Result<i32, Error> {
            *self.handle.waits.lock().unwrap() += 1;
            Ok(self.exit)
        }
    }

    /// Bounded spin for a detached cleanup job to land.
    fn await_job(pred: impl Fn() -> bool, what: &str) {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !pred() {
            assert!(std::time::Instant::now() < deadline, "{what}");
            std::thread::yield_now();
        }
    }

    #[test]
    fn exit_worker_spawn_failure_errors_instead_of_releasing_the_terminal() {
        // The trailing `done` decodes at EOF and queues `Finished`,
        // held for the exit status. When the exit worker cannot
        // start, that status can never be collected — the stream must
        // end on the failure, not on the unchecked `Finished`, and
        // the still-living child is cleaned up.
        let process = StubProcess {
            handle: Arc::new(StubHandle::default()),
            chunks: VecDeque::from(vec![bytes::Bytes::from_static(b"{\"type\":\"done\"}")]),
            exit: 0,
        };
        let handle = process.handle.clone();
        let mut session = ProcessSession::new(
            Box::new(process),
            Arc::new(JsonLinesProtocol::new("stub", "", "stub")),
            CancellationToken::new(),
        );
        arm_exit_spawn_disabled();
        let waker = futures_util::task::noop_waker();
        let mut cx = Context::from_waker(&waker);

        // The `done` object's unclaimed fields still deliver.
        assert!(matches!(
            Pin::new(&mut session).poll_next(&mut cx),
            Poll::Ready(Some(Ok(StreamEvent::Native { .. })))
        ));
        match Pin::new(&mut session).poll_next(&mut cx) {
            Poll::Ready(Some(Err(Error::Provider {
                code: Some(code), ..
            }))) => assert_eq!(code, "exit-unavailable"),
            other => panic!("expected the spawn failure as a terminal error: {other:?}"),
        }
        assert!(matches!(
            Pin::new(&mut session).poll_next(&mut cx),
            Poll::Ready(None)
        ));
        // Cleanup ran: the child was terminated promptly and its
        // single reap was dispatched off the poll path.
        assert_eq!(*handle.terminates.lock().unwrap(), 1);
        await_job(
            || *handle.waits.lock().unwrap() == 1,
            "the child was never reaped after the spawn failure",
        );
    }

    #[test]
    fn a_post_terminal_fragment_is_drained_not_decoded_at_eof() {
        // One chunk carries a complete `done` line followed by an
        // unterminated `{`. The framer retains the fragment; at EOF it
        // must be consumed as pipe drain — decoding it would raise a
        // protocol error and abort a child that already succeeded.
        let process = StubProcess {
            handle: Arc::new(StubHandle::default()),
            chunks: VecDeque::from(vec![bytes::Bytes::from_static(b"{\"type\":\"done\"}\n{")]),
            exit: 0,
        };
        let handle = process.handle.clone();
        let mut session = ProcessSession::new(
            Box::new(process),
            Arc::new(JsonLinesProtocol::new("stub", "", "stub")),
            CancellationToken::new(),
        );
        let waker = futures_util::task::noop_waker();
        let mut cx = Context::from_waker(&waker);

        // The `done` object's unclaimed fields still deliver.
        assert!(matches!(
            Pin::new(&mut session).poll_next(&mut cx),
            Poll::Ready(Some(Ok(StreamEvent::Native { .. })))
        ));
        // The fragment stays buffered while output drains and the exit
        // status is collected — the held terminal is then released.
        let mut got_finished = false;
        for _ in 0..50 {
            match Pin::new(&mut session).poll_next(&mut cx) {
                Poll::Ready(Some(Ok(StreamEvent::Finished { .. }))) => {
                    got_finished = true;
                    break;
                }
                Poll::Ready(Some(Err(e))) => {
                    panic!("post-terminal fragment surfaced as an error: {e:?}")
                }
                Poll::Ready(Some(_)) | Poll::Pending => {
                    std::thread::sleep(std::time::Duration::from_millis(20));
                }
                Poll::Ready(None) => break,
            }
        }
        assert!(
            got_finished,
            "the held Finished was never released after the exit status"
        );
        assert_eq!(
            *handle.terminates.lock().unwrap(),
            0,
            "a successful child was terminated over a post-terminal fragment"
        );
        assert_eq!(*handle.waits.lock().unwrap(), 1);
        assert!(matches!(
            Pin::new(&mut session).poll_next(&mut cx),
            Poll::Ready(None)
        ));
    }

    // -----------------------------------------------------------------
    // Adapter-level cold start: scheduler refusals must not hold a
    // spawned child across an uncancellable wait.
    // -----------------------------------------------------------------

    /// A transport the external lane never calls; spawn-parity only.
    struct StubTransport;

    #[async_trait::async_trait]
    impl Transport for StubTransport {
        async fn send(
            &self,
            _req: crate::transport::HttpRequest,
            _ctrl: &RequestControl,
        ) -> Result<crate::transport::HttpResponse, crate::transport::TransportError> {
            Err(crate::transport::TransportError::Io(
                "external lane sends no HTTP".into(),
            ))
        }

        async fn send_stream(
            &self,
            _req: crate::transport::HttpRequest,
            _ctrl: &RequestControl,
        ) -> Result<crate::transport::StreamingResponse, crate::transport::TransportError> {
            Err(crate::transport::TransportError::Io(
                "external lane sends no HTTP".into(),
            ))
        }
    }

    /// Stub effect host: records every `ProcessSpec` and hands out the
    /// one scripted process — the same shape the lane's integration
    /// fixtures use.
    struct StubEffects {
        next: Mutex<Option<StubProcess>>,
        specs: Mutex<Vec<ProcessSpec>>,
    }

    #[async_trait::async_trait]
    impl EffectHost for StubEffects {
        async fn spawn(
            &self,
            spec: &ProcessSpec,
            _ctrl: &RequestControl,
        ) -> Result<Box<dyn Process>, Error> {
            self.specs.lock().unwrap().push(spec.clone());
            self.next
                .lock()
                .unwrap()
                .take()
                .map(|p| Box::new(p) as Box<dyn Process>)
                .ok_or_else(|| Error::Unsupported("no scripted process".into()))
        }
    }

    /// A bound `ExternalAdapter` over the stubs, plus the effects
    /// handle for spawn assertions.
    fn adapter_with(process: StubProcess) -> (ExternalAdapter, Arc<StubEffects>) {
        let effects = Arc::new(StubEffects {
            next: Mutex::new(Some(process)),
            specs: Mutex::new(Vec::new()),
        });
        let adapter = ExternalAdapter::new(
            ServiceTarget::new(
                "stub",
                Protocol::Other("stub".into()),
                url::Url::parse("https://agent.invalid/").unwrap(),
            ),
            AuthKind::External {
                client: "stub".into(),
            },
            Arc::new(StubTransport),
            Arc::new(crate::auth::NoCredentials),
            effects.clone(),
            Arc::new(JsonLinesProtocol::new("stub", "", "stub")),
        )
        .expect("the stub adapter binds");
        (adapter, effects)
    }

    #[test]
    fn cold_start_scheduler_refusals_cancel_before_the_spawn() {
        // Repeated scheduler- and pacer-spawn refusals park
        // `chat_stream` inside the detached warm-up: the request
        // yields to the executor instead of sleeping on it, so
        // cancellation still lands and the child is never spawned
        // while no retry owner exists.
        let isolated = crate::detached::tests::isolate();
        // Enough refusals that no retry thread can land between the
        // two polls below; the few dozen left over expire on their
        // own once the test returns.
        isolated.refuse_scheduler_spawns(64);
        isolated.refuse_pacer_spawns(64);
        let (adapter, effects) = adapter_with(StubProcess {
            handle: Arc::new(StubHandle::default()),
            chunks: VecDeque::new(),
            exit: 0,
        });
        let ctrl = RequestControl::default();
        let mut request = Box::pin(adapter.chat_stream(ChatRequest::default(), &ctrl));
        let waker = futures_util::task::noop_waker();
        let mut cx = Context::from_waker(&waker);

        assert!(
            request.as_mut().poll(&mut cx).is_pending(),
            "a refused cold start parked on the caller instead of yielding"
        );
        ctrl.cancel.cancel();
        match request.as_mut().poll(&mut cx) {
            Poll::Ready(Err(Error::Cancelled)) => {}
            Poll::Ready(Err(e)) => panic!("expected cancellation, got {e:?}"),
            Poll::Ready(Ok(_)) | Poll::Pending => {
                panic!("the request ignored cancellation while no scheduler could start")
            }
        }
        assert!(
            effects.specs.lock().unwrap().is_empty(),
            "the child was spawned before the scheduler owned a live thread"
        );
    }
}
