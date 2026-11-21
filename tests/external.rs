//! Original fixtures for the external-client lane: a scripted `Process`
//! stub behind a stub `EffectHost`, a `JsonLinesProtocol` client config,
//! request→stdin bytes, event decode (incl. mid-line reassembly), exit
//! codes, lifecycle termination and cancellation. Payloads are
//! hand-authored from the IPC contract, not copied from real CLIs.
//!
//! The provider module is included through `#[path]` so this file works
//! before `src/providers/mod.rs` registers it: `crate::` paths inside the
//! included file resolve through the shim modules below.

// Shared fixtures: only `MockTransport` is used (the external lane makes
// no HTTP calls; the transport slot is parity); other helpers stay
// available to sibling suites.
mod common;

use std::collections::VecDeque;
use std::pin::Pin;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};

use a4mp::*;
use common::{MockTransport, collect};
use futures_core::Stream;
use serde_json::{Value, json};

use a4mp::providers::{ClientFraming, ClientProtocol, ExternalAdapter, JsonLinesProtocol};

// ---------------------------------------------------------------------------
// ScriptProcess: scripted output chunks, recorded stdin, scripted exit
// ---------------------------------------------------------------------------

/// Shared observation handle: what the process saw and how it ended.
#[derive(Default)]
struct ProcHandle {
    stdin: Mutex<Vec<bytes::Bytes>>,
    terminates: Mutex<u32>,
    waits: Mutex<u32>,
    /// `wait` ran while scripted output was still undrained — the
    /// lock-held blocking call the drain-before-wait ordering forbids.
    waited_with_undrained_output: std::sync::atomic::AtomicBool,
}

/// A shared "still running" latch for a gated `wait`: `wait` blocks
/// until the latch opens — released by the test (natural exit) or by
/// the terminator (a killed child resolving its blocked wait, the way
/// a kill resolves `waitpid`).
#[derive(Default)]
struct WaitLatch {
    open: Mutex<bool>,
    ready: std::sync::Condvar,
}

impl WaitLatch {
    fn wait(&self) {
        let mut open = self.open.lock().unwrap();
        while !*open {
            open = self.ready.wait(open).unwrap();
        }
    }

    fn release(&self) {
        *self.open.lock().unwrap() = true;
        self.ready.notify_all();
    }
}

/// A stub `Process`: scripted output chunks (a chunk may split a JSON
/// line mid-line), optional stall (output pends forever once drained),
/// a scripted exit code, recorded stdin frames and lifecycle counts.
struct ScriptProcess {
    handle: Arc<ProcHandle>,
    chunks: VecDeque<Result<bytes::Bytes, Error>>,
    /// When drained, yield `Pending` forever instead of `None`.
    stall: bool,
    exit: i32,
    /// When set, `wait` blocks until the latch opens — the "pipes
    /// closed, child still running" shape.
    wait_gate: Option<Arc<WaitLatch>>,
}

impl ScriptProcess {
    fn new(chunks: Vec<&str>, exit: i32) -> (Self, Arc<ProcHandle>) {
        let h = Arc::new(ProcHandle::default());
        (
            Self {
                handle: h.clone(),
                chunks: chunks
                    .into_iter()
                    .map(|c| Ok(bytes::Bytes::from(c.to_owned())))
                    .collect(),
                stall: false,
                exit,
                wait_gate: None,
            },
            h,
        )
    }

    fn stalling(mut self) -> Self {
        self.stall = true;
        self
    }

    /// `wait` blocks until the returned latch is released — by the
    /// test (natural exit) or by the terminator (killed child).
    fn gated_wait(mut self) -> (Self, Arc<WaitLatch>) {
        let latch = Arc::new(WaitLatch::default());
        self.wait_gate = Some(latch.clone());
        (self, latch)
    }
}

/// The resumable per-poll output view: each `output()` call returns a
/// stream that continues where the previous one left off, as the
/// session's poll model requires of host implementations.
struct ProcOut<'a> {
    p: &'a mut ScriptProcess,
}

impl Stream for ProcOut<'_> {
    type Item = Result<bytes::Bytes, Error>;

    fn poll_next(mut self: Pin<&mut Self>, _cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        match self.p.chunks.pop_front() {
            Some(item) => Poll::Ready(Some(item)),
            None if self.p.stall => Poll::Pending,
            None => Poll::Ready(None),
        }
    }
}

/// The shareable stop signal: counts the terminate and releases a
/// gated `wait`, as a real kill resolves a blocked `waitpid`.
struct ScriptTerminator {
    handle: Arc<ProcHandle>,
    gate: Option<Arc<WaitLatch>>,
}

impl ProcessTerminator for ScriptTerminator {
    fn terminate(&self) -> Result<(), Error> {
        *self.handle.terminates.lock().unwrap() += 1;
        if let Some(gate) = &self.gate {
            gate.release();
        }
        Ok(())
    }
}

impl Process for ScriptProcess {
    fn output(&mut self) -> DynStream<'_, bytes::Bytes> {
        Box::pin(ProcOut { p: self })
    }

    fn send_input(&mut self, data: bytes::Bytes) -> Result<(), Error> {
        self.handle.stdin.lock().unwrap().push(data);
        Ok(())
    }

    fn terminator(&self) -> Arc<dyn ProcessTerminator> {
        Arc::new(ScriptTerminator {
            handle: self.handle.clone(),
            gate: self.wait_gate.clone(),
        })
    }

    fn wait(&mut self) -> Result<i32, Error> {
        *self.handle.waits.lock().unwrap() += 1;
        if !self.chunks.is_empty() {
            self.handle
                .waited_with_undrained_output
                .store(true, std::sync::atomic::Ordering::SeqCst);
        }
        if let Some(gate) = self.wait_gate.take() {
            gate.wait();
        }
        Ok(self.exit)
    }
}

/// Stub effect host: records every `ProcessSpec` and hands out the one
/// scripted process. A second spawn without a script reports refusal.
#[derive(Default)]
struct StubEffects {
    next: Mutex<Option<ScriptProcess>>,
    specs: Mutex<Vec<ProcessSpec>>,
}

impl StubEffects {
    fn with(proc: ScriptProcess) -> Self {
        Self {
            next: Mutex::new(Some(proc)),
            specs: Mutex::new(Vec::new()),
        }
    }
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

// ---------------------------------------------------------------------------
// Construction helpers
// ---------------------------------------------------------------------------

fn jsonl_protocol() -> JsonLinesProtocol {
    JsonLinesProtocol::new("acp-test", "cursor-agent >= 1.2", "cursor-agent")
        .with_args(vec![
            "-p".into(),
            "--output-format".into(),
            "stream-json".into(),
            "--model".into(),
            "{model}".into(),
        ])
        .with_method("session/prompt")
}

fn bind(
    proc: ScriptProcess,
    protocol: Arc<dyn ClientProtocol>,
    protocol_name: &str,
) -> (ExternalAdapter, Arc<StubEffects>) {
    let effects = Arc::new(StubEffects::with(proc));
    let target = ServiceTarget::new(
        "cursor",
        Protocol::Other(protocol_name.into()),
        url::Url::parse("https://agent.invalid/").unwrap(),
    );
    let adapter = ExternalAdapter::new(
        target,
        AuthKind::External {
            client: "cursor-agent".into(),
        },
        Arc::new(MockTransport::new()),
        Arc::new(NoCredentials),
        effects.clone(),
        protocol,
    )
    .unwrap();
    (adapter, effects)
}

fn jsonl_adapter(proc: ScriptProcess) -> (ExternalAdapter, Arc<StubEffects>) {
    bind(proc, Arc::new(jsonl_protocol()), "acp-test")
}

fn stdin_json(h: &ProcHandle) -> Value {
    let frames = h.stdin.lock().unwrap();
    assert_eq!(frames.len(), 1, "expected exactly one stdin frame");
    let frame = frames[0].clone();
    assert!(frame.ends_with(b"\n"), "frame must be newline-terminated");
    serde_json::from_slice(&frame).unwrap()
}

// ---------------------------------------------------------------------------
// Request → stdin bytes
// ---------------------------------------------------------------------------

#[tokio::test]
async fn chat_writes_one_jsonrpc_request_line() {
    let (proc, h) = ScriptProcess::new(
        vec![
            "{\"id\":1,\"result\":{\"stopReason\":\"end_turn\",\"usage\":{\"inputTokens\":5,\"outputTokens\":2}}}\n",
        ],
        0,
    );
    let (a, fx) = jsonl_adapter(proc);

    let mut req = ChatRequest {
        model: "gpt-5".into(),
        ..Default::default()
    };
    req.messages.push(Message::text(Role::User, "say hi"));
    req.tools.push(ToolDef {
        name: "lookup".into(),
        description: "find things".into(),
        parameters: json!({"type": "object"}),
        strict: true,
    });
    req.sampling.temperature = Some(0.5);
    req.sampling.max_output_tokens = Some(64);
    req.extensions.insert("cwd".into(), json!("/repo"));

    let out = a.chat(req, &RequestControl::default()).await.unwrap();

    // Launch spec: requirement string and argv template substitution.
    let spec = &fx.specs.lock().unwrap()[0];
    assert_eq!(spec.requirement, "cursor-agent >= 1.2");
    assert_eq!(spec.program, "cursor-agent");
    assert_eq!(
        spec.args,
        vec!["-p", "--output-format", "stream-json", "--model", "gpt-5"]
    );

    // The single stdin frame is one JSON-RPC request line.
    let body = stdin_json(&h);
    assert_eq!(body["jsonrpc"], "2.0");
    assert_eq!(body["id"], 1);
    assert_eq!(body["method"], "session/prompt");
    assert_eq!(body["params"]["model"], "gpt-5");
    assert_eq!(
        body["params"]["messages"],
        json!([{"role": "user", "content": "say hi"}])
    );
    assert_eq!(body["params"]["tools"][0]["name"], "lookup");
    assert_eq!(body["params"]["tools"][0]["strict"], true);
    assert_eq!(body["params"]["temperature"], 0.5);
    assert_eq!(body["params"]["max_output_tokens"], 64);
    assert_eq!(body["params"]["cwd"], "/repo");

    assert!(matches!(out.stop, Some(StopReason::Complete)));
    let usage = out.usage.unwrap();
    assert_eq!(usage.input_tokens, Some(5));
    assert_eq!(usage.output_tokens, Some(2));
    // Exit 0 ran finish → wait observed; a naturally-exited child is
    // reaped, never terminated.
    await_reaped(
        || *h.waits.lock().unwrap() >= 1,
        "the detached reaper never collected the process",
    );
    assert_eq!(*h.terminates.lock().unwrap(), 0);
}

// ---------------------------------------------------------------------------
// JSONL event decode
// ---------------------------------------------------------------------------

#[tokio::test]
async fn chat_stream_decodes_delta_usage_and_finished() {
    let (proc, _h) = ScriptProcess::new(
        vec![
            "{\"type\":\"delta\",\"text\":\"Hel\"}\n",
            "{\"type\":\"delta\",\"text\":\"lo\"}\n",
            "{\"type\":\"usage\",\"input_tokens\":4,\"output_tokens\":1}\n",
            "{\"type\":\"result\",\"stop_reason\":\"end_turn\"}\n",
        ],
        0,
    );
    let (a, _fx) = jsonl_adapter(proc);
    let stream = a
        .chat_stream(ChatRequest::default(), &RequestControl::default())
        .await
        .unwrap();
    let events = collect(stream).await.unwrap();

    let mut text = String::new();
    let mut started = Vec::new();
    let mut finished_parts = Vec::new();
    let mut usage_in = None;
    let mut stop = None;
    for e in &events {
        match e {
            StreamEvent::PartStarted { index, kind } => started.push((*index, *kind)),
            StreamEvent::TextDelta { text: t, .. } => text.push_str(t),
            StreamEvent::PartFinished { index } => finished_parts.push(*index),
            StreamEvent::Usage(u) => usage_in = u.input_tokens,
            StreamEvent::Finished { stop: s } => stop = s.clone(),
            _ => {}
        }
    }
    // The foundation synthesizes PartStarted/PartFinished around bare
    // deltas: the client protocol only mapped frames.
    assert_eq!(started, [(0, PartKind::Text)]);
    assert_eq!(finished_parts, [0]);
    assert_eq!(text, "Hello");
    assert_eq!(usage_in, Some(4));
    assert!(matches!(stop, Some(StopReason::Complete)));
}

#[tokio::test]
async fn eof_with_open_tool_call_reports_incomplete_tool_calls() {
    // The process exits after starting a tool call without a protocol
    // terminal event: the unfinished call must not be silently closed —
    // normalization reports `incomplete_tool_calls`.
    let (proc, _h) = ScriptProcess::new(
        vec![
            "{\"type\":\"tool_call\",\"id\":\"call-7\",\"name\":\"lookup\",\"arguments\":\"{\\\"q\\\":\"}\n",
        ],
        0,
    );
    let (a, _fx) = jsonl_adapter(proc);
    let events = collect(
        a.chat_stream(ChatRequest::default(), &RequestControl::default())
            .await
            .unwrap(),
    )
    .await
    .unwrap();

    assert!(events.iter().any(|e| matches!(
        e,
        StreamEvent::ToolCallStarted { id, name, .. } if id == "call-7" && name == "lookup"
    )));
    assert!(events.iter().any(|e| matches!(
        e,
        StreamEvent::Interrupted {
            cause: InterruptCause::UnexpectedEof,
            incomplete_tool_calls: true
        }
    )));
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, StreamEvent::Finished { .. }))
    );
}

#[tokio::test]
async fn eof_with_open_text_reports_complete_tool_call_state() {
    // Same truncation but only a text part is open: interrupted, and
    // `incomplete_tool_calls` stays false.
    let (proc, _h) = ScriptProcess::new(vec!["{\"type\":\"delta\",\"text\":\"Hel\"}\n"], 0);
    let (a, _fx) = jsonl_adapter(proc);
    let events = collect(
        a.chat_stream(ChatRequest::default(), &RequestControl::default())
            .await
            .unwrap(),
    )
    .await
    .unwrap();

    assert!(events.iter().any(|e| matches!(
        e,
        StreamEvent::Interrupted {
            cause: InterruptCause::UnexpectedEof,
            incomplete_tool_calls: false
        }
    )));
}

#[tokio::test]
async fn terminal_event_closes_open_parts_before_finished() {
    // A `done` frame while a tool call is still open must close the
    // part first: a `PartFinished` landing after `Finished` is invisible
    // to consumers that stop at the terminal event.
    let (proc, _h) = ScriptProcess::new(
        vec![
            "{\"type\":\"tool_call\",\"id\":\"call-9\",\"name\":\"lookup\",\"arguments\":\"{\\\"q\\\":1}\"}\n",
            "{\"type\":\"done\"}\n",
        ],
        0,
    );
    let (a, _fx) = jsonl_adapter(proc);
    let events = collect(
        a.chat_stream(ChatRequest::default(), &RequestControl::default())
            .await
            .unwrap(),
    )
    .await
    .unwrap();

    let part_finished = events
        .iter()
        .position(|e| matches!(e, StreamEvent::PartFinished { .. }));
    let finished = events
        .iter()
        .position(|e| matches!(e, StreamEvent::Finished { .. }));
    assert!(part_finished.is_some() && finished.is_some(), "{events:?}");
    assert!(
        part_finished < finished,
        "PartFinished must precede Finished: {events:?}"
    );
}

#[tokio::test]
async fn chat_fails_when_client_exits_mid_tool_call() {
    // Buffered chat shares the stream's truncation contract: a client
    // that exits with an open tool call and no protocol terminal does
    // not yield a successful `Output` with the partial arguments.
    let (proc, _h) = ScriptProcess::new(
        vec![
            "{\"type\":\"tool_call\",\"id\":\"call-7\",\"name\":\"lookup\",\"arguments\":\"{\\\"q\\\":\"}\n",
        ],
        0,
    );
    let (a, _fx) = jsonl_adapter(proc);
    match a
        .chat(ChatRequest::default(), &RequestControl::default())
        .await
    {
        Err(Error::UpstreamProtocol(m)) => {
            assert!(m.contains("interrupted"), "{m}");
            assert!(m.contains("incomplete"), "{m}");
        }
        other => panic!("expected an interruption error, got {other:?}"),
    }
}

#[tokio::test]
async fn frames_after_done_do_not_reach_the_stream() {
    // The first terminal outcome ends event delivery: a delta the
    // client emits after `done` is dropped, not surfaced.
    let (proc, _h) = ScriptProcess::new(
        vec![
            "{\"type\":\"done\"}\n",
            "{\"type\":\"delta\",\"text\":\"late\"}\n",
        ],
        0,
    );
    let (a, _fx) = jsonl_adapter(proc);
    let events = collect(
        a.chat_stream(ChatRequest::default(), &RequestControl::default())
            .await
            .unwrap(),
    )
    .await
    .unwrap();

    let finished = events
        .iter()
        .position(|e| matches!(e, StreamEvent::Finished { .. }))
        .expect("no Finished event");
    assert_eq!(
        finished,
        events.len() - 1,
        "events followed the terminal: {events:?}"
    );
    assert!(!events.iter().any(|e| matches!(
        e,
        StreamEvent::TextDelta { text, .. } if text == "late"
    )));
}

#[tokio::test]
async fn finished_tool_call_with_truncated_arguments_errors() {
    // `done` after an argument fragment is truncation: the stream
    // reports Interrupted rather than completing the call, and the
    // buffered path surfaces that interruption as an error.
    let (proc, _h) = ScriptProcess::new(
        vec![
            "{\"type\":\"tool_call\",\"id\":\"call-3\",\"name\":\"lookup\",\"arguments\":\"{\\\"q\\\":\"}\n",
            "{\"type\":\"done\"}\n",
        ],
        0,
    );
    let (a, _fx) = jsonl_adapter(proc);
    let events = collect(
        a.chat_stream(ChatRequest::default(), &RequestControl::default())
            .await
            .unwrap(),
    )
    .await
    .unwrap();
    assert!(
        events.iter().any(|e| matches!(
            e,
            StreamEvent::Interrupted {
                incomplete_tool_calls: true,
                ..
            }
        )),
        "expected Interrupted with incomplete_tool_calls: {events:?}"
    );
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, StreamEvent::Finished { .. })),
        "a malformed call must not end in Finished: {events:?}"
    );
    assert!(
        !events
            .iter()
            .any(|e| matches!(e, StreamEvent::PartFinished { .. })),
        "a malformed call is never marked complete: {events:?}"
    );

    let (proc, _h) = ScriptProcess::new(
        vec![
            "{\"type\":\"tool_call\",\"id\":\"call-4\",\"name\":\"lookup\",\"arguments\":\"{\\\"q\\\":\"}\n",
            "{\"type\":\"done\"}\n",
        ],
        0,
    );
    let (a, _fx) = jsonl_adapter(proc);
    match a
        .chat(ChatRequest::default(), &RequestControl::default())
        .await
    {
        Err(Error::UpstreamProtocol(m)) => {
            assert!(m.contains("interrupted"), "{m}");
            assert!(m.contains("incomplete"), "{m}");
        }
        other => panic!("expected an interruption error, got {other:?}"),
    }
}

/// A client whose `finish` hook emits a terminal event followed by
/// more events: the first terminal must end delivery at EOF too.
struct SpillingFinishProtocol;

impl ClientProtocol for SpillingFinishProtocol {
    fn name(&self) -> &str {
        "finish-spill"
    }

    fn spec(&self, _model: &str) -> ProcessSpec {
        ProcessSpec {
            requirement: String::new(),
            program: "spill".into(),
            args: Vec::new(),
            env: Vec::new(),
            cwd: None,
        }
    }

    fn encode(&self, _req: &ChatRequest) -> Result<Vec<bytes::Bytes>, Error> {
        Ok(Vec::new())
    }

    fn decode(&self, _chunk: &[u8], out: &mut Vec<StreamEvent>) -> Result<(), Error> {
        out.push(StreamEvent::Finished { stop: None });
        Ok(())
    }

    fn finish(&self, _exit_code: i32, out: &mut Vec<StreamEvent>) -> Result<(), Error> {
        out.push(StreamEvent::Finished { stop: None });
        out.push(StreamEvent::TextDelta {
            index: 0,
            text: "late".into(),
        });
        Ok(())
    }
}

#[tokio::test]
async fn finish_hook_events_after_a_terminal_are_dropped() {
    // No output at all: EOF runs the finish hook, whose terminal ends
    // delivery — the delta after it never reaches the stream.
    let (proc, _h) = ScriptProcess::new(vec![], 0);
    let (a, _fx) = bind(proc, Arc::new(SpillingFinishProtocol), "finish-spill");
    let events = collect(
        a.chat_stream(ChatRequest::default(), &RequestControl::default())
            .await
            .unwrap(),
    )
    .await
    .unwrap();
    assert_eq!(events.len(), 1, "{events:?}");
    assert!(matches!(events[0], StreamEvent::Finished { .. }));
}

#[tokio::test]
async fn trailing_terminal_line_guards_finish_hook_events() {
    // An unterminated final line still decodes at EOF; once it emits
    // the terminal, the finish hook's events are dropped too.
    let (proc, _h) = ScriptProcess::new(vec!["unterminated trailing line"], 0);
    let (a, _fx) = bind(proc, Arc::new(SpillingFinishProtocol), "finish-spill");
    let events = collect(
        a.chat_stream(ChatRequest::default(), &RequestControl::default())
            .await
            .unwrap(),
    )
    .await
    .unwrap();
    assert_eq!(events.len(), 1, "{events:?}");
    assert!(matches!(events[0], StreamEvent::Finished { .. }));
}

#[tokio::test]
async fn jsonl_line_split_mid_line_is_reassembled() {
    // One JSON line split inside a string token across two chunks.
    let (proc, _h) = ScriptProcess::new(
        vec![
            "{\"type\":\"delta\",\"text\":\"sp",
            "lit\"}\n{\"type\":\"done\"}\n",
        ],
        0,
    );
    let (a, _fx) = jsonl_adapter(proc);
    let events = collect(
        a.chat_stream(ChatRequest::default(), &RequestControl::default())
            .await
            .unwrap(),
    )
    .await
    .unwrap();
    let text: String = events
        .iter()
        .filter_map(|e| match e {
            StreamEvent::TextDelta { text, .. } => Some(text.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(text, "split");
    assert!(
        events
            .iter()
            .any(|e| matches!(e, StreamEvent::Finished { .. }))
    );
}

#[tokio::test]
async fn acp_notification_envelope_decodes_updates() {
    // ACP-shaped notifications: params.update carries the event object.
    let (proc, _h) = ScriptProcess::new(
        vec![
            "{\"jsonrpc\":\"2.0\",\"method\":\"session/update\",\"params\":{\"update\":{\"sessionUpdate\":\"agent_thought_chunk\",\"content\":{\"type\":\"text\",\"text\":\"thinking\"}}}}\n",
            "{\"jsonrpc\":\"2.0\",\"method\":\"session/update\",\"params\":{\"update\":{\"sessionUpdate\":\"agent_message_chunk\",\"content\":{\"type\":\"text\",\"text\":\"answer\"}}}}\n",
            "{\"jsonrpc\":\"2.0\",\"method\":\"session/update\",\"params\":{\"update\":{\"sessionUpdate\":\"tool_call\",\"toolCallId\":\"tc1\",\"title\":\"search\",\"status\":\"in_progress\"}}}\n",
            "{\"jsonrpc\":\"2.0\",\"id\":1,\"result\":{\"stopReason\":\"end_turn\",\"usage\":{\"prompt_tokens\":9,\"completion_tokens\":3,\"total_tokens\":12}}}\n",
        ],
        0,
    );
    let (a, _fx) = jsonl_adapter(proc);
    let events = collect(
        a.chat_stream(ChatRequest::default(), &RequestControl::default())
            .await
            .unwrap(),
    )
    .await
    .unwrap();

    let reasoning: String = events
        .iter()
        .filter_map(|e| match e {
            StreamEvent::ReasoningDelta { text, .. } => Some(text.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(reasoning, "thinking");
    let text: String = events
        .iter()
        .filter_map(|e| match e {
            StreamEvent::TextDelta { text, .. } => Some(text.clone()),
            _ => None,
        })
        .collect();
    assert_eq!(text, "answer");
    assert!(events.iter().any(|e| matches!(
        e,
        StreamEvent::ToolCallStarted { id, name, .. } if id == "tc1" && name == "search"
    )));
    let usage = events
        .iter()
        .filter_map(|e| match e {
            StreamEvent::Usage(u) => Some(u),
            _ => None,
        })
        .last()
        .unwrap();
    assert_eq!(usage.input_tokens, Some(9));
    assert_eq!(usage.output_tokens, Some(3));
    // Unclaimed usage fields stay verbatim.
    assert_eq!(usage.extensions["total_tokens"], 12);
}

#[tokio::test]
async fn non_json_diagnostics_are_tolerated_and_captured() {
    let (proc, _h) = ScriptProcess::new(
        vec!["progress: warming up\n{\"type\":\"delta\",\"text\":\"ok\"}\n{\"type\":\"done\"}\n"],
        0,
    );
    let (a, _fx) = jsonl_adapter(proc);
    let out = a
        .chat(ChatRequest::default(), &RequestControl::default())
        .await
        .unwrap();
    match &out.parts[0] {
        ContentPart::Text { text } => assert_eq!(text, "ok"),
        other => panic!("expected text part, got {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// Exit codes and errors
// ---------------------------------------------------------------------------

#[tokio::test]
async fn nonzero_exit_is_provider_error_with_output_tail() {
    let (proc, _h) = ScriptProcess::new(
        vec![
            "{\"type\":\"delta\",\"text\":\"partial\"}\n",
            "fatal: quota exhausted\n",
        ],
        3,
    );
    let (a, _fx) = jsonl_adapter(proc);
    let err = a
        .chat(ChatRequest::default(), &RequestControl::default())
        .await
        .unwrap_err();
    match err {
        Error::Provider {
            code,
            message,
            retry,
            ..
        } => {
            assert_eq!(code.as_deref(), Some("exit:3"));
            assert!(message.contains("quota exhausted"), "{message}");
            assert!(matches!(retry, RetrySafety::Unsafe));
        }
        other => panic!("expected provider error, got {other:?}"),
    }
}

#[tokio::test]
async fn jsonrpc_error_response_maps_to_provider_error() {
    let (proc, _h) = ScriptProcess::new(
        vec!["{\"id\":1,\"error\":{\"code\":-32601,\"message\":\"method not found\"}}\n"],
        0,
    );
    let (a, _fx) = jsonl_adapter(proc);
    let err = a
        .chat(ChatRequest::default(), &RequestControl::default())
        .await
        .unwrap_err();
    match err {
        Error::Provider {
            code,
            message,
            retry,
            ..
        } => {
            assert_eq!(code.as_deref(), Some("-32601"));
            assert!(message.contains("method not found"), "{message}");
            // A JSON-RPC reserved code means rejected before work.
            assert!(matches!(retry, RetrySafety::Safe));
        }
        other => panic!("expected provider error, got {other:?}"),
    }
}

#[tokio::test]
async fn stream_error_events_terminate_process() {
    let (proc, h) = ScriptProcess::new(
        vec![
            "{\"type\":\"delta\",\"text\":\"half\"}\n",
            "{\"type\":\"error\",\"message\":\"model blew up\"}\n",
            "{\"type\":\"delta\",\"text\":\"never\"}\n",
        ],
        0,
    );
    let (a, _fx) = jsonl_adapter(proc);
    let events = a
        .chat_stream(ChatRequest::default(), &RequestControl::default())
        .await
        .unwrap();
    // Already-decoded events survive; the error then ends the stream.
    match collect(events).await {
        Err(Error::Provider { message, .. }) => assert_eq!(message, "model blew up"),
        other => panic!("expected provider error, got {other:?}"),
    }
    assert!(*h.terminates.lock().unwrap() >= 1);
}

// ---------------------------------------------------------------------------
// Binding gates
// ---------------------------------------------------------------------------

#[tokio::test]
async fn non_external_auth_is_rejected() {
    let (proc, _h) = ScriptProcess::new(vec![], 0);
    let target = ServiceTarget::new(
        "cursor",
        Protocol::Other("acp-test".into()),
        url::Url::parse("https://agent.invalid/").unwrap(),
    );
    match ExternalAdapter::new(
        target,
        AuthKind::Bearer,
        Arc::new(MockTransport::new()),
        Arc::new(NoCredentials),
        Arc::new(StubEffects::with(proc)),
        Arc::new(jsonl_protocol()),
    ) {
        Err(Error::Unsupported(_)) => {}
        Err(other) => panic!("expected unsupported, got {other:?}"),
        Ok(_) => panic!("AuthKind::Bearer must not bind an external lane"),
    }
}

#[tokio::test]
async fn protocol_gate_requires_matching_other_name() {
    let (proc, _h) = ScriptProcess::new(vec![], 0);
    // Wrong family name.
    let target = ServiceTarget::new(
        "cursor",
        Protocol::Other("not-acp".into()),
        url::Url::parse("https://agent.invalid/").unwrap(),
    );
    match ExternalAdapter::new(
        target,
        AuthKind::External {
            client: "cursor-agent".into(),
        },
        Arc::new(MockTransport::new()),
        Arc::new(NoCredentials),
        Arc::new(StubEffects::with(proc)),
        Arc::new(jsonl_protocol()),
    ) {
        Err(Error::Unsupported(m)) => assert!(m.contains("acp-test"), "{m}"),
        Err(other) => panic!("expected unsupported, got {other:?}"),
        Ok(_) => panic!("a mismatched protocol family must not bind"),
    }

    // A named non-Other protocol is rejected too.
    let (proc2, _h2) = ScriptProcess::new(vec![], 0);
    let target = ServiceTarget::new(
        "cursor",
        Protocol::OpenAiChatCompletions,
        url::Url::parse("https://agent.invalid/").unwrap(),
    );
    match ExternalAdapter::new(
        target,
        AuthKind::External {
            client: "cursor-agent".into(),
        },
        Arc::new(MockTransport::new()),
        Arc::new(NoCredentials),
        Arc::new(StubEffects::with(proc2)),
        Arc::new(jsonl_protocol()),
    ) {
        Err(Error::Unsupported(_)) => {}
        Err(other) => panic!("expected unsupported, got {other:?}"),
        Ok(_) => panic!("a named non-Other protocol must not bind"),
    }
}

#[tokio::test]
async fn non_none_credential_is_rejected_before_spawn() {
    let (proc, _h) = ScriptProcess::new(vec![], 0);
    let effects = Arc::new(StubEffects::with(proc));
    let target = ServiceTarget::new(
        "cursor",
        Protocol::Other("acp-test".into()),
        url::Url::parse("https://agent.invalid/").unwrap(),
    );
    let a = ExternalAdapter::new(
        target,
        AuthKind::External {
            client: "cursor-agent".into(),
        },
        Arc::new(MockTransport::new()),
        Arc::new(StaticCredential(Credential::ApiKey(Secret::new(
            common::run_token("api-key"),
        )))),
        effects.clone(),
        Arc::new(jsonl_protocol()),
    )
    .unwrap();
    let err = a
        .chat(ChatRequest::default(), &RequestControl::default())
        .await
        .unwrap_err();
    assert!(matches!(err, Error::Credential(_)));
    // Refused before spawn: the client process never ran with foreign
    // material.
    assert!(effects.specs.lock().unwrap().is_empty());
}

// ---------------------------------------------------------------------------
// Lifecycle: cancellation, end-of-stream, drop
// ---------------------------------------------------------------------------

/// Bounded wait for a detached reaper to land on the handle: process
/// `wait` collects off the poll path now, so its counts are async.
fn await_reaped(pred: impl Fn() -> bool, what: &str) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
    while !pred() {
        assert!(std::time::Instant::now() < deadline, "{what}");
        std::thread::yield_now();
    }
}

#[tokio::test]
async fn cancel_during_stall_terminates_the_process() {
    let (proc, h) = ScriptProcess::new(vec!["{\"type\":\"delta\",\"text\":\"a\"}\n"], 0);
    let (a, _fx) = jsonl_adapter(proc.stalling());
    let ctrl = RequestControl::default();
    let cancel = ctrl.cancel.clone();
    let stream = a.chat_stream(ChatRequest::default(), &ctrl).await.unwrap();
    cancel.cancel();
    match collect(stream).await {
        Err(Error::Cancelled) => {}
        other => panic!("expected cancellation, got {other:?}"),
    }
    assert!(*h.terminates.lock().unwrap() >= 1);
    await_reaped(
        || *h.waits.lock().unwrap() >= 1,
        "the detached reaper never collected the process",
    );
}

#[tokio::test]
async fn cancellation_wakes_an_already_pending_process_stream() {
    struct CancelWake(std::sync::atomic::AtomicBool);
    impl std::task::Wake for CancelWake {
        fn wake(self: Arc<Self>) {
            self.0.store(true, std::sync::atomic::Ordering::SeqCst);
        }
    }
    let (proc, handle) = ScriptProcess::new(vec![], 0);
    let (adapter, effects) = jsonl_adapter(proc.stalling());
    let control = RequestControl::default();
    let mut stream = adapter
        .chat_stream(ChatRequest::default(), &control)
        .await
        .unwrap();
    let notified = Arc::new(CancelWake(std::sync::atomic::AtomicBool::new(false)));
    let waker = std::task::Waker::from(notified.clone());
    let mut context = Context::from_waker(&waker);
    assert!(stream.as_mut().poll_next(&mut context).is_pending());
    control.cancel.cancel();
    assert!(notified.0.load(std::sync::atomic::Ordering::SeqCst));
    assert!(matches!(
        stream.as_mut().poll_next(&mut context),
        Poll::Ready(Some(Err(Error::Cancelled)))
    ));
    assert!(matches!(
        stream.as_mut().poll_next(&mut context),
        Poll::Ready(None)
    ));
    assert_eq!(effects.specs.lock().unwrap().len(), 1);
    assert_eq!(*handle.terminates.lock().unwrap(), 1);
    await_reaped(
        || *handle.waits.lock().unwrap() == 1,
        "the detached reaper never collected the process",
    );
    drop(stream);
    assert_eq!(*handle.waits.lock().unwrap(), 1);
}

#[tokio::test]
async fn eof_exit_wait_is_detached_and_releases_the_held_terminal() {
    // The child closed its pipes while still running: `wait` blocks
    // until the test releases the gate. The trailing `done` decodes at
    // EOF and queues `Finished`, but that event is held for the exit
    // status — and the poll path must not stall inside `wait`.
    let (proc, h) = ScriptProcess::new(
        vec![
            "{\"type\":\"delta\",\"text\":\"hi\"}\n",
            "{\"type\":\"done\"}",
        ],
        0,
    );
    let (proc, gate) = proc.gated_wait();
    let (a, _fx) = jsonl_adapter(proc);
    let mut stream = a
        .chat_stream(ChatRequest::default(), &RequestControl::default())
        .await
        .unwrap();
    let waker = futures_util::task::noop_waker();
    let mut cx = Context::from_waker(&waker);

    assert!(matches!(
        stream.as_mut().poll_next(&mut cx),
        Poll::Ready(Some(Ok(StreamEvent::PartStarted {
            kind: PartKind::Text,
            ..
        })))
    ));
    assert!(matches!(
        stream.as_mut().poll_next(&mut cx),
        Poll::Ready(Some(Ok(StreamEvent::TextDelta { .. })))
    ));
    // The `done` frame's native payload and the decoded part close
    // still deliver — partial output is not held, only the terminal.
    assert!(matches!(
        stream.as_mut().poll_next(&mut cx),
        Poll::Ready(Some(Ok(StreamEvent::Native { .. })))
    ));
    assert!(matches!(
        stream.as_mut().poll_next(&mut cx),
        Poll::Ready(Some(Ok(StreamEvent::PartFinished { .. })))
    ));
    assert!(stream.as_mut().poll_next(&mut cx).is_pending());

    // Releasing the child's `wait` resolves the exit status; the held
    // `Finished` is then released because `finish` accepts code 0.
    gate.release();
    let rest = collect(stream).await.unwrap();
    assert!(
        matches!(rest.last(), Some(StreamEvent::Finished { .. })),
        "expected the held Finished once the exit status was accepted: {rest:?}"
    );
    // Natural exit: no `terminate`, exactly one `wait`.
    assert_eq!(*h.terminates.lock().unwrap(), 0);
    assert_eq!(*h.waits.lock().unwrap(), 1);
}

#[tokio::test]
async fn a_refused_exit_status_suppresses_the_queued_finished() {
    // `done` decodes at EOF and queues `Finished`, but the child exits
    // nonzero: `finish` rejects the status, so the error — not a
    // successful terminal — ends the stream.
    let (proc, _h) = ScriptProcess::new(vec!["{\"type\":\"done\"}"], 7);
    let (a, _fx) = jsonl_adapter(proc);
    let stream = a
        .chat_stream(ChatRequest::default(), &RequestControl::default())
        .await
        .unwrap();
    match collect(stream).await {
        Err(Error::Provider {
            code: Some(code), ..
        }) => assert_eq!(code, "exit:7"),
        other => panic!("expected the refused exit status, got {other:?}"),
    }
}

#[tokio::test]
async fn a_newline_terminated_done_waits_for_the_refused_exit() {
    // `done` arrives newline-terminated before EOF: the terminal must
    // still wait for the child's exit status. Exit 7 ends the stream
    // on the provider error — not on a `Finished` published ahead of
    // the status — and the delta decoded before `done` still delivers.
    let (proc, _h) = ScriptProcess::new(
        vec![
            "{\"type\":\"delta\",\"text\":\"partial\"}\n",
            "{\"type\":\"done\"}\n",
        ],
        7,
    );
    let (a, _fx) = jsonl_adapter(proc);
    let mut stream = a
        .chat_stream(ChatRequest::default(), &RequestControl::default())
        .await
        .unwrap();

    let mut text = String::new();
    loop {
        match std::future::poll_fn(|cx| stream.as_mut().poll_next(cx)).await {
            Some(Ok(StreamEvent::TextDelta { text: delta, .. })) => text.push_str(&delta),
            Some(Ok(StreamEvent::Finished { .. })) => {
                panic!("Finished was published before the exit status")
            }
            Some(Ok(_)) => {}
            Some(Err(Error::Provider {
                code: Some(code), ..
            })) => {
                assert_eq!(code, "exit:7");
                break;
            }
            Some(Err(other)) => panic!("expected the refused exit status, got {other:?}"),
            None => panic!("a refused exit must not end the stream cleanly"),
        }
    }
    assert_eq!(text, "partial");
}

#[tokio::test]
async fn a_mid_stream_terminal_drains_output_before_the_exit_wait() {
    // `done` arrives newline-terminated while output is still behind
    // it: the child's exit can depend on that pipe draining — a
    // real child blocked on a full pipe cannot exit until the reader
    // consumes it. `wait` must therefore run only after output EOF,
    // never holding the process lock across the drain.
    let (proc, h) = ScriptProcess::new(
        vec![
            "{\"type\":\"done\"}\n",
            "trailing diagnostic output the child must flush\n",
        ],
        0,
    );
    let (a, _fx) = jsonl_adapter(proc);
    let events = collect(
        a.chat_stream(ChatRequest::default(), &RequestControl::default())
            .await
            .unwrap(),
    )
    .await
    .unwrap();

    assert!(
        matches!(events.last(), Some(StreamEvent::Finished { .. })),
        "expected the held terminal after the exit status: {events:?}"
    );
    assert_eq!(*h.terminates.lock().unwrap(), 0);
    assert_eq!(*h.waits.lock().unwrap(), 1);
    assert!(
        !h.waited_with_undrained_output
            .load(std::sync::atomic::Ordering::SeqCst),
        "the exit wait ran before the post-terminal output drained"
    );
}

#[tokio::test]
async fn cancellation_during_exit_wait_still_terminates_the_child() {
    // The child closed its pipes but keeps running: `wait` is blocked
    // on the gate. Cancellation must still stop the child — the
    // terminator handle does not need the lock `wait` holds, and
    // terminating releases that blocked wait so the child is reaped
    // exactly once.
    let (proc, h) = ScriptProcess::new(vec!["{\"type\":\"done\"}"], 0);
    let (proc, _gate) = proc.gated_wait();
    let (a, _fx) = jsonl_adapter(proc);
    let ctrl = RequestControl::default();
    let cancel = ctrl.cancel.clone();
    let mut stream = a.chat_stream(ChatRequest::default(), &ctrl).await.unwrap();
    let waker = futures_util::task::noop_waker();
    let mut cx = Context::from_waker(&waker);

    // Output EOF: the trailing `done` decodes — its `Native` payload
    // still delivers while `Finished` is held — and the detached
    // `wait` pends on the gate, keeping the stream cancellable.
    assert!(matches!(
        stream.as_mut().poll_next(&mut cx),
        Poll::Ready(Some(Ok(StreamEvent::Native { .. })))
    ));
    assert!(stream.as_mut().poll_next(&mut cx).is_pending());
    cancel.cancel();
    assert!(matches!(
        stream.as_mut().poll_next(&mut cx),
        Poll::Ready(Some(Err(Error::Cancelled)))
    ));
    // Termination itself released the blocked `wait`: the exit
    // worker's `wait` is the child's single reap — no second `wait`
    // queues behind it.
    await_reaped(
        || *h.terminates.lock().unwrap() == 1 && *h.waits.lock().unwrap() == 1,
        "termination never released the child's blocked wait",
    );
}

#[tokio::test]
async fn cancellation_before_open_never_spawns_the_process() {
    let (proc, handle) = ScriptProcess::new(vec![], 0);
    let (adapter, effects) = jsonl_adapter(proc);
    let control = RequestControl::default();
    control.cancel.cancel();
    assert!(matches!(
        adapter.chat_stream(ChatRequest::default(), &control).await,
        Err(Error::Cancelled)
    ));
    assert!(effects.specs.lock().unwrap().is_empty());
    assert!(handle.stdin.lock().unwrap().is_empty());
}

#[tokio::test]
async fn dropping_the_stream_terminates_the_process() {
    let (proc, h) = ScriptProcess::new(
        vec![
            "{\"type\":\"delta\",\"text\":\"x\"}\n",
            "{\"type\":\"delta\",\"text\":\"y\"}\n",
        ],
        0,
    );
    let (a, _fx) = jsonl_adapter(proc.stalling());
    let mut stream = a
        .chat_stream(ChatRequest::default(), &RequestControl::default())
        .await
        .unwrap();
    // Pull one event, then drop with output still pending.
    let first = std::future::poll_fn(|cx| stream.as_mut().poll_next(cx)).await;
    assert!(matches!(first, Some(Ok(StreamEvent::PartStarted { .. }))));
    drop(stream);
    assert!(*h.terminates.lock().unwrap() >= 1);
    await_reaped(
        || *h.waits.lock().unwrap() >= 1,
        "the detached reaper never collected the process",
    );
}

#[tokio::test]
async fn end_of_stream_waits_and_closes_parts() {
    let (proc, h) = ScriptProcess::new(vec!["{\"type\":\"delta\",\"text\":\"x\"}\n"], 0);
    let (a, _fx) = jsonl_adapter(proc);
    let events = collect(
        a.chat_stream(ChatRequest::default(), &RequestControl::default())
            .await
            .unwrap(),
    )
    .await
    .unwrap();
    assert!(
        events
            .iter()
            .any(|e| matches!(e, StreamEvent::PartFinished { index: 0 }))
    );
    // A natural completion collects the exit status without forced
    // shutdown: terminating first would overwrite it with a signal code.
    assert!(*h.waits.lock().unwrap() >= 1);
    assert_eq!(*h.terminates.lock().unwrap(), 0);
}

// ---------------------------------------------------------------------------
// Output assembly
// ---------------------------------------------------------------------------

#[tokio::test]
async fn chat_assembles_output_from_the_event_stream() {
    let (proc, _h) = ScriptProcess::new(
        vec![
            "{\"type\":\"thought\",\"text\":\"plan\"}\n",
            "{\"type\":\"delta\",\"text\":\"Hello \"}\n",
            "{\"type\":\"delta\",\"text\":\"world\"}\n",
            "{\"type\":\"tool_call\",\"id\":\"t9\",\"name\":\"lookup\",\"arguments\":{\"q\":\"x\"}}\n",
            "{\"id\":1,\"result\":{\"stop_reason\":\"tool_use\",\"usage\":{\"input_tokens\":7,\"output_tokens\":5}}}\n",
        ],
        0,
    );
    let (a, _fx) = jsonl_adapter(proc);
    let out = a
        .chat(ChatRequest::default(), &RequestControl::default())
        .await
        .unwrap();

    assert_eq!(out.parts.len(), 3);
    match &out.parts[0] {
        ContentPart::Reasoning(rb) => {
            assert_eq!(rb.protocol, Protocol::Other("acp-test".into()));
            assert_eq!(rb.summary.as_deref(), Some("plan"));
        }
        other => panic!("expected reasoning part, got {other:?}"),
    }
    match &out.parts[1] {
        ContentPart::Text { text } => assert_eq!(text, "Hello world"),
        other => panic!("expected text part, got {other:?}"),
    }
    match &out.parts[2] {
        ContentPart::ToolCall(tc) => {
            assert_eq!(tc.id, "t9");
            assert_eq!(tc.name, "lookup");
            assert_eq!(tc.arguments, json!({"q": "x"}));
        }
        other => panic!("expected tool call, got {other:?}"),
    }
    assert!(matches!(out.stop, Some(StopReason::ToolUse)));
    let usage = out.usage.unwrap();
    assert_eq!(usage.input_tokens, Some(7));
    assert_eq!(usage.output_tokens, Some(5));
}

// ---------------------------------------------------------------------------
// ClientFraming::Whole — the argv/stdin-once client shape
// ---------------------------------------------------------------------------

/// A one-shot test client: takes the request via argv (`encode` is
/// empty), prints a single JSON object, exits. Covers the non-line
/// framing arm of the foundation and proves `ClientProtocol` is the
/// extension point (not a JSONL-only hook).
struct WholeShot;

impl ClientProtocol for WholeShot {
    fn name(&self) -> &str {
        "whole-shot"
    }

    fn spec(&self, model: &str) -> ProcessSpec {
        ProcessSpec {
            requirement: "oneshot-cli >= 0.1".into(),
            program: "oneshot".into(),
            args: vec!["--model".into(), model.into()],
            env: vec![],
            cwd: None,
        }
    }

    fn encode(&self, _req: &ChatRequest) -> Result<Vec<bytes::Bytes>, Error> {
        Ok(vec![])
    }

    fn framing(&self) -> ClientFraming {
        ClientFraming::Whole
    }

    fn decode(&self, chunk: &[u8], out: &mut Vec<StreamEvent>) -> Result<(), Error> {
        let v: Value = serde_json::from_slice(chunk)
            .map_err(|e| Error::Protocol(format!("oneshot output: {e}")))?;
        if let Some(t) = v["text"].as_str() {
            out.push(StreamEvent::TextDelta {
                index: 0,
                text: t.to_owned(),
            });
        }
        out.push(StreamEvent::Finished {
            stop: Some(StopReason::Complete),
        });
        Ok(())
    }

    fn finish(&self, exit_code: i32, _out: &mut Vec<StreamEvent>) -> Result<(), Error> {
        if exit_code == 0 {
            Ok(())
        } else {
            Err(Error::Provider {
                status: None,
                code: Some(format!("exit:{exit_code}")),
                message: "oneshot failed".into(),
                retry: RetrySafety::Unsafe,
                raw: None,
                failure_class: None,
                retry_after_ms: None,
            })
        }
    }
}

#[tokio::test]
async fn whole_framing_delivers_one_frame_at_eof() {
    let (proc, h) = ScriptProcess::new(
        // Output split across chunks; Whole buffers it all.
        vec!["{\"text\":\"one", " shot\"}"],
        0,
    );
    let (a, fx) = bind(proc, Arc::new(WholeShot), "whole-shot");
    let out = a
        .chat(
            ChatRequest {
                model: "m9".into(),
                ..Default::default()
            },
            &RequestControl::default(),
        )
        .await
        .unwrap();
    match &out.parts[0] {
        ContentPart::Text { text } => assert_eq!(text, "one shot"),
        other => panic!("expected text, got {other:?}"),
    }
    // argv carried the model; no stdin frames were written.
    let spec = &fx.specs.lock().unwrap()[0];
    assert_eq!(spec.args, vec!["--model", "m9"]);
    assert!(h.stdin.lock().unwrap().is_empty());
    assert!(matches!(out.stop, Some(StopReason::Complete)));
}
