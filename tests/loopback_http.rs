//! Provider contract tests over a real loopback HTTP socket.
//!
//! These tests intentionally do not use the scripted in-memory transport:
//! the provider adapter, reqwest transport, HTTP framing and SSE decoder all
//! participate, while the only peer is a listener bound to `127.0.0.1`.

#![cfg(feature = "reqwest-transport")]

mod common;

use std::io;
use std::sync::Arc;
use std::time::Duration;

use a4mp::*;
use common::collect;
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::TcpStream;
use tokio::sync::oneshot;
use tokio::task::JoinHandle;

const TIMEOUT: Duration = Duration::from_secs(5);

#[derive(Debug)]
struct CapturedRequest {
    method: String,
    path: String,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
}

impl CapturedRequest {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(key, _)| key.eq_ignore_ascii_case(name))
            .map(|(_, value)| value.as_str())
    }

    fn json(&self) -> Value {
        serde_json::from_slice(&self.body).expect("captured request body is JSON")
    }
}

struct LoopbackServer {
    addr: std::net::SocketAddr,
    captured: oneshot::Receiver<CapturedRequest>,
    join: JoinHandle<()>,
}

impl LoopbackServer {
    async fn finish(self) -> CapturedRequest {
        let captured = tokio::time::timeout(TIMEOUT, self.captured)
            .await
            .expect("loopback server did not capture the request")
            .expect("loopback server dropped the capture channel");
        tokio::time::timeout(TIMEOUT, self.join)
            .await
            .expect("loopback server did not finish")
            .expect("loopback server task panicked");
        captured
    }
}

struct ScriptResponse {
    status: u16,
    reason: &'static str,
    headers: Vec<(String, String)>,
    body: Vec<u8>,
    chunks: Vec<Vec<u8>>,
    event_stream: bool,
}

impl ScriptResponse {
    fn json(
        status: u16,
        reason: &'static str,
        headers: Vec<(String, String)>,
        body: Value,
    ) -> Self {
        Self {
            status,
            reason,
            headers,
            body: serde_json::to_vec(&body).unwrap(),
            chunks: Vec::new(),
            event_stream: false,
        }
    }

    fn sse(chunks: Vec<Vec<u8>>) -> Self {
        Self {
            status: 200,
            reason: "OK",
            headers: Vec::new(),
            body: Vec::new(),
            chunks,
            event_stream: true,
        }
    }

    async fn write(self, socket: &mut TcpStream) {
        let mut head = format!(
            "HTTP/1.1 {} {}\r\nconnection: close\r\n",
            self.status, self.reason
        );
        if self.event_stream {
            head.push_str("content-type: text/event-stream\r\ntransfer-encoding: chunked\r\n");
        } else {
            head.push_str("content-type: application/json\r\n");
            head.push_str(&format!("content-length: {}\r\n", self.body.len()));
        }
        for (name, value) in &self.headers {
            head.push_str(&format!("{name}: {value}\r\n"));
        }
        head.push_str("\r\n");
        socket.write_all(head.as_bytes()).await.unwrap();

        if self.event_stream {
            // Emit one HTTP chunk per scripted piece, flushing between pieces
            // so frame fragments really can arrive across byte-stream reads.
            for chunk in self.chunks {
                socket
                    .write_all(format!("{:x}\r\n", chunk.len()).as_bytes())
                    .await
                    .unwrap();
                socket.write_all(&chunk).await.unwrap();
                socket.write_all(b"\r\n").await.unwrap();
                socket.flush().await.unwrap();
                tokio::task::yield_now().await;
            }
            socket.write_all(b"0\r\n\r\n").await.unwrap();
        } else {
            socket.write_all(&self.body).await.unwrap();
        }
        socket.flush().await.unwrap();
    }
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n").map(|p| p + 4)
}

async fn read_request(socket: &mut TcpStream) -> CapturedRequest {
    let mut buf = Vec::new();
    let header_end = loop {
        if let Some(end) = find_header_end(&buf) {
            break end;
        }
        let mut chunk = [0_u8; 4096];
        let n = socket.read(&mut chunk).await.unwrap();
        assert!(n > 0, "loopback client closed before completing headers");
        buf.extend_from_slice(&chunk[..n]);
        assert!(buf.len() <= 64 * 1024, "loopback request head is too large");
    };

    let head = String::from_utf8_lossy(&buf[..header_end - 4]).into_owned();
    let mut lines = head.split("\r\n");
    let request_line = lines.next().expect("request line");
    let mut request_parts = request_line.split_whitespace();
    let method = request_parts.next().expect("request method").to_owned();
    let path = request_parts.next().expect("request path").to_owned();
    let headers: Vec<(String, String)> = lines
        .filter_map(|line| {
            let (name, value) = line.split_once(':')?;
            Some((name.trim().to_owned(), value.trim().to_owned()))
        })
        .collect();
    let content_length = headers
        .iter()
        .find(|(name, _)| name.eq_ignore_ascii_case("content-length"))
        .and_then(|(_, value)| value.parse::<usize>().ok())
        .unwrap_or(0);

    while buf.len() < header_end + content_length {
        let mut chunk = [0_u8; 4096];
        let n = socket.read(&mut chunk).await.unwrap();
        assert!(n > 0, "loopback client closed before completing the body");
        buf.extend_from_slice(&chunk[..n]);
    }

    CapturedRequest {
        method,
        path,
        headers,
        body: buf[header_end..header_end + content_length].to_vec(),
    }
}

async fn spawn_loopback(response: ScriptResponse) -> LoopbackServer {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (tx, rx) = oneshot::channel();
    let join = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let request = read_request(&mut socket).await;
        response.write(&mut socket).await;
        let _ = tx.send(request);
    });
    LoopbackServer {
        addr,
        captured: rx,
        join,
    }
}

fn awkward_sse_chunks(body: &str) -> Vec<Vec<u8>> {
    let widths = [1_usize, 7, 2, 19, 3, 31, 5, 13];
    let bytes = body.as_bytes();
    let mut out = Vec::new();
    let mut at = 0;
    let mut width_index = 0;
    while at < bytes.len() {
        let width = widths[width_index % widths.len()].min(bytes.len() - at);
        out.push(bytes[at..at + width].to_vec());
        at += width;
        width_index += 1;
    }
    out
}

fn sse_frame(value: Value) -> String {
    format!("data: {}\n\n", serde_json::to_string(&value).unwrap())
}

fn transport() -> ReqwestTransport {
    ReqwestTransport::with_client(reqwest::Client::builder().no_proxy().build().unwrap())
}

fn openai_adapter(addr: std::net::SocketAddr, token: &str) -> OpenAiAdapter {
    let target = ServiceTarget::new(
        "loopback-openai",
        Protocol::OpenAiChatCompletions,
        url::Url::parse(&format!("http://{addr}/v1")).unwrap(),
    );
    OpenAiAdapter::new(
        target,
        AuthKind::Bearer,
        Arc::new(transport()),
        Arc::new(StaticCredential(Credential::Bearer {
            token: Secret::new(token),
            expires_at: None,
        })),
    )
    .unwrap()
}

fn anthropic_adapter(addr: std::net::SocketAddr, token: &str) -> AnthropicAdapter {
    let target = ServiceTarget::new(
        "loopback-anthropic",
        Protocol::AnthropicMessages,
        url::Url::parse(&format!("http://{addr}")).unwrap(),
    );
    AnthropicAdapter::new(
        target,
        AuthKind::ApiKey,
        Arc::new(transport()),
        Arc::new(StaticCredential(Credential::ApiKey(Secret::new(token)))),
    )
    .unwrap()
}

fn gemini_adapter(addr: std::net::SocketAddr, token: &str) -> GeminiAdapter {
    let target = ServiceTarget::new(
        "loopback-gemini",
        Protocol::GeminiGenerateContent,
        url::Url::parse(&format!("http://{addr}")).unwrap(),
    );
    GeminiAdapter::new(
        target,
        AuthKind::ApiKey,
        Arc::new(transport()),
        Arc::new(StaticCredential(Credential::ApiKey(Secret::new(token)))),
    )
    .unwrap()
}

#[derive(Clone, Copy)]
enum LoopbackProvider {
    OpenAi,
    Anthropic,
    Gemini,
}

impl LoopbackProvider {
    const ALL: [Self; 3] = [Self::OpenAi, Self::Anthropic, Self::Gemini];

    fn name(self) -> &'static str {
        match self {
            Self::OpenAi => "openai-chat",
            Self::Anthropic => "anthropic-messages",
            Self::Gemini => "gemini-generate",
        }
    }

    fn adapter(self, addr: std::net::SocketAddr) -> Arc<dyn Adapter> {
        match self {
            Self::OpenAi => Arc::new(openai_adapter(
                addr,
                common::run_token("loopback-matrix-openai-key"),
            )),
            Self::Anthropic => Arc::new(anthropic_adapter(
                addr,
                common::run_token("loopback-matrix-anthropic-key"),
            )),
            Self::Gemini => Arc::new(gemini_adapter(
                addr,
                common::run_token("loopback-matrix-gemini-key"),
            )),
        }
    }

    fn stream_body(self) -> &'static str {
        match self {
            Self::OpenAi => concat!(
                "data: {\"choices\":[{\"delta\":{\"content\":\"Hel\"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"content\":\"lo\"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":2,\"total_tokens\":7}}\n\n",
                "data: [DONE]\n\n"
            ),
            Self::Anthropic => concat!(
                "event: message_start\n",
                "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_loopback_matrix\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"blackbox-model\",\"content\":[],\"stop_reason\":null,\"usage\":{\"input_tokens\":5,\"output_tokens\":1}}}\n\n",
                "event: content_block_start\n",
                "data: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
                "event: content_block_delta\n",
                "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hel\"}}\n\n",
                "event: content_block_delta\n",
                "data: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"lo\"}}\n\n",
                "event: content_block_stop\n",
                "data: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
                "event: message_delta\n",
                "data: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\",\"stop_sequence\":null},\"usage\":{\"output_tokens\":2}}\n\n",
                "event: message_stop\n",
                "data: {\"type\":\"message_stop\"}\n\n"
            ),
            Self::Gemini => concat!(
                "data: {\"candidates\":[{\"index\":0,\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"Hel\"}]}}]}\n\n",
                "data: {\"candidates\":[{\"index\":0,\"content\":{\"role\":\"model\",\"parts\":[{\"text\":\"lo\"}]}}]}\n\n",
                "data: {\"candidates\":[{\"index\":0,\"content\":{\"role\":\"model\",\"parts\":[]},\"finishReason\":\"STOP\"}],\"usageMetadata\":{\"promptTokenCount\":5,\"candidatesTokenCount\":2}}\n\n"
            ),
        }
    }

    fn expected_target(self) -> &'static str {
        match self {
            Self::OpenAi => "/v1/chat/completions",
            Self::Anthropic => "/v1/messages",
            Self::Gemini => "/v1beta/models/blackbox-model:streamGenerateContent?alt=sse",
        }
    }
}

fn matrix_chat_request() -> ChatRequest {
    ChatRequest {
        model: "blackbox-model".into(),
        messages: vec![Message::text(Role::User, "hello")],
        ..Default::default()
    }
}

fn streamed_text(events: &[StreamEvent]) -> String {
    events
        .iter()
        .filter_map(|event| match event {
            StreamEvent::TextDelta { text, .. } => Some(text.as_str()),
            _ => None,
        })
        .collect()
}

#[tokio::test]
async fn fragmented_sse_streams_survive_real_loopback_http_for_all_chat_providers() {
    for provider in LoopbackProvider::ALL {
        let server = spawn_loopback(ScriptResponse::sse(awkward_sse_chunks(
            provider.stream_body(),
        )))
        .await;
        let adapter = provider.adapter(server.addr);

        let stream = tokio::time::timeout(
            TIMEOUT,
            adapter.chat_stream(matrix_chat_request(), &RequestControl::default()),
        )
        .await
        .expect("opening the loopback stream timed out")
        .unwrap_or_else(|err| panic!("{} did not open its stream: {err}", provider.name()));
        let events = tokio::time::timeout(TIMEOUT, collect(stream))
            .await
            .expect("collecting the loopback stream timed out")
            .unwrap_or_else(|err| panic!("{} stream failed: {err}", provider.name()));

        assert_eq!(
            streamed_text(&events),
            "Hello",
            "{} lost or reordered fragmented SSE deltas",
            provider.name()
        );
        assert!(
            events.iter().any(
                |event| matches!(event, StreamEvent::Usage(usage) if usage.output_tokens == Some(2))
            ),
            "{} did not surface terminal usage: {events:?}",
            provider.name()
        );
        assert_eq!(
            events
                .iter()
                .filter(|event| matches!(event, StreamEvent::Finished { .. }))
                .count(),
            1,
            "{} emitted zero or duplicate terminal events: {events:?}",
            provider.name()
        );
        let mut content_events = events
            .iter()
            .filter(|event| !matches!(event, StreamEvent::Usage(_)));
        assert!(
            matches!(
                content_events.next_back(),
                Some(StreamEvent::Finished {
                    stop: Some(StopReason::Complete)
                })
            ),
            "{} content stream did not terminate cleanly: {events:?}",
            provider.name()
        );

        let captured = server.finish().await;
        assert_eq!(captured.method, "POST", "{}", provider.name());
        assert_eq!(
            captured.path,
            provider.expected_target(),
            "{}",
            provider.name()
        );
        let sent = captured.json();
        match provider {
            LoopbackProvider::OpenAi | LoopbackProvider::Anthropic => {
                assert_eq!(sent["model"], "blackbox-model", "{}", provider.name());
                assert_eq!(sent["stream"], true, "{}", provider.name());
            }
            LoopbackProvider::Gemini => {
                assert!(sent["contents"].is_array(), "{}", provider.name());
            }
        }
    }
}

struct LoopbackErrorCase {
    provider: LoopbackProvider,
    status: u16,
    body: Value,
    code: &'static str,
    message: &'static str,
    retry: RetrySafety,
}

#[tokio::test]
async fn upstream_error_status_and_body_survive_real_loopback_http() {
    let cases = vec![
        LoopbackErrorCase {
            provider: LoopbackProvider::OpenAi,
            status: 429,
            body: json!({"error":{"message":"quota denied","type":"rate_limited","code":"rate_limited"}}),
            code: "rate_limited",
            message: "quota denied",
            retry: RetrySafety::Safe,
        },
        LoopbackErrorCase {
            provider: LoopbackProvider::Anthropic,
            status: 529,
            body: json!({"type":"error","error":{"type":"overloaded_error","message":"upstream overloaded"}}),
            code: "overloaded_error",
            message: "upstream overloaded",
            retry: RetrySafety::Unsafe,
        },
        LoopbackErrorCase {
            provider: LoopbackProvider::Gemini,
            status: 503,
            body: json!({"error":{"code":503,"message":"backend unavailable","status":"UNAVAILABLE"}}),
            code: "UNAVAILABLE",
            message: "backend unavailable",
            retry: RetrySafety::Unsafe,
        },
    ];

    for case in cases {
        let server = spawn_loopback(ScriptResponse::json(
            case.status,
            "upstream-error",
            Vec::new(),
            case.body.clone(),
        ))
        .await;
        let adapter = case.provider.adapter(server.addr);

        let err = match tokio::time::timeout(
            TIMEOUT,
            adapter.chat_stream(matrix_chat_request(), &RequestControl::default()),
        )
        .await
        {
            Err(_) => panic!("{} loopback request timed out", case.provider.name()),
            Ok(Ok(_)) => panic!(
                "{} turned a non-2xx upstream response into a stream",
                case.provider.name()
            ),
            Ok(Err(err)) => err,
        };
        match err {
            Error::Provider {
                status,
                code,
                message,
                retry,
                raw,
                ..
            } => {
                assert_eq!(status, Some(case.status), "{}", case.provider.name());
                assert_eq!(code.as_deref(), Some(case.code), "{}", case.provider.name());
                assert_eq!(message, case.message, "{}", case.provider.name());
                assert_eq!(retry, case.retry, "{}", case.provider.name());
                assert_eq!(raw.as_ref(), Some(&case.body), "{}", case.provider.name());
            }
            other => panic!(
                "{} collapsed an upstream rejection into a non-provider error: {other:?}",
                case.provider.name()
            ),
        }

        let captured = server.finish().await;
        assert_eq!(captured.method, "POST", "{}", case.provider.name());
    }
}

#[tokio::test]
async fn unsupported_capabilities_fail_before_any_loopback_network_dispatch() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let addr = listener.local_addr().unwrap();
    let openai = LoopbackProvider::OpenAi.adapter(addr);
    let anthropic = LoopbackProvider::Anthropic.adapter(addr);
    let gemini = LoopbackProvider::Gemini.adapter(addr);
    let ctrl = RequestControl::default();

    let err = openai
        .rerank(
            RerankRequest {
                model: "blackbox-model".into(),
                query: "q".into(),
                documents: vec!["d".into()],
                top_n: None,
                extensions: Default::default(),
            },
            &ctrl,
        )
        .await
        .expect_err("OpenAI-compatible rerank is not an implemented capability");
    assert!(matches!(err, Error::Unsupported(_)), "{err:?}");
    assert_eq!(err.retry_safety(), RetrySafety::Safe);

    let err = anthropic
        .embed(EmbedRequest::default(), &ctrl)
        .await
        .expect_err("Anthropic embeddings are not an implemented capability");
    assert!(matches!(err, Error::Unsupported(_)), "{err:?}");
    assert_eq!(err.retry_safety(), RetrySafety::Safe);

    let err = gemini
        .classify(
            ClassifyRequest {
                model: "blackbox-model".into(),
                inputs: vec!["x".into()],
                labels: vec!["yes".into(), "no".into()],
                extensions: Default::default(),
            },
            &ctrl,
        )
        .await
        .expect_err("Gemini classification is not an implemented capability");
    assert!(matches!(err, Error::Unsupported(_)), "{err:?}");
    assert_eq!(err.retry_safety(), RetrySafety::Safe);
    assert_eq!(
        listener.accept().unwrap_err().kind(),
        io::ErrorKind::WouldBlock
    );
}

#[tokio::test]
async fn openai_streaming_tool_call_chunks_survive_real_loopback_http() {
    let mut sse = String::new();
    sse.push_str(&sse_frame(json!({
        "choices": [{
            "delta": {
                "tool_calls": [{
                    "index": 0,
                    "id": "call_1",
                    "function": {"name": "lookup", "arguments": "{\"q\":\""}
                }]
            }
        }]
    })));
    sse.push_str(&sse_frame(json!({
        "choices": [{
            "delta": {
                "tool_calls": [{
                    "index": 0,
                    "function": {"arguments": "x\",\"nested\":"}
                }]
            }
        }]
    })));
    sse.push_str(&sse_frame(json!({
        "choices": [{
            "delta": {
                "tool_calls": [{
                    "index": 0,
                    "function": {"arguments": "true}"}
                }]
            }
        }]
    })));
    sse.push_str(&sse_frame(json!({
        "choices": [{"delta": {}, "finish_reason": "tool_calls"}],
        "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}
    })));
    sse.push_str("data: [DONE]\n\n");

    let server = spawn_loopback(ScriptResponse::sse(awkward_sse_chunks(&sse))).await;
    let token = common::fixture_token("loopback-openai-bearer");
    let adapter = openai_adapter(server.addr, &token);
    let mut request = ChatRequest {
        model: "loopback-chat".into(),
        ..Default::default()
    };
    request
        .messages
        .push(Message::text(Role::User, "look up x"));
    request.tools.push(ToolDef {
        name: "lookup".into(),
        description: "lookup tool".into(),
        parameters: json!({"type": "object"}),
        strict: true,
    });

    let stream = tokio::time::timeout(
        TIMEOUT,
        adapter.chat_stream(request, &RequestControl::default()),
    )
    .await
    .expect("opening the loopback stream timed out")
    .unwrap();
    let events = tokio::time::timeout(TIMEOUT, collect(stream))
        .await
        .expect("collecting the loopback stream timed out")
        .unwrap();
    let captured = server.finish().await;

    assert_eq!(captured.method, "POST");
    assert_eq!(captured.path, "/v1/chat/completions");
    assert_eq!(
        captured.header("authorization"),
        Some(format!("Bearer {token}").as_str())
    );
    let body = captured.json();
    assert_eq!(body["stream"], true);
    assert_eq!(body["stream_options"]["include_usage"], true);
    assert_eq!(body["tools"][0]["function"]["name"], "lookup");

    let mut starts = Vec::new();
    let mut arguments = String::new();
    let mut finished_tool_part = false;
    let mut usage_position = None;
    let mut finish_position = None;
    for (position, event) in events.iter().enumerate() {
        match event {
            StreamEvent::ToolCallStarted { id, name, .. } => {
                starts.push((id.clone(), name.clone()));
            }
            StreamEvent::ToolCallDelta {
                arguments: delta, ..
            } => arguments.push_str(delta),
            StreamEvent::PartFinished { .. } => finished_tool_part = true,
            StreamEvent::Usage(usage) => {
                assert_eq!(usage.input_tokens, Some(11));
                assert_eq!(usage.output_tokens, Some(7));
                usage_position = Some(position);
            }
            StreamEvent::Finished { stop } => {
                assert!(matches!(stop, Some(StopReason::ToolUse)));
                finish_position = Some(position);
            }
            _ => {}
        }
    }
    assert_eq!(
        starts,
        vec![("call_1".to_owned(), "lookup".to_owned())],
        "the chunked tool call must produce exactly one start event"
    );
    assert_eq!(arguments, "{\"q\":\"x\",\"nested\":true}");
    assert!(finished_tool_part, "the tool part did not close");
    let usage_position = usage_position.expect("the stream did not emit usage");
    let finish_position = finish_position.expect("the stream did not finish");
    assert!(
        usage_position < finish_position,
        "usage must precede the terminal event: {events:?}"
    );
}

#[tokio::test]
async fn anthropic_stop_sequence_stream_survives_real_loopback_http() {
    let mut sse = String::new();
    sse.push_str(&sse_frame(json!({
        "type": "message_start",
        "message": {
            "id": "msg_loopback",
            "type": "message",
            "role": "assistant",
            "model": "claude-loopback",
            "content": [],
            "usage": {"input_tokens": 9, "output_tokens": 0}
        }
    })));
    sse.push_str(&sse_frame(json!({
        "type": "content_block_start",
        "index": 0,
        "content_block": {"type": "text", "text": ""}
    })));
    sse.push_str(&sse_frame(json!({
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": "done"}
    })));
    sse.push_str(&sse_frame(json!({
        "type": "content_block_stop",
        "index": 0
    })));
    sse.push_str(&sse_frame(json!({
        "type": "message_delta",
        "delta": {"stop_reason": "stop_sequence", "stop_sequence": "END"},
        "usage": {"output_tokens": 2}
    })));
    sse.push_str(&sse_frame(json!({"type": "message_stop"})));

    let server = spawn_loopback(ScriptResponse::sse(awkward_sse_chunks(&sse))).await;
    let token = common::fixture_token("loopback-anthropic-key");
    let adapter = anthropic_adapter(server.addr, &token);
    let mut request = ChatRequest {
        model: "claude-loopback".into(),
        ..Default::default()
    };
    request
        .messages
        .push(Message::text(Role::User, "finish at END"));
    request.sampling.max_output_tokens = Some(32);
    request.sampling.stop.push("END".into());

    let stream = tokio::time::timeout(
        TIMEOUT,
        adapter.chat_stream(request, &RequestControl::default()),
    )
    .await
    .expect("opening the loopback stream timed out")
    .unwrap();
    let events = tokio::time::timeout(TIMEOUT, collect(stream))
        .await
        .expect("collecting the loopback stream timed out")
        .unwrap();
    let captured = server.finish().await;

    assert_eq!(captured.method, "POST");
    assert_eq!(captured.path, "/v1/messages");
    assert_eq!(captured.header("x-api-key"), Some(token.as_str()));
    assert_eq!(captured.header("anthropic-version"), Some("2023-06-01"));
    let body = captured.json();
    assert_eq!(body["stream"], true);
    assert_eq!(body["stop_sequences"], json!(["END"]));
    assert_eq!(body["max_tokens"], 32);

    let text: String = events
        .iter()
        .filter_map(|event| match event {
            StreamEvent::TextDelta { text, .. } => Some(text.as_str()),
            _ => None,
        })
        .collect();
    assert_eq!(text, "done");
    let usages: Vec<&Usage> = events
        .iter()
        .filter_map(|event| match event {
            StreamEvent::Usage(usage) => Some(usage),
            _ => None,
        })
        .collect();
    assert_eq!(
        usages.len(),
        2,
        "message-start and delta usage both surface"
    );
    assert_eq!(usages[0].input_tokens, Some(9));
    assert_eq!(usages[1].output_tokens, Some(2));
    assert!(
        matches!(
            events.last(),
            Some(StreamEvent::Finished {
                stop: Some(StopReason::Complete)
            })
        ),
        "stop_sequence must terminate as a complete turn: {events:?}"
    );
}

#[tokio::test]
async fn openai_rate_limit_rejection_survives_real_loopback_http() {
    let server = spawn_loopback(ScriptResponse::json(
        429,
        "Too Many Requests",
        vec![("retry-after".into(), "3".into())],
        json!({
            "error": {
                "message": "slow down",
                "type": "rate_limit_error",
                "code": "rate_limit_exceeded"
            }
        }),
    ))
    .await;
    let token = common::fixture_token("loopback-rate-limit-bearer");
    let adapter = openai_adapter(server.addr, &token);
    let request = ChatRequest {
        model: "loopback-chat".into(),
        ..Default::default()
    };

    let err = match tokio::time::timeout(
        TIMEOUT,
        adapter.chat_stream(request, &RequestControl::default()),
    )
    .await
    {
        Err(_) => panic!("the rate-limited loopback request timed out"),
        Ok(Ok(_)) => panic!("a 429 response must reject the stream before events"),
        Ok(Err(err)) => err,
    };
    let captured = server.finish().await;
    assert_eq!(captured.path, "/v1/chat/completions");
    assert_eq!(
        captured.header("authorization"),
        Some(format!("Bearer {token}").as_str())
    );

    match err {
        Error::Provider {
            status,
            code,
            retry,
            failure_class,
            retry_after_ms,
            ..
        } => {
            assert_eq!(status, Some(429));
            assert_eq!(code.as_deref(), Some("rate_limit_error"));
            assert_eq!(retry, RetrySafety::Safe);
            assert_eq!(failure_class, Some(FailureClass::RateLimited));
            assert_eq!(retry_after_ms, Some(3_000));
        }
        other => panic!("expected a provider rejection, got {other:?}"),
    }
}

#[tokio::test]
async fn anthropic_auth_rejection_debug_redacts_a_reflected_key_over_loopback() {
    let token = common::fixture_token("loopback-reflected-key");
    let server = spawn_loopback(ScriptResponse::json(
        401,
        "Unauthorized",
        Vec::new(),
        json!({
            "type": "error",
            "error": {
                "type": "authentication_error",
                "message": format!("invalid x-api-key {token}")
            }
        }),
    ))
    .await;
    let adapter = anthropic_adapter(server.addr, &token);
    let request = ChatRequest {
        model: "claude-loopback".into(),
        ..Default::default()
    };

    let err = match tokio::time::timeout(
        TIMEOUT,
        adapter.chat_stream(request, &RequestControl::default()),
    )
    .await
    {
        Err(_) => panic!("the rejected loopback request timed out"),
        Ok(Ok(_)) => panic!("a 401 response must reject the stream before events"),
        Ok(Err(err)) => err,
    };
    let captured = server.finish().await;
    assert_eq!(captured.path, "/v1/messages");
    assert_eq!(captured.header("x-api-key"), Some(token.as_str()));

    let debug = format!("{err:?}");
    assert!(
        !debug.contains(&token),
        "provider error Debug reflected the credential: {debug}"
    );
    match err {
        Error::Provider {
            status,
            failure_class,
            retry,
            ..
        } => {
            assert_eq!(status, Some(401));
            assert_eq!(failure_class, Some(FailureClass::AuthExpired));
            assert_eq!(retry, RetrySafety::Safe);
        }
        other => panic!("expected a provider rejection, got {other:?}"),
    }
}
