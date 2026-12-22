//! Black-box contract tests through real loopback HTTP/SSE servers.
//!
//! These tests never use provider API keys or canned in-process transports:
//! the adapter under test serializes a request, the default reqwest transport
//! crosses a real `TcpListener` boundary, and the handwritten server returns
//! deliberately fragmented HTTP chunks.

#![cfg(feature = "reqwest-transport")]

use std::io;
use std::sync::Arc;
use std::time::Duration;

use a4mp::*;
use serde_json::{Value, json};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::oneshot;
use tokio::task::JoinHandle;

#[derive(Debug)]
struct CapturedRequest {
    method: String,
    target: String,
    body: Vec<u8>,
}

struct ResponseSpec {
    status: u16,
    reason: &'static str,
    content_type: &'static str,
    chunks: Vec<Vec<u8>>,
}

struct LoopbackServer {
    addr: std::net::SocketAddr,
    request_rx: oneshot::Receiver<CapturedRequest>,
    task: JoinHandle<()>,
}

impl LoopbackServer {
    async fn start(response: ResponseSpec) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let (request_tx, request_rx) = oneshot::channel();
        let task = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let request = read_request(&mut socket).await.unwrap();
            write_chunked_response(&mut socket, response).await.unwrap();
            let _ = request_tx.send(request);
        });
        Self {
            addr,
            request_rx,
            task,
        }
    }

    fn url(&self) -> url::Url {
        url::Url::parse(&format!("http://{}/", self.addr)).unwrap()
    }

    async fn captured(self) -> CapturedRequest {
        let request = tokio::time::timeout(Duration::from_secs(5), self.request_rx)
            .await
            .expect("loopback server did not receive the adapter request")
            .expect("loopback server ended before reporting the request");
        tokio::time::timeout(Duration::from_secs(5), self.task)
            .await
            .expect("loopback server did not finish")
            .expect("loopback server task panicked");
        request
    }
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack
        .windows(needle.len())
        .position(|window| window == needle)
}

async fn read_request(socket: &mut TcpStream) -> io::Result<CapturedRequest> {
    let mut buf = Vec::new();
    let header_len = loop {
        if let Some(pos) = find_subslice(&buf, b"\r\n\r\n") {
            break pos + 4;
        }
        let mut chunk = [0u8; 4096];
        let n = socket.read(&mut chunk).await?;
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "connection closed before request headers",
            ));
        }
        buf.extend_from_slice(&chunk[..n]);
        if buf.len() > 64 * 1024 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "request headers exceed test cap",
            ));
        }
    };

    let head = std::str::from_utf8(&buf[..header_len - 4])
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "non-UTF8 request head"))?;
    let mut lines = head.split("\r\n");
    let request_line = lines.next().unwrap_or_default();
    let mut request_parts = request_line.split_whitespace();
    let method = request_parts.next().unwrap_or_default().to_owned();
    let target = request_parts.next().unwrap_or_default().to_owned();
    let mut content_length = 0usize;
    for line in lines {
        if let Some((name, value)) = line.split_once(':') {
            if name.trim().eq_ignore_ascii_case("content-length") {
                content_length = value.trim().parse().map_err(|_| {
                    io::Error::new(io::ErrorKind::InvalidData, "invalid content-length")
                })?;
            }
        }
    }

    while buf.len() < header_len + content_length {
        let mut chunk = [0u8; 4096];
        let n = socket.read(&mut chunk).await?;
        if n == 0 {
            return Err(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "connection closed before request body",
            ));
        }
        buf.extend_from_slice(&chunk[..n]);
    }

    Ok(CapturedRequest {
        method,
        target,
        body: buf[header_len..header_len + content_length].to_vec(),
    })
}

async fn write_chunked_response(socket: &mut TcpStream, response: ResponseSpec) -> io::Result<()> {
    let head = format!(
        "HTTP/1.1 {} {}\r\ncontent-type: {}\r\ntransfer-encoding: chunked\r\nconnection: close\r\n\r\n",
        response.status, response.reason, response.content_type
    );
    socket.write_all(head.as_bytes()).await?;

    for chunk in response.chunks {
        socket
            .write_all(format!("{:x}\r\n", chunk.len()).as_bytes())
            .await?;
        socket.write_all(&chunk).await?;
        socket.write_all(b"\r\n").await?;
        socket.flush().await?;
        tokio::task::yield_now().await;
    }
    socket.write_all(b"0\r\n\r\n").await?;
    socket.flush().await
}

/// Split the body into intentionally irregular HTTP chunks. Several cuts
/// land inside SSE frames and JSON strings, so the adapter can only pass by
/// incrementally reassembling bytes across the network boundary.
fn fragmented(body: &str) -> Vec<Vec<u8>> {
    let widths = [1usize, 7, 2, 19, 3, 31, 5, 13];
    let bytes = body.as_bytes();
    let mut chunks = Vec::new();
    let mut pos = 0usize;
    let mut width_index = 0usize;
    while pos < bytes.len() {
        let width = widths[width_index % widths.len()].min(bytes.len() - pos);
        chunks.push(bytes[pos..pos + width].to_vec());
        pos += width;
        width_index += 1;
    }
    chunks
}

#[derive(Clone, Copy)]
enum ProviderCase {
    OpenAi,
    Anthropic,
    Gemini,
}

impl ProviderCase {
    const ALL: [Self; 3] = [Self::OpenAi, Self::Anthropic, Self::Gemini];

    fn name(self) -> &'static str {
        match self {
            Self::OpenAi => "openai-chat",
            Self::Anthropic => "anthropic-messages",
            Self::Gemini => "gemini-generate",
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
                "data: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_blackbox\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"blackbox-model\",\"content\":[],\"stop_reason\":null,\"usage\":{\"input_tokens\":5,\"output_tokens\":1}}}\n\n",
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
            Self::OpenAi => "/chat/completions",
            Self::Anthropic => "/v1/messages",
            Self::Gemini => "/v1beta/models/blackbox-model:streamGenerateContent?alt=sse",
        }
    }

    fn adapter(self, base_url: url::Url, transport: Arc<ReqwestTransport>) -> Arc<dyn Adapter> {
        let resolver: Arc<dyn CredentialResolver> = Arc::new(NoCredentials);
        match self {
            Self::OpenAi => Arc::new(
                OpenAiAdapter::new(
                    ServiceTarget::new(
                        "blackbox-openai",
                        Protocol::OpenAiChatCompletions,
                        base_url,
                    ),
                    AuthKind::None,
                    transport,
                    resolver,
                )
                .unwrap(),
            ),
            Self::Anthropic => Arc::new(
                AnthropicAdapter::new(
                    ServiceTarget::new("blackbox-anthropic", Protocol::AnthropicMessages, base_url),
                    AuthKind::None,
                    transport,
                    resolver,
                )
                .unwrap(),
            ),
            Self::Gemini => Arc::new(
                GeminiAdapter::new(
                    ServiceTarget::new(
                        "blackbox-gemini",
                        Protocol::GeminiGenerateContent,
                        base_url,
                    ),
                    AuthKind::None,
                    transport,
                    resolver,
                )
                .unwrap(),
            ),
        }
    }
}

fn loopback_transport() -> Arc<ReqwestTransport> {
    Arc::new(ReqwestTransport::with_client(
        reqwest::Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(5))
            .build()
            .unwrap(),
    ))
}

fn chat_request() -> ChatRequest {
    ChatRequest {
        model: "blackbox-model".into(),
        messages: vec![Message::text(Role::User, "hello")],
        ..Default::default()
    }
}

async fn collect_stream(
    mut stream: DynStream<'static, StreamEvent>,
) -> Result<Vec<StreamEvent>, Error> {
    let mut events = Vec::new();
    while let Some(item) = std::future::poll_fn(|cx| stream.as_mut().poll_next(cx)).await {
        events.push(item?);
    }
    Ok(events)
}

fn streamed_text(events: &[StreamEvent]) -> String {
    let mut text = String::new();
    for event in events {
        if let StreamEvent::TextDelta { text: delta, .. } = event {
            text.push_str(delta);
        }
    }
    text
}

#[tokio::test]
async fn loopback_sse_streams_reassemble_fragmented_frames_for_multiple_providers() {
    let transport = loopback_transport();
    for case in ProviderCase::ALL {
        let server = LoopbackServer::start(ResponseSpec {
            status: 200,
            reason: "OK",
            content_type: "text/event-stream",
            chunks: fragmented(case.stream_body()),
        })
        .await;
        let adapter = case.adapter(server.url(), transport.clone());

        let stream = adapter
            .chat_stream(chat_request(), &RequestControl::default())
            .await
            .unwrap_or_else(|err| panic!("{} did not open its stream: {err}", case.name()));
        let events = collect_stream(stream)
            .await
            .unwrap_or_else(|err| panic!("{} stream failed: {err}", case.name()));

        assert_eq!(
            streamed_text(&events),
            "Hello",
            "{} lost or reordered fragmented SSE deltas",
            case.name()
        );
        // Usage can arrive after the stop reason, but content cannot.
        let mut content = events
            .iter()
            .filter(|event| !matches!(event, StreamEvent::Usage(_)));
        assert!(
            matches!(
                content.next_back(),
                Some(StreamEvent::Finished {
                    stop: Some(StopReason::Complete)
                })
            ),
            "{events:?}"
        );
        assert!(
            !content.any(|event| matches!(event, StreamEvent::Finished { .. })),
            "{events:?}"
        );
        assert!(
            events.iter().any(
                |event| matches!(event, StreamEvent::Usage(usage) if usage.output_tokens == Some(2))
            ),
            "{events:?}"
        );

        let captured = server.captured().await;
        assert_eq!(captured.method, "POST", "{}", case.name());
        assert_eq!(captured.target, case.expected_target(), "{}", case.name());
        let sent: Value = serde_json::from_slice(&captured.body).unwrap();
        if matches!(case, ProviderCase::OpenAi | ProviderCase::Anthropic) {
            assert_eq!(sent["model"], "blackbox-model", "{}", case.name());
            assert_eq!(sent["stream"], true, "{}", case.name());
        }
    }
}

struct ErrorCase {
    provider: ProviderCase,
    status: u16,
    body: Value,
    code: &'static str,
    message: &'static str,
    retry: RetrySafety,
}

#[tokio::test]
async fn loopback_upstream_error_status_and_body_map_without_collapsing_to_transport() {
    let cases = vec![
        ErrorCase {
            provider: ProviderCase::OpenAi,
            status: 429,
            body: json!({"error":{"message":"quota denied","type":"rate_limited","code":"rate_limited"}}),
            code: "rate_limited",
            message: "quota denied",
            retry: RetrySafety::Safe,
        },
        ErrorCase {
            provider: ProviderCase::Anthropic,
            status: 529,
            body: json!({"type":"error","error":{"type":"overloaded_error","message":"upstream overloaded"}}),
            code: "overloaded_error",
            message: "upstream overloaded",
            retry: RetrySafety::Unsafe,
        },
        ErrorCase {
            provider: ProviderCase::Gemini,
            status: 503,
            body: json!({"error":{"code":503,"message":"backend unavailable","status":"UNAVAILABLE"}}),
            code: "UNAVAILABLE",
            message: "backend unavailable",
            retry: RetrySafety::Unsafe,
        },
    ];
    let transport = loopback_transport();

    for case in cases {
        let body = case.body.to_string();
        let server = LoopbackServer::start(ResponseSpec {
            status: case.status,
            reason: "upstream-error",
            content_type: "application/json",
            chunks: fragmented(&body),
        })
        .await;
        let adapter = case.provider.adapter(server.url(), transport.clone());

        let err = match adapter
            .chat_stream(chat_request(), &RequestControl::default())
            .await
        {
            Ok(_) => panic!("a non-2xx upstream response must not become a stream"),
            Err(err) => err,
        };
        match err {
            Error::Provider {
                status,
                code,
                message,
                retry,
                raw,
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

        let captured = server.captured().await;
        assert_eq!(captured.method, "POST", "{}", case.provider.name());
    }
}

#[tokio::test]
async fn unsupported_capabilities_fail_deterministically_before_any_network_dispatch() {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let base = url::Url::parse(&format!("http://{}/", listener.local_addr().unwrap())).unwrap();
    let transport = loopback_transport();
    let openai = ProviderCase::OpenAi.adapter(base.clone(), transport.clone());
    let anthropic = ProviderCase::Anthropic.adapter(base.clone(), transport.clone());
    let gemini = ProviderCase::Gemini.adapter(base, transport);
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
