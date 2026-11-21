//! Shared test fixtures: an in-memory transport that replays recorded
//! responses and captures requests for assertions.

// Each test binary includes this module and uses its own subset of the
// helpers; items unused by one binary are exercised by another.
#![allow(dead_code)]

use std::collections::VecDeque;
use std::sync::{Arc, Mutex};

use a4mp::*;

/// Recorded request for assertion.
#[derive(Clone)]
pub struct RecordedRequest {
    pub method: http::Method,
    pub url: url::Url,
    pub headers: http::HeaderMap,
    pub body: Vec<u8>,
}

/// One queued response (buffered or streaming).
pub enum Response {
    Json(u16, serde_json::Value),
    /// JSON body with response headers (for rate-limit/refusal tests).
    JsonWithHeaders(u16, http::HeaderMap, serde_json::Value),
    Text(u16, &'static str),
    /// Text body with response headers (for streaming status errors).
    TextWithHeaders(u16, http::HeaderMap, &'static str),
    /// Raw SSE body emitted as one or more byte chunks.
    Sse(Vec<&'static str>),
    /// Streaming body that yields chunks then fails mid-body; carries a
    /// status and headers for error-path tests.
    StreamFail(u16, http::HeaderMap, Vec<&'static str>, Error),
    Fail(TransportError),
}

/// A scripted transport: every `send`/`send_stream` pops the next queued
/// response and records the request. Deterministic, no sockets.
#[derive(Clone, Default)]
pub struct MockTransport {
    pub requests: Arc<Mutex<Vec<RecordedRequest>>>,
    pub responses: Arc<Mutex<VecDeque<Response>>>,
}

impl MockTransport {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn push(&self, response: Response) -> &Self {
        self.responses.lock().unwrap().push_back(response);
        self
    }

    pub fn recorded(&self) -> Vec<RecordedRequest> {
        self.requests.lock().unwrap().clone()
    }

    fn record(&self, req: &HttpRequest) {
        self.requests.lock().unwrap().push(RecordedRequest {
            method: req.method.clone(),
            url: req.url.clone(),
            headers: req.headers.clone(),
            body: req.body.to_vec(),
        });
    }

    fn next(&self) -> Response {
        self.responses
            .lock()
            .unwrap()
            .pop_front()
            .unwrap_or(Response::Fail(TransportError::Io(
                "no scripted response".into(),
            )))
    }
}

#[async_trait::async_trait]
impl Transport for MockTransport {
    async fn send(
        &self,
        req: HttpRequest,
        _ctrl: &RequestControl,
    ) -> Result<HttpResponse, TransportError> {
        self.record(&req);
        match self.next() {
            Response::Json(status, v) => Ok(HttpResponse {
                status: http::StatusCode::from_u16(status).unwrap(),
                headers: http::HeaderMap::new(),
                body: serde_json::to_vec(&v).unwrap().into(),
            }),
            Response::JsonWithHeaders(status, headers, v) => Ok(HttpResponse {
                status: http::StatusCode::from_u16(status).unwrap(),
                headers,
                body: serde_json::to_vec(&v).unwrap().into(),
            }),
            Response::Text(status, t) => Ok(HttpResponse {
                status: http::StatusCode::from_u16(status).unwrap(),
                headers: http::HeaderMap::new(),
                body: t.as_bytes().to_vec().into(),
            }),
            Response::TextWithHeaders(status, headers, t) => Ok(HttpResponse {
                status: http::StatusCode::from_u16(status).unwrap(),
                headers,
                body: t.as_bytes().to_vec().into(),
            }),
            Response::Sse(_) | Response::StreamFail(..) => {
                Err(TransportError::Io("stream response for send".into()))
            }
            Response::Fail(e) => Err(e),
        }
    }

    async fn send_stream(
        &self,
        req: HttpRequest,
        _ctrl: &RequestControl,
    ) -> Result<StreamingResponse, TransportError> {
        self.record(&req);
        match self.next() {
            Response::Sse(chunks) => {
                let body: DynStream<'static, bytes::Bytes> =
                    Box::pin(futures_util::stream::iter(chunks.into_iter().map(|c| {
                        Ok::<_, Error>(bytes::Bytes::from_static(c.as_bytes()))
                    })));
                Ok(StreamingResponse {
                    status: http::StatusCode::OK,
                    headers: http::HeaderMap::new(),
                    body,
                })
            }
            Response::Json(status, v) => {
                let body: DynStream<'static, bytes::Bytes> = Box::pin(futures_util::stream::iter(
                    [Ok::<_, Error>(serde_json::to_vec(&v).unwrap().into())],
                ));
                Ok(StreamingResponse {
                    status: http::StatusCode::from_u16(status).unwrap(),
                    headers: http::HeaderMap::new(),
                    body,
                })
            }
            Response::JsonWithHeaders(status, headers, v) => {
                let body: DynStream<'static, bytes::Bytes> = Box::pin(futures_util::stream::iter(
                    [Ok::<_, Error>(serde_json::to_vec(&v).unwrap().into())],
                ));
                Ok(StreamingResponse {
                    status: http::StatusCode::from_u16(status).unwrap(),
                    headers,
                    body,
                })
            }
            Response::Text(status, t) => {
                let body: DynStream<'static, bytes::Bytes> = Box::pin(futures_util::stream::iter(
                    [Ok::<_, Error>(bytes::Bytes::from_static(t.as_bytes()))],
                ));
                Ok(StreamingResponse {
                    status: http::StatusCode::from_u16(status).unwrap(),
                    headers: http::HeaderMap::new(),
                    body,
                })
            }
            Response::TextWithHeaders(status, headers, t) => {
                let body: DynStream<'static, bytes::Bytes> = Box::pin(futures_util::stream::iter(
                    [Ok::<_, Error>(bytes::Bytes::from_static(t.as_bytes()))],
                ));
                Ok(StreamingResponse {
                    status: http::StatusCode::from_u16(status).unwrap(),
                    headers,
                    body,
                })
            }
            Response::StreamFail(status, headers, chunks, e) => {
                let items: Vec<Result<bytes::Bytes, Error>> = chunks
                    .into_iter()
                    .map(|c| Ok(bytes::Bytes::from_static(c.as_bytes())))
                    .chain([Err(e)])
                    .collect();
                let body: DynStream<'static, bytes::Bytes> =
                    Box::pin(futures_util::stream::iter(items));
                Ok(StreamingResponse {
                    status: http::StatusCode::from_u16(status).unwrap(),
                    headers,
                    body,
                })
            }
            Response::Fail(e) => Err(e),
        }
    }
}

/// Collect a `DynStream` into a Vec.
pub async fn collect<T>(mut stream: DynStream<'_, T>) -> Result<Vec<T>, Error> {
    let mut out = Vec::new();
    while let Some(item) = std::future::poll_fn(|cx| stream.as_mut().poll_next(cx)).await {
        out.push(item?);
    }
    Ok(out)
}

/// A request body parsed back to JSON for assertions.
pub fn body_json(req: &RecordedRequest) -> serde_json::Value {
    serde_json::from_slice(&req.body).unwrap()
}

/// Opaque fixture tokens are minted per run, not written into the
/// file — test-custody rules keep even fake credential-shaped
/// literals out of test material.
pub fn fixture_token(tag: &str) -> String {
    format!(
        "fixture-{tag}-{:x}",
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    )
}

/// One fixture token per tag for the whole test binary, so an adapter
/// built in a helper and the assertion that checks its header agree on
/// the minted value.
pub fn run_token(tag: &str) -> &'static str {
    static TOKENS: std::sync::OnceLock<
        std::sync::Mutex<std::collections::HashMap<String, &'static str>>,
    > = std::sync::OnceLock::new();
    let mut tokens = TOKENS.get_or_init(Default::default).lock().unwrap();
    tokens
        .entry(tag.to_owned())
        .or_insert_with(|| Box::leak(fixture_token(tag).into_boxed_str()))
}
