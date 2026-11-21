//! Default transport backed by `reqwest` (feature `reqwest-transport`,
//! on by default). Hosts that need their own pool, TLS or proxy policy
//! inject `Transport` directly; this is the batteries-included default
//! so the SDK is usable without extra wiring.

use std::pin::Pin;
use std::task::{Context, Poll};

use futures_core::Stream;
use futures_util::{StreamExt, future::Either};

use crate::api::{DynStream, RequestControl};
use crate::transport::{HttpRequest, HttpResponse, StreamingResponse, Transport, TransportError};

/// `reqwest`-backed `Transport`. Clones share the connection pool.
#[derive(Clone)]
pub struct ReqwestTransport {
    client: reqwest::Client,
}

impl ReqwestTransport {
    pub fn new() -> Self {
        Self {
            client: reqwest::Client::new(),
        }
    }

    /// Wrap a caller-configured `reqwest::Client` (custom TLS, proxy,
    /// pool limits) without giving up the `Transport` port.
    pub fn with_client(client: reqwest::Client) -> Self {
        Self { client }
    }

    fn request(&self, req: &HttpRequest) -> reqwest::RequestBuilder {
        self.client
            .request(req.method.clone(), req.url.clone())
            .headers(req.headers.clone())
            .body(req.body.clone())
    }

    /// Race the request against caller cancellation; a cancelled caller
    /// surfaces as `TransportError::Cancelled`, never a phantom failure.
    async fn send_inner(
        &self,
        req: &HttpRequest,
        ctrl: &RequestControl,
    ) -> Result<reqwest::Response, TransportError> {
        let send = self.request(req).send();
        let cancelled = ctrl.cancel.cancelled();
        futures_util::pin_mut!(send, cancelled);
        match futures_util::future::select(send, cancelled).await {
            Either::Left((Ok(res), _)) => Ok(res),
            Either::Left((Err(e), _)) => Err(map_reqwest(e)),
            Either::Right(((), _)) => Err(TransportError::Cancelled),
        }
    }
}

impl Default for ReqwestTransport {
    fn default() -> Self {
        Self::new()
    }
}

/// A response body that still answers caller cancellation. Headers
/// arriving does not end the cancellation watch: a peer that stops
/// sending mid-body (e.g. a rejected response drained for its error
/// payload) would otherwise hold the drain open forever, so each poll
/// races the byte stream against `RequestControl::cancel`. The
/// cancellation future is retained across polls: a dropped future
/// unregisters its waiter and a stalled body would never wake.
struct CancellableBody {
    inner: DynStream<'static, bytes::Bytes>,
    cancelled: Pin<Box<tokio_util::sync::WaitForCancellationFutureOwned>>,
    done: bool,
}

impl Stream for CancellableBody {
    type Item = Result<bytes::Bytes, crate::api::Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if self.done {
            return Poll::Ready(None);
        }
        if self.cancelled.as_mut().poll(cx).is_ready() {
            self.done = true;
            return Poll::Ready(Some(Err(crate::api::Error::Transport(
                TransportError::Cancelled,
            ))));
        }
        match self.inner.as_mut().poll_next(cx) {
            Poll::Ready(None) => {
                self.done = true;
                Poll::Ready(None)
            }
            other => other,
        }
    }
}

fn map_reqwest(e: reqwest::Error) -> TransportError {
    // Caller URLs can carry a credential in their query. `without_url`
    // drops the URL (and its Display rendering) before the error becomes
    // a `TransportError` that a host may log.
    let connect = e.is_connect();
    let e = e.without_url();
    if connect {
        TransportError::Connect(e.to_string())
    } else {
        TransportError::Io(e.to_string())
    }
}

/// Read a success body to completion: an accepted response is only
/// meaningful whole, so a mid-body failure surfaces as a transport
/// error — except caller cancellation, which keeps its own shape.
async fn strict_body(
    body: &mut DynStream<'static, bytes::Bytes>,
) -> Result<Vec<u8>, crate::api::Error> {
    let mut bytes = Vec::new();
    while let Some(chunk) = std::future::poll_fn(|cx| body.as_mut().poll_next(cx)).await {
        bytes.extend_from_slice(&chunk?);
    }
    Ok(bytes)
}

#[async_trait::async_trait]
impl Transport for ReqwestTransport {
    async fn send(
        &self,
        req: HttpRequest,
        ctrl: &RequestControl,
    ) -> Result<HttpResponse, TransportError> {
        let res = self.send_inner(&req, ctrl).await?;
        let status = res.status();
        let headers = res.headers().clone();
        // The body read races cancellation too: once headers arrive the
        // peer can still stall mid-body.
        let body = res
            .bytes_stream()
            .map(|chunk| chunk.map_err(|e| crate::api::Error::Transport(map_reqwest(e))));
        let mut body: DynStream<'static, bytes::Bytes> = Box::pin(CancellableBody {
            inner: Box::pin(body),
            cancelled: Box::pin(ctrl.cancel.clone().cancelled_owned()),
            done: false,
        });
        let body = if !status.is_success() {
            // The refusal already arrived — every non-2xx status, not
            // only 4xx/5xx, is provider evidence the caller maps: a
            // mid-body failure must not erase its status, headers or
            // the bytes that did arrive, matching the refusal path the
            // streaming adapters already use. Only caller cancellation
            // keeps its own shape.
            crate::transport::drain_error_body(&mut body).await
        } else {
            strict_body(&mut body).await
        };
        match body {
            Ok(bytes) => Ok(HttpResponse {
                status,
                headers,
                body: bytes.into(),
            }),
            Err(crate::api::Error::Cancelled)
            | Err(crate::api::Error::Transport(TransportError::Cancelled)) => {
                Err(TransportError::Cancelled)
            }
            Err(crate::api::Error::Transport(e)) => Err(e),
            Err(e) => Err(TransportError::Io(e.to_string())),
        }
    }

    async fn send_stream(
        &self,
        req: HttpRequest,
        ctrl: &RequestControl,
    ) -> Result<StreamingResponse, TransportError> {
        let res = self.send_inner(&req, ctrl).await?;
        let status = res.status();
        let headers = res.headers().clone();
        let body = res
            .bytes_stream()
            .map(|chunk| chunk.map_err(|e| crate::api::Error::Transport(map_reqwest(e))));
        Ok(StreamingResponse {
            status,
            headers,
            body: Box::pin(CancellableBody {
                inner: Box::pin(body),
                cancelled: Box::pin(ctrl.cancel.clone().cancelled_owned()),
                done: false,
            }),
        })
    }
}
