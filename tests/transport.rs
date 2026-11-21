//! Transport contract tests that exercise a real socket: cancellation after
//! the request has been dispatched must not be classified as safe to retry.

#![cfg(feature = "reqwest-transport")]

use std::task::Poll;
use std::time::Duration;

use a4mp::transport::{HttpRequest, ReqwestTransport, Transport, TransportError};
use a4mp::{RequestControl, RetrySafety};

mod common;

#[tokio::test]
async fn cancellation_after_dispatch_is_unsafe_to_retry() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (accepted, accepted_rx) = tokio::sync::oneshot::channel();

    tokio::spawn(async move {
        let (_conn, _) = listener.accept().await.unwrap();
        let _ = accepted.send(());
        // Hold the connection open without responding: the request has been
        // dispatched and the transport future remains pending.
        tokio::time::sleep(Duration::from_secs(30)).await;
    });

    let transport =
        ReqwestTransport::with_client(reqwest::Client::builder().no_proxy().build().unwrap());
    let ctrl = RequestControl::default();
    let cancel = ctrl.cancel.clone();
    let req = HttpRequest::get(url::Url::parse(&format!("http://{addr}/")).unwrap());
    let send = tokio::spawn(async move { transport.send(req, &ctrl).await });

    // `accept` only completes after the send future was polled and the
    // request reached the server, so cancellation below races a dispatched
    // request.
    tokio::time::timeout(Duration::from_secs(5), accepted_rx)
        .await
        .expect("request dispatch timed out")
        .expect("accept task ended before dispatch");
    cancel.cancel();

    let err = tokio::time::timeout(Duration::from_secs(5), send)
        .await
        .expect("cancelled send did not settle")
        .expect("send task panicked")
        .expect_err("a cancelled request must return an error");
    assert!(matches!(err, TransportError::Cancelled), "{err:?}");
    assert_eq!(err.retry_safety(), RetrySafety::Unsafe);
}

#[tokio::test]
async fn cancellation_wakes_a_stalled_response_body() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let (headers_sent, headers_rx) = tokio::sync::oneshot::channel();

    tokio::spawn(async move {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let (mut conn, _) = listener.accept().await.unwrap();
        // Read the request head first, as a real server would, before
        // answering with headers plus a deliberately incomplete body.
        let mut buf = [0u8; 4096];
        let _ = conn.read(&mut buf).await;
        conn.write_all(b"HTTP/1.1 429 Too Many Requests\r\ncontent-length: 100\r\n\r\npartial")
            .await
            .unwrap();
        let _ = headers_sent.send(());
        // Headers and a partial body are out; the rest never arrives.
        tokio::time::sleep(Duration::from_secs(30)).await;
    });

    let transport =
        ReqwestTransport::with_client(reqwest::Client::builder().no_proxy().build().unwrap());
    let ctrl = RequestControl::default();
    let cancel = ctrl.cancel.clone();
    let req = HttpRequest::get(url::Url::parse(&format!("http://{addr}/")).unwrap());
    let mut res = transport
        .send_stream(req, &ctrl)
        .await
        .expect("send_stream failed");
    tokio::time::timeout(Duration::from_secs(5), headers_rx)
        .await
        .expect("response headers never arrived")
        .unwrap();

    // Drain the partial first chunk, then park one read: its registered
    // waiter must fire when the caller cancels.
    let _ = tokio::time::timeout(
        Duration::from_secs(5),
        std::future::poll_fn(|cx| res.body.as_mut().poll_next(cx)),
    )
    .await;

    struct Flag(std::sync::atomic::AtomicBool);
    impl futures_util::task::ArcWake for Flag {
        fn wake_by_ref(arc_self: &std::sync::Arc<Self>) {
            arc_self.0.store(true, std::sync::atomic::Ordering::SeqCst);
        }
    }
    let flag = std::sync::Arc::new(Flag(std::sync::atomic::AtomicBool::new(false)));
    let waker = futures_util::task::waker(flag.clone());
    let mut cx = std::task::Context::from_waker(&waker);

    // The body stalls: the read parks and keeps its waiter registered.
    assert!(res.body.as_mut().poll_next(&mut cx).is_pending());
    cancel.cancel();
    assert!(
        flag.0.load(std::sync::atomic::Ordering::SeqCst),
        "cancelling a stalled body read did not wake the parked waiter"
    );
    let item = match res.body.as_mut().poll_next(&mut cx) {
        Poll::Ready(Some(item)) => item,
        other => panic!("cancelled body read produced no item: {other:?}"),
    };
    match item {
        Err(a4mp::Error::Transport(TransportError::Cancelled)) => {}
        other => panic!("expected transport cancellation, got {other:?}"),
    }
    // The body ends after the single cancellation error.
    assert!(matches!(
        res.body.as_mut().poll_next(&mut cx),
        Poll::Ready(None)
    ));
    assert!(matches!(
        a4mp::Error::Transport(TransportError::Cancelled).interrupt_cause(),
        Some(a4mp::InterruptCause::Cancelled)
    ));
}

#[tokio::test]
async fn a_refused_response_survives_a_failed_body_read() {
    // 429 and Retry-After arrive, then the connection dies mid-body:
    // the buffered send must keep the rejection — status, headers and
    // the bytes that did arrive — instead of discarding the refusal
    // for a transport error.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();

    tokio::spawn(async move {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let (mut conn, _) = listener.accept().await.unwrap();
        let mut buf = [0u8; 4096];
        let _ = conn.read(&mut buf).await;
        conn.write_all(
            b"HTTP/1.1 429 Too Many Requests\r\nretry-after: 9\r\ncontent-length: 100\r\n\r\n{\"error\":{\"type\":\"rate_lim",
        )
        .await
        .unwrap();
        // Dropping the connection truncates the declared body.
    });

    let transport =
        ReqwestTransport::with_client(reqwest::Client::builder().no_proxy().build().unwrap());
    let res = transport
        .send(
            HttpRequest::get(url::Url::parse(&format!("http://{addr}/")).unwrap()),
            &RequestControl::default(),
        )
        .await
        .expect("a refused response must outlive its failed body");
    assert_eq!(res.status.as_u16(), 429);
    assert_eq!(
        res.headers.get("retry-after").unwrap(),
        "9",
        "retry metadata was lost with the failed body"
    );
    assert_eq!(
        &res.body[..],
        b"{\"error\":{\"type\":\"rate_lim",
        "the partial body bytes were lost"
    );
}

#[tokio::test]
async fn a_non_success_status_survives_a_failed_body_read() {
    // A surfaced 3xx carries the same refusal contract as a 429:
    // status, headers and the bytes that did arrive — a mid-body
    // failure must not erase them for a transport error. `300` is not
    // auto-followed, so the status reaches the buffered path intact.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();

    tokio::spawn(async move {
        use tokio::io::{AsyncReadExt, AsyncWriteExt};
        let (mut conn, _) = listener.accept().await.unwrap();
        let mut buf = [0u8; 4096];
        let _ = conn.read(&mut buf).await;
        conn.write_all(
            b"HTTP/1.1 300 Multiple Choices\r\nx-trace: t-9\r\ncontent-length: 100\r\n\r\n{\"choices\":[{\"href\":\"/a\"",
        )
        .await
        .unwrap();
        // Dropping the connection truncates the declared body.
    });

    let transport =
        ReqwestTransport::with_client(reqwest::Client::builder().no_proxy().build().unwrap());
    let res = transport
        .send(
            HttpRequest::get(url::Url::parse(&format!("http://{addr}/")).unwrap()),
            &RequestControl::default(),
        )
        .await
        .expect("a non-success response must outlive its failed body");
    assert_eq!(res.status.as_u16(), 300);
    assert_eq!(
        res.headers.get("x-trace").unwrap(),
        "t-9",
        "response metadata was lost with the failed body"
    );
    assert_eq!(
        &res.body[..],
        b"{\"choices\":[{\"href\":\"/a\"",
        "the partial body bytes were lost"
    );
}

#[tokio::test]
async fn connect_error_does_not_echo_a_url_query_credential() {
    // Reserve a free port, then drop the listener so the connect is
    // refused deterministically without a real network dependency.
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    drop(listener);

    let credential = common::fixture_token("query");
    let url = url::Url::parse(&format!("http://{addr}/v1/chat?api_key={credential}")).unwrap();
    let transport =
        ReqwestTransport::with_client(reqwest::Client::builder().no_proxy().build().unwrap());
    let err = transport
        .send(HttpRequest::get(url), &RequestControl::default())
        .await
        .expect_err("a refused connect must surface as an error");

    let rendered = format!("{err} {err:?}");
    assert!(
        !rendered.contains(&credential),
        "transport error echoed the URL query: {rendered}"
    );
    assert!(!rendered.contains("api_key"), "{rendered}");
}
