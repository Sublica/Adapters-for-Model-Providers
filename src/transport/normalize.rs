//! One canonical terminal event for every streaming operation.
//!
//! Provider framings disagree about how a stream ends: OpenAI sends
//! `[DONE]`, Anthropic `message_stop`, Gemini a final chunk with a finish
//! reason, Ollama `done: true`, Bedrock an event-stream `messageStop`.
//! Some also just close the body. [`NormalizedStream`] wraps a canonical
//! event stream and guarantees that the last delivered item is a terminal
//! [`StreamEvent::Finished`] or [`StreamEvent::Interrupted`], so a gateway
//! never has to infer an abrupt end from silence.
//!
//! The wrapper changes no partial output: events already emitted pass
//! through untouched. It only adds the missing terminal event and reports
//! whether a tool call was still receiving arguments at that point.

use std::collections::BTreeSet;
use std::pin::Pin;
use std::task::{Context, Poll};

use futures_core::Stream;

use crate::api::{DynStream, InterruptCause, StreamEvent};

/// Wrap a canonical stream so it always ends with exactly one terminal
/// event.
///
/// A stream that already ends with `Finished` or `Interrupted` is passed
/// through unchanged. A stream that returns `None` first is extended with
/// [`StreamEvent::Interrupted`] (`cause: UnexpectedEof`). An `Err` item is
/// passed through and terminates the wrapper; its cause is available from
/// [`crate::Error::interrupt_cause`].
pub fn normalize_stream(inner: DynStream<'static, StreamEvent>) -> DynStream<'static, StreamEvent> {
    Box::pin(NormalizedStream::new(inner))
}

/// The stream behind [`normalize_stream`].
pub struct NormalizedStream {
    /// `None` once the stream ends: the upstream is released after the
    /// first terminal event, an error, or EOF, so a completed wrapper
    /// cannot retain an external process or an HTTP body. Releasing
    /// runs off the poll path — upstream `Drop` may synchronously reap
    /// a child or close a connection.
    inner: Option<DynStream<'static, StreamEvent>>,
    /// Tool-call parts opened but not yet `PartFinished`.
    open_tool_calls: BTreeSet<u32>,
    terminal_seen: bool,
    done: bool,
}

impl NormalizedStream {
    pub fn new(inner: DynStream<'static, StreamEvent>) -> Self {
        // The stream will park its release job on the detached backlog
        // at completion — adapter entry points already awaited the
        // scheduler's live report before opening the body, so this is
        // only a non-blocking kick for direct users of the wrapper.
        crate::detached::prewarm();
        Self {
            inner: Some(inner),
            open_tool_calls: BTreeSet::new(),
            terminal_seen: false,
            done: false,
        }
    }

    /// Drop the upstream off the poll path. `Drop` of a provider
    /// stream can synchronously terminate and reap a child process;
    /// running it inside `poll_next` would block the executor thread
    /// that still owes the caller the terminal event. The job waits
    /// parked until the detached retry can start a worker — the
    /// blocking destructor never runs in place.
    fn release(&mut self) {
        if let Some(inner) = self.inner.take() {
            crate::detached::run_detached(move || drop(inner));
        }
    }
}

impl Stream for NormalizedStream {
    type Item = Result<StreamEvent, crate::api::Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if self.done {
            return Poll::Ready(None);
        }
        let Some(inner) = self.inner.as_mut() else {
            self.done = true;
            return Poll::Ready(None);
        };
        match inner.as_mut().poll_next(cx) {
            Poll::Pending => Poll::Pending,
            Poll::Ready(Some(Err(e))) => {
                self.done = true;
                self.release();
                Poll::Ready(Some(Err(e)))
            }
            Poll::Ready(Some(Ok(event))) => {
                match &event {
                    StreamEvent::ToolCallStarted { index, .. }
                    | StreamEvent::ToolCallDelta { index, .. } => {
                        // A bare delta implies an open call: external
                        // client protocols can emit argument deltas
                        // without a start event.
                        self.open_tool_calls.insert(*index);
                    }
                    StreamEvent::PartFinished { index } => {
                        self.open_tool_calls.remove(index);
                    }
                    StreamEvent::Finished { .. } | StreamEvent::Interrupted { .. } => {
                        self.terminal_seen = true;
                        // The first terminal event ends the stream:
                        // nothing after it is delivered and the
                        // upstream is never polled again.
                        self.done = true;
                    }
                    _ => {}
                }
                if self.done {
                    self.release();
                }
                Poll::Ready(Some(Ok(event)))
            }
            Poll::Ready(None) => {
                self.done = true;
                self.release();
                if self.terminal_seen {
                    return Poll::Ready(None);
                }
                self.terminal_seen = true;
                let incomplete_tool_calls = !self.open_tool_calls.is_empty();
                Poll::Ready(Some(Ok(StreamEvent::Interrupted {
                    cause: InterruptCause::UnexpectedEof,
                    incomplete_tool_calls,
                })))
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::{
        Arc,
        atomic::{AtomicBool, AtomicUsize, Ordering},
    };

    use futures_util::{StreamExt, stream};

    use super::*;

    #[test]
    fn first_terminal_event_ends_delivery_and_releases_upstream() {
        // An upstream that keeps producing after `Finished` must not be
        // polled again — the wrapper ends and releases it.
        let polls = Arc::new(AtomicUsize::new(0));
        let counter = polls.clone();
        let mut yielded = false;
        let inner = stream::poll_fn(move |_| {
            counter.fetch_add(1, Ordering::SeqCst);
            if yielded {
                return Poll::Ready(Some(Ok(StreamEvent::TextDelta {
                    index: 0,
                    text: "late".into(),
                })));
            }
            yielded = true;
            Poll::Ready(Some(Ok(StreamEvent::Finished { stop: None })))
        });
        let mut normalized = NormalizedStream::new(Box::pin(inner));
        let waker = futures_util::task::noop_waker();
        let mut cx = Context::from_waker(&waker);

        assert!(matches!(
            Pin::new(&mut normalized).poll_next(&mut cx),
            Poll::Ready(Some(Ok(StreamEvent::Finished { .. })))
        ));
        assert!(matches!(
            Pin::new(&mut normalized).poll_next(&mut cx),
            Poll::Ready(None)
        ));
        assert_eq!(
            polls.load(Ordering::SeqCst),
            1,
            "upstream was polled after the terminal event"
        );
    }

    #[test]
    fn a_bare_tool_call_delta_counts_as_an_open_call() {
        // External client protocols can emit argument deltas with no
        // start event; an abrupt EOF still reports the call incomplete.
        let inner = stream::iter(vec![Ok(StreamEvent::ToolCallDelta {
            index: 2,
            arguments: "{\"q\":".into(),
        })]);
        let mut normalized = NormalizedStream::new(Box::pin(inner));
        let waker = futures_util::task::noop_waker();
        let mut cx = Context::from_waker(&waker);

        assert!(matches!(
            Pin::new(&mut normalized).poll_next(&mut cx),
            Poll::Ready(Some(Ok(StreamEvent::ToolCallDelta { .. })))
        ));
        match Pin::new(&mut normalized).poll_next(&mut cx) {
            Poll::Ready(Some(Ok(StreamEvent::Interrupted {
                cause: InterruptCause::UnexpectedEof,
                incomplete_tool_calls: true,
            }))) => {}
            other => panic!("expected Interrupted with incomplete calls: {other:?}"),
        }
    }

    #[test]
    fn the_upstream_is_released_after_the_terminal_event() {
        // A completed wrapper must not retain its upstream: a kept
        // inner stream can hold an external process or an HTTP body
        // alive. Releasing runs off the poll path — wait for the flag.
        let dropped = Arc::new(AtomicBool::new(false));
        struct Flag(Arc<AtomicBool>);
        impl Drop for Flag {
            fn drop(&mut self) {
                self.0.store(true, Ordering::SeqCst);
            }
        }
        let flag = Flag(dropped.clone());
        let inner = stream::iter(vec![Ok(StreamEvent::Finished { stop: None })]).chain(
            stream::poll_fn(move |_| {
                let _ = &flag;
                Poll::<Option<Result<StreamEvent, crate::api::Error>>>::Pending
            }),
        );
        let mut normalized = NormalizedStream::new(Box::pin(inner));
        let waker = futures_util::task::noop_waker();
        let mut cx = Context::from_waker(&waker);

        assert!(matches!(
            Pin::new(&mut normalized).poll_next(&mut cx),
            Poll::Ready(Some(Ok(StreamEvent::Finished { .. })))
        ));
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !dropped.load(Ordering::SeqCst) {
            assert!(
                std::time::Instant::now() < deadline,
                "the upstream was not released after the terminal event"
            );
            std::thread::yield_now();
        }
    }

    #[test]
    fn release_parks_the_upstream_when_no_cleanup_worker_can_start() {
        // A refused worker spawn must not run the upstream destructor
        // inside `poll_next`: the job waits parked for the worker
        // that can start, so a blocking `Drop` never stalls the
        // poller. The backlog is isolated to this thread — on the
        // shared queue the refusal could be consumed by a spawn from
        // a test running in parallel (parking its release forever),
        // and a foreign worker could drain this parked job early.
        let isolated = crate::detached::tests::isolate();
        isolated.refuse_next_spawn();
        let dropped = Arc::new(AtomicBool::new(false));
        struct Flag(Arc<AtomicBool>);
        impl Drop for Flag {
            fn drop(&mut self) {
                self.0.store(true, Ordering::SeqCst);
            }
        }
        let flag = Flag(dropped.clone());
        let inner = stream::iter(vec![Ok(StreamEvent::Finished { stop: None })]).chain(
            stream::poll_fn(move |_| {
                let _ = &flag;
                Poll::<Option<Result<StreamEvent, crate::api::Error>>>::Pending
            }),
        );
        let mut normalized = NormalizedStream::new(Box::pin(inner));
        let waker = futures_util::task::noop_waker();
        let mut cx = Context::from_waker(&waker);

        assert!(matches!(
            Pin::new(&mut normalized).poll_next(&mut cx),
            Poll::Ready(Some(Ok(StreamEvent::Finished { .. })))
        ));
        assert!(
            !dropped.load(Ordering::SeqCst),
            "the upstream destructor ran inside poll_next when no worker could start"
        );

        // The single parked job drains on its own once the detached
        // retry can start a worker — no later cleanup job has to
        // arrive to re-arm the spawn.
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(10);
        while !dropped.load(Ordering::SeqCst) {
            assert!(
                std::time::Instant::now() < deadline,
                "the parked upstream was never released once a worker could start"
            );
            std::thread::yield_now();
        }
    }

    #[test]
    fn a_second_terminal_is_never_delivered() {
        let inner = stream::iter(vec![
            Ok(StreamEvent::Finished { stop: None }),
            Ok(StreamEvent::Interrupted {
                cause: InterruptCause::Transport,
                incomplete_tool_calls: false,
            }),
        ]);
        let mut normalized = NormalizedStream::new(Box::pin(inner));
        let waker = futures_util::task::noop_waker();
        let mut cx = Context::from_waker(&waker);

        assert!(matches!(
            Pin::new(&mut normalized).poll_next(&mut cx),
            Poll::Ready(Some(Ok(StreamEvent::Finished { .. })))
        ));
        assert!(matches!(
            Pin::new(&mut normalized).poll_next(&mut cx),
            Poll::Ready(None)
        ));
    }
}
