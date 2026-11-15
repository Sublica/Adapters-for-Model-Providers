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
    inner: DynStream<'static, StreamEvent>,
    /// Tool-call parts opened but not yet `PartFinished`.
    open_tool_calls: BTreeSet<u32>,
    terminal_seen: bool,
    done: bool,
}

impl NormalizedStream {
    pub fn new(inner: DynStream<'static, StreamEvent>) -> Self {
        Self {
            inner,
            open_tool_calls: BTreeSet::new(),
            terminal_seen: false,
            done: false,
        }
    }
}

impl Stream for NormalizedStream {
    type Item = Result<StreamEvent, crate::api::Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if self.done {
            return Poll::Ready(None);
        }
        match self.inner.as_mut().poll_next(cx) {
            Poll::Pending => Poll::Pending,
            Poll::Ready(Some(Err(e))) => {
                self.done = true;
                Poll::Ready(Some(Err(e)))
            }
            Poll::Ready(Some(Ok(event))) => {
                match &event {
                    StreamEvent::ToolCallStarted { index, .. } => {
                        self.open_tool_calls.insert(*index);
                    }
                    StreamEvent::PartFinished { index } => {
                        self.open_tool_calls.remove(index);
                    }
                    StreamEvent::Finished { .. } | StreamEvent::Interrupted { .. } => {
                        self.terminal_seen = true;
                    }
                    _ => {}
                }
                Poll::Ready(Some(Ok(event)))
            }
            Poll::Ready(None) => {
                self.done = true;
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
