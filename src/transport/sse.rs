//! Incremental Server-Sent Events decoding and typed event streams.

use std::collections::VecDeque;
use std::pin::Pin;
use std::task::{Context, Poll};

use futures_core::Stream;

use crate::api::{DynStream, Error, StreamEvent};

/// One decoded SSE frame.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct SseEvent {
    /// The `event:` field, if present.
    pub event: Option<String>,
    /// Joined `data:` lines.
    pub data: String,
    /// The `id:` field, if present.
    pub id: Option<String>,
}

/// A single SSE frame is capped at 8 MiB: frames carry one JSON event
/// apiece and are kilobytes in practice, so a complete frame, an
/// unterminated line, or a separator-free blob beyond this is a peer
/// pathological enough to cut off rather than keep buffering.
const MAX_FRAME: usize = 8 * 1024 * 1024;

/// Incremental byte→frame decoder. Frames may split across arbitrary
/// chunk boundaries; `feed` yields only complete frames.
#[derive(Default)]
pub struct SseDecoder {
    buf: Vec<u8>,
    /// Bytes already proven not to start a frame separator — scanning
    /// for `\n\n` resumes here instead of rescanning every chunk from
    /// zero (a terminator is always `\n`-led, so the cursor may sit at a
    /// `\n` whose lookahead was incomplete).
    scan: usize,
    /// Frames decoded before a cap violation, queued for the driver so
    /// valid progress reaches the caller before the error does.
    pending: Vec<SseEvent>,
}

impl SseDecoder {
    pub fn new() -> Self {
        Self::default()
    }

    /// Feed bytes; returns every complete frame now decodable.
    ///
    /// Complete frames are drained before the cap is applied, so one large
    /// transport chunk carrying many small frames decodes normally. The cap
    /// binds an individual event, and both of these are refused: a *complete*
    /// frame above the cap (checked before parsing) and a residual
    /// *unterminated* frame above the cap — an unbounded line or
    /// separator-less blob from a broken peer. Both failures happen after
    /// dispatch, so they are `Error::UpstreamProtocol` (retry-unsafe): the
    /// provider may already have billed the stream.
    pub fn feed(&mut self, bytes: &[u8]) -> Result<Vec<SseEvent>, Error> {
        self.buf.extend_from_slice(bytes);
        let mut out = Vec::new();
        // Parse frames in place and drain once at the end. Draining per
        // frame would move the whole remaining chunk every time, which is
        // quadratic for a large chunk carrying many small frames.
        let mut consumed = 0;
        let mut resume = self.scan;
        loop {
            match find_frame_end(&self.buf, resume) {
                (Some((frame_end, next_frame)), _) => {
                    // The cap binds an individual event, not the transport
                    // chunk: a chunk above the cap made of small frames is
                    // valid, while one complete event above it is refused
                    // like a residual unterminated frame. Checking before
                    // parsing keeps a pathological peer from forcing a
                    // multi-megabyte `String` allocation either way.
                    if frame_end - consumed > MAX_FRAME {
                        self.pending = out;
                        return Err(Error::UpstreamProtocol(format!(
                            "SSE frame exceeds {} MiB cap",
                            MAX_FRAME / (1024 * 1024)
                        )));
                    }
                    if let Some(ev) = parse_frame(&self.buf[consumed..frame_end]) {
                        out.push(ev);
                    }
                    consumed = next_frame;
                    resume = next_frame;
                }
                (None, next_resume) => {
                    resume = next_resume;
                    break;
                }
            }
        }
        if consumed > 0 {
            self.buf.drain(..consumed);
            resume -= consumed;
        }
        self.scan = resume;
        // The cap binds payload bytes, not an incomplete separator
        // lookahead. `scan` is the earliest position that could still
        // lead a terminator (`\n`, `\n\r`, or `\r\n` completing a CRLF
        // pair), and a `\r` immediately before it is stripped from the
        // payload on completion — so the provable payload ends one byte
        // earlier still. A frame exactly at the cap whose `\n\n`,
        // `\n\r\n` or `\r\n\r\n` splits across feeds is accepted the
        // same as one whose separator arrived in this chunk.
        let residual = self.scan - usize::from(self.scan > 0 && self.buf[self.scan - 1] == b'\r');
        if residual > MAX_FRAME {
            self.pending = out;
            return Err(Error::UpstreamProtocol(format!(
                "SSE frame exceeds {} MiB cap",
                MAX_FRAME / (1024 * 1024)
            )));
        }
        Ok(out)
    }

    /// Frames decoded before a cap violation. The driver drains these
    /// after `feed` reports the error so the valid prefix is delivered
    /// before the retry-unsafe failure.
    pub fn take_pending(&mut self) -> Vec<SseEvent> {
        std::mem::take(&mut self.pending)
    }

    /// End of stream. Leftover bytes are a frame cut in the middle of
    /// its bytes, never a complete event — a stream cut after
    /// `data: [DONE]` but before the blank-line delimiter must not
    /// reach the provider decoder as a terminator, so the residual is
    /// refused as a truncation instead of being dispatched. Residue
    /// that holds no event (blank lines or a severed heartbeat) is
    /// not a frame and ends cleanly.
    pub fn finish(&mut self) -> Result<Vec<SseEvent>, Error> {
        self.scan = 0;
        let frame = std::mem::take(&mut self.buf);
        if frame.is_empty() {
            return Ok(Vec::new());
        }
        if parse_frame(&frame).is_some() {
            return Err(Error::UpstreamProtocol(
                "stream ended inside an SSE frame".into(),
            ));
        }
        Ok(Vec::new())
    }
}

/// Locate the first complete frame at or after `from`. Returns
/// `(Some((frame_len, total_len_including_separator)), _)` on a hit, or
/// `(None, resume)` where `resume` is the position scanning may safely
/// restart from next feed — the earliest `\n` whose lookahead could not
/// complete a separator, or `buf.len()` when none was seen.
fn find_frame_end(buf: &[u8], from: usize) -> (Option<(usize, usize)>, usize) {
    let mut i = from;
    while i < buf.len() {
        if buf[i] != b'\n' {
            i += 1;
            continue;
        }
        if i + 1 >= buf.len() {
            // Trailing `\n` — could lead a `\n\n` or `\n\r\n` next feed.
            return (None, i);
        }
        // "\n\n": LF-terminated line followed by a bare LF.
        if buf[i + 1] == b'\n' {
            let end = if i > 0 && buf[i - 1] == b'\r' {
                i - 1
            } else {
                i
            };
            return (Some((end, i + 2)), 0);
        }
        if buf[i + 1] == b'\r' {
            if i + 2 >= buf.len() {
                // Trailing `\n\r` — could complete to `\n\r\n` next feed.
                return (None, i);
            }
            // "\n\r\n": LF-terminated line followed by a CRLF line.
            if buf[i + 2] == b'\n' {
                let end = if i > 0 && buf[i - 1] == b'\r' {
                    i - 1
                } else {
                    i
                };
                return (Some((end, i + 3)), 0);
            }
        }
        i += 1;
    }
    (None, buf.len())
}

fn parse_frame(frame: &[u8]) -> Option<SseEvent> {
    let text = String::from_utf8_lossy(frame);
    let mut ev = SseEvent::default();
    let mut data = String::new();
    let mut has_data = false;
    for line in text.split('\n') {
        let line = line.strip_suffix('\r').unwrap_or(line);
        if line.is_empty() || line.starts_with(':') {
            continue; // blank lines and comments/heartbeats
        }
        let (field, value) = match line.split_once(':') {
            Some((f, v)) => (f, v.strip_prefix(' ').unwrap_or(v)),
            None => (line, ""),
        };
        match field {
            "data" => {
                if has_data {
                    data.push('\n');
                }
                data.push_str(value);
                has_data = true;
            }
            "event" => ev.event = Some(value.to_owned()),
            "id" => ev.id = Some(value.to_owned()),
            _ => {} // `retry:` and unknown fields are ignored
        }
    }
    if !has_data && ev.event.is_none() && ev.id.is_none() {
        return None;
    }
    ev.data = data;
    Some(ev)
}

/// A byte stream decoded into SSE frames.
pub struct SseStream {
    inner: DynStream<'static, bytes::Bytes>,
    decoder: SseDecoder,
    pending: VecDeque<SseEvent>,
    /// A cap violation or truncation queued behind the frames decoded
    /// before it.
    terminal: Option<Error>,
    finished: bool,
}

impl SseStream {
    pub fn new(inner: DynStream<'static, bytes::Bytes>) -> Self {
        Self {
            inner,
            decoder: SseDecoder::new(),
            pending: VecDeque::new(),
            terminal: None,
            finished: false,
        }
    }
}

impl Stream for SseStream {
    type Item = Result<SseEvent, Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        loop {
            if let Some(ev) = self.pending.pop_front() {
                return Poll::Ready(Some(Ok(ev)));
            }
            if let Some(e) = self.terminal.take() {
                self.finished = true;
                return Poll::Ready(Some(Err(e)));
            }
            if self.finished {
                return Poll::Ready(None);
            }
            match self.inner.as_mut().poll_next(cx) {
                Poll::Ready(Some(Ok(bytes))) => match self.decoder.feed(&bytes) {
                    Ok(events) => self.pending.extend(events),
                    Err(e) => {
                        let drained = self.decoder.take_pending();
                        self.pending.extend(drained);
                        self.finished = true;
                        self.terminal = Some(e);
                    }
                },
                Poll::Ready(Some(Err(e))) => return Poll::Ready(Some(Err(e))),
                Poll::Ready(None) => {
                    self.finished = true;
                    match self.decoder.finish() {
                        // Frames already decoded deliver first; a
                        // severed residual ends the stream on the
                        // truncation error behind them.
                        Ok(events) => self.pending.extend(events),
                        Err(e) => self.terminal = Some(e),
                    }
                }
                Poll::Pending => return Poll::Pending,
            }
        }
    }
}

/// Maps decoded SSE frames into canonical stream events.
/// Each protocol implements this against its own chunk shape.
pub trait SseEventDecoder: Send {
    /// Decode one frame into zero or more canonical events.
    /// `event.data` equal to the protocol's terminator (e.g. `[DONE]`)
    /// produces no events; the stream then ends naturally.
    fn decode(&mut self, event: &SseEvent) -> Result<Vec<StreamEvent>, Error>;

    /// Flush any decoder-held terminal event when the byte stream ends
    /// without an explicit terminator. The default emits nothing.
    fn finish(&mut self) -> Vec<StreamEvent> {
        Vec::new()
    }
}

/// An SSE byte stream decoded straight into canonical `StreamEvent`s.
pub struct EventStream {
    inner: SseStream,
    decoder: Box<dyn SseEventDecoder>,
    pending: VecDeque<StreamEvent>,
    source_finished: bool,
}

impl EventStream {
    pub fn new(inner: DynStream<'static, bytes::Bytes>, decoder: Box<dyn SseEventDecoder>) -> Self {
        Self {
            inner: SseStream::new(inner),
            decoder,
            pending: VecDeque::new(),
            source_finished: false,
        }
    }
}

impl Stream for EventStream {
    type Item = Result<StreamEvent, Error>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        loop {
            if let Some(ev) = self.pending.pop_front() {
                return Poll::Ready(Some(Ok(ev)));
            }
            if self.source_finished {
                return Poll::Ready(None);
            }
            match Pin::new(&mut self.inner).poll_next(cx) {
                Poll::Ready(Some(Ok(frame))) => match self.decoder.decode(&frame) {
                    Ok(events) => self.pending.extend(events),
                    Err(e) => return Poll::Ready(Some(Err(e))),
                },
                Poll::Ready(Some(Err(e))) => return Poll::Ready(Some(Err(e))),
                Poll::Ready(None) => {
                    self.source_finished = true;
                    let events = self.decoder.finish();
                    self.pending.extend(events);
                }
                Poll::Pending => return Poll::Pending,
            }
        }
    }
}
