//! Original fixtures for the Chat Completions protocol family.
//! Payloads are hand-authored from the wire contract, not copied
//! from reference projects.

mod common;

use std::sync::Arc;
use std::task::Poll;

use a4mp::*;
use common::{MockTransport, Response, body_json, collect};
use futures_core::Stream;
use serde_json::json;

fn adapter(transport: MockTransport) -> OpenAiAdapter {
    let target = ServiceTarget::new(
        "test-vendor",
        Protocol::OpenAiChatCompletions,
        url::Url::parse("https://api.vendor.test/v1").unwrap(),
    );
    OpenAiAdapter::new(
        target,
        AuthKind::Bearer,
        Arc::new(transport),
        Arc::new(StaticCredential(Credential::Bearer {
            token: Secret::new(common::run_token("bearer")),
            expires_at: None,
        })),
    )
    .unwrap()
}

#[tokio::test]
async fn chat_request_maps_messages_tools_sampling_and_extensions() {
    let t = MockTransport::new();
    t.push(Response::Json(
        200,
        json!({
            "choices": [{"message": {"role":"assistant","content":"hi"}, "finish_reason":"stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4}
        }),
    ));
    let a = adapter(t.clone());

    let mut req = ChatRequest {
        model: "vendor-model".into(),
        ..Default::default()
    };
    req.messages.push(Message::text(Role::System, "be brief"));
    req.messages.push(Message::text(Role::User, "hello"));
    req.messages.push(Message {
        role: Role::Assistant,
        content: vec![
            ContentPart::Text {
                text: "calling".into(),
            },
            ContentPart::ToolCall(ToolCall {
                id: "call_1".into(),
                name: "lookup".into(),
                arguments: json!({"q": "x"}),
            }),
        ],
    });
    req.messages.push(Message {
        role: Role::User,
        content: vec![ContentPart::ToolResult(ToolResult {
            call_id: "call_1".into(),
            content: vec![ContentPart::Text { text: "42".into() }],
            is_error: false,
        })],
    });
    req.tools.push(ToolDef {
        name: "lookup".into(),
        description: "search".into(),
        parameters: json!({"type":"object"}),
        strict: true,
    });
    req.tool_choice = Some(ToolChoice::Named("lookup".into()));
    req.parallel_tool_calls = Some(false);
    req.sampling.temperature = Some(0.5);
    req.sampling.max_output_tokens = Some(64);
    req.extensions.insert("service_tier".into(), json!("flex"));

    let out = a.chat(req, &RequestControl::default()).await.unwrap();

    let req = &t.recorded()[0];
    assert_eq!(req.url.path(), "/v1/chat/completions");
    assert_eq!(
        req.headers.get("authorization").unwrap(),
        format!("Bearer {}", common::run_token("bearer")).as_str()
    );
    let b = body_json(req);
    assert_eq!(b["model"], "vendor-model");
    assert_eq!(
        b["messages"][0],
        json!({"role":"system","content":"be brief"})
    );
    assert_eq!(b["messages"][1], json!({"role":"user","content":"hello"}));
    assert_eq!(
        b["messages"][2]["tool_calls"][0]["function"]["name"],
        "lookup"
    );
    assert_eq!(
        b["messages"][3],
        json!({"role":"tool","tool_call_id":"call_1","content":"42"})
    );
    assert_eq!(b["tool_choice"]["function"]["name"], "lookup");
    assert_eq!(b["parallel_tool_calls"], false);
    assert_eq!(b["temperature"], 0.5);
    assert_eq!(b["max_completion_tokens"], 64);
    assert_eq!(b["service_tier"], "flex");

    assert!(matches!(out.stop, Some(StopReason::Complete)));
    assert_eq!(out.usage.unwrap().input_tokens, Some(3));
    match &out.parts[0] {
        ContentPart::Text { text } => assert_eq!(text, "hi"),
        other => panic!("expected text, got {other:?}"),
    }
}

#[tokio::test]
async fn chat_request_encodes_inline_file_as_file_data() {
    let t = MockTransport::new();
    t.push(Response::Json(
        200,
        json!({"choices": [{"message": {"role":"assistant","content":""}, "finish_reason":"stop"}]}),
    ));
    let a = adapter(t.clone());

    let mut req = ChatRequest {
        model: "m".into(),
        ..Default::default()
    };
    req.messages.push(Message {
        role: Role::User,
        content: vec![
            ContentPart::Media {
                kind: MediaKind::File,
                source: MediaSource::Inline {
                    media_type: "application/pdf".into(),
                    data: bytes::Bytes::from_static(b"hi"),
                },
                detail: Some("brief.pdf".into()),
            },
            ContentPart::Media {
                kind: MediaKind::File,
                source: MediaSource::Inline {
                    media_type: "text/csv".into(),
                    data: bytes::Bytes::from_static(b"a,b"),
                },
                detail: None,
            },
        ],
    });
    a.chat(req, &RequestControl::default()).await.unwrap();

    let b = body_json(&t.recorded()[0]);
    // Inline bytes become `file_data`; `file_id` stays reserved for
    // provider file ids, which no canonical source can mint.
    assert_eq!(
        b["messages"][0]["content"][0]["file"],
        json!({"file_data": "data:application/pdf;base64,aGk=", "filename": "brief.pdf"})
    );
    assert_eq!(
        b["messages"][0]["content"][1]["file"],
        json!({"file_data": "data:text/csv;base64,YSxi", "filename": "file.csv"})
    );
    assert!(
        b["messages"][0]["content"][0]["file"]
            .get("file_id")
            .is_none()
    );
}

#[tokio::test]
async fn chat_request_rejects_unresolvable_file_sources() {
    let t = MockTransport::new();
    let a = adapter(t.clone());
    for source in [
        MediaSource::Url("https://x.test/a.pdf".into()),
        MediaSource::Resource("file-unresolved".into()),
    ] {
        let mut req = ChatRequest {
            model: "m".into(),
            ..Default::default()
        };
        req.messages.push(Message {
            role: Role::User,
            content: vec![ContentPart::Media {
                kind: MediaKind::File,
                source,
                detail: None,
            }],
        });
        let err = a.chat(req, &RequestControl::default()).await.unwrap_err();
        assert!(matches!(err, Error::Unsupported(_)), "{err:?}");
    }
    assert!(t.recorded().is_empty(), "no request may be dispatched");
}

#[tokio::test]
async fn chat_response_preserves_reasoning_and_tool_calls() {
    let t = MockTransport::new();
    t.push(Response::Json(
        200,
        json!({
            "choices": [{
                "message": {
                    "role": "assistant",
                    "content": "done",
                    "reasoning_content": "thinking step",
                    "tool_calls": [{
                        "id": "call_9", "type": "function",
                        "function": {"name": "f", "arguments": "{\"x\":1}"}
                    }]
                },
                "finish_reason": "tool_calls"
            }]
        }),
    ));
    let a = adapter(t);
    let out = a
        .chat(ChatRequest::default(), &RequestControl::default())
        .await
        .unwrap();
    assert!(matches!(out.stop, Some(StopReason::ToolUse)));
    let mut kinds = Vec::new();
    for p in &out.parts {
        kinds.push(match p {
            ContentPart::Reasoning(b) => {
                format!("reasoning:{}", b.summary.as_deref().unwrap_or(""))
            }
            ContentPart::ToolCall(tc) => format!("tool:{}:{}", tc.name, tc.id),
            ContentPart::Text { .. } => "text".into(),
            _ => "other".into(),
        });
    }
    assert_eq!(kinds, ["reasoning:thinking step", "text", "tool:f:call_9"]);
}

#[tokio::test]
async fn chat_stream_decodes_reasoning_text_toolcalls_and_usage() {
    let sse = concat!(
        "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"step \"}}]}\n\n",
        "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"one\"}}]}\n\n",
        "data: {\"choices\":[{\"delta\":{\"content\":\"Hello\"}}]}\n\n",
        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"function\":{\"name\":\"lookup\",\"arguments\":\"{\\\"q\\\"\"}}]}}]}\n\n",
        "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\":\\\"x\\\"}\"}}]}}]}\n\n",
        "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"tool_calls\"}],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":9,\"total_tokens\":14}}\n\n",
        "data: [DONE]\n\n"
    );
    let t = MockTransport::new();
    // Split mid-frame to prove incremental decoding.
    let at = sse.len() / 3;
    t.push(Response::Sse(vec![&sse[..at], &sse[at..]]));
    let a = adapter(t.clone());
    let stream = a
        .chat_stream(ChatRequest::default(), &RequestControl::default())
        .await
        .unwrap();
    let events = collect(stream).await.unwrap();

    let req = &t.recorded()[0];
    assert_eq!(body_json(req)["stream"], true);
    assert_eq!(body_json(req)["stream_options"]["include_usage"], true);

    let mut reasoning = String::new();
    let mut text = String::new();
    let mut args = String::new();
    let mut started = Vec::new();
    let mut ended = Vec::new();
    let mut usage = false;
    let mut finish = false;
    for e in &events {
        match e {
            StreamEvent::PartStarted { kind, .. } => started.push(*kind),
            StreamEvent::PartFinished { index } => ended.push(*index),
            StreamEvent::ReasoningDelta { text: d, .. } => reasoning.push_str(d),
            StreamEvent::TextDelta { text: d, .. } => text.push_str(d),
            StreamEvent::ToolCallStarted { id, name, .. } => {
                assert_eq!(id, "call_1");
                assert_eq!(name, "lookup");
            }
            StreamEvent::ToolCallDelta { arguments, .. } => args.push_str(arguments),
            StreamEvent::Usage(u) => usage = u.output_tokens == Some(9),
            StreamEvent::Finished { stop } => finish = matches!(stop, Some(StopReason::ToolUse)),
            _ => {}
        }
    }
    assert_eq!(started, [PartKind::Reasoning, PartKind::Text]);
    assert_eq!(reasoning, "step one");
    assert_eq!(text, "Hello");
    assert_eq!(args, "{\"q\":\"x\"}");
    // Every open part — reasoning, text and the tool call — is closed
    // before Finished; per-part consumers must not leak state.
    assert_eq!(ended, [0, 1, 2]);
    assert!(usage);
    assert!(finish);
}

#[tokio::test]
async fn a_severed_done_frame_reports_truncation_not_success() {
    // The response is cut after `data: [DONE]` but before the
    // blank-line delimiter: the residual bytes are a truncated frame,
    // never a terminator. Complete events decoded before the cut still
    // deliver, then the stream ends on the truncation — not Finished.
    let sse = concat!(
        "data: {\"choices\":[{\"delta\":{\"content\":\"Hello\"}}]}\n\n",
        "data: [DONE]"
    );
    let t = MockTransport::new();
    t.push(Response::Sse(vec![sse]));
    let a = adapter(t);
    let mut stream = a
        .chat_stream(ChatRequest::default(), &RequestControl::default())
        .await
        .unwrap();

    let mut text = String::new();
    loop {
        match std::future::poll_fn(|cx| stream.as_mut().poll_next(cx)).await {
            Some(Ok(StreamEvent::TextDelta { text: delta, .. })) => text.push_str(&delta),
            Some(Ok(StreamEvent::Finished { .. })) => {
                panic!("a severed terminator reported success")
            }
            Some(Ok(_)) => {}
            Some(Err(e)) => {
                assert_eq!(
                    e.interrupt_cause(),
                    Some(InterruptCause::TruncatedFrame),
                    "{e:?}"
                );
                break;
            }
            None => panic!("a severed terminator ended the stream cleanly"),
        }
    }
    assert_eq!(text, "Hello");
}

#[tokio::test]
async fn a_usage_chunk_does_not_hide_a_severed_done_frame() {
    // `finish_reason` lands, then the empty-choices usage chunk, then
    // the connection is cut after `data: [DONE]` but before its blank
    // line. `Finished` must wait for an intact terminator or a clean
    // EOF: emitting it at the usage chunk would release the upstream
    // and bury the truncation behind a success event.
    let sse = concat!(
        "data: {\"choices\":[{\"delta\":{\"content\":\"Hello\"}}]}\n\n",
        "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}]}\n\n",
        "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":5,\"completion_tokens\":1,\"total_tokens\":6}}\n\n",
        "data: [DONE]"
    );
    let t = MockTransport::new();
    t.push(Response::Sse(vec![sse]));
    let a = adapter(t);
    let mut stream = a
        .chat_stream(ChatRequest::default(), &RequestControl::default())
        .await
        .unwrap();

    let mut saw_usage = false;
    loop {
        match std::future::poll_fn(|cx| stream.as_mut().poll_next(cx)).await {
            Some(Ok(StreamEvent::Usage(_))) => saw_usage = true,
            Some(Ok(StreamEvent::Finished { .. })) => {
                panic!("a severed terminator reported success")
            }
            Some(Ok(_)) => {}
            Some(Err(e)) => {
                assert_eq!(
                    e.interrupt_cause(),
                    Some(InterruptCause::TruncatedFrame),
                    "{e:?}"
                );
                break;
            }
            None => panic!("a severed terminator ended the stream cleanly"),
        }
    }
    assert!(saw_usage, "the usage chunk still delivered");
}

#[tokio::test]
async fn a_cr_delimited_done_frame_ends_the_stream() {
    // `data: [DONE]` closed by two bare carriage returns is a valid
    // complete frame — WHATWG framing accepts CR, LF and CRLF — not a
    // truncated one.
    let sse = "data: {\"choices\":[{\"delta\":{\"content\":\"Hello\"},\"finish_reason\":\"stop\"}]}\r\rdata: [DONE]\r\r";
    let t = MockTransport::new();
    t.push(Response::Sse(vec![sse]));
    let a = adapter(t);
    let events = collect(
        a.chat_stream(ChatRequest::default(), &RequestControl::default())
            .await
            .unwrap(),
    )
    .await
    .unwrap();
    assert!(
        matches!(events.last(), Some(StreamEvent::Finished { .. })),
        "a CR-delimited terminator must complete the stream: {events:?}"
    );
}

#[tokio::test]
async fn chat_stream_surfaces_provider_error_body() {
    let t = MockTransport::new();
    t.push(Response::Json(
        429,
        json!({"error": {"message": "rate limited", "type": "rate_limit_error"}}),
    ));
    let a = adapter(t);
    let err = match a
        .chat_stream(ChatRequest::default(), &RequestControl::default())
        .await
    {
        Err(e) => e,
        Ok(_) => panic!("expected error"),
    };
    match err {
        Error::Provider {
            status,
            code,
            retry,
            ..
        } => {
            assert_eq!(status, Some(429));
            assert_eq!(code.as_deref(), Some("rate_limit_error"));
            assert_eq!(retry, RetrySafety::Safe);
        }
        other => panic!("expected provider error, got {other:?}"),
    }
}

#[tokio::test]
async fn chat_completions_rejects_foreign_reasoning_replay() {
    let t = MockTransport::new();
    t.push(Response::Json(200, json!({})));
    let a = adapter(t);
    let mut req = ChatRequest::default();
    req.messages.push(Message {
        role: Role::Assistant,
        content: vec![ContentPart::Reasoning(ReasoningBlock {
            protocol: Protocol::AnthropicMessages,
            opaque: json!({"signature": "abc"}),
            summary: None,
        })],
    });
    let err = a.chat(req, &RequestControl::default()).await.unwrap_err();
    assert!(matches!(err, Error::Unsupported(_)));
}

#[test]
fn sse_decoder_handles_crlf_and_split_frames() {
    let mut dec = SseDecoder::new();
    // CRLF frame boundary followed by a partial frame in one chunk.
    let ev = dec.feed(b"data: a\r\n\r\nda").unwrap().pop().unwrap();
    assert_eq!(ev.data, "a");
    let ev = dec.feed(b"ta: b\n\n").unwrap().pop().unwrap();
    assert_eq!(ev.data, "b");
    // Comment/heartbeat frames produce nothing.
    assert!(dec.feed(b": keep-alive\n\n").unwrap().is_empty());
    // Multi-line data joins with newline.
    let ev = dec.feed(b"data: x\ndata: y\n\n").unwrap().pop().unwrap();
    assert_eq!(ev.data, "x\ny");
    // A trailing unterminated frame is a truncation, not an event:
    // `data: [DONE]` severed before its blank line must never reach a
    // provider decoder as a terminator.
    assert!(dec.feed(b"data: tail").unwrap().is_empty());
    match dec.finish() {
        Err(e @ Error::UpstreamProtocol(_)) => {
            assert_eq!(e.interrupt_cause(), Some(InterruptCause::TruncatedFrame));
        }
        other => panic!("expected a truncation error, got {other:?}"),
    }
    // A severed heartbeat holds no event: the residue ends cleanly.
    let mut dec = SseDecoder::new();
    assert!(dec.feed(b": keep-alive").unwrap().is_empty());
    assert!(dec.finish().unwrap().is_empty());
}

#[test]
fn sse_decoder_handles_cr_separators_and_split_terminators() {
    // WHATWG framing: LF, CRLF and a bare CR are all line
    // terminators, so two bare carriage returns close a frame just
    // like `\n\n`. A bare CR closing the blank line dispatches at once
    // — a following LF only lengthens the same break — so a complete
    // frame never waits for the next byte or EOF.
    let mut dec = SseDecoder::new();
    let ev = dec.feed(b"data: a\r\rdata: b\r\r").unwrap();
    assert_eq!(ev.len(), 2);
    assert_eq!(ev[0].data, "a");
    assert_eq!(ev[1].data, "b");
    // The tail CR pairs a leading LF into the same line break: it is
    // consumed, not parsed as a new line.
    assert!(dec.feed(b"\ndata: x").unwrap().is_empty());
    match dec.finish() {
        Err(e @ Error::UpstreamProtocol(_)) => {
            assert_eq!(e.interrupt_cause(), Some(InterruptCause::TruncatedFrame));
        }
        other => panic!("expected a truncation error, got {other:?}"),
    }

    // `\r` + `\r` across a feed boundary: the second CR closes the
    // blank line and the frame dispatches immediately.
    let mut dec = SseDecoder::new();
    assert!(dec.feed(b"data: a\r").unwrap().is_empty());
    let ev = dec.feed(b"\r").unwrap();
    assert_eq!(ev.len(), 1);
    assert_eq!(ev[0].data, "a");

    // The same ambiguity resolved as CRLF: `\r` at a chunk end pairs
    // with the `\n` that arrives next feed, then the closing CR
    // dispatches — its own LF pair is consumed on the next feed.
    let mut dec = SseDecoder::new();
    assert!(dec.feed(b"data: a\r").unwrap().is_empty());
    let ev = dec.feed(b"\n\r").unwrap();
    assert_eq!(ev.len(), 1);
    assert_eq!(ev[0].data, "a");
    assert!(dec.feed(b"\n").unwrap().is_empty());

    // Mixed terminators inside one frame.
    let mut dec = SseDecoder::new();
    let ev = dec.feed(b"data: x\ndata: y\r\r\n").unwrap();
    assert_eq!(ev.len(), 1);
    assert_eq!(ev[0].data, "x\ny");

    // The reviewer's case: `data: [DONE]` closed by two bare carriage
    // returns is a complete frame — it dispatches at feed time, not
    // just at EOF.
    let mut dec = SseDecoder::new();
    let ev = dec.feed(b"data: [DONE]\r\r").unwrap();
    assert_eq!(ev.len(), 1);
    assert_eq!(ev[0].data, "[DONE]");
    assert!(dec.finish().unwrap().is_empty());

    // A single `data: a\r` at EOF is an unterminated line —
    // event-bearing residue that still reports truncation.
    let mut dec = SseDecoder::new();
    assert!(dec.feed(b"data: a\r").unwrap().is_empty());
    match dec.finish() {
        Err(e @ Error::UpstreamProtocol(_)) => {
            assert_eq!(e.interrupt_cause(), Some(InterruptCause::TruncatedFrame));
        }
        other => panic!("expected a truncation error, got {other:?}"),
    }
}

#[test]
fn sse_decoder_bounds_residual_frame_memory_after_draining_frames() {
    let mut dec = SseDecoder::new();
    // An unterminated blob past the 8 MiB cap is a broken peer, not
    // more buffering. Dispatch already happened, so replay is unsafe.
    let big = vec![b'x'; 9 * 1024 * 1024];
    match dec.feed(&big) {
        Err(e @ Error::UpstreamProtocol(_)) => {
            assert!(e.to_string().contains("cap"), "{e}");
            assert_eq!(e.retry_safety(), RetrySafety::Unsafe);
        }
        other => panic!("expected UpstreamProtocol error, got {other:?}"),
    }

    // One chunk larger than the cap that consists entirely of complete
    // small frames must decode; the cap applies to the residual frame,
    // not to the transport chunk.
    let frame = b"data: x\n\n";
    let count = (8 * 1024 * 1024) / frame.len() + 1;
    let mut chunk = Vec::with_capacity(count * frame.len());
    for _ in 0..count {
        chunk.extend_from_slice(frame);
    }
    assert!(chunk.len() > 8 * 1024 * 1024);
    let mut dec = SseDecoder::new();
    let events = dec.feed(&chunk).unwrap();
    assert_eq!(events.len(), count);
    assert_eq!(events[0].data, "x");
    assert!(dec.finish().unwrap().is_empty());

    // A separator split across three feeds still frames correctly. The
    // bare CR closing the blank line dispatches `a` at once; the
    // pairing LF on the next feed is consumed as the same break.
    let mut dec = SseDecoder::new();
    assert_eq!(dec.feed(b"data: a\r\n\r").unwrap().pop().unwrap().data, "a");
    assert!(dec.feed(b"\ndata: b\n").unwrap().is_empty());
    assert_eq!(dec.feed(b"\n").unwrap().pop().unwrap().data, "b");
    assert_eq!(dec.feed(b"data: c\n\n").unwrap().pop().unwrap().data, "c");
}

#[test]
fn sse_decoder_refuses_one_complete_event_above_the_cap() {
    let mut dec = SseDecoder::new();
    // A *complete* event above the cap is as pathological as an
    // unterminated blob: refuse it before parsing instead of allocating a
    // multi-megabyte frame string.
    let mut frame = b"data: ".to_vec();
    frame.resize(frame.len() + 9 * 1024 * 1024, b'x');
    frame.extend_from_slice(b"\n\n");
    match dec.feed(&frame) {
        Err(e @ Error::UpstreamProtocol(_)) => {
            assert!(e.to_string().contains("cap"), "{e}");
            assert_eq!(e.retry_safety(), RetrySafety::Unsafe);
        }
        other => panic!("expected UpstreamProtocol error, got {other:?}"),
    }
}

#[test]
fn sse_decoder_cap_is_consistent_across_split_separators() {
    // A frame exactly at the cap is accepted whether its separator
    // arrives whole or split across transport chunks.
    let max = 8 * 1024 * 1024;
    let mut frame = b"data: ".to_vec();
    frame.resize(max, b'x');
    assert_eq!(frame.len(), max);

    // One-shot: whole frame + separator in a single feed.
    let mut dec = SseDecoder::new();
    let mut whole = frame.clone();
    whole.extend_from_slice(b"\n\n");
    let ev = dec.feed(&whole).unwrap();
    assert_eq!(ev.len(), 1);
    assert_eq!(ev[0].data.len(), max - 6);

    // `\n\n` split: first feed ends on the separator-leading `\n`, which
    // is ambiguous lookahead, not over-cap payload.
    let mut dec = SseDecoder::new();
    let mut first = frame.clone();
    first.push(b'\n');
    assert!(dec.feed(&first).unwrap().is_empty());
    let ev = dec.feed(b"\n").unwrap();
    assert_eq!(ev.len(), 1);
    assert_eq!(ev[0].data.len(), max - 6);

    // `\n\r\n` split three ways across feeds: the closing CR already
    // completes the frame; its LF pair is consumed on the next feed.
    let mut dec = SseDecoder::new();
    assert!(dec.feed(&frame).unwrap().is_empty());
    assert!(dec.feed(b"\n").unwrap().is_empty());
    let ev = dec.feed(b"\r").unwrap();
    assert_eq!(ev.len(), 1);
    assert_eq!(ev[0].data.len(), max - 6);
    assert!(dec.feed(b"\n").unwrap().is_empty());

    // `\r\n\r\n` split after the leading `\r`: the trailing CR is
    // ambiguous separator lookahead, not over-cap payload.
    let mut dec = SseDecoder::new();
    let mut first = frame.clone();
    first.push(b'\r');
    assert!(dec.feed(&first).unwrap().is_empty());
    let ev = dec.feed(b"\n\r\n").unwrap();
    assert_eq!(ev.len(), 1);
    assert_eq!(ev[0].data.len(), max - 6);

    // Every split point of `\r\n\r\n`.
    let mut dec = SseDecoder::new();
    assert!(dec.feed(&frame).unwrap().is_empty());
    assert!(dec.feed(b"\r").unwrap().is_empty());
    assert!(dec.feed(b"\n").unwrap().is_empty());
    let ev = dec.feed(b"\r").unwrap();
    assert_eq!(ev.len(), 1);
    assert_eq!(ev[0].data.len(), max - 6);
    assert!(dec.feed(b"\n").unwrap().is_empty());
}

#[test]
fn sse_decoder_delivers_valid_frames_before_a_cap_violation() {
    // One transport chunk: a complete valid frame followed by an
    // oversized frame. The valid prefix must reach the caller before
    // the error does.
    let mut chunk = b"data: small\n\n".to_vec();
    let mut big = b"data: ".to_vec();
    big.resize(big.len() + 9 * 1024 * 1024, b'x');
    big.extend_from_slice(b"\n\n");
    chunk.extend_from_slice(&big);

    let mut dec = SseDecoder::new();
    match dec.feed(&chunk) {
        Err(e @ Error::UpstreamProtocol(_)) => assert!(e.to_string().contains("cap")),
        other => panic!("expected UpstreamProtocol error, got {other:?}"),
    }
    let pending = dec.take_pending();
    assert_eq!(pending.len(), 1);
    assert_eq!(pending[0].data, "small");
    assert!(dec.take_pending().is_empty());
}

#[test]
fn a_cr_closed_frame_delivers_before_a_transport_error() {
    // The reviewer's stall: a chunk ending in a bare-CR blank line used
    // to hold the complete frame hostage — an open connection left the
    // caller waiting, and a following transport error discarded the
    // frame entirely. The frame must now dispatch on arrival, so its
    // events reach the caller before the error does.
    let mut sent = false;
    let body: DynStream<'static, bytes::Bytes> =
        Box::pin(futures_util::stream::poll_fn(move |_| {
            if sent {
                return Poll::Ready(Some(Err(Error::Transport(TransportError::Io(
                    "connection reset".into(),
                )))));
            }
            sent = true;
            Poll::Ready(Some(Ok(bytes::Bytes::from_static(
                b"data: {\"choices\":[{\"delta\":{\"content\":\"Hi\"}}]}\r\r",
            ))))
        }));
    let mut stream = EventStream::new(
        body,
        Box::new(protocols::openai_chat::ChatStreamDecoder::new()),
    );
    let waker = futures_util::task::noop_waker();
    let mut cx = std::task::Context::from_waker(&waker);

    // The decoder opens the text part, then delivers the delta — both
    // from the frame that used to stay buffered.
    match std::pin::Pin::new(&mut stream).poll_next(&mut cx) {
        Poll::Ready(Some(Ok(StreamEvent::PartStarted { .. }))) => {}
        other => panic!("the CR-closed frame was not dispatched on arrival: {other:?}"),
    }
    match std::pin::Pin::new(&mut stream).poll_next(&mut cx) {
        Poll::Ready(Some(Ok(StreamEvent::TextDelta { text, .. }))) => {
            assert_eq!(text, "Hi");
        }
        other => panic!("the CR-closed frame's delta was not delivered: {other:?}"),
    }
    match std::pin::Pin::new(&mut stream).poll_next(&mut cx) {
        Poll::Ready(Some(Err(_))) => {}
        other => panic!("expected the transport error after the frame: {other:?}"),
    }
}
