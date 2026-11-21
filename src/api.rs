//! Public SDK contracts: provider identity, model operations, results,
//! invocation lifecycles, request control and errors.

use std::collections::BTreeMap;
use std::fmt;
use std::pin::Pin;

use futures_core::Stream;
use serde::{Deserialize, Serialize};

use crate::refusal::{FailureClass, RefusalMetadata, RetryMetadata};
use crate::transport::TransportError;

/// A pull-based event or byte stream. Backpressure flows to the caller;
/// adapters must not buffer whole responses or unbounded pending frames.
pub type DynStream<'a, T> = Pin<Box<dyn Stream<Item = Result<T, Error>> + Send + 'a>>;

// ---------------------------------------------------------------------------
// Identity
// ---------------------------------------------------------------------------

/// Canonical identity of a provider service operator (not the model author).
/// Open-ended by design: a provider id is a string, never a closed enum.
#[derive(Clone, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ProviderId(String);

impl ProviderId {
    pub fn new(id: impl Into<String>) -> Self {
        Self(id.into())
    }
    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Debug for ProviderId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ProviderId({:?})", self.0)
    }
}
impl fmt::Display for ProviderId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}
impl From<&str> for ProviderId {
    fn from(s: &str) -> Self {
        Self(s.to_owned())
    }
}
impl From<String> for ProviderId {
    fn from(s: String) -> Self {
        Self(s)
    }
}
impl AsRef<str> for ProviderId {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

/// Native wire protocol family a service target speaks.
///
/// `Other` keeps the set open without weakening the named families.
#[derive(Clone, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum Protocol {
    OpenAiChatCompletions,
    OpenAiResponses,
    AnthropicMessages,
    GeminiGenerateContent,
    BedrockConverse,
    /// A provider-native protocol not yet named by this crate.
    Other(String),
}

/// One reachable provider service: endpoint, protocol and deployment detail.
/// Region/deployment and access variant belong here, not in `ProviderId`.
#[derive(Clone, Debug)]
pub struct ServiceTarget {
    pub provider: ProviderId,
    pub protocol: Protocol,
    pub base_url: url::Url,
    pub region: Option<String>,
    pub headers: http::HeaderMap,
}

impl ServiceTarget {
    pub fn new(provider: impl Into<ProviderId>, protocol: Protocol, base_url: url::Url) -> Self {
        Self {
            provider: provider.into(),
            protocol,
            base_url,
            region: None,
            headers: http::HeaderMap::new(),
        }
    }

    /// Join an API path onto the base URL, normalizing the trailing slash
    /// so `v1` + `chat/completions` yields `v1/chat/completions`.
    pub fn endpoint(&self, path: &str) -> url::Url {
        let mut base = self.base_url.clone();
        if !base.path().ends_with('/') {
            base.set_path(&format!("{}/", base.path()));
        }
        base.join(path).unwrap_or_else(|_| self.base_url.clone())
    }
}

/// A model addressed through a service target. `model` is the upstream
/// identifier; there is no closed vendor or model enum.
#[derive(Clone, Debug)]
pub struct ModelRef {
    pub target: ServiceTarget,
    pub model: String,
}

/// A model reported by live endpoint discovery. Reported presence is an
/// observed claim for that account/endpoint — never a verified-capability
/// or entitlement statement.
///
/// The struct is the extensible model-metadata contract: `id` and
/// `owned_by` are the only cross-vendor fields, and every provider-native
/// field (context window, latency/cost labels, deployment details, …) is
/// preserved in `extensions` under its own key. Serialization flattens
/// those keys into the same object, so a gateway can forward or store the
/// metadata without a schema change while unknown keys survive a round
/// trip.
#[derive(Clone, Debug, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ModelInfo {
    pub id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owned_by: Option<String>,
    /// Provider-native model fields not represented above.
    #[serde(flatten)]
    pub extensions: Extensions,
}

/// Canonical keys an extension may not duplicate or replace on the
/// wire: flattening shares the object, so `id` and `ownedBy` are
/// reserved at the serialization boundary.
const MODEL_INFO_RESERVED: &[&str] = &["id", "ownedBy"];

impl Serialize for ModelInfo {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        let mut map = serializer.serialize_map(None)?;
        map.serialize_entry("id", &self.id)?;
        if let Some(owned_by) = &self.owned_by {
            map.serialize_entry("ownedBy", owned_by)?;
        }
        for (key, value) in &self.extensions {
            if MODEL_INFO_RESERVED.contains(&key.as_str()) {
                continue;
            }
            map.serialize_entry(key, value)?;
        }
        map.end()
    }
}

impl ModelInfo {
    /// Look up one provider-native metadata slot.
    pub fn extension(&self, key: &str) -> Option<&serde_json::Value> {
        self.extensions.get(key)
    }

    /// Insert or replace a provider-native metadata slot. The canonical
    /// keys (`id`, `ownedBy`) are reserved and are never stored here.
    pub fn set_extension(
        &mut self,
        key: impl Into<String>,
        value: impl Into<serde_json::Value>,
    ) -> &mut Self {
        let key = key.into();
        if !MODEL_INFO_RESERVED.contains(&key.as_str()) {
            self.extensions.insert(key, value.into());
        }
        self
    }
}

// ---------------------------------------------------------------------------
// Operations
// ---------------------------------------------------------------------------

/// Model operation family. Each family keeps its own request/result
/// contract; nothing is emulated through chat.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[non_exhaustive]
pub enum OperationKind {
    Chat,
    Embed,
    Rerank,
    Classify,
    Moderate,
    Image,
    Audio,
    Video,
    Batch,
    Realtime,
}

/// Whether a failed operation may be repeated without replaying billed work.
///
/// Serializes as `safe` / `unsafe` so retry metadata can cross a process or
/// wire boundary without a second vocabulary.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RetrySafety {
    /// Safe: the provider did not accept or bill the work (connect refused,
    /// local pre-send validation/conversion, explicit rejection, idempotent
    /// read).
    Safe,
    /// Unsafe: the provider may have accepted or billed the work, or
    /// acceptance cannot be ruled out. Only an explicit caller decision may
    /// repeat it.
    Unsafe,
}

// ---------------------------------------------------------------------------
// Content model
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Role {
    System,
    User,
    Assistant,
    /// Provider-specific role kept verbatim.
    Other(String),
}

/// Media payload: remote URL, inline bytes, or a host-resolved resource.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum MediaSource {
    Url(String),
    Inline {
        media_type: String,
        data: bytes::Bytes,
    },
    /// Opaque handle the host resolves through its effect port.
    Resource(String),
}

/// The kind of media a part carries — required to pick the correct
/// native encoding (image vs audio vs file differ on the wire).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum MediaKind {
    Image,
    Audio,
    Video,
    File,
}

/// One ordered content part inside a message or output.
///
/// Order is preserved across protocols that support ordered blocks.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum ContentPart {
    Text {
        text: String,
    },
    Media {
        kind: MediaKind,
        source: MediaSource,
        /// Optional provider detail (e.g. image detail level).
        detail: Option<String>,
    },
    ToolCall(ToolCall),
    ToolResult(ToolResult),
    /// Provider-native opaque reasoning state (signature, encrypted thought,
    /// interleaved thinking). Never flattened into visible text.
    Reasoning(ReasoningBlock),
}

/// A complete tool invocation requested by the model.
#[derive(Clone, Debug)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: serde_json::Value,
}

/// A tool execution result returned to the model.
#[derive(Clone, Debug)]
pub struct ToolResult {
    pub call_id: String,
    pub content: Vec<ContentPart>,
    pub is_error: bool,
}

/// Opaque, origin-bound reasoning state. Replayable only to the protocol
/// family that issued it; never converted to user-visible text.
#[derive(Clone, Debug)]
pub struct ReasoningBlock {
    /// The protocol family that issued this state.
    pub protocol: Protocol,
    /// Provider-native payload (signature, encrypted blob, summary refs).
    pub opaque: serde_json::Value,
    /// Optional provider-supplied summary; never chain-of-thought.
    pub summary: Option<String>,
}

#[derive(Clone, Debug)]
pub struct Message {
    pub role: Role,
    pub content: Vec<ContentPart>,
}

impl Message {
    pub fn text(role: Role, text: impl Into<String>) -> Self {
        Self {
            role,
            content: vec![ContentPart::Text { text: text.into() }],
        }
    }
}

#[derive(Clone, Debug)]
pub struct ToolDef {
    pub name: String,
    pub description: String,
    /// JSON Schema for the tool parameters.
    pub parameters: serde_json::Value,
    pub strict: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum ToolChoice {
    Auto,
    None,
    Required,
    Named(String),
}

/// Sampling parameters shared across protocols. Fields a target cannot
/// express surface as conversion losses, never silent drops.
#[derive(Clone, Debug, Default)]
pub struct Sampling {
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub max_output_tokens: Option<u32>,
    pub stop: Vec<String>,
}

/// Provider-native request fields merged into the target protocol's body.
/// Keys the protocol cannot accept are rejected, never silently dropped.
pub type Extensions = serde_json::Map<String, serde_json::Value>;

// ---------------------------------------------------------------------------
// Requests
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<Message>,
    pub tools: Vec<ToolDef>,
    pub tool_choice: Option<ToolChoice>,
    /// Whether the provider may fan the request out into parallel tool
    /// calls. Maps to Chat/Responses `parallel_tool_calls` and Anthropic
    /// `tool_choice.disable_parallel_tool_use`.
    pub parallel_tool_calls: Option<bool>,
    pub sampling: Sampling,
    pub extensions: Extensions,
}

#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum EmbedInput {
    Text(String),
    Media(MediaSource),
}

#[derive(Clone, Debug, Default)]
pub struct EmbedRequest {
    pub model: String,
    pub inputs: Vec<EmbedInput>,
    pub dimensions: Option<u32>,
    pub extensions: Extensions,
}

#[derive(Clone, Debug)]
pub struct RerankRequest {
    pub model: String,
    pub query: String,
    pub documents: Vec<String>,
    pub top_n: Option<usize>,
    pub extensions: Extensions,
}

#[derive(Clone, Debug)]
pub struct ClassifyRequest {
    pub model: String,
    pub inputs: Vec<String>,
    /// Allowed labels when the provider requires a closed set.
    pub labels: Vec<String>,
    pub extensions: Extensions,
}

#[derive(Clone, Debug)]
pub struct ModerateRequest {
    pub model: String,
    pub inputs: Vec<String>,
    pub extensions: Extensions,
}

#[derive(Clone, Debug)]
pub struct ImageRequest {
    pub model: String,
    pub prompt: String,
    pub count: Option<u32>,
    /// Provider-specific size/aspect string kept verbatim.
    pub size: Option<String>,
    pub extensions: Extensions,
}

/// Audio operations share a family but keep distinct directions.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum AudioRequest {
    Synthesize {
        model: String,
        input: String,
        voice: Option<String>,
        format: Option<String>,
        extensions: Extensions,
    },
    Transcribe {
        model: String,
        audio: MediaSource,
        language: Option<String>,
        extensions: Extensions,
    },
}

#[derive(Clone, Debug)]
pub struct VideoRequest {
    pub model: String,
    pub prompt: String,
    /// Requested duration hint; providers may ignore or approximate it.
    pub duration_secs: Option<f32>,
    pub extensions: Extensions,
}

// ---------------------------------------------------------------------------
// Results
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, Default)]
pub struct Output {
    /// Ordered output parts (text, tool calls, opaque reasoning, media).
    pub parts: Vec<ContentPart>,
    pub stop: Option<StopReason>,
    pub usage: Option<Usage>,
    /// Provider-native response fields not represented above.
    pub extensions: Extensions,
}

#[derive(Clone, Debug, Default)]
pub struct Usage {
    pub input_tokens: Option<u64>,
    pub output_tokens: Option<u64>,
    /// Provider-native usage fields (cache hits, reasoning tokens, …).
    pub extensions: Extensions,
}

#[derive(Clone, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum StopReason {
    Complete,
    Length,
    ToolUse,
    Filtered,
    Paused,
    Other(String),
}

#[derive(Clone, Debug, Default)]
pub struct EmbedOutput {
    pub embeddings: Vec<Vec<f32>>,
    pub usage: Option<Usage>,
    pub extensions: Extensions,
}

#[derive(Clone, Debug)]
pub struct RerankHit {
    pub index: usize,
    pub score: f64,
}

#[derive(Clone, Debug, Default)]
pub struct RerankOutput {
    pub results: Vec<RerankHit>,
    pub usage: Option<Usage>,
    pub extensions: Extensions,
}

#[derive(Clone, Debug)]
pub struct Classification {
    /// Index into the request's `inputs`.
    pub input: usize,
    pub label: String,
    pub confidence: Option<f64>,
}

#[derive(Clone, Debug, Default)]
pub struct ClassifyOutput {
    pub predictions: Vec<Classification>,
    pub usage: Option<Usage>,
    pub extensions: Extensions,
}

#[derive(Clone, Debug, Default)]
pub struct ModerationResult {
    pub flagged: bool,
    /// Category → flagged/score map, provider-native shape preserved.
    pub categories: BTreeMap<String, serde_json::Value>,
}

#[derive(Clone, Debug, Default)]
pub struct ModerateOutput {
    pub results: Vec<ModerationResult>,
    pub usage: Option<Usage>,
    pub extensions: Extensions,
}

/// Generated or transformed media (image, audio, video).
#[derive(Clone, Debug, Default)]
pub struct MediaOutput {
    pub media: Vec<MediaSource>,
    /// Textual output some providers return alongside media.
    pub text: Vec<String>,
    pub usage: Option<Usage>,
    pub extensions: Extensions,
}

// ---------------------------------------------------------------------------
// Streaming
// ---------------------------------------------------------------------------

/// Kind of an output part currently streaming.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PartKind {
    Text,
    ToolCall,
    Reasoning,
    Media,
    /// Provider-native part kind kept verbatim.
    Other,
}

/// Why a streaming operation ended before its provider's terminal frame.
///
/// Transport framing differs per vendor (SSE `[DONE]`, Anthropic
/// `message_stop`, Gemini's final chunk, NDJSON `done`), so the SDK
/// normalizes the *outcome*: an interrupted stream is one canonical event
/// regardless of which byte framing broke.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub enum InterruptCause {
    /// The byte stream closed after a complete frame but before the
    /// provider's terminal frame.
    UnexpectedEof,
    /// A frame or line was cut in the middle of its bytes.
    TruncatedFrame,
    /// The transport reported a failure after the stream started.
    Transport,
    /// The provider reported an in-band error, including a rate limit or
    /// overload. The `Error` item carries the structured retry metadata.
    ProviderError,
    /// The host cancelled the request.
    Cancelled,
    /// A provider-native cause kept verbatim.
    Other(String),
}

/// Incremental events of a streaming operation. A complete buffered
/// response is never required; partial progress survives failures.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum StreamEvent {
    /// A new output part begins.
    PartStarted { index: u32, kind: PartKind },
    /// Text appended to an open part.
    TextDelta { index: u32, text: String },
    /// A tool call begins; carries the full call identity up front.
    /// Partial arguments follow as `ToolCallDelta`.
    ToolCallStarted {
        index: u32,
        id: String,
        name: String,
    },
    /// Partial tool-call arguments appended to an open part.
    ToolCallDelta { index: u32, arguments: String },
    /// Reasoning/thinking text appended to an open reasoning part.
    ReasoningDelta { index: u32, text: String },
    /// Media bytes appended to an open part.
    MediaDelta {
        index: u32,
        data: bytes::Bytes,
        media_type: Option<String>,
    },
    /// An open part is complete.
    PartFinished { index: u32 },
    /// A complete, provider-native object with no canonical form
    /// (opaque reasoning signature, server tool block, …).
    Native {
        part_index: Option<u32>,
        value: serde_json::Value,
    },
    /// Cumulative or incremental usage reported mid- or post-stream.
    Usage(Usage),
    /// Terminal event with the final stop reason.
    Finished { stop: Option<StopReason> },
    /// The stream ended without the provider's terminal frame. Events
    /// already delivered stay valid partial output; `incomplete_tool_calls`
    /// says whether one or more tool calls were still streaming arguments
    /// (such a call must not be replayed as if it were complete). The host
    /// decides whether to retry, fail over or surface the partial output.
    Interrupted {
        cause: InterruptCause,
        incomplete_tool_calls: bool,
    },
}

impl StreamEvent {
    /// Whether this event terminates the stream (`Finished` or
    /// `Interrupted`). Exactly one such event ends a normalized stream.
    pub fn is_terminal(&self) -> bool {
        matches!(
            self,
            StreamEvent::Finished { .. } | StreamEvent::Interrupted { .. }
        )
    }
}

// ---------------------------------------------------------------------------
// Jobs
// ---------------------------------------------------------------------------

/// Credential-free, resumable handle for an accepted asynchronous job.
/// Carrying it across processes or restarts resubmits nothing.
///
/// A `JobHandle` is a bearer reference to provider-side work: whoever
/// presents it can poll or cancel that job. Adapters verify the handle
/// was minted for their own provider/protocol and that `id` is path-safe
/// before use, but job *ownership* stays a host concern — the host
/// authorizes that the caller presenting a stored handle is entitled to
/// the job it names.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct JobHandle {
    pub provider: ProviderId,
    pub protocol: Protocol,
    /// Provider job identifier.
    pub id: String,
    /// Opaque provider resume token; never contains credentials.
    #[serde(default)]
    pub state: serde_json::Value,
}

impl JobHandle {
    /// Assert this handle was minted by `provider`/`protocol` — the
    /// adapter about to serve it. A handle replayed against a different
    /// adapter (cross-provider, cross-protocol, or a stale catalog
    /// binding) fails closed instead of driving the wrong endpoint.
    pub fn check_binding(&self, provider: &ProviderId, protocol: &Protocol) -> Result<(), Error> {
        if self.provider != *provider {
            return Err(Error::Protocol(format!(
                "job handle bound to provider {}, not {}",
                self.provider, provider
            )));
        }
        if self.protocol != *protocol {
            return Err(Error::Protocol(format!(
                "job handle bound to protocol {:?}, not {protocol:?}",
                self.protocol
            )));
        }
        Ok(())
    }

    /// Assert every `/`-separated segment of `id` is a non-empty path
    /// atom: no `.`/`..` segments and none of `% \ ? # @ :` or
    /// whitespace. The id lands inside request paths, so this keeps a
    /// forged handle inside the provider's own job namespace.
    pub fn check_path_id(&self) -> Result<(), Error> {
        let bad = self.id.split('/').any(|seg| {
            seg.is_empty()
                || seg == "."
                || seg == ".."
                || seg.bytes().any(|b| {
                    matches!(b, b'%' | b'\\' | b'?' | b'#' | b'@' | b':') || b.is_ascii_whitespace()
                })
        });
        if bad || self.id.is_empty() {
            return Err(Error::Protocol(format!(
                "job id is not a safe path ({:?})",
                self.id
            )));
        }
        Ok(())
    }
}

/// Operation payload submitted as an asynchronous job.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum JobOperation {
    Chat(ChatRequest),
    Embed(EmbedRequest),
    Image(ImageRequest),
    Audio(AudioRequest),
    Video(VideoRequest),
    /// Operation-specific payload outside the named set.
    Custom {
        kind: String,
        payload: serde_json::Value,
    },
}

#[derive(Clone, Debug)]
pub struct RemoteFile {
    pub id: String,
    pub purpose: Option<String>,
    /// Downloadable location when the provider exposes one directly.
    pub url: Option<String>,
}

/// Provider-produced job output plus any associated remote resources.
#[derive(Clone, Debug, Default)]
pub struct JobResult {
    /// Operation-specific result payload (native shape).
    pub output: serde_json::Value,
    pub files: Vec<RemoteFile>,
}

/// Lifecycle state of an accepted job. Distinct from transport failure:
/// a failed fetch retries the same job; it never resubmits it.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum JobState {
    Submitted,
    Running,
    Succeeded(JobResult),
    Failed {
        code: Option<String>,
        message: String,
    },
    Cancelled,
}

// ---------------------------------------------------------------------------
// Realtime
// ---------------------------------------------------------------------------

/// Configuration for opening a bidirectional realtime session.
#[derive(Clone, Debug, Default)]
pub struct RealtimeConfig {
    pub model: String,
    /// Session modalities, provider-native naming preserved.
    pub modalities: Vec<String>,
    pub extensions: Extensions,
}

/// One event into an open realtime session.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum RealtimeInput {
    Text(String),
    Audio {
        data: bytes::Bytes,
        media_type: String,
    },
    ToolResult(ToolResult),
    /// Provider-native client event verbatim.
    Native(serde_json::Value),
    Commit,
    Cancel,
}

/// One event emitted by a realtime session.
#[derive(Clone, Debug)]
#[non_exhaustive]
pub enum RealtimeEvent {
    Text(String),
    Audio {
        data: bytes::Bytes,
        media_type: String,
    },
    Transcript {
        text: String,
        final_: bool,
    },
    ToolCall(ToolCall),
    Usage(Usage),
    /// Provider-native server event verbatim.
    Native(serde_json::Value),
    Closed {
        reason: Option<String>,
    },
}

/// An open bidirectional session. Input and output are independent;
/// it is not an SSE response.
#[async_trait::async_trait]
pub trait RealtimeSession: Send {
    async fn send(&mut self, event: RealtimeInput) -> Result<(), Error>;
    /// Events from the server, independent of `send` ordering.
    fn events(&mut self) -> DynStream<'_, RealtimeEvent>;
    /// Graceful close; distinct from remote failure.
    async fn close(self: Box<Self>) -> Result<(), Error>;
}

// ---------------------------------------------------------------------------
// Control
// ---------------------------------------------------------------------------

/// Per-request control: caller cancellation plus tracing identity.
///
/// There are deliberately no deadlines, silence timeouts or attempt
/// limits: a viable request runs to completion; the caller cancels.
#[derive(Clone, Debug)]
pub struct RequestControl {
    pub cancel: tokio_util::sync::CancellationToken,
    pub request_id: Option<String>,
}

impl Default for RequestControl {
    fn default() -> Self {
        Self {
            cancel: tokio_util::sync::CancellationToken::new(),
            request_id: None,
        }
    }
}

// ---------------------------------------------------------------------------
// Errors
// ---------------------------------------------------------------------------

/// One semantic loss detected in a cross-protocol conversion.
#[derive(Clone, Debug)]
pub struct ConversionLoss {
    /// Request/response path where the semantic lives.
    pub path: String,
    /// What could not be represented.
    pub kind: LossKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LossKind {
    /// The target protocol cannot express this semantic at all.
    Unsupported,
    /// Representable only with changed meaning.
    Lossy,
}

/// Conversion report attached to rejected transformations.
#[derive(Clone, Debug)]
pub struct ConversionReport {
    pub source: Protocol,
    pub target: Protocol,
    pub losses: Vec<ConversionLoss>,
}

#[derive(thiserror::Error)]
#[non_exhaustive]
pub enum Error {
    /// Transport-layer failure before/during the byte stream.
    #[error("transport: {0}")]
    Transport(#[from] TransportError),

    /// Provider rejected or failed the request with its own semantics.
    #[error("provider error{status} ({code}): {message}", status = status.map(|s| format!(" {s}")).unwrap_or_default(), code = code.as_deref().unwrap_or("-"))]
    Provider {
        status: Option<u16>,
        code: Option<String>,
        message: String,
        /// Whether an automatic retry could repeat billed work.
        retry: RetrySafety,
        /// Provider-native error payload preserved verbatim.
        raw: Option<serde_json::Value>,
        /// Structured refusal class in the A4AA cross-vendor vocabulary
        /// (`quota_exhausted`, `rate_limited`, `model_overloaded`,
        /// `auth_expired`), when the response identifies one.
        failure_class: Option<FailureClass>,
        /// Delay the provider asked the caller to wait, in milliseconds
        /// (HTTP `Retry-After` or a provider rate-limit reset header).
        retry_after_ms: Option<u64>,
    },

    /// The provider profile does not implement this operation/capability.
    #[error("unsupported: {0}")]
    Unsupported(String),

    /// A cross-protocol conversion could not preserve semantics.
    #[error("conversion {report:?}")]
    Conversion { report: Box<ConversionReport> },

    /// Credential generation or resolution failed.
    #[error("credentials: {0}")]
    Credential(String),

    /// A local request, configuration or callback violated a protocol
    /// contract before dispatch. No provider work could have been accepted.
    #[error("protocol violation: {0}")]
    Protocol(String),

    /// The upstream payload violated the protocol contract after dispatch.
    /// The provider may already have accepted or billed the work.
    #[error("upstream protocol violation: {0}")]
    UpstreamProtocol(String),

    /// Caller cancellation via `RequestControl::cancel`. Cancellation can
    /// race a request that has already reached the provider, so the
    /// upstream outcome is unknown.
    #[error("cancelled")]
    Cancelled,
}

impl Error {
    /// Build a provider error, deriving the structured refusal metadata
    /// from the status, code, message, body and response headers.
    pub(crate) fn provider(
        status: Option<u16>,
        code: Option<String>,
        message: String,
        retry: RetrySafety,
        raw: Option<serde_json::Value>,
        headers: Option<&http::HeaderMap>,
    ) -> Self {
        let (failure_class, retry_after_ms) = crate::refusal::classify_provider_failure(
            status,
            code.as_deref(),
            &message,
            raw.as_ref(),
            headers,
        );
        Error::Provider {
            status,
            code,
            message,
            retry,
            raw,
            failure_class,
            retry_after_ms,
        }
    }

    /// Whether an automatic retry is safe for this failure.
    ///
    /// `Safe` means the provider did not accept or bill the work: connect
    /// refusal, local pre-send validation/conversion, unsupported
    /// operations, credential generation, or an explicit provider
    /// rejection. `Unsafe` means the provider may have accepted or billed
    /// the work, or acceptance cannot be ruled out: cancellation,
    /// upstream payload violations and mid-flight transport failures.
    pub fn retry_safety(&self) -> RetrySafety {
        match self {
            Error::Transport(e) => e.retry_safety(),
            Error::Provider { retry, .. } => *retry,
            Error::Unsupported(_) => RetrySafety::Safe,
            // Local, pre-send failures cannot have billed upstream work.
            Error::Conversion { .. } | Error::Credential(_) | Error::Protocol(_) => {
                RetrySafety::Safe
            }
            // Post-dispatch failures: upstream acceptance cannot be ruled out.
            Error::Cancelled | Error::UpstreamProtocol(_) => RetrySafety::Unsafe,
        }
    }

    /// The structured refusal class a host maps to a recovery policy.
    ///
    /// Only provider rejections carry a class; local, transport and
    /// conversion failures return `None`.
    pub fn failure_class(&self) -> Option<FailureClass> {
        match self {
            Error::Provider { failure_class, .. } => *failure_class,
            _ => None,
        }
    }

    /// The delay the provider asked the caller to wait, in milliseconds.
    ///
    /// Extracted from `Retry-After` (delta seconds or HTTP-date),
    /// provider rate-limit reset headers, or an error-body retry hint.
    pub fn retry_after_ms(&self) -> Option<u64> {
        match self {
            Error::Provider { retry_after_ms, .. } => *retry_after_ms,
            _ => None,
        }
    }

    /// Both refusal fields when the provider supplied either one.
    pub fn refusal(&self) -> Option<RefusalMetadata> {
        match self {
            Error::Provider {
                failure_class,
                retry_after_ms,
                ..
            } if failure_class.is_some() || retry_after_ms.is_some() => Some(RefusalMetadata {
                failure_class: *failure_class,
                retry_after_ms: *retry_after_ms,
            }),
            _ => None,
        }
    }

    /// The unified retry/failover decision for a provider rejection.
    ///
    /// This is the shape a gateway consumes: the A4AA refusal class and the
    /// provider's advertised delay, plus A4MP's replay-safety judgment and a
    /// concrete backoff. `None` means the error is not a provider rejection
    /// (transport, local validation, conversion, credential or cancellation),
    /// so route policy stays with the host.
    ///
    /// The decision is intentionally factual, not a routing command: an
    /// overloaded provider is `retryable` even when replaying the same call
    /// is `unsafe`, leaving a gateway free to fail over to another route
    /// while still knowing billed work may have run.
    pub fn retry_metadata(&self) -> Option<RetryMetadata> {
        match self {
            Error::Provider {
                failure_class,
                retry_after_ms,
                retry,
                ..
            } => Some(RetryMetadata::new(*failure_class, *retry_after_ms, *retry)),
            _ => None,
        }
    }

    /// Normalized cause for an error that ended a stream.
    ///
    /// This is the `Err` counterpart to [`StreamEvent::Interrupted`]: a
    /// host that receives an error mid-stream can classify it in the same
    /// vocabulary as a silent end-of-stream. `None` means the error is a
    /// local, pre-dispatch failure (validation, conversion, credentials or
    /// unsupported operation), so no stream existed to interrupt.
    pub fn interrupt_cause(&self) -> Option<InterruptCause> {
        match self {
            Error::Transport(TransportError::Cancelled) => Some(InterruptCause::Cancelled),
            Error::Transport(_) => Some(InterruptCause::Transport),
            Error::Provider { .. } => Some(InterruptCause::ProviderError),
            Error::UpstreamProtocol(_) => Some(InterruptCause::TruncatedFrame),
            Error::Cancelled => Some(InterruptCause::Cancelled),
            Error::Unsupported(_)
            | Error::Conversion { .. }
            | Error::Credential(_)
            | Error::Protocol(_) => None,
        }
    }
}

/// `Debug` is a diagnostic projection, not a payload dump. The provider
/// `code`, `message` and `raw` are redacted because rejection bodies can
/// echo credentials, prompts or account identifiers; `code` is copied
/// verbatim from the upstream `error.type`/`error.code` field, so it is not
/// trusted to be a bounded enum. `HttpResponse` redacts its body for the
/// same reason. Callers that need the payload match on the `Provider`
/// fields (or use `Display`), which stays explicit.
impl fmt::Debug for Error {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Transport(e) => f.debug_tuple("Transport").field(e).finish(),
            Error::Provider {
                status,
                code,
                retry,
                raw,
                failure_class,
                retry_after_ms,
                ..
            } => f
                .debug_struct("Provider")
                .field("status", status)
                .field("code", &code.as_ref().map(|_| "<redacted>"))
                .field("message", &"<redacted>")
                .field("retry", retry)
                .field("raw", &raw.as_ref().map(|_| "<redacted>"))
                .field("failure_class", failure_class)
                .field("retry_after_ms", retry_after_ms)
                .finish(),
            Error::Unsupported(message) => f.debug_tuple("Unsupported").field(message).finish(),
            Error::Conversion { report } => f
                .debug_struct("Conversion")
                .field("report", report)
                .finish(),
            Error::Credential(message) => f.debug_tuple("Credential").field(message).finish(),
            Error::Protocol(message) => f.debug_tuple("Protocol").field(message).finish(),
            Error::UpstreamProtocol(message) => {
                f.debug_tuple("UpstreamProtocol").field(message).finish()
            }
            Error::Cancelled => f.write_str("Cancelled"),
        }
    }
}

// ---------------------------------------------------------------------------
// Adapter
// ---------------------------------------------------------------------------

/// A bound provider adapter: one `ServiceTarget` plus resolved
/// authentication mechanics. Every model operation family is a first-class
/// method; unimplemented families return `Error::Unsupported` explicitly
/// rather than being emulated through another family.
#[async_trait::async_trait]
pub trait Adapter: Send + Sync {
    fn target(&self) -> &ServiceTarget;

    /// Native capability matrix for this bound target.
    ///
    /// The matrix is a description, not a filter: parameters without a
    /// typed canonical field remain reachable through request
    /// [`Extensions`], and no provider-native capability is removed to
    /// reach a cross-vendor intersection. The default derives the matrix
    /// from the target's protocol family; adapters with narrower or wider
    /// native surfaces override it.
    fn capabilities(&self) -> crate::capabilities::CapabilityMatrix {
        crate::capabilities::CapabilityMatrix::for_target(self.target())
    }

    fn unsupported(&self, op: &'static str) -> Error {
        Error::Unsupported(format!(
            "{} does not implement {op}",
            self.target().provider
        ))
    }

    /// Live model discovery against the bound endpoint. A missing or
    /// failed listing means "unknown", never "no models exist"; an
    /// adapter without a discovery surface reports `Unsupported`.
    async fn models(&self, _ctrl: &RequestControl) -> Result<Vec<ModelInfo>, Error> {
        Err(self.unsupported("models"))
    }

    async fn chat(&self, _req: ChatRequest, _ctrl: &RequestControl) -> Result<Output, Error> {
        Err(self.unsupported("chat"))
    }

    /// The returned stream owns its data; it does not borrow `ctrl`,
    /// so it may outlive the call and move across tasks.
    async fn chat_stream(
        &self,
        _req: ChatRequest,
        _ctrl: &RequestControl,
    ) -> Result<DynStream<'static, StreamEvent>, Error> {
        Err(self.unsupported("chat_stream"))
    }

    async fn embed(
        &self,
        _req: EmbedRequest,
        _ctrl: &RequestControl,
    ) -> Result<EmbedOutput, Error> {
        Err(self.unsupported("embed"))
    }

    async fn rerank(
        &self,
        _req: RerankRequest,
        _ctrl: &RequestControl,
    ) -> Result<RerankOutput, Error> {
        Err(self.unsupported("rerank"))
    }

    async fn classify(
        &self,
        _req: ClassifyRequest,
        _ctrl: &RequestControl,
    ) -> Result<ClassifyOutput, Error> {
        Err(self.unsupported("classify"))
    }

    async fn moderate(
        &self,
        _req: ModerateRequest,
        _ctrl: &RequestControl,
    ) -> Result<ModerateOutput, Error> {
        Err(self.unsupported("moderate"))
    }

    async fn image(
        &self,
        _req: ImageRequest,
        _ctrl: &RequestControl,
    ) -> Result<MediaOutput, Error> {
        Err(self.unsupported("image"))
    }

    async fn audio(
        &self,
        _req: AudioRequest,
        _ctrl: &RequestControl,
    ) -> Result<MediaOutput, Error> {
        Err(self.unsupported("audio"))
    }

    async fn video(
        &self,
        _req: VideoRequest,
        _ctrl: &RequestControl,
    ) -> Result<MediaOutput, Error> {
        Err(self.unsupported("video"))
    }

    /// Submit an asynchronous job; returns a resumable, credential-free handle.
    async fn submit_job(
        &self,
        _op: JobOperation,
        _ctrl: &RequestControl,
    ) -> Result<JobHandle, Error> {
        Err(self.unsupported("submit_job"))
    }

    /// Poll an accepted job. A transport failure retries the same job;
    /// it must never resubmit work.
    async fn job_state(
        &self,
        _handle: &JobHandle,
        _ctrl: &RequestControl,
    ) -> Result<JobState, Error> {
        Err(self.unsupported("job_state"))
    }

    /// Cancel an accepted job.
    async fn cancel_job(&self, _handle: &JobHandle, _ctrl: &RequestControl) -> Result<(), Error> {
        Err(self.unsupported("cancel_job"))
    }

    /// Open a bidirectional realtime session.
    async fn open_realtime(
        &self,
        _config: RealtimeConfig,
        _ctrl: &RequestControl,
    ) -> Result<Box<dyn RealtimeSession>, Error> {
        Err(self.unsupported("open_realtime"))
    }
}
