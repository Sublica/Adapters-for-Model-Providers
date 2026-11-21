//! Declarative native-capability matrices and extensible metadata slots.
//!
//! A matrix describes what a bound target *can* carry on its native wire;
//! it is not a feature allowlist and it never narrows a provider to a
//! cross-vendor intersection. Parameters without a typed canonical field
//! travel through request `extensions`, and every provider-native field a
//! matrix does not name remains reachable through the same open map.
//!
//! Routing belongs to the host: the matrix reports facts (which parameters,
//! modalities, thinking, cache and tool-call shapes exist) and the gateway
//! alone decides whether to stay on a model or fail over.

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use crate::api::{Extensions, OperationKind, Protocol, ServiceTarget};

/// Well-known extension key for a provider/model latency label. The value
/// is free-form provider vocabulary (`"low"`, `"standard"`, `"p99-800ms"`,
/// …); the SDK never interprets or filters it.
pub const LATENCY_LABEL: &str = "latencyLabel";

/// Well-known extension key for a provider/model cost label. As with
/// [`LATENCY_LABEL`], the value is provider or host vocabulary, preserved
/// verbatim.
pub const COST_LABEL: &str = "costLabel";

/// How a native parameter is represented by the SDK.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum ParameterSurface {
    /// The canonical request has a typed field for it.
    Typed,
    /// The value must travel through request `extensions` (nested or
    /// otherwise provider-specific shape).
    Extension,
}

/// Input/output modality. Open-ended: a provider-native modality is kept
/// verbatim instead of being flattened into `Other` by the SDK.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub enum Modality {
    Text,
    Image,
    Audio,
    Video,
    File,
    /// Provider-native modality name, preserved verbatim.
    Other(String),
}

/// Tool-call wire shape. The canonical `ToolCall`/`ToolResult` types keep
/// the same semantics; this names the shape a target actually speaks.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
#[non_exhaustive]
pub enum ToolCallFormat {
    OpenAiFunctionCall,
    OpenAiResponsesFunctionCall,
    AnthropicToolUse,
    GeminiFunctionCall,
    BedrockToolUse,
    CohereToolCalls,
    OllamaToolCalls,
    /// Provider-native tool-call shape, preserved verbatim.
    Native(String),
}

/// Thinking/reasoning support on one target.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ThinkingCapability {
    /// Reasoning/thinking text streams as deltas, not only in the final body.
    pub streaming_deltas: bool,
    /// Opaque provider state (signature, encrypted reasoning, thought
    /// signature) survives a decode/replay round trip.
    pub opaque_state: bool,
    /// Native control parameter for the thinking budget/effort, by wire
    /// name (for example `reasoning_effort`, `thinking` or
    /// `generationConfig.thinkingConfig`).
    pub control_parameter: Option<String>,
}

/// Prompt-cache support on one target.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CacheCapability {
    /// Explicit request-side cache breakpoints are accepted.
    pub request_breakpoints: bool,
    /// Cache-hit/miss accounting is reported in usage.
    pub usage_reporting: bool,
    /// A cache lifetime/TTL can be requested.
    pub ttl_control: bool,
}

/// Tool-call support on one target.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct ToolCallCapability {
    pub format: ToolCallFormat,
    /// Tool arguments arrive incrementally (`ToolCallDelta`) rather than as
    /// one complete value.
    pub streaming_arguments: bool,
    /// Several tool calls may be emitted for one request.
    pub parallel: bool,
    /// The target supports a strict JSON-schema mode for tool arguments.
    pub strict_schema: bool,
}

/// One target's native capability matrix.
///
/// The matrix is data: gateways can serialize it, cache it and merge route
/// facts. `extensions` is the open slot set; [`LATENCY_LABEL`] and
/// [`COST_LABEL`] are simply the two names this crate gives well-known
/// entries, and any other provider/model label may be stored alongside
/// them without a schema change.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct CapabilityMatrix {
    /// Native protocol family this matrix describes.
    pub protocol: Protocol,
    /// Operation families the adapter implements natively through their
    /// synchronous methods. A family absent here has no synchronous
    /// entry point; a family that runs only as an asynchronous job is
    /// in [`Self::job_operations`] instead. Listing a family in neither
    /// returns [`crate::Error::Unsupported`] rather than emulating it
    /// through chat.
    pub operations: Vec<OperationKind>,
    /// Operation families the adapter accepts through `submit_job`,
    /// `job_state` and `cancel_job`. A family may appear here alone
    /// (Gemini video is job-only) or beside `operations` (OpenAI chat
    /// and embed also run as batch jobs) — the two lists name distinct
    /// entry points, so a gateway can pick the runnable one instead of
    /// calling a synchronous method that reports `Unsupported`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub job_operations: Vec<OperationKind>,
    /// Native wire parameters accepted by the target, keyed by wire name.
    /// Nested provider parameters use dotted paths
    /// (`generationConfig.topK`).
    pub parameters: BTreeMap<String, ParameterSurface>,
    pub input_modalities: BTreeSet<Modality>,
    pub output_modalities: BTreeSet<Modality>,
    /// Input modality sets that differ by operation family (a text-only
    /// chat lane beside an image-capable embed lane). An operation
    /// absent here accepts `input_modalities`.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub operation_input_modalities: BTreeMap<OperationKind, BTreeSet<Modality>>,
    pub thinking: ThinkingCapability,
    pub cache: CacheCapability,
    pub tool_calls: ToolCallCapability,
    /// Open provider/model metadata slots, including latency and cost
    /// labels. Values are preserved verbatim; unknown keys are never
    /// dropped.
    pub extensions: Extensions,
}

impl CapabilityMatrix {
    /// Matrix for a bound target, derived from its native protocol family.
    pub fn for_target(target: &ServiceTarget) -> Self {
        Self::for_protocol(&target.protocol)
    }

    /// Matrix for a protocol family, independent of a concrete endpoint.
    pub fn for_protocol(protocol: &Protocol) -> Self {
        match protocol {
            Protocol::OpenAiChatCompletions => openai_chat(),
            Protocol::OpenAiResponses => openai_responses(),
            Protocol::AnthropicMessages => anthropic_messages(),
            Protocol::GeminiGenerateContent => gemini_generate(),
            Protocol::BedrockConverse => bedrock_converse(),
            Protocol::Other(name) if name.eq_ignore_ascii_case("cohere") => cohere(),
            Protocol::Other(name) if name.eq_ignore_ascii_case("ollama") => ollama(),
            other => generic(other),
        }
    }

    /// How `name` is accepted, if it is a declared native parameter.
    pub fn parameter(&self, name: &str) -> Option<ParameterSurface> {
        self.parameters.get(name).copied()
    }

    /// Whether `name` is a declared native parameter (typed or extension).
    pub fn accepts_parameter(&self, name: &str) -> bool {
        self.parameters.contains_key(name)
    }

    /// Whether the adapter implements this operation family through
    /// its synchronous method.
    pub fn supports_operation(&self, operation: OperationKind) -> bool {
        self.operations.contains(&operation)
    }

    /// Whether the adapter accepts this operation family through the
    /// asynchronous job surface (`submit_job`/`job_state`/`cancel_job`).
    pub fn supports_job_operation(&self, operation: OperationKind) -> bool {
        self.job_operations.contains(&operation)
    }

    /// The input modalities `operation` accepts: its own declared set
    /// when it differs from the adapter-wide default, else
    /// `input_modalities`.
    pub fn input_modalities_for(&self, operation: OperationKind) -> &BTreeSet<Modality> {
        self.operation_input_modalities
            .get(&operation)
            .unwrap_or(&self.input_modalities)
    }

    /// Look up an extension slot by key.
    pub fn extension(&self, key: &str) -> Option<&Value> {
        self.extensions.get(key)
    }

    /// Insert or replace an extension slot.
    pub fn set_extension(&mut self, key: impl Into<String>, value: impl Into<Value>) -> &mut Self {
        self.extensions.insert(key.into(), value.into());
        self
    }

    /// Builder form of [`Self::set_extension`].
    pub fn with_extension(mut self, key: impl Into<String>, value: impl Into<Value>) -> Self {
        self.set_extension(key, value);
        self
    }

    /// Read a string-valued extension slot (the shape latency/cost labels
    /// use).
    pub fn label(&self, key: &str) -> Option<&str> {
        self.extensions.get(key).and_then(Value::as_str)
    }

    /// Provider/model latency label, when the target or host supplied one.
    pub fn latency_label(&self) -> Option<&str> {
        self.label(LATENCY_LABEL)
    }

    /// Provider/model cost label, when the target or host supplied one.
    pub fn cost_label(&self) -> Option<&str> {
        self.label(COST_LABEL)
    }

    /// Set a string-valued extension slot.
    pub fn set_label(&mut self, key: &str, value: impl Into<String>) -> &mut Self {
        self.set_extension(key, Value::String(value.into()))
    }

    /// Builder form of [`Self::set_label`].
    pub fn with_label(mut self, key: &str, value: impl Into<String>) -> Self {
        self.set_label(key, value);
        self
    }
}

fn empty(protocol: &Protocol) -> CapabilityMatrix {
    CapabilityMatrix {
        protocol: protocol.clone(),
        operations: Vec::new(),
        job_operations: Vec::new(),
        parameters: BTreeMap::new(),
        input_modalities: BTreeSet::new(),
        output_modalities: BTreeSet::new(),
        operation_input_modalities: BTreeMap::new(),
        thinking: ThinkingCapability::default(),
        cache: CacheCapability::default(),
        tool_calls: ToolCallCapability {
            format: ToolCallFormat::Native(String::new()),
            streaming_arguments: false,
            parallel: false,
            strict_schema: false,
        },
        extensions: Map::new(),
    }
}

fn params(matrix: &mut CapabilityMatrix, names: &[&str], surface: ParameterSurface) {
    for name in names {
        matrix.parameters.insert((*name).to_owned(), surface);
    }
}

fn modalities(matrix: &mut CapabilityMatrix, input: &[Modality], output: &[Modality]) {
    matrix.input_modalities.extend(input.iter().cloned());
    matrix.output_modalities.extend(output.iter().cloned());
}

fn openai_chat() -> CapabilityMatrix {
    let mut m = empty(&Protocol::OpenAiChatCompletions);
    m.operations = vec![
        OperationKind::Chat,
        OperationKind::Embed,
        OperationKind::Moderate,
        OperationKind::Image,
        OperationKind::Audio,
        OperationKind::Realtime,
    ];
    // The batch surface runs chat and embed through `submit_job` —
    // the asynchronous entry point, listed separately so a gateway
    // does not look for a synchronous `batch` method that does not
    // exist.
    m.job_operations = vec![OperationKind::Chat, OperationKind::Embed];
    params(
        &mut m,
        &[
            "model",
            "messages",
            "tools",
            "tool_choice",
            "parallel_tool_calls",
            "temperature",
            "top_p",
            "max_completion_tokens",
            "stop",
        ],
        ParameterSurface::Typed,
    );
    params(
        &mut m,
        &[
            // Compatibility spellings and provider-native controls ride the
            // open extension map; the SDK neither renames nor filters them.
            "max_tokens",
            "stream",
            "stream_options",
            "reasoning_effort",
            "reasoning",
            "reasoning_content",
            "response_format",
            "seed",
            "logprobs",
            "top_logprobs",
            "presence_penalty",
            "frequency_penalty",
            "n",
            "user",
            "service_tier",
            "logit_bias",
            "prediction",
            "modalities",
            "audio",
            "metadata",
            "store",
            "web_search_options",
            "verbosity",
        ],
        ParameterSurface::Extension,
    );
    modalities(
        &mut m,
        &[
            Modality::Text,
            Modality::Image,
            Modality::Audio,
            Modality::File,
        ],
        // The chat decoders discard `message.audio`/`delta.audio`; audio
        // output stays unadvertised until both result paths carry it.
        &[Modality::Text],
    );
    // `/embeddings` accepts text only — the encoder rejects
    // `EmbedInput::Media`; the adapter-wide set is the chat shape.
    m.operation_input_modalities
        .insert(OperationKind::Embed, [Modality::Text].into());
    m.thinking = ThinkingCapability {
        streaming_deltas: true,
        opaque_state: true,
        control_parameter: Some("reasoning_effort".into()),
    };
    m.cache = CacheCapability {
        request_breakpoints: false,
        usage_reporting: true,
        ttl_control: false,
    };
    m.tool_calls = ToolCallCapability {
        format: ToolCallFormat::OpenAiFunctionCall,
        streaming_arguments: true,
        parallel: true,
        strict_schema: true,
    };
    m
}

fn openai_responses() -> CapabilityMatrix {
    let mut m = empty(&Protocol::OpenAiResponses);
    m.operations = vec![
        OperationKind::Chat,
        OperationKind::Embed,
        OperationKind::Moderate,
        OperationKind::Image,
        OperationKind::Audio,
        OperationKind::Realtime,
    ];
    // The batch surface runs chat and embed through `submit_job` —
    // the asynchronous entry point, listed separately so a gateway
    // does not look for a synchronous `batch` method that does not
    // exist.
    m.job_operations = vec![OperationKind::Chat, OperationKind::Embed];
    params(
        &mut m,
        &[
            "model",
            "input",
            "instructions",
            "tools",
            "tool_choice",
            "parallel_tool_calls",
            "temperature",
            "top_p",
            "max_output_tokens",
        ],
        ParameterSurface::Typed,
    );
    params(
        &mut m,
        &[
            "include",
            "reasoning",
            "store",
            "text",
            "truncation",
            "stream",
            "seed",
            "metadata",
            "previous_response_id",
            "background",
            "prompt_cache_key",
            "safety_identifier",
            "service_tier",
            "top_logprobs",
        ],
        ParameterSurface::Extension,
    );
    modalities(
        &mut m,
        &[
            Modality::Text,
            Modality::Image,
            Modality::Audio,
            Modality::File,
        ],
        // `output_audio` content is not decoded; audio output stays
        // unadvertised until the result paths carry it.
        &[Modality::Text],
    );
    // `/embeddings` accepts text only — the encoder rejects
    // `EmbedInput::Media`; the adapter-wide set is the chat shape.
    m.operation_input_modalities
        .insert(OperationKind::Embed, [Modality::Text].into());
    m.thinking = ThinkingCapability {
        streaming_deltas: true,
        opaque_state: true,
        control_parameter: Some("reasoning".into()),
    };
    m.cache = CacheCapability {
        request_breakpoints: false,
        usage_reporting: true,
        ttl_control: false,
    };
    m.tool_calls = ToolCallCapability {
        format: ToolCallFormat::OpenAiResponsesFunctionCall,
        streaming_arguments: true,
        parallel: true,
        strict_schema: true,
    };
    m
}

fn anthropic_messages() -> CapabilityMatrix {
    let mut m = empty(&Protocol::AnthropicMessages);
    m.operations = vec![OperationKind::Chat];
    params(
        &mut m,
        &[
            "model",
            "messages",
            "system",
            "max_tokens",
            "temperature",
            "top_p",
            "stop_sequences",
            "tools",
            "tool_choice",
            "stream",
        ],
        ParameterSurface::Typed,
    );
    params(
        &mut m,
        &[
            "top_k",
            "thinking",
            "metadata",
            "cache_control",
            "mcp_servers",
            "service_tier",
            "container",
            "betas",
        ],
        ParameterSurface::Extension,
    );
    modalities(
        &mut m,
        &[Modality::Text, Modality::Image, Modality::File],
        &[Modality::Text],
    );
    m.thinking = ThinkingCapability {
        streaming_deltas: true,
        opaque_state: true,
        control_parameter: Some("thinking".into()),
    };
    m.cache = CacheCapability {
        request_breakpoints: true,
        usage_reporting: true,
        ttl_control: true,
    };
    m.tool_calls = ToolCallCapability {
        format: ToolCallFormat::AnthropicToolUse,
        streaming_arguments: true,
        parallel: true,
        strict_schema: true,
    };
    m
}

fn gemini_generate() -> CapabilityMatrix {
    let mut m = empty(&Protocol::GeminiGenerateContent);
    // Veo video runs as a long-running job (`predictLongRunning` via
    // `submit_job`/`job_state`); the synchronous `video` method is
    // Unsupported, so the family is advertised on the job surface
    // alone. No batch surface exists on this adapter.
    m.operations = vec![OperationKind::Chat, OperationKind::Image];
    m.job_operations = vec![OperationKind::Video];
    params(
        &mut m,
        &[
            "contents",
            "systemInstruction",
            "tools",
            "toolConfig",
            "generationConfig.temperature",
            "generationConfig.topP",
            "generationConfig.maxOutputTokens",
            "generationConfig.stopSequences",
        ],
        ParameterSurface::Typed,
    );
    params(
        &mut m,
        &[
            "generationConfig",
            "generationConfig.topK",
            "generationConfig.candidateCount",
            "generationConfig.seed",
            "generationConfig.responseMimeType",
            "generationConfig.responseSchema",
            "generationConfig.thinkingConfig",
            "generationConfig.presencePenalty",
            "generationConfig.frequencyPenalty",
            "generationConfig.mediaResolution",
            "safetySettings",
            "cachedContent",
            "labels",
            "toolConfig.functionCallingConfig",
        ],
        ParameterSurface::Extension,
    );
    modalities(
        &mut m,
        &[
            Modality::Text,
            Modality::Image,
            Modality::Audio,
            Modality::Video,
            Modality::File,
        ],
        &[Modality::Text, Modality::Image],
    );
    m.thinking = ThinkingCapability {
        streaming_deltas: true,
        opaque_state: true,
        control_parameter: Some("generationConfig.thinkingConfig".into()),
    };
    m.cache = CacheCapability {
        request_breakpoints: false,
        usage_reporting: true,
        ttl_control: false,
    };
    m.tool_calls = ToolCallCapability {
        format: ToolCallFormat::GeminiFunctionCall,
        // generateContent emits each functionCall complete.
        streaming_arguments: false,
        parallel: true,
        strict_schema: false,
    };
    m
}

fn bedrock_converse() -> CapabilityMatrix {
    let mut m = empty(&Protocol::BedrockConverse);
    m.operations = vec![OperationKind::Chat];
    params(
        &mut m,
        &[
            "messages",
            "system",
            "inferenceConfig.maxTokens",
            "inferenceConfig.temperature",
            "inferenceConfig.topP",
            "inferenceConfig.stopSequences",
            "toolConfig",
        ],
        ParameterSurface::Typed,
    );
    params(
        &mut m,
        &[
            "inferenceConfig",
            "inferenceConfig.topK",
            "additionalModelRequestFields",
            "guardrailConfig",
            "performanceConfig",
            "serviceTier",
            "promptVariables",
            "requestMetadata",
        ],
        ParameterSurface::Extension,
    );
    modalities(
        &mut m,
        &[
            Modality::Text,
            Modality::Image,
            Modality::Video,
            Modality::File,
        ],
        &[Modality::Text],
    );
    m.thinking = ThinkingCapability {
        streaming_deltas: true,
        opaque_state: true,
        control_parameter: None,
    };
    m.cache = CacheCapability {
        request_breakpoints: false,
        usage_reporting: true,
        ttl_control: false,
    };
    m.tool_calls = ToolCallCapability {
        format: ToolCallFormat::BedrockToolUse,
        streaming_arguments: true,
        parallel: true,
        strict_schema: false,
    };
    m
}

fn cohere() -> CapabilityMatrix {
    let mut m = empty(&Protocol::Other("cohere".into()));
    m.operations = vec![
        OperationKind::Chat,
        OperationKind::Embed,
        OperationKind::Rerank,
        OperationKind::Classify,
    ];
    params(
        &mut m,
        &[
            "model",
            "messages",
            "tools",
            "tool_choice",
            "temperature",
            "p",
            "max_tokens",
            "stop_sequences",
            "stream",
        ],
        ParameterSurface::Typed,
    );
    params(
        &mut m,
        &[
            "seed",
            "response_format",
            "documents",
            "citation_options",
            "safety_mode",
            "strict_tools",
            "thinking",
            // The canonical request has no top-k field: `k` reaches the
            // encoder only through extensions.
            "k",
        ],
        ParameterSurface::Extension,
    );
    // The Cohere chat encoder rejects media input, but the embed lane
    // encodes images to /v2/embed: advertise the wider input set per
    // operation rather than adapter-wide.
    modalities(&mut m, &[Modality::Text], &[Modality::Text]);
    m.operation_input_modalities.insert(
        OperationKind::Embed,
        [Modality::Text, Modality::Image].into(),
    );
    m.thinking = ThinkingCapability {
        streaming_deltas: false,
        opaque_state: false,
        control_parameter: None,
    };
    m.cache = CacheCapability {
        request_breakpoints: false,
        usage_reporting: true,
        ttl_control: false,
    };
    m.tool_calls = ToolCallCapability {
        format: ToolCallFormat::CohereToolCalls,
        streaming_arguments: true,
        parallel: true,
        strict_schema: true,
    };
    m
}

fn ollama() -> CapabilityMatrix {
    let mut m = empty(&Protocol::Other("ollama".into()));
    m.operations = vec![OperationKind::Chat, OperationKind::Embed];
    params(
        &mut m,
        &[
            "model",
            "messages",
            "tools",
            "options.temperature",
            "options.top_p",
            "options.num_predict",
            "options.stop",
            "stream",
        ],
        ParameterSurface::Typed,
    );
    params(
        &mut m,
        &[
            "think",
            "keep_alive",
            "format",
            "raw",
            "options",
            "options.top_k",
            "options.seed",
            "options.num_ctx",
            "options.repeat_penalty",
            "options.presence_penalty",
            "options.frequency_penalty",
            "options.mirostat",
            "options.mirostat_eta",
            "options.mirostat_tau",
            "options.typical_p",
            "options.min_p",
        ],
        ParameterSurface::Extension,
    );
    modalities(
        &mut m,
        &[Modality::Text, Modality::Image],
        &[Modality::Text],
    );
    // `/api/embed` accepts text only — the encoder rejects
    // `EmbedInput::Media`; the adapter-wide set is the chat shape.
    m.operation_input_modalities
        .insert(OperationKind::Embed, [Modality::Text].into());
    m.thinking = ThinkingCapability {
        streaming_deltas: true,
        opaque_state: false,
        control_parameter: Some("think".into()),
    };
    m.cache = CacheCapability {
        request_breakpoints: false,
        usage_reporting: true,
        ttl_control: false,
    };
    m.tool_calls = ToolCallCapability {
        format: ToolCallFormat::OllamaToolCalls,
        // /api/chat emits a complete tool_calls array per line.
        streaming_arguments: false,
        parallel: true,
        strict_schema: false,
    };
    m
}

fn generic(protocol: &Protocol) -> CapabilityMatrix {
    let mut m = empty(protocol);
    m.operations = vec![OperationKind::Chat];
    modalities(&mut m, &[Modality::Text], &[Modality::Text]);
    m.tool_calls = ToolCallCapability {
        format: ToolCallFormat::Native(generic_name(&m.protocol)),
        streaming_arguments: false,
        parallel: false,
        strict_schema: false,
    };
    m
}

fn generic_name(protocol: &Protocol) -> String {
    match protocol {
        Protocol::Other(name) => name.clone(),
        other => format!("{other:?}"),
    }
}
