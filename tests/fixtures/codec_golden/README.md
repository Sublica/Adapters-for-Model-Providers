# Streaming codec golden fixtures

Each `.sse` file is a hand-authored stream from the provider's published
wire contract; the matching `.expected.json` is the canonical
`StreamEvent` sequence the codec must produce, rendered by
`tests/codec_golden.rs`.

| Fixture | Surface | Pins |
| --- | --- | --- |
| `openai_chat_reasoning_cache_usage.*` | OpenAI Chat Completions | `reasoning_content` deltas, `prompt_tokens_details.cached_tokens`, `completion_tokens_details.reasoning_tokens` |
| `anthropic_thinking_cache_usage.*` | Anthropic Messages | thinking/signature deltas, `cache_creation_input_tokens`, `cache_read_input_tokens` on start and delta events |
| `gemini_thought_cache_usage.*` | Gemini generateContent | `thought` deltas, `thoughtSignature`, `cachedContentTokenCount`, `thoughtsTokenCount` |
| `deepseek_reasoning_cache_usage.*` | DeepSeek via the OpenAI-compatible adapter | `reasoning_content`, `prompt_cache_hit_tokens`, `prompt_cache_miss_tokens` |
| `anthropic_cache_breakpoints.*` | Anthropic Messages request decode | preserved thinking-block `cache_control`; reported losses for breakpoints with no canonical slot |

Fixtures are not recordings. If a provider changes its wire shape, update
the `.sse` input and the `.expected.json` contract together so the change
is reviewable.
