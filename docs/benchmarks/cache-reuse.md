# Alternating conversations and cache reuse

The [prompt cache guide](../guides/prompt-cache.md) describes the current settings. These measurements compare prompt-only cache implementations.

## Alternating conversations

On an M1 Pro with four CPU threads, we compared the [previous single entry](https://github.com/gregbuehler/switchyard/tree/34a1dca) with the multi-entry cache. Both used the [same Qwen3-0.6B GGUF](methodology.md#reference-artifacts), packed weights, Q8 activations, FP32 KV and a 256-token cache. The comparison isolates the cache change on top of that revision.

| Request keys | Previous reused tokens | New reused tokens | Previous median ms | New median ms |
| --- | ---: | ---: | ---: | ---: |
| Both omitted | 67 | 77 | 43.45 | 7.15 |
| Separate keys | 0 | 77 | 167.89 | 8.02 |

Warm both local services once with `Reply with OK.`. Send successive non-streaming Chat Completions requests with a single user message containing 64 repetitions of ` once` followed by ` blue` or ` green`, alternating at each step. Include each leading space. Use temperature zero, a one-token generation limit and `cache_prompt` true. Test first with omitted keys, then use the suffix as the key. For each configuration discard four warm-up requests and time ten requests per server through JSON parsing. Alternate which server goes first. All measured pairs returned matching text.

These timings measure repeated prompts with a minimal answer. They do not predict the cost of processing new text or generating long answers. See [fresh prompt and decode measurements](archive/prefill.md) for those costs.
