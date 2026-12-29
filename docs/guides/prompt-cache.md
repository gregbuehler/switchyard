# Reusing prompt prefixes

A chat client keeps sending the full message history. The service renders and tokenizes the request, finds the longest matching token prefix in RAM and evaluates the remaining positions. The context check still covers the entire prompt and requested output. A cache hit saves prompt computation. Each request samples its own answer.

## Operating the cache

- Start a trusted host with `switchyard serve Qwen3-0.6B-Q8_0 --prompt-cache 1024 --monitor`. Server caching defaults to off. Interactive local chat has a [small automatic cache](cli.md#prompt-caching). Use `--prompt-cache 0` to disable it.
- The token limit applies across all retained prompts. Alternatively, use `--prompt-cache-mib N` to choose a KV budget in MiB. Switchyard rounds down to whole positions. Set `--prompt-cache-entries N` with either budget to limit the cache to 1 through 1,024 prompts. The entry limit defaults to 16. Both can trigger least-recently-used eviction. If one prompt is larger than the entire token budget, the cache keeps its beginning. A budget larger than one context can serve multiple conversations.
- The optional string `prompt_cache_key` scopes reuse. For example, two conversations that share a system prompt and use the same key can reuse that prompt. Requests without a key share one namespace. Different explicit keys never reuse one another's data. Use `"cache_prompt": false` to bypass read and write for a request.
- Keys and hit counters can reveal that a prefix was used. Caller-supplied keys provide no authentication or access control. Use separate hosts for mutually untrusted clients.
- See `usage.prompt_tokens_details.cached_tokens` on the [HTTP endpoint](http-api.md#prompt-caching). The count covers reused positions. A short request ending inside a longer cached prompt replays its final token unless the cache already has the exact activation. Total prompt usage includes both evaluated and reused tokens.

## Storage and correctness

The [lookup](../../src/Switchyard/Runtime/PromptCache.cs) compares token IDs within the same cache key. Even if every input token matches, the session needs the activation at the end of **this** prompt to generate its first answer token.

```mermaid
flowchart TD
    accTitle: How much of a prompt can Switchyard reuse?
    accDescr: A miss evaluates the whole prompt. A partial match evaluates the new suffix. A complete match can skip evaluation if the final activation is available. Otherwise Switchyard replays the last token.
    lookup{"Matching prefix?"}
    lookup -->|None| full["Evaluate full prompt"]
    lookup -->|Some tokens| suffix["Evaluate new suffix"]
    lookup -->|All tokens| saved{"Final activation saved?"}
    saved -->|Yes| restore["Restore activation"]
    saved -->|No| replay["Replay last token"]
```

For example, cache a 100-token prompt and then ask for its first 80 tokens under the same key. If the cache only has the 100-token entry, the second request reuses 79 positions and evaluates token 80. An exact repeat of the original prompt can reuse all 100 positions.

The [cache](../../src/Switchyard/Runtime/PromptCache.cs) belongs to a single loaded model. Each immutable page holds consecutive token IDs and their keys and values for all active layers. Pages hold up to 512 positions, reduced when necessary to target at most 128 MiB of KV per page with a minimum of one position. At lookup, a request takes a snapshot of page references and the exact range it can read. It never writes to the shared prefix. Branches can end inside a page.

[Session history](../../src/Switchyard/Runtime/KvHistory.cs) allocates private KV for the remaining prompt and at most the output limit minus one. The final sampled token needs no KV slot. For a complete 1,024-token hit on Qwen3-0.6B with eight requested tokens and FP32 KV, the session shares 224 MiB and reserves 1.53 MiB of its own. With one requested token it needs no private KV. Use `bench --prompt-cache N --profile` to see both figures.

New positions are copied into immutable pages when admitted to the cache. If eviction leaves an unused tail, the cache compacts that page before publication. Active sessions retain their original pages across eviction, compaction or a cache clear. The retained-cache budget excludes those old pages once evicted, so physical memory can fall later when the sessions release them.

A completed prompt also retains its final normalized activation. This lets a repeat compute fresh logits with no additional prompt passes. The default cache retains prompt positions only. Stop buffers and sampling state stay private to a request. A cancellation during prefill leaves existing entries and their recency intact. After a successful prefill the prompt can remain cached even if the client cancels decoding.

For example, two 77-token prompts with a common 67-token prefix occupy 87 unique positions in the same namespace. Separate keys require 154 positions. FP32 KV uses 224 KiB per position on Qwen3-0.6B. FP16 uses 112 KiB. The 87 shared positions therefore take about 19 MiB of FP32 KV or 9.5 MiB of FP16 KV.

KV accounting covers the retained arrays of keys and values. Budget separately for live sessions, token IDs, entry metadata and final activations. A replacement may temporarily require memory for both old and new data. Use `switchyard status --json` with monitoring enabled to see the `promptCache` counters. The cumulative hit and miss counters count successfully prefilled cache-enabled requests, with a hit defined as at least one reused token. Stored tokens count newly admitted positions and exclude shared positions. Evictions count displaced entries. Clearing a local cache resets its counters.

## Completed answers

For direct-only Qwen3-Coder chat, `--prompt-cache auto --cache-continuations` also retains completed assistant turns. Auto selects up to one context of KV positions, bounded by 1/64 of the memory limit reported by .NET and 512 MiB. This ceiling is per cache and ignores other allocations. Use `--prompt-cache-mib N` for a known budget. Entry limits, namespaces and eviction still apply.

Only a natural end token publishes the new snapshot. It includes generated positions that have run through the model, excluding the end token itself. Responses that exceed the cache capacity, truncate, use custom stops, enable tools or use hybrid thinking templates retain only the original prompt. Hybrid templates change the assistant prefix when rendering history. The next request always re-tokenizes the full conversation and only reuses identical IDs. A different token boundary can reduce the hit length.

This opt-in retains model output in process memory. Use it only on trusted hosts and scope conversations with `prompt_cache_key`. `cache_prompt: false` bypasses both reads and writes. The cumulative `continuationTokens` counter counts newly admitted generated positions. Publishing a continuation does not add another prompt hit or miss.

## Measurements

See [shared host pages and alternating conversations](../benchmarks/cache-reuse.md) for the test setups, results and limitations.
