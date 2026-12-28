# Alternating conversations and cache reuse

The [prompt cache guide](../guides/prompt-cache.md) describes the current settings. These measurements compare prompt-only cache implementations.

## Shared host pages

For an exact 1,024-token hit on [Qwen3-0.6B Q8_0](methodology.md#reference-artifacts), [the earlier implementation](https://github.com/gregbuehler/switchyard/tree/b234b04) copied 224 MiB of FP32 KV into each session. [Reading the cached pages directly](../guides/prompt-cache.md#storage-and-correctness) leaves only 1.53 MiB of private KV capacity for an eight-token answer. Both versions restore the final prompt activation and compute fresh logits.

| Host | First token before | First token shared | Total before | Total shared |
| --- | ---: | ---: | ---: | ---: |
| Ryzen 7 5800X3D + RTX 3080, Windows | 52.0 ms | 3.3 ms | 105.5 ms | 56.3 ms |
| M1 Pro CPU, macOS | 33.3 ms | 5.2 ms | 132.8 ms | 87.2 ms |

These are medians of 14 warm requests per build on each host. Each process ran one cold warm-up and seven timed requests. Windows ran the old, new, new and old builds in order. macOS reversed that order. Timing starts before tokenization and includes allocation and sampling. It excludes loading and the first cache insertion.

The Windows run used FP32 activations and device KV. Decode was similar at 130.3 and 131.9 tokens/s. Both versions uploaded 253.67 MiB per process including warm-up because the baseline already reused the device copy. The Mac used Q8 activations and profiling. Its decode rates varied with load. Compare builds within each host. This repeated input measures cache hits, and gives limited evidence about fresh prompts or sustained generation.

### Reproduce the comparison

Run the same command with each build. In PowerShell, use `$prompt = ' once' * 1024` to create the prompt.

```powershell
switchyard bench Qwen3-0.6B-Q8_0 "$prompt" --threads 4 --cuda-mib 1200 --cuda-kv 1200 --prompt-cache 1100 --max-tokens 8 --runs 7
```

For the Mac CPU run, use a shell with Python 3.

```sh
prompt=$(python3 -c "print(' once' * 1024)")
switchyard bench Qwen3-0.6B-Q8_0 "$prompt" --threads 4 --activations q8 \
  --prompt-cache 1100 --max-tokens 8 --runs 7 --profile
```

Check for 1,024 cached and zero evaluated positions. Add `--profile` to the Windows command for a separate token check. On both hosts the measured token IDs matched each build's own warm-up in the profiled runs. On Windows CPU, Qwen3-Coder 30B Q4_K_M also reproduced its eight warm-up tokens three times with a 256-token prefix, eight threads and Q8 activations. The Coder run shared 48 MiB and reserved 1.31 MiB privately.

[Offline tests](../../tests/Switchyard.Tests/KvHistoryTests.cs) compare contiguous and paged attention with FP32, FP16 and Q8 history, exercise partial page reads and keep sessions alive during eviction. [CUDA tests](../../tests/Switchyard.Tests/CudaTests.cs) alternate branches across the device window and check host fallback.

## Alternating conversations

On an M1 Pro with four CPU threads, we compared the [previous single entry](https://github.com/gregbuehler/switchyard/tree/34a1dca) with the multi-entry cache. Both used the [same Qwen3-0.6B GGUF](methodology.md#reference-artifacts), packed weights, Q8 activations, FP32 KV and a 256-token cache. The comparison isolates the cache change on top of that revision.

| Request keys | Previous reused tokens | New reused tokens | Previous median ms | New median ms |
| --- | ---: | ---: | ---: | ---: |
| Both omitted | 67 | 77 | 43.45 | 7.15 |
| Separate keys | 0 | 77 | 167.89 | 8.02 |

Warm both local services once with `Reply with OK.`. Send successive non-streaming Chat Completions requests with a single user message containing 64 repetitions of ` once` followed by ` blue` or ` green`, alternating at each step. Include each leading space. Use temperature zero, a one-token generation limit and `cache_prompt` true. Test first with omitted keys, then use the suffix as the key. For each configuration discard four warm-up requests and time ten requests per server through JSON parsing. Alternate which server goes first. All measured pairs returned matching text.

These timings measure repeated prompts with a minimal answer. They do not predict the cost of processing new text or generating long answers. See [fresh prompt and decode measurements](archive/prefill.md) for those costs.
