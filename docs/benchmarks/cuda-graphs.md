# CUDA graphs for sustained decode

The [graph implementation](../../src/Switchyard/Cuda/CudaGraphs.cs) replays a layer's attention work with a fresh position and rotation each step. Small graph outputs can return through mapped host memory. On mixed layers with dynamic row scheduling, CPU workers can start multiplying expert weights while the caller submits work to CUDA. On short contexts, AVX2 workers with Q8 activations can warm up to two predicted host experts while CUDA runs attention. The real router still selects all experts after attention.

These tests compare the previous implementation of `--cuda-graphs` with that combination. The previous version already captured expert groups and standalone projections. Both builds used .NET 10 Release on Windows x64 with a Ryzen 7 5800X3D, RTX 3080, eight threads, Q8 activations, FP32 KV and a 7,168 MiB combined CUDA cap. The 6,144-position KV window used 1,152 MiB of the cap. Prompt caching, adaptive prefill, Flash-Decoding and GPU routing were off. Load time is excluded.

## Q4_K_M with frequency placement

[Qwen3-Coder 30B A3B Q4_K_M](cuda-windows.md#full-model-on-windows) kept 1,889 experts resident. Each process evaluated the 44-token raw prompt once for warm-up and twice for timing. The two pairs reversed the order of the builds. We ran the 4K workloads and development experiments between some processes. Compare medians across all four timed requests for each build. The p95 gap is reported per process over 766 timed decode steps.

| Order | Graph implementation | First token | Decode tokens/s | Total | p95 gap |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | Previous | 667.9 ms | 45.24 | 9.133 s | 26.6 ms |
| 2 | Updated | 670.2 ms | 52.74 | 7.934 s | 23.0 ms |
| 3 | Updated | 656.7 ms | 52.65 | 7.932 s | 23.0 ms |
| 4 | Previous | 706.3 ms | 44.45 | 9.322 s | 26.9 ms |

Across all four timed requests per build, median decode rose from **44.95 to 52.65 tokens/s** (17.1%). Median request time went from 9.211 to 7.932 seconds. Projection synchronization stayed at 49 calls per decode step. Average time waiting at those calls went from 3.49 to 2.03 ms per step. The CPU can warm expert weights during that interval, so the wait alone understates the work being done.

All 12 completions produced the same 384 greedy token IDs, with SHA-256 `2ea77b55089650ce3ed0e8a97873e4063b23a5504ff4a4828cd82bcf0030e2cf`. The token cap cuts off the program. This probe measures decode speed. The full poker task below checks a complete response.

### Reproduce the short prompt

Use the [same routing trace](coder-longform.md#reproduce-the-cuda-comparison) for both builds. Preserve the two spaces before the Markdown fence in the prompt.

```sh
model=models/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf
prompt='Implement a command line poker game in C# with a deck of cards, shuffling, dealing, betting and hand ranking. Include tests for each hand type. Print the complete implementation.  ```csharp using System;'
switchyard bench "$model" "$prompt" --threads 8 --activations q8 --batch-size 128 \
  --cuda-mib 7168 --cuda-kv 6144 --cuda-placement frequency --cuda-routes "$routes" \
  --cuda-graphs --max-tokens 384 --runs 2 --profile
```

## Q6_K with rolling placement

Follow the [4K service and client protocol](coder-longform.md#reproduce-the-cuda-comparison) with 128-token batches. Start a fresh service for each row. Run the presentation first and poker second because rolling placement carries across requests. Each service started with 1,368 resident experts. The first row used the previous binary without graph replay. For the next two rows add `--cuda-graphs`. Each received the same 4,117-token presentation prompt and 4,102-token poker prompt.

| Graph implementation | Presentation first text | Presentation tokens/s | Poker first text | Poker tokens/s | Total for both |
| --- | ---: | ---: | ---: | ---: | ---: |
| Off | 34.92 s | 38.45 | 25.80 s | 33.01 | 136.86 s |
| Previous | 35.46 s | 39.92 | 25.98 s | 34.75 | 133.96 s |
| Updated | 34.54 s | 42.56 | 25.91 s | 36.84 | 128.79 s |

All three services generated the same 622-token presentation and 1,981-token program, byte for byte. Both answers matched the [recorded hashes](coder-cuda.csv), including mistakes. The updated service replayed attention 124,848 times. All three made 1,450,291 GPU assignments, 2,709,965 CPU assignments and 10,493 expert replacements. Post-first-text rates divide output tokens after the first by elapsed time from first visible text to the end of the stream. Pooling both requests, the previous graph implementation delivered **35.86 tokens/s** and the updated build delivered **38.06 tokens/s** (+6.1%). This is one pair of requests per configuration on one machine. The timing includes graph capture when the context first enters a new grid.

### What the probes isolate

In a separate diagnostic build we rotated scheduling choices between decode steps after warm-up. On the short Q4 prompt the existing path averaged 21.94 ms per token. Replaying attention alone took 21.41 ms. Adding mapped returns and warming two predicted host experts reduced it to 18.76 ms. In another run, overlapping CPU rows with GPU submission reduced the average from 19.01 to 18.55 ms over 336 steps per choice. These samples used different positions within each response. Use the matched, whole-request numbers above for speed comparisons.

For the 4K Q6 poker prompt with **static frequency placement**, a separate 920-token probe favored warming up to four experts at long contexts. With attention replay and mapped returns, four took 36.98 ms per step and two took 38.24 ms. The diagnostic runs with and without attention replay produced matching hashes of token IDs, routing choices and logits on both prompt sizes. These observations apply to the tested machine and workloads.

The [replay tests](../../tests/Switchyard.Tests/CudaAttentionGraphTests.cs) compare every logit with graph capture disabled, across repeated prompts, grid changes, FP16 and FP32 KV, Flash-Decoding and fallback beyond the device window. The [mixed dispatch test](../../tests/Switchyard.Tests/CudaTests.cs) checks exact logits with two resident experts and one CPU expert. See [profiling and graphs](../guides/cuda.md#profiling-and-graphs) for counter definitions.
