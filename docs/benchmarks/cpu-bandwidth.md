# CPU memory bandwidth

When routed experts live in host memory, decode speed depends on how quickly the CPU can fetch and use their weights. We compared two .NET 10 Release builds from the same development tree based on `e1b1db2`. The baseline already included [attention graphs and expert read-ahead](cuda-graphs.md). The second build added [packed NEON and AVX2 kernels](../architecture/k-quants.md#using-cpu-bandwidth) and varied the frequency of cache hints with context length. Both used the same weights, Q8 activations, FP32 KV, greedy decoding and no prompt cache. Times exclude model loading.

## Granite on Apple silicon

On an M1 Pro, the Arm64 dot-product kernel works on four consecutive groups per vector during decode. For batched prompts, it shares unpacked weights across four positions. The [Granite 3.1 1B-A400M Instruct Q4_K_M fixture](methodology.md#reference-artifacts) selects eight of 32 experts per layer, with 174.38 MiB of routed weights per token. This run used only the CPU.

| Four threads | First token | Decode tokens/s | Total for 512 tokens |
| --- | ---: | ---: | ---: |
| Baseline | 399 ms | 54.84 | 9.716 s |
| Updated | 239 ms | 128.87 | 4.222 s |

Median throughput increased **2.35×**. Each of four processes ran one warm-up and two timed requests, in baseline, updated, updated, baseline order. All 512 token IDs matched across builds and runs, with SHA-256 `d99773da55a25543248bb2fe8560b61370f331c94a7dcb5d8895c8fb13c3d426`. A six-thread trial on the same active laptop had more variable timings, with medians of 44.49 and 100.80 tokens/s. One baseline sample overlapped a build. Use the four-thread results for the controlled comparison.

Set `prompt` to the [raw poker prompt](cuda-graphs.md#reproduce-the-short-prompt). Granite tokenizes it to 46 input tokens.

```sh
model=models/granite-3.1-1b-a400m-instruct-Q4_K_M.gguf
switchyard bench "$model" "$prompt" --threads 4 --activations q8 \
  --batch-size 32 --max-tokens 512 --runs 2 --profile
```

## Qwen3-Coder 30B A3B on Windows

The Ryzen 7 5800X3D and RTX 3080 ran with eight CPU workers, 128-token batches, CUDA graphs, a 7,168 MiB combined CUDA limit and a 6,144-position device KV window. These are measurement settings. The engine does not require this split.

### Q6_K with rolling placement

Follow the [4K service protocol](cuda-graphs.md#q6_k-with-rolling-placement). Each build started a fresh service with 1,368 resident experts. The presentation ran first so that both poker requests inherited the same placement history. Rates measure tokens after the first divided by seconds from first visible text through the final stream marker.

| Task | Input | Output | First text, before → after | Tokens/s, before → after | Total, before → after |
| --- | ---: | ---: | ---: | ---: | ---: |
| Presentation | 4,117 | 622 | 34.46 → 34.22 s | 42.58 → 44.93 | 49.04 → 48.04 s |
| Poker CLI | 4,102 | 1,981 | 25.71 → 25.80 s | 36.87 → 39.04 | 79.42 → 76.52 s |

The two outputs matched byte for byte. Both services reported 1,450,291 GPU and 2,709,965 CPU assignments with 10,493 replacements. Pooled throughput rose **5.8%**, from 38.09 to 40.30 tokens/s. Total time fell from 128.46 to 124.56 seconds. This is one pair per task on one machine. The comparison preserves any mistakes in the responses.

### Q4_K_M with frequency placement

The [short prompt protocol](cuda-graphs.md#reproduce-the-short-prompt) used 44 input tokens, 384 generated tokens and 1,889 resident experts. Each build ran two processes with one warm-up and two measured requests apiece. The second pair reversed the order. Experiments and the long requests separated the first two processes.

Median decode **fell 1.3%**, from 53.59 to 52.92 tokens/s. Median first-token time rose from 658 to 687 ms, and total time increased from 7.812 to 7.934 seconds. The measured decode ranges overlap. This prompt stays below the first read-ahead threshold and showed no speedup. All requests matched the same token SHA-256, `2ea77b55089650ce3ed0e8a97873e4063b23a5504ff4a4828cd82bcf0030e2cf`.

### Choosing when to issue cache hints

The [host read-ahead path](../../src/Switchyard/Cpu/ExpertReadAhead.cs) uses the pre-attention residual to estimate which experts the CPU may need. It issues hints while CUDA reads the KV cache. Repeating hints can help when a processor drops requests while other misses are outstanding. More hints also take more CPU time. The predictor still covers at most 2 MiB per worker and 16 MiB per layer. The router always chooses experts from the actual post-attention state.

A diagnostic build rotated the hint spacing between decode steps under static frequency placement. The table shows mean milliseconds per token after skipping 48 steps per request. The rows used different positions for each spacing, so use the full requests above for throughput comparisons.

| Model and input tokens | Steps per spacing | 32 bytes | 16 bytes | 8 bytes |
| --- | ---: | ---: | ---: | ---: |
| Q4_K_M, 44 | 168 | 18.38 | 18.38 | 18.48 |
| Q6_K, 1,400 | 230–231 | 31.92 | 31.17 | 32.02 |
| Q6_K, 4,102 | 230–231 | 35.24 | 33.96 | 33.49 |

Forcing a load every 64 bytes raised short-prompt time to 21.33 ms. The retained path uses hints every 32 bytes below 1,024 prior positions, every 16 bytes up to 4,095, and every 8 bytes thereafter. The breakpoints are heuristics. The time available to overlap CPU work depends on the attention kernel, GPU and context.

## Reproduce the memory probe

The [opt-in probe](../../tests/Switchyard.Tests/CpuBandwidthTests.cs) needs no model or GPU. Set the variable to an available worker count. Q6_K allocates 630 MiB of weights.

```sh
SWITCHYARD_BENCH_CPU_THREADS=4 dotnet test -c Release \
  --filter FullyQualifiedName~CpuBandwidthTests --logger 'console;verbosity=detailed'
```

Each worker visits a disjoint set of rows in three 768 × 2,048 matrices. Repeated runs reuse the same three matrices. Streaming runs cycle through 512. The read test touches one 32-byte vector per 64-byte interval. The multiply test uses prequantized activations and includes weight decoding and output writes. The probe rotates the four cases and reports medians from nine samples of 240 groups after four warm-ups.

| Updated build | Repeated read | Repeated multiply | Streaming read | Streaming multiply | Streaming multiply, effective GB/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| M1 Pro, four workers, Q4_K | 8.14 µs | 60.22 µs | 30.46 µs | 63.74 µs | 41.64 |
| M1 Pro, four workers, Q6_K | 11.00 µs | 64.53 µs | 43.34 µs | 72.99 µs | 53.03 |
| Ryzen, eight workers, Q4_K | 6.69 µs | 52.49 µs | 60.88 µs | 66.44 µs | 39.95 |
| Ryzen, eight workers, Q6_K | 10.04 µs | 52.85 µs | 94.34 µs | 95.82 µs | 40.40 |

On this Ryzen the Q6_K streaming multiply took only 1.48 µs longer than the read, while the repeated multiply took 42.81 µs longer. This explains the focus on warming weights during GPU attention. The gap on the M1 Pro suggests further scope for faster arithmetic and unpacking.

Effective GB/s divides the packed bytes in the three matrices by elapsed time. This measures the rate of processing the weight layout. We did not measure DRAM traffic with hardware counters. For real requests, use time to first text, generation rate and total time together.
