# Faster CPU projections for long prompts

On two 4K requests to Qwen3-Coder 30B A3B Q4_K_M, the [updated CPU kernels](../architecture/k-quants.md#using-cpu-bandwidth) saved **38.13 seconds**. Of that, **36.80 seconds** came before the first visible text. Prompt processing can reuse a weight block for several positions. Generating a token usually requires fetching that block for just one position.

The baseline is the final build in the [CPU bandwidth experiment](cpu-bandwidth.md), including its context-dependent read-ahead. The .NET 10 Release builds came from the development tree based on `e1b1db2`. They used packed weights, Q8 activations, FP32 KV, greedy generation and no prompt cache. The update reuses a binary16 lookup table, specializes Q4_K prompt batches and shares Q6_K unpacking across pairs of inputs on AVX2. We kept the same router and placement policy.

## Qwen3-Coder on Ryzen and CUDA

We used the [4K rolling-placement protocol](cuda-graphs.md#q6_k-with-rolling-placement) with the same calibration trace for both builds. The Windows host had a Ryzen 7 5800X3D and RTX 3080. We used eight CPU workers, 128-token prompt batches, CUDA graphs, a 7,168 MiB combined CUDA cap and 6,144 device KV positions. The model files and prompt packets follow the [long-form setup](coder-longform.md#reproduce-the-cuda-comparison).

Each service received the presentation first and poker second. The table shows one pair per task, excluding model load. The token rate divides generated tokens after the first by the interval between the first nonempty text and the end of the stream. Compare times within each row. Quantization changes the answers.

| Export | Task | Input | Output | First text, before → after | Tokens/s, before → after | Total, before → after |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Q4_K_M | Presentation | 4,117 | 599 | 64.42 → 41.25 s | 49.89 → 51.70 | 76.41 → 52.82 s |
| Q4_K_M | Poker CLI | 4,102 | 1,620 | 42.55 → 28.93 s | 46.79 → 48.06 | 77.15 → 62.61 s |
| Q6_K | Presentation | 4,117 | 622 | 34.22 → 34.14 s | 44.93 → 44.09 | 48.04 → 48.23 s |
| Q6_K | Poker CLI | 4,102 | 1,981 | 25.80 → 25.59 s | 39.04 → 38.80 | 76.52 → 76.62 s |

For Q4_K_M, combined time to first text fell **34.4%**, from 106.98 to 70.18 seconds. Pooled generation rose **2.9%**, from 47.59 to 48.99 tokens/s. End-to-end time fell **24.8%**, from 153.56 to 115.43 seconds. Both outputs matched byte for byte. Both services reported 1,688,082 GPU assignments, 2,324,718 CPU assignments and 8,593 expert replacements.

Q6_K was effectively flat. Total time went from 124.56 to 124.84 seconds and pooled generation from 40.30 to 39.94 tokens/s. The Q6_K baseline is the capture from the [previous run](cpu-bandwidth.md#q6_k-with-rolling-placement) on the same machine and baseline binary. Both responses matched byte for byte. Both services reported 1,450,291 GPU assignments, 2,709,965 CPU assignments and 10,493 replacements.

The [comparison tool](../../tests/longform/compare.py) checks paired completions, so these speed measurements also preserve mistakes in the original answers. We tried warming more predicted experts in a separate short-prompt diagnostic. An initial improvement did not repeat consistently, so the hint policy stayed unchanged.

On the separate [44-token Q4_K_M prompt](cuda-graphs.md#reproduce-the-short-prompt) with frequency placement, median time to first token fell from 661 to 497 ms. Decode went from 53.20 to 53.96 tokens/s and total time from 7.85 to 7.59 seconds. Both builds ran twice with one warm-up and two timed requests per process, reversing the order for the second pair. We ran the 4K trials between the first two processes. All 384 generated token IDs matched across runs.

### What changed inside the AVX2 kernel

A single-thread probe alternated the old and new projection methods on synthetic 768-row matrices with 2,048 columns. Each cell is the median in microseconds **per position** from 13 samples of 54 calls after 15 warm-up samples per method. Input quantization was outside the timer. Each sample matched the scalar reference on every output row.

| Type | One position, before → after | Two positions, before → after | Four positions, before → after |
| --- | ---: | ---: | ---: |
| Q4_K | 97.48 → 66.98 | 79.51 → 50.20 | 108.97 → 63.72 |
| Q6_K | 74.52 → 71.20 | 57.63 → 49.51 | 39.12 → 39.12 |

The largest gain came from processing four Q4_K inputs together. Q6_K already had an efficient four-position kernel, so a faster two-position tail had little effect on the overall Q6_K request. These timings reuse the same matrix throughout. See the [streaming probe](cpu-bandwidth.md#reproduce-the-memory-probe) for the cost of fetching different weights on each call.

## Granite on Apple silicon

The M1 Pro used four CPU threads and the [Granite 3.1 1B-A400M Instruct Q4_K_M fixture](methodology.md#reference-artifacts). We used the user message from the poker packet as a raw prompt. Each process ran one warm-up and one timed request without cache reuse. The updated Arm64 build also includes the four-position NEON kernel that reads both nibbles from a single pair of vectors.

Both pairs evaluated 4,320 prompt tokens and generated the same 512 token IDs, including the warm-ups. The token SHA-256 was `c92858e931f997983973e0a9d686faf4b5891f8cdd3c972060ea60561dc45514`. The second pair reversed the order. Mean time to first token fell from 32.01 to 26.44 seconds. Mean total time fell **13.8%**. Generation rates varied between runs on the active laptop.

| Order | First token | Decode tokens/s | Total |
| --- | ---: | ---: | ---: |
| 1. Baseline | 32.07 s | 69.92 | 39.38 s |
| 2. Updated | 26.79 s | 65.33 | 34.61 s |
| 3. Updated | 26.10 s | 75.77 | 32.84 s |
| 4. Baseline | 31.95 s | 73.75 | 38.88 s |

```sh
python3 tests/longform/run.py --prepare --tasks poker --sizes 4096 --out TestResults/packets
prompt=$(python3 -c 'import json; print(json.load(open("TestResults/packets/poker-4096.json"))[1]["content"])')
model=models/granite-3.1-1b-a400m-instruct-Q4_K_M.gguf
switchyard bench "$model" "$prompt" --threads 4 --activations q8 --max-tokens 512 --runs 1 --profile
```
