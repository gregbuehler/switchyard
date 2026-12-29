# CUDA attention on Coder 30B

The [CUDA guide](../guides/cuda.md#device-attention) explains the settings. Grouped prefill runs automatically on eligible shapes. Flash-Decoding and FP16 history each require an explicit choice. These measurements use Windows x64, .NET 10 Release, an RTX 3080 and a Ryzen 7 5800X3D.

## Kernel times

The probe timed GPU attention alone with 32 query heads, four KV heads and 128 channels per head. Each comparison used the same random queries and history across implementations of that precision. Times are medians of five CUDA event intervals after two warm-ups, rotating the implementation order. Each interval used 6 to 48 calls for decode and 1 to 12 for prefill, with fewer repeats at longer prefixes. These measurements exclude projections, KV setup, host synchronization and expert work.

### Single-token decode

The [ordered kernels](../../src/Switchyard/Cuda/Projection.cu) score key tiles in parallel and accumulate values in sequence. [Flash-Decoding](../../src/Switchyard/Cuda/FlashDecode.cuh) computes a local weighted sum per chunk and merges the partial results. Both use the entire history.

| Positions including the current token | FP32 ordered | FP32 Flash | FP16 ordered | FP16 Flash |
| ---: | ---: | ---: | ---: | ---: |
| 512 | 26.13 µs | 20.59 µs | 25.73 µs | 23.21 µs |
| 2,048 | 60.71 µs | 33.79 µs | 56.68 µs | 34.22 µs |
| 4,096 | 101.58 µs | 53.53 µs | 114.55 µs | 64.34 µs |
| 8,192 | 197.12 µs | 106.10 µs | 228.01 µs | 111.10 µs |
| 16,384 | 382.52 µs | 213.67 µs | 411.42 µs | 190.81 µs |
| 32,768 | 754.01 µs | 428.37 µs | 808.79 µs | 367.27 µs |

The probe forced both implementations even at 512 total positions, where runtime dispatch still uses fused attention. The largest absolute output difference against ordered attention across 15 lengths was 2.09 × 10⁻⁶ with FP32 history and 2.86 × 10⁻⁶ with FP16. Those errors measure the reduction change within each precision. Model logits can diverge further once routing and activation quantization enter the computation.

### Prompt batches

[Grouped attention](../../src/Switchyard/Cuda/GroupedAttention.cuh) shares reads across query heads. With 4,096 previous positions and FP32 history, the single-head, two-head and four-head kernels gave the following times. The dispatcher uses the selected column in bold.

| Input positions | Single head | Pair | Quartet |
| ---: | ---: | ---: | ---: |
| 8 | **0.391 ms** | 0.752 ms | 1.028 ms |
| 32 | 1.861 ms | **0.835 ms** | 1.010 ms |
| 128 | 7.686 ms | 3.459 ms | **3.280 ms** |

For 128 inputs with FP16 history the same comparison was 7.753, 3.645 and 3.435 ms. Both grouped kernels matched the ungrouped output bytes in all twelve tested shapes for each precision. The [hardware tests](../../tests/Switchyard.Tests/GroupedAttentionTests.cs) also compare against smaller causal batches using the device KV mirror.

## End-to-end checks

The [long-form protocol](coder-longform.md#reproduce-the-cuda-comparison) used Qwen3-Coder 30B A3B Q6_K, Q8 activations, a 7,168 MiB combined GPU budget, a 6,144-position window, rolling placement, batches of 128 and eight threads. All requests started with uncached prompts.

| Ordered FP32 build | Presentation | Poker CLI | Combined |
| --- | ---: | ---: | ---: |
| Before grouping | 49.32 s | 83.85 s | 133.17 s |
| With grouping | 50.82 s | 85.10 s | 135.92 s |

The two answers matched byte for byte and all recorded CUDA counters agreed. A separate 128-token poker run reproduced the previous token IDs and SHA-256 digests of 19,447,808 FP32 logits and 1,623,936 expert IDs with their weights. The grouped build took 2.1% longer across these two streams in one trial per build. The kernel improvement did not translate into a measured end-to-end win here. Paired prefill can already run GPU attention concurrently with CPU expert work.

### Free generation with FP16 and Flash

One more run added `--kv-cache f16 --cuda-flash` to the same grouped configuration. The final build counted 100,944 token/layer pairs using Flash-Decoding and 394,224 using grouped prefill. The ordered control predates these two counters. Rates exclude the first visible token.

| Task | History and reduction | First visible | Output tokens | Tokens/s | Total |
| --- | --- | ---: | ---: | ---: | ---: |
| Presentation | FP32 ordered | 34.53 s | 622 | 38.13 | 50.82 s |
| Presentation | FP16 Flash | 32.78 s | 650 | 44.75 | 47.28 s |
| Poker CLI | FP32 ordered | 25.68 s | 1,981 | 33.32 | 85.10 s |
| Poker CLI | FP16 Flash | 25.37 s | 1,455 | 39.95 | 61.77 s |

All four streams stopped naturally. Both answers changed, so the [comparison tool](../../tests/longform/compare.py) rejected both pairs for speedup claims. The poker answer alone shrank by 526 tokens. Neither configuration passed the full [long-form rubric](longform.md). Both presentations missed speaker and framing requirements, and both poker responses lacked the requested QA receipts. The generated programs were not executed.

### Same histories across modes

The poker probe loaded each configuration in a fresh process and ran the same 4,102-token prompt. At each step it recorded the model's preferred token and fed the reference token to the next step. This keeps histories comparable even if the predicted tokens differ. Decode overlap counts selected expert IDs in common at the same layer and position regardless of rank. The rate covers the last 63 measured steps, excluding the first token and the following 64 steps.

| History | Reduction | GPU experts | Top choice matches | First difference | Decode overlap | Mean KL¹ | Tokens/s |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| FP32 | Ordered | 1,368 | 128/128 | — | 48,768/48,768 | 0 | 29.65 |
| FP32 | Flash | 1,368 | 126/128 | 41 | 48,169/48,768 | 0.00432 | 30.46 |
| FP16 | Ordered | 1,524 | 127/128 | 41 | 47,941/48,768 | 0.00853 | 30.34 |
| FP16 | Flash | 1,524 | 127/128 | 128 | 47,933/48,768 | 0.00566 | 32.65 |

¹ Mean Kullback–Leibler divergence from the ordered FP32 next-token distribution, in nats, across all 128 positions. The probe used the [existing logit comparison](../../src/Switchyard/Benchmarks/ExpertSweep.cs) over 151,936 logits per position.

Switching history to FP16 released 576 MiB for expert weights. The comparison includes both the precision change and the extra GPU residency. These are single instrumented runs. Time spent waiting for attention also lets the CPU warm expert weights, which limits the savings from faster GPU kernels.

## Scored tasks beyond the split threshold

A second test added the same synthetic build log before each of the [24 quality questions](../../tests/qwen-quality.json). The first question had 1,071 prompt tokens. The second reused 1,039 positions. The prefix moves the short questions past the Flash-Decoding threshold, and a 4,096-token prompt cache makes repeated runs affordable. This changes the inputs, so use the ordered FP32 result here as the control.

| History | Reduction | Strict passes | Generated tokens | Flash token/layer pairs | Seconds | ms per strict pass |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| FP32 | Ordered | 16/24 | 297 | 0 | 25.52 | 1,595 |
| FP32 | Flash | 16/24 | 297 | 13,008 | 25.09 | 1,568 |
| FP16 | Ordered | 16/24 | 278 | 0 | 23.79 | 1,487 |
| FP16 | Flash | 16/24 | 278 | 12,096 | 23.78 | 1,486 |

The same 16 tasks passed in every configuration. All four had three additional answers that failed formatting. On task 4 the FP16 runs produced a wrong answer before the limit, while FP32 ran out of tokens. All 19 saved tokens came from failed tasks. Each configuration ran once, excluding startup and warm-up. None of these checks establishes general quality equivalence.

### Reproduce the scored comparison

Use the [same model and routing calibration](coder-longform.md#reproduce-the-cuda-comparison). From the repository root, create a new directory for each comparison. The test changes only the initial user prompt of each case. It retains the original expected answers, checks, follow-ups and output limit.

```sh
out=$(mktemp -d)
python3 - > "$out/attention-quality.json" <<'PYTHON'
import json
from pathlib import Path

tasks = json.loads(Path("tests/qwen-quality.json").read_text())
rows = [f"Build {i:03d} on worker {i % 7} finished in {10 + i % 43} seconds." for i in range(64)]
prefix = "Archived build log for context only.\n" + "\n".join(rows) + "\n\nCurrent request\n"
for task in tasks:
    task["prompt"] = prefix + task["prompt"]
print(json.dumps(tasks, indent=2))
PYTHON
run_attention_check() {
  local name="$1" precision="$2"
  shift 2
  switchyard bench "$model" --threads 8 --activations q8 --kv-cache "$precision" \
    --prompt-cache 4096 --batch-size 128 --cuda-mib 7168 --cuda-kv 6144 \
    --cuda-placement rolling --cuda-routes "$routes" --temperature 0 --effort none \
    --max-tokens 64 --tasks "$out/attention-quality.json" --report "$out/$name.json" "$@"
}
run_attention_check control f32
run_attention_check flash f32 --cuda-flash
run_attention_check half f16
run_attention_check both f16 --cuda-flash
for name in flash half both
do
  switchyard compare "$out/control.json" "$out/$name.json"
done
```
