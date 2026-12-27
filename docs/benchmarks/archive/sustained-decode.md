# Sustained decode, FP16 history and Metal output

> **Historical measurements.** See the [benchmark index](../README.md) for current checks and the [CLI reference](../../guides/cli.md) for available options.

The [follow-up attention benchmark](attention.md) measures paired queries and compares time to correct answers with Qwen3 thinking on and off.

On the M1 Pro, the biggest improvement came from splitting attention heads across the CPU workers. For 512 decode steps, Switchyard with FP32 KV went from **42.76 to 72.85 tokens/s**. FP16 history halved cache capacity requirements and reached **58.32 tokens/s**. The CPU with FP32 history was fastest on this workload.

## End-to-end results

The model is the [pinned Qwen3-0.6B Q8_0](../methodology.md#reference-artifacts). All variants used four CPU threads, `--activations q8`, a four-token prompt and 513 generated tokens. Each row gives the median of five timed completions after a warm-up. The gap column is the 95th percentile of all 2,560 inter-token intervals in the row. Total time includes prompt work and sampling and excludes loading.

| Placement | KV | Decode tok/s | Total ms | p95 gap ms |
| --- | --- | ---: | ---: | ---: |
| Previous CPU | FP32 | 42.76 | 12003.2 | 38.6 |
| CPU | FP32 | 72.85 | 7068.2 | 21.8 |
| CPU | FP16 | 58.32 | 8811.4 | 26.5 |
| CPU + Metal output | FP32 | 67.69 | 7599.9 | 21.0 |
| CPU + Metal output | FP16 | 53.87 | 9531.6 | 27.3 |

[Raw run and window data](sustained-decode.csv) include five measurements for each of seven configurations. `base` is [5073a3a](https://github.com/gregbuehler/switchyard/commit/5073a3a0c17c7452ae798ce8beb47f0a5ac2c364), the previous CPU implementation without the profiler. `cpu` is [62eec67](https://github.com/gregbuehler/switchyard/commit/62eec6792c16aa293206ac9d7a9bdd9cc1dacbff). `metal` records the first GPU experiment with the CPU weight layout. The Metal rows in the table use `packed`, the GPU layout from [6e1f757](https://github.com/gregbuehler/switchyard/commit/6e1f757c7370019684d700a13085ca06be13e6e7). The CSV records one load time and pooled p95 per process on the first run row. Each window row reports mean milliseconds per step for each stage.

## Where time goes

Each row gives the median for that 64-step window across five runs of the new CPU implementation.

| CPU history | Steps | Tok/s | Attention ms/step | FFN ms/step | Output ms/step |
| --- | --- | ---: | ---: | ---: | ---: |
| FP32 | 1–64 | 114.56 | 0.877 | 3.547 | 1.643 |
| FP32 | 193–256 | 80.53 | 4.613 | 3.508 | 1.636 |
| FP32 | 449–512 | 54.91 | 10.323 | 3.558 | 1.632 |
| FP16 | 1–64 | 106.06 | 1.602 | 3.538 | 1.662 |
| FP16 | 193–256 | 63.53 | 7.759 | 3.546 | 1.628 |
| FP16 | 449–512 | 41.00 | 16.529 | 3.525 | 1.632 |

The final FP32 window spends over half its time attending to history. Feed-forward and vocabulary projection times stay close to their initial values. The [attention code](../../../src/Switchyard/Runtime/TransformerModel.cs) assigns disjoint query heads to the existing CPU team when the history is large enough. Each worker has its own scores and scratch head, preserving the order of each reduction.

The [KV cache](../../../src/Switchyard/Runtime/KvCache.cs) stores 229,376 bytes per position in FP32 or 114,688 in FP16. The benchmark reserves 516 positions, so KV arrays occupy 112.875 MiB or 56.4375 MiB. At 8,192 positions those figures would be 1,792 or 896 MiB. These are storage calculations, excluding scratch and array headers. The current token stays in FP32 and only its history copy is rounded. Each read of a previous FP16 head widens it into FP32 for attention. Two query heads share each KV head in this model. Reusing a single expansion across both queries is a promising next experiment.

## Metal experiment

Switchyard runs one GPU dispatch per generated token. Each 32-lane SIMD group computes one vocabulary row. The optional [bridge](../../../src/Switchyard/Metal/Bridge.m) uses Apple's [runtime library compilation](https://developer.apple.com/documentation/metal/mtldevice/makelibrary%28source%3Aoptions%3A%29) to build the shader. It keeps an extra **157.65 MiB** copy of the tied vocabulary matrix in a Metal buffer alongside the 604.15 MiB CPU weights. For Q8 activations each step copies 1,024 codes and 32 FP32 scales into the input buffers and reads back the full FP32 vocabulary logits. The CPU still samples the token.

The first shader read the interleaved CPU layout. The [current shader](../../../src/Switchyard/Metal/Output.metal) reads corresponding four-byte chunks of adjacent blocks together. With FP32 history this reduced median output time from **3.720 to 3.172 ms/step** across all 40 windows. The CPU took **1.656 ms/step**. This measurement includes CPU quantization, submission, waiting and readback. It does not separate GPU compute time from those costs. Keeping an entire decoder on Metal has a different synchronization pattern, as in the [earlier llama.cpp comparison](apple-silicon.md).

## Reproduction and limits

Apple M1 Pro, 6 performance and 2 efficiency cores, 14 GPU cores, 16 GiB unified memory. macOS 26.6.2, native arm64 .NET 10.0.6, SDK 10.0.106, Release. No core pinning or file-cache controls. The processes ran sequentially in CSV order. The CPU FP32 runs ranged from 61.41 to 74.89 tokens/s. Small differences should be retested under alternating run order.

Follow the [fixture download](../../guides/examples.md#benchmark-qwen3-06b) and run from the repo root. Omit the build property and Metal commands for a CPU-only machine.

```sh
dotnet build -c Release -p:EnableMetal=true
cli=src/Switchyard/bin/Release/net10.0/Switchyard.dll
for kv in f32 f16; do
  dotnet "$cli" bench --threads 4 --activations q8 --kv-cache "$kv" --max-tokens 513 --profile
  dotnet "$cli" bench --threads 4 --activations q8 --kv-cache "$kv" --max-tokens 513 --profile --metal-output
done
```

The first sample follows prefill. [Profiling](../../../src/Switchyard/Runtime/DecodeProfile.cs) starts after that sample and includes all subsequent gaps. `proj` covers Q/K/V projections, normalization, rotation and attention output projection. `attention` covers KV commitment, history reads, scores, softmax and accumulation. `ffn` covers the feed-forward block and `output` covers vocabulary projection. The overall rate also includes sampling, text decoding and timing overhead.

All warm-ups produced the same repetitive continuation of `Once upon a time`. [Qwen tests](../../../tests/Switchyard.Tests/QwenTests.cs) compare FP16 with FP32 on five fixed prompts, verify parallel versus serial logits, and compare Metal with CPU for eight samples in each activation mode. [Cache tests](../../../tests/Switchyard.Tests/KvCacheTests.cs) cover finite binary16 values and replay. [Metal tests](../../../tests/Switchyard.Tests/MetalTests.cs) exercise partial groups, both layouts and repeated dispatch. These checks do not establish quality on other prompts or performance on MoE models.
