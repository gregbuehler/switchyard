# CPU decode after worker reuse

> **Historical measurements.** See the [benchmark index](../README.md) for current checks and the [CLI reference](../../guides/cli.md) for available options.

The [follow-up on Apple silicon](apple-silicon.md) measures the eight-row NEON kernels and compares llama.cpp on CPU and Metal. This earlier comparison used a CPU-only build of llama.cpp.

With eight Ryzen threads and 24 output tokens, Switchyard improved from **45.28 to 59.06 tokens/s** with Q8 activations. llama.cpp reached **52.65 tokens/s** in the same comparison. With default FP32 activations, Switchyard reached **55.14 tokens/s**. The FP32 completion still took about 7 ms longer than llama.cpp including prompt evaluation.

The Q8 lead narrowed at 64 tokens. Four threads also beat eight for the short Ryzen Q8 run. The M1 Pro improved substantially but the reference retained the higher pooled median at each thread count. These are measurements of one prompt on two CPUs.

## Decode speed

Median tokens/s. Both Switchyard versions used packed Q8_0 weights. FP32 and Q8 refer to the activation mode. See [all 200 timed runs](decode-comparison.csv) and the [original CPU comparison](cpu-comparison.md) for background.

| CPU | Threads | Tokens | Previous FP32 | New FP32 | Previous Q8 | New Q8 | llama.cpp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5800X3D | 4 | 24 | 41.46 | 53.87 | 51.26 | 62.72 | 51.79 |
| 5800X3D | 8 | 24 | 39.84 | 55.14 | 45.28 | 59.06 | 52.65 |
| 5800X3D | 8 | 64 | 40.16 | 54.16 | 44.85 | 56.03 | 53.88 |
| M1 Pro | 4 | 24 | 34.81 | 55.12 | 47.14 | 82.39 | 102.58 |
| M1 Pro | 6 | 24 | 32.85 | 55.57 | 50.24 | 87.42 | 96.67 |
| M1 Pro | 6 | 64 | 32.28 | 52.71 | 41.44 | 68.72 | 98.49 |

**Repeatability.** For 24 tokens with eight Ryzen threads, the two Q8 series had medians of 58.66 and 59.31 tokens/s. The ten runs ranged from 56.17 to 59.89. llama.cpp ranged from 51.16 to 54.58. With six Mac threads the Q8 series medians were 89.16 and 62.67. Individual Mac Q8 runs ranged from 47.01 to 96.82 and llama.cpp ranged from 57.04 to 111.09. The Mac results are sensitive to run order or other system activity. We did not isolate the cause.

## Full completion time

Median milliseconds excluding load, including prompt work and sampling. Switchyard starts at session creation and measures decode from first to last sample. llama.cpp reports model evaluation separately from sampling. Decode rates cover 23 or 63 steps in both engines. Use total times for the more direct comparison. Neither metric measures network latency.

| CPU | Threads | Tokens | Previous FP32 | New FP32 | Previous Q8 | New Q8 | llama.cpp |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 5800X3D | 4 | 24 | 627.50 | 489.80 | 513.80 | 422.00 | 476.35 |
| 5800X3D | 8 | 24 | 656.60 | 473.20 | 580.05 | 442.15 | 466.44 |
| 5800X3D | 8 | 64 | 1643.50 | 1217.10 | 1473.20 | 1179.20 | 1206.86 |
| M1 Pro | 4 | 24 | 754.80 | 473.90 | 562.20 | 313.40 | 239.70 |
| M1 Pro | 6 | 24 | 793.15 | 472.25 | 527.35 | 317.20 | 252.37 |
| M1 Pro | 6 | 64 | 2052.20 | 1257.50 | 1587.40 | 959.90 | 661.24 |

## What changed

- **Worker reuse.** The 28 layers still perform 197 matrix products per decode step including the vocabulary projection. Grouping Q/K/V and gate/up brings that down to 113 worker dispatches. The calling thread participates. Other [workers](../../../src/Switchyard/Cpu/CpuWorkers.cs) park when idle and shut down with the model.
- **Shared inputs.** The [projection code](../../../src/Switchyard/Cpu/CpuMatVec.cs) quantizes a shared input once per group. It rounds in SIMD using FP32 division and ties to even. A 256 KiB table caches the conversion of every binary16 scale to FP32 across models.
- **Attention.** The [decoder](../../../src/Switchyard/Runtime/TransformerModel.cs) reuses rotary angles across layers at each position and accumulates value vectors in SIMD while preserving the order of history entries.

In a separate 64-token diagnostic, process-wide managed allocations per Ryzen Q8 decode step fell from about **588 KB to 30 bytes**. This uses the difference in `GC.GetTotalAllocatedBytes(true)` between the first and last samples of the second completion, divided by 63. It excludes initial session and worker creation. Allocation traffic differs from peak memory. The model's weight arrays still occupy 604.15 MiB.

**Output checks.** Every Switchyard warm-up and llama.cpp run produced the same text at each length. In the separate diagnostic we hashed the raw FP32 logits over all 64 positions. The previous and new Switchyard digests matched within each host and activation mode. Q8 and FP32 logits differ from each other. [Kernel tests](../../../tests/Switchyard.Tests/CpuTests.cs) cover quantization and mixed matrices. [Worker tests](../../../tests/Switchyard.Tests/CpuWorkersTests.cs) cover concurrent callers, errors, idle wake-up and shutdown. This repetitive continuation does not assess general answer quality.

## Reproduction

Use [77e2813](https://github.com/gregbuehler/switchyard/commit/77e281348e82d9bf982621fadf4d3688053f85af) for the previous build and [0f63f02](https://github.com/gregbuehler/switchyard/commit/0f63f02a4b630dc6750b8ce8ca2c555b53139bbf) for the new build. Both were retimed. The [hosts, CPU builds, pinned GGUF and reference version](cpu-comparison.md#setup-and-reproduction) were unchanged. We used llama.cpp b13729 with GPU offload disabled. Each run used the four-token raw prompt `Once upon a time`, greedy sampling and FP32 KV. No CPU affinity or filesystem cache controls were applied.

Set `T` and `N` from the tables. Use the [CLI shortcut](../../guides/examples.md#run-locally) for each build or call its Windows executable. Run each Switchyard mode once per series. Each command handles its own warm-up and five timed completions. For llama.cpp discard run 0 and retain runs 1 through 5.

```sh
T=8
N=24
switchyard bench --threads "$T" --max-tokens "$N" --activations f32
switchyard bench --threads "$T" --max-tokens "$N" --activations q8
for run in 0 1 2 3 4 5; do
  llama-completion -m models/Qwen3-0.6B-Q8_0.gguf -ngl 0 -t "$T" -tb "$T" \
    -c 256 -ctk f32 -ctv f32 -n "$N" --temp 0 --no-display-prompt \
    --no-conversation -p "Once upon a time"
done
```

The first 24-token series ran in CSV variant order `oldFP`, `newFP`, `ref`, `oldQ`, `newQ`. The 64-token series reversed that order. We repeated the 24-token comparison in reverse order at eight Ryzen and six Mac threads, pooling all ten runs for each median at those settings. Other cells contain five runs each. First-token and prompt evaluation times are separate CSV fields because their timing boundaries differ.
