# Qwen3-0.6B CPU comparison

> **Historical measurements.** See the [benchmark index](../README.md) for current checks and the [CLI reference](../../guides/cli.md) for available options.

This report covers the first packed kernels. The [follow-up comparison](decode-comparison.md) retimes these kernels alongside the build with reusable workers and grouped projections.

On the Ryzen 7 5800X3D with eight threads, Switchyard decoded **39.78 tokens/s** with packed Q8_0 weights and FP32 activations. Optional Q8 activations reached **45.20 tokens/s**. llama.cpp reported **53.35 tokens/s**. On the M1 Pro with six threads the corresponding rates were **36.07**, **49.86** and **113.21** tokens/s. llama.cpp was faster on both hosts at every tested thread count.

Keep packed weights and FP32 activations as the default. The weight arrays occupy **604.15 MiB** packed and **2,273.75 MiB** expanded, a 73.4% reduction. This counts the tied embedding and output matrix once and includes normalization vectors. Process memory also includes the tokenizer, KV cache, workspace and runtime. Q8 activations change scores and require explicit opt-in.

## Decode speed

Median tokens/s across five runs. The first three result columns show Switchyard. Both hosts default to four threads with packed weights and FP32 activations.

| CPU | Threads | Packed / FP32 | Packed / Q8 | Expanded / FP32 | llama.cpp |
| --- | ---: | ---: | ---: | ---: | ---: |
| M1 Pro | 1 | 13.79 | 21.83 | 19.75 | 67.80 |
| M1 Pro | 4 | 34.75 | 48.65 | 31.37 | 109.17 |
| M1 Pro | 6 | 36.07 | 49.86 | 32.04 | 113.21 |
| 5800X3D | 1 | 13.41 | 18.18 | 13.39 | 24.51 |
| 5800X3D | 4 | 32.86 | 40.14 | 16.18 | 51.72 |
| 5800X3D | 8 | 39.78 | 45.20 | 15.56 | 53.35 |

Packing alone did not always increase throughput. On a single M1 Pro thread the expanded SIMD kernel beat packed/FP32. On the Ryzen, increasing from four to eight threads helped packed weights while expanded throughput fell slightly. Worker counts are limits, with no core pinning. These results do not determine the best thread count for another system.

## Time for the full completion

Median milliseconds, including prompt evaluation and sampling. Startup and model loading are excluded. See [all 120 timed samples](cpu-comparison.csv) for individual runs.

| CPU | Threads | Packed / FP32 | Packed / Q8 | Expanded / FP32 | llama.cpp |
| --- | ---: | ---: | ---: | ---: | ---: |
| M1 Pro | 1 | 1897.60 | 1198.80 | 1326.10 | 365.67 |
| M1 Pro | 4 | 749.40 | 535.50 | 833.40 | 224.54 |
| M1 Pro | 6 | 726.10 | 523.50 | 813.90 | 220.87 |
| 5800X3D | 1 | 1948.30 | 1441.80 | 1951.10 | 1024.65 |
| 5800X3D | 4 | 818.20 | 676.40 | 1621.90 | 479.11 |
| 5800X3D | 8 | 659.40 | 577.30 | 1679.80 | 460.58 |

**Timing boundaries.** Switchyard times from session creation, including tokenization, to the last sample. Its decode rate divides 23 by the seconds from first to last sample. llama.cpp reports 23 model evaluations in `eval time` and accounts for sampling separately. Its `total time` includes prompt evaluation, decoding, sampling and loop overhead. Prompt evaluation alone does not measure first-token latency. The CSV leaves unavailable fields empty. Both tables use each engine's internal clocks.

## Accuracy

Each Switchyard warm-up and each llama.cpp run emitted the same text on the timed prompt. The [reference test](../../../tests/Switchyard.Tests/QwenTests.cs) checks all 24 greedy token IDs and five selected logits against fixed references with a 0.005 absolute tolerance for the default path.

Q8 activations retained the same next token as FP32 on six fixed prefixes including code, multilingual text and arithmetic. The test also measures total variation distance at temperature 1, half the sum of absolute differences between the two normalized distributions. A distance of 0.01 means that 1% of probability mass moved. The regression limit for this fixture is 0.10 per prefix. The largest observed distances were 0.0632 on NEON, 0.0384 on AVX2 and 0.0468 on the Mac with intrinsics disabled. On the scalar multilingual prefix the top logit shifted by 0.103 while the distribution distance was 0.0106. The full distribution check accounts for score shifts that leave relative probabilities unchanged.

These are narrow regression checks. Long-context performance, model quality across tasks, throughput under concurrent requests and GPU performance remain unmeasured here.

## Setup and reproduction

- [Switchyard 05e02a1](https://github.com/gregbuehler/switchyard/commit/05e02a11c0c82a467eb74533633cd3fcb9146745), .NET SDK 10.0.106, runtime 10.0.6, Release. [llama.cpp b13729](https://github.com/ggml-org/llama.cpp/releases/tag/b13729), commit `a7309679f`, external comparator only.
- Apple M1 Pro, 16 GiB, macOS 26.6.2, native arm64 .NET, NEON. llama.cpp built with AppleClang 17, native CPU optimizations, Accelerate enabled and Metal disabled.
- Ryzen 7 5800X3D, eight cores, 16 logical processors, 128 GiB, Windows 11 Pro, self-contained win-x64 .NET, AVX2. Official `llama-b13729-bin-win-cpu-x64.zip`. Neither engine used the GPU.
- Same [Qwen3-0.6B Q8_0 GGUF](../methodology.md#reference-artifacts), all 28 layers, FP32 keys and values, one sequence, raw prompt `Once upon a time` (four tokens), 24 greedy output tokens, no template or prefix reuse. Switchyard allocates 27 KV positions for this request. llama.cpp used a 256-position context. The same 27 positions were evaluated.
- Run configurations serially per host. Switchyard runs one warm-up and five measurements in one process. For llama.cpp run six independent processes per thread count, discard the first and retain five. Each invocation uses llama.cpp's built-in warm-up. The OS file cache was uncontrolled. These numbers measure short CPU completions only.

After [downloading the fixture](../../guides/examples.md#benchmark-qwen3-06b), put `llama-completion` on the executable search path and run the following from the repository root. Set `N` to 1, 4, and 6 on the Mac or 1, 4, and 8 on the desktop. Use the Windows executable in place of the shell function on Windows.

```sh
dotnet build -c Release
switchyard() { dotnet src/Switchyard/bin/Release/net10.0/Switchyard.dll "$@"; }
N=4
for run in 0 1 2 3 4 5; do
  llama-completion -m models/Qwen3-0.6B-Q8_0.gguf -ngl 0 -t "$N" -tb "$N" \
    -c 256 -ctk f32 -ctv f32 -n 24 --temp 0 --no-display-prompt \
    --no-conversation -p "Once upon a time"
done
switchyard bench --threads "$N"
switchyard bench --threads "$N" --activations q8
switchyard bench --threads "$N" --weights f32
```
