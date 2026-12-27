# Apple silicon decode on the M1 Pro

> **Historical measurements.** See the [benchmark index](../README.md) for current checks and the [CLI reference](../../guides/cli.md) for available options.

Switchyard's new ARM64 CPU kernels raised four-thread decode from **81.50 to 108.69 tokens/s** with optional Q8 activations and from **55.48 to 64.00** with the default FP32 activations. Both measurements use 24 output tokens from [Qwen3-0.6B Q8_0](../methodology.md#reference-artifacts).

[llama.cpp enables Metal by default on macOS](https://github.com/ggml-org/llama.cpp/blob/master/docs/build.md#metal-build). On this Mac the default run offloaded all 29 reported layers including the output layer and placed the KV cache on `MTL0`. With `-ngl 0`, the log showed zero offloaded layers, a CPU cache and zero Metal compute buffer bytes. The [previous comparison](decode-comparison.md) used a CPU-only build. Here we ran the same Metal-capable binary for both placements. Switchyard ran entirely on CPU.

## Switchyard before and after

Median decode in tokens/s. Both builds keep packed Q8_0 weights and an FP32 KV cache. Each cell pools ten runs from two series. See [all 280 measurements](apple-silicon.csv).

| Threads | Output tokens | Previous FP32 | New FP32 | Previous Q8 | New Q8 |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 24 | 55.48 | 64.00 | 81.50 | 108.69 |
| 4 | 64 | 47.31 | 58.24 | 66.88 | 84.47 |
| 6 | 24 | 54.84 | 59.55 | 84.16 | 95.06 |
| 6 | 64 | 50.85 | 59.30 | 78.05 | 89.95 |

The [loader](../../../src/Switchyard/Cpu/WeightMatrix.cs) groups eight rows in place using a pooled buffer for one group. The [eight-row NEON kernels](../../../src/Switchyard/Cpu/CpuKernels.cs) reuse the same 32 input values across eight independent sums, preserving reduction order within each row. The Q8 path uses ARM dot-product instructions. The engine selects the layout automatically for eligible matrices. `--activations q8` still opts into approximate activation quantization.

Weight storage stayed at **604.15 MiB**. Median load time after reading metadata rose from **242.05 to 283.80 ms** across 16 process starts per build. Once loaded, the four-thread 24-token Q8 completion took **240.45 ms** versus **319.00 ms** previously. A persistent service pays the extra packing cost once per load.

## Comparison with llama.cpp

Each cell gives **median decode tokens/s** followed by **median total ms** in parentheses. Lower total time is better. The two medians are computed independently. Total time includes prompt evaluation and sampling and excludes model loading.

| Engine and settings | Threads | 24 tokens | 64 tokens |
| --- | ---: | ---: | ---: |
| Switchyard CPU, FP32 activations | 4 | 64.00 (407.45) | 58.24 (1136.35) |
| Switchyard CPU, Q8 activations | 4 | 108.69 (240.45) | 84.47 (782.80) |
| llama.cpp CPU, FP32 KV | 4 | 97.84 (250.54) | 100.06 (649.22) |
| llama.cpp CPU, default FP16 KV | 4 | 111.00 (220.49) | 111.42 (584.07) |
| Switchyard CPU, FP32 activations | 6 | 59.55 (441.85) | 59.30 (1107.35) |
| Switchyard CPU, Q8 activations | 6 | 95.06 (272.70) | 89.95 (734.30) |
| llama.cpp CPU, FP32 KV | 6 | 90.98 (272.62) | 83.62 (791.81) |
| llama.cpp CPU, default FP16 KV | 6 | 102.14 (239.43) | 102.71 (636.88) |
| llama.cpp Metal, FP32 KV | 6 | 67.87 (358.86) | 68.00 (952.00) |
| llama.cpp Metal, default FP16 KV | 6 | 127.69 (193.47) | 128.06 (509.83) |

Switchyard's activation mode controls inputs to packed matrix products. KV precision controls storage of earlier keys and values in attention. At 64 tokens with all layers offloaded, llama.cpp on Metal reached **128.06 tokens/s** with its default FP16 cache and **68.00** with FP32. Both runs reported Flash Attention enabled. The measurements do not isolate which operations caused the difference.

At four threads with Q8 activations, Switchyard reached 98% of llama.cpp's default-cache CPU decode rate for 24 tokens and 76% for 64 tokens. The new four-thread Q8 series medians were 107.70 and 109.67 tokens/s for 24 tokens, then 92.17 and 81.49 for 64. The previous build's 64-token series medians varied even more, from 47.86 to 73.81. Six threads led Switchyard at 64 tokens. The short run alone would overstate performance on longer completions.

## Checks and reproduction

- The machine was an M1 Pro with six performance cores, two efficiency cores, a 14-core GPU and 16 GiB of unified memory. macOS 26.6.2, arm64 .NET SDK 10.0.106, runtime 10.0.6, Release. We left scheduling and file caching to macOS.
- We retimed [97efb2d](https://github.com/gregbuehler/switchyard/commit/97efb2d3512dcb2e2e783df175eb5b5939301862) (`baseline` in the CSV) and [3b3d695](https://github.com/gregbuehler/switchyard/commit/3b3d69537ff09392e474f820985a2758de9306eb) (`packed`). The reference was the official macOS arm64 binary from [llama.cpp b13729](https://github.com/ggml-org/llama.cpp/releases/tag/b13729), commit `a7309679f`. Archive SHA-256 was `3b8458cfc42f940fd9d13c442674900f20f5c143701e153ab706698689225bbf`.
- Each command used the same model, four-token raw prompt, greedy sampling and no template. Every Switchyard warm-up and llama.cpp completion produced the same text at each length after trimming whitespace. In a separate six-thread diagnostic we hashed the raw FP32 logits at all 64 positions twice per build and mode. The digests matched across builds for each activation mode. FP32 and Q8 produce different logits. [Kernel tests](../../../tests/Switchyard.Tests/CpuTests.cs) also check embedding lookup and uneven worker partitions. This prompt gives a repetitive continuation and provides little evidence about quality or long-context performance.
- Switchyard measures from session creation through final sampling, with decode measured from the first sampled token to the last. llama.cpp reports `eval time` separately from sampling and `total time` including sampling. Both decode rates cover 23 or 63 steps. The CSV separates first-token and prompt-evaluation times. Switchyard reports one load time per process, recorded on the first timed row.

Run two series for each row using the [Switchyard CLI shortcut](../../guides/examples.md#run-locally). Set `T` and `N` from the tables. Each `bench` process runs one warm-up and five timed completions. Reverse the order of Switchyard variants for the second series.

```sh
T=4
N=64
switchyard bench --threads "$T" --max-tokens "$N" --activations f32
switchyard bench --threads "$T" --max-tokens "$N" --activations q8
```

For llama.cpp run six separate processes per series and discard the first. The command below uses default Metal placement and cache precision. Add `-ngl 0` for CPU. To test FP32 KV use `-ctk f32 -ctv f32` with `-ngl 0` for CPU or `-ngl 99` for Metal. Add `--verbose` separately to check layer placement and cache buffers.

```sh
T=6
N=64
for run in 0 1 2 3 4 5; do
  llama-completion -m models/Qwen3-0.6B-Q8_0.gguf -t "$T" -tb "$T" \
    -c 256 -n "$N" --temp 0 --no-display-prompt --no-conversation \
    -p "Once upon a time"
done
```
