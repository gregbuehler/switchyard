# Switchyard and llama.cpp on a C# completion

The [README](../../README.md#performance-vs-llamacpp) compares generation speed for two workloads. Each pair uses the same [GGUF file](methodology.md#reference-artifacts), a 37-token C# prompt and 257 greedy output tokens. There is no chat template or prefix reuse. The output limit cuts off the code. For tasks with graded answers, see [time per correct answer](correctness.md).

Both rates cover 256 steps after the first token. Switchyard times the interval from first to last sample, including sampling and profiling overhead. [llama.cpp b13729](https://github.com/ggml-org/llama.cpp/releases/tag/b13729) reports model evaluation time with sampling counted separately. Neither rate includes loading, warm-up or prompt processing.

## M1 Pro CPU

We ran [Switchyard af45f3a](https://github.com/gregbuehler/switchyard/commit/af45f3a7ec51d0df2b86cfc692295df4638be1f8) and llama.cpp on Qwen3-0.6B Q8_0 with four threads each. The table shows medians across eight fresh processes per configuration. Total time includes the prompt, generation and sampling, excluding loading and warm-up. Switchyard also includes tokenization in its total.

| Run | Engine | Activations | KV cache | Decode tok/s | Range | Total ms |
| --- | --- | --- | --- | ---: | ---: | ---: |
| A | Switchyard | FP32 | FP32 | 63.19 | 58.48–65.81 | 4,310.6 |
| B | llama.cpp | Native | FP32 | 94.09 | 76.35–101.41 | 2,811.4 |
| C | Switchyard | Q8 | FP32 | 108.87 | 86.35–115.10 | 2,429.0 |
| D | llama.cpp | Native | FP16 | 98.24 | 88.15–106.87 | 2,691.7 |

The decode ranges for Switchyard Q8 and both llama.cpp configurations overlap. These measurements cover one prompt on one machine.

Switchyard defaults to FP32 activations. With `--activations q8`, Switchyard and both llama.cpp configurations produced the same text after trimming outer whitespace. Switchyard produced a different continuation with FP32 activations. Equal output length does not guarantee equal text or quality.

The [individual timings](llama-cpp-m1.csv) include a SHA-256 digest of each trimmed UTF-8 completion. Switchyard prints the warm-up text and compares all 257 timed token IDs to that warm-up. All 16 Switchyard runs passed this check. llama.cpp prints the timed completion. The CSV uses `native` for llama.cpp’s own activation handling.

### Reproduce the CPU runs

The machine had 16 GiB of unified memory and ran macOS 26.6.2, arm64 .NET SDK 10.0.106 and runtime 10.0.6. We built llama.cpp `a7309679f` in Release mode with AppleClang 17, native optimizations and Accelerate. We disabled Metal. Both engines ran entirely on CPU. See the [separate Metal measurements](archive/apple-silicon.md#comparison-with-llamacpp) for GPU results on an earlier workload.

[Download the model](../guides/examples.md#benchmark-qwen3-06b) and put the `llama-completion` binary built with `-DGGML_METAL=OFF` on your path. Run from the repository root in Bash or Zsh.

```sh
dotnet build src/Switchyard -c Release
model=models/Qwen3-0.6B-Q8_0.gguf
prompt='// Implement bubble sort, insertion sort, quicksort and merge sort in C#.
public static class SortingAlgorithms
{
    public static void BubbleSort(int[] array)
    {'

for order in ABDC BCAD CDBA DACB DACB CDBA BCAD ABDC; do
  for i in 1 2 3 4; do
    run=$(printf '%s' "$order" | cut -c "$i")
    case "$run" in
      A|C)
        act=f32
        if [ "$run" = C ]; then act=q8; fi
        dotnet src/Switchyard/bin/Release/net10.0/Switchyard.dll bench "$model" "$prompt" \
          --threads 4 --activations "$act" --kv-cache f32 --max-tokens 257 --runs 1 --profile
        ;;
      B|D)
        kv=f32
        if [ "$run" = D ]; then kv=f16; fi
        llama-completion -m "$model" --offline --no-display-prompt --no-conversation \
          -c 1024 -t 4 -tb 4 -ctk "$kv" -ctv "$kv" -ngl 0 --temp 0 -n 257 -p "$prompt"
        ;;
    esac
  done
done
```

Each setting occupied each position in the order twice. Switchyard ran one full warm-up before each timed pass. llama.cpp used its built-in warm-up. Switchyard reserved 293 KV positions, while llama.cpp had a 1,024-position context. Both evaluated 293 positions. The OS controlled core scheduling and filesystem caching.

## RTX 3080 and Ryzen 7 5800X3D

The Windows figures come from the [earlier paired CUDA test](archive/cuda-decode.md#measured-performance) recorded in [7378fa6](https://github.com/gregbuehler/switchyard/commit/7378fa6e50bccffae3dbb564220f8ac89f13e5b9). Both engines used Qwen3-Coder-30B-A3B-Instruct Q4_K_M, eight CPU threads, FP32 KV and about 6 GiB of GPU weights. This budget excludes device overhead. KV placement and activation handling differ.

| Engine and placement | Runs | Decode tok/s | Range |
| --- | ---: | ---: | ---: |
| Switchyard, round-robin | 1 | 26.05 | — |
| Switchyard, rolling | 3 | 35.78 | 35.52–36.37 |
| llama.cpp, fixed split | 3 | 30.16 | 30.15–30.20 |

Switchyard used Q8 activations for both placements. [Rolling placement](../guides/placement.md#rolling-placement-for-long-responses) moves experts onto the GPU as the completion progresses. llama.cpp kept the first 33 layers’ experts on CPU and the final 15 layers’ experts on GPU. Neither placement used a calibration trace. The [commands](archive/sustained-moe.md#reproduce) also include separate experiments with a trace. [Later Switchyard measurements](correctness.md#device-attention) changed the attention path and used a trace, so the README keeps the original paired measurements together.
