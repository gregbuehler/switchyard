# Early Windows CUDA measurements

These historical checks use the [original CUDA setup](../guides/cuda.md). Define `model=models/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf` for the full-model commands. See [device attention](correctness.md#device-attention) for the later implementation.

## Full model on Windows

The initial Coder measurements below used `10c9788`. See [updated measurements](archive/moe-performance.md) for the newer scheduler, workspace and CUDA comparison.

The [pinned Coder GGUF](methodology.md#reference-artifacts) contains 17,149 MiB of packed weights, including 15,552 MiB of experts. We tested all 48 layers on a Ryzen 7 5800X3D with an RTX 3080 10 GiB and driver 621.14. The model selected eight experts per layer. A 6 GiB cap placed 6,143.92 MiB of weights on device, including 1,940 of 6,144 layer-expert pairs. Device workspace used another 4.19 MiB. Of 32,256 assignments across warm-up and three runs, 9,620 ran on GPU and 22,636 on CPU.

```sh
prompt='public static int Add(int a, int b)'
switchyard bench "$model" "$prompt" --threads 8 --activations q8 --runs 3 --max-tokens 12 --profile --cuda-mib 6144
switchyard bench "$model" "$prompt" --threads 8 --activations q8 --runs 3 --max-tokens 12 --profile
llama-completion -m "$model" --offline -c 256 --no-conversation --no-display-prompt --temp 0 \
  -ctk f32 -ctv f32 -ngl 0 --device none -t 8 -tb 8 -n 12 -p "$prompt"
```

| Engine | Prompt ms | First token ms | Decode tokens/s | Total ms |
| --- | ---: | ---: | ---: | ---: |
| Switchyard CPU | 835.0 | 844.2 | 8.01 | 2,216.4 |
| Switchyard CPU + CUDA | 600.7 | 604.2 | 10.59 | 1,646.2 |
| llama.cpp b13729 CPU | 217.2 | — | 14.82 | — |

These are medians on a short raw completion with ten prompt tokens, twelve greedy output tokens, FP32 KV and no prompt reuse. Switchyard excludes loading and warm-up. The [llama.cpp CPU build](https://github.com/ggml-org/llama.cpp/releases/tag/b13729) reports prompt evaluation and eleven decode steps, excluding sampling, across three process invocations. All produced the same trimmed continuation. Timing boundaries differ across engines. Longer prompts, sustained generation, output quality and a CUDA-enabled peer remain separate comparisons.

We also sent `Reply with OK.` twice over Chat Completions with temperature zero and an eight-token output limit. Both responses contained `OK.`. Client time fell from 1,128 to 96 ms as cached positions rose from zero to twelve. Appending that answer and `Now reply with YES.` reused twelve positions and returned `YES.`. This was a single service check, including first-request overhead.

## Dense model on Windows

Same host, [Qwen3-0.6B Q8_0](methodology.md#reference-artifacts), 64 repetitions of ` once` including the leading space, `--threads 4 --runs 5 --max-tokens 32`, FP32 KV. Automatic placement put 603.90 MiB on device, while the 256 MiB cap placed 255.40 MiB. Medians exclude loading and warm-up.

| Activations | Placement | Prompt tokens/s | First token ms | Decode tokens/s | Total ms |
| --- | --- | ---: | ---: | ---: | ---: |
| FP32 | CPU | 77.2 | 833.9 | 51.79 | 1,454.6 |
| FP32 | CUDA 256 MiB | 100.2 | 640.0 | 66.52 | 1,104.0 |
| FP32 | CUDA auto | 842.3 | 77.3 | 89.63 | 423.0 |
| Q8 | CPU | 212.3 | 306.3 | 62.23 | 814.0 |
| Q8 | CUDA 256 MiB | 231.5 | 278.2 | 77.59 | 677.4 |
| Q8 | CUDA auto | 835.1 | 77.9 | 87.75 | 432.7 |
