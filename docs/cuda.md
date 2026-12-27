# Experimental CUDA inference

Run a [Qwen3MoE](moe.md) GGUF larger than VRAM on a single NVIDIA GPU and the host CPU. The entire packed model still needs to fit in host memory alongside the active KV cache, any [prompt cache](prompt-cache.md) and working buffers. CPU is the default.

```sh
model=models/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf
switchyard plan "$model" --cuda-mib 6144
switchyard serve "$model" --cuda-mib 6144 --threads 8 --activations q8 --prompt-cache-mib 32 --monitor
```

Use `--cuda` to choose a weight budget from free memory on device 0. Either `--cuda-device N` or `--cuda-mib N` enables CUDA too. The latter caps **device weights plus optional device KV** in MiB. The example values reproduce one test. The runtime checks free memory after allocating the context, module and workspace, reserves the larger of 256 MiB or 10% of free memory, and honors any lower user cap. A missing driver, unsupported kernel or inability to fit a single projection group fails startup. `plan` reads metadata only. Check actual residency after loading the model.

See [CUDA decode measurements](cuda-decode.md) for the current projection and synchronization results. Earlier [MoE benchmarks](moe-performance.md) cover placement and prefill.

## How work is divided

- The [placement code](../src/Switchyard/Cuda/CudaExecution.cs) tries the vocabulary projection first, then attention and dense feed-forward projections in layer order. It fills remaining space with whole experts, visiting each layer before moving to the next expert ID by default. Groups that do not fit remain on CPU. [Other policies](placement.md) include contiguous layers, frequency and balanced placement. Adaptive placement exchanges experts between requests. Rolling placement exchanges experts during decode.
- The [backend](../src/Switchyard/Cuda/CudaBackend.cs) stores weights in one aligned allocation with separate device scratch and page-locked host staging buffers. [Kernels](../src/Switchyard/Cuda/Projection.cu) support F32, Q8_0, Q3_K, Q4_K, Q5_K and Q6_K and reuse each weight across up to four positions. Q8 activations round in blocks of 32 on device. Products accumulate in FP32.
- By default the CPU handles tokenization, normalization, attention over the KV cache, routing, reduction and sampling. Each mixed layer queues copies and computation for resident experts on one nonblocking stream. Their gate, up, SiLU product and down projections stay on the GPU. CPU experts can run while this work is pending. For a mixed layer, the CPU combines the results in routing rank order. When every selected expert is resident, the GPU reduces in that order and returns one vector per token. The [grouped kernels](../src/Switchyard/Cuda/CudaGrouped.cs) stage one normalized input per token, fuse gate, up and SiLU, and use a single down launch across resident experts. Prompt processing reuses weights for up to four tokens per tile. Q, K and V can share one launch.
- `bench` and `status --json` expose residency, launches, bytes moved and counts of expert assignments. An assignment is one selected expert for one token at one layer. Counters include warm-up, and transfer counters exclude the initial weight upload. Each service handles one generation at a time. CUDA cannot be combined with Metal or draft verification.

### Device attention

`--cuda-kv N` enables CUDA and reserves N FP32 positions per layer before placing weights. The [implementation](../src/Switchyard/Cuda/CudaAttention.cs) supports Qwen3 dense and MoE models with head width up to 256, no loop and N within the model context. At least one compatible layer must fit Q, K, V and output projections. With Q8 activations the QKV inputs must share the same rounding policy. Other layers and batches extending past N run host attention. No token is discarded. The service still allocates the full host KV.

The GPU applies per-head normalization, split-half RoPE and a tiled causal softmax over the prefix. Projected output and the new K/V rows return together. A new session or prefix hit can require re-uploading the matched history. This mirror favors consecutive decode steps. Check `kvBytes` and `attentionTokens` in CUDA stats. The latter counts token/layer pairs. `budget` is the remaining weight budget after reserving KV. In profiles, combined attention work is included in `proj`.

See the [matched runs](correctness.md#device-attention) before increasing the window. More positions can displace frequently used experts.

### Small inputs and expert uploads

For inputs of at most 64 KiB, a [staging kernel](../src/Switchyard/Cuda/Projection.cu) reads the mapped page-locked buffer directly and can round Q8 activations in the same launch. It copies tile descriptors and rank weights bit for bit. Larger inputs and systems without a mapped device address use asynchronous copies and a separate rounding kernel when needed. Results return via asynchronous copies in both cases. Transfer counters include the logical bytes read by the staging kernel.

The single-token kernels specialize Q8_0 and Q3_K projections and Q3_K, Q4_K or Q6_K expert tiles. The Q6_K path unrolls each 256-weight block as eight groups of 32 and retains the general kernel’s summation order. Multi-token projections and tiles with multiple assignments use the general kernels. A mixed F32 and quantized projection group still evaluates float matrices with unrounded input.

[Pageable weight uploads](https://docs.nvidia.com/cuda/cuda-driver-api/api-sync-behavior.html) can return before the device copy completes. Each ordinary [expert exchange](../src/Switchyard/Cuda/CudaAdaptive.cs) records an event on the default stream after the three copies. The nonblocking inference stream [waits on that event](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__STREAM.html) before consuming new weights. The initial bulk upload still synchronizes the context.

[Predictive prefetch](placement.md#predictive-prefetch) uses a separate nonblocking copy stream and up to 24 MiB of additional pinned host memory. The [transfer queue](../src/Switchyard/Cuda/CudaPrefetch.cs) records an event per uploaded expert. The compute stream waits before the first tile using that expert, including during graph replay and the next request's prefill. Busy staging memory causes the next prediction batch to be skipped. Disposal drains both streams before releasing the weight arena.

### Profiling and graphs

With `--profile`, [CUDA events](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EVENT.html) bracket the resident experts' stream work. The host separately times submission, CPU expert evaluation and the wait at the end of each layer with GPU assignments. The stream span can include idle time. The minimum overlap estimate sums the positive remainder after subtracting submission and wait time from each mixed layer's event span. The estimate includes idle periods and cannot establish device utilization. Capture a hardware trace to attribute time to individual transfers and kernels.

`CUDA decode` counts kernels per measured post-first-token step. [Decode windows](sustained-moe.md) show deltas for measured steps, including all uploads and the time spent changing placement. Aggregate CUDA counters include warm-up and prefill. Graph replays count separately and their constituent kernels still count towards launch totals. `--cuda-graphs` uses [stream capture](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__STREAM.html) and [CUDA Graphs](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GRAPH.html) on fixed single-token projections. The model reuses the same pinned buffers and weight addresses. Dynamic expert groups remain outside the graphs.

## Full model on Windows

The initial Coder measurements below used `10c9788`. See [updated measurements](moe-performance.md) for the newer scheduler, workspace and CUDA comparison.

The [pinned Coder GGUF](plan.md#reference-artifacts) contains 17,149 MiB of packed weights, including 15,552 MiB of experts. We tested all 48 layers on a Ryzen 7 5800X3D with an RTX 3080 10 GiB and driver 621.14. The model selected eight experts per layer. A 6 GiB cap placed 6,143.92 MiB of weights on device, including 1,940 of 6,144 layer-expert pairs. Device workspace used another 4.19 MiB. Of 32,256 assignments across warm-up and three runs, 9,620 ran on GPU and 22,636 on CPU.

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

Same host, [Qwen3-0.6B Q8_0](plan.md#reference-artifacts), 64 repetitions of ` once` including the leading space, `--threads 4 --runs 5 --max-tokens 32`, FP32 KV. Automatic placement put 603.90 MiB on device, while the 256 MiB cap placed 255.40 MiB. Medians exclude loading and warm-up.

| Activations | Placement | Prompt tokens/s | First token ms | Decode tokens/s | Total ms |
| --- | --- | ---: | ---: | ---: | ---: |
| FP32 | CPU | 77.2 | 833.9 | 51.79 | 1,454.6 |
| FP32 | CUDA 256 MiB | 100.2 | 640.0 | 66.52 | 1,104.0 |
| FP32 | CUDA auto | 842.3 | 77.3 | 89.63 | 423.0 |
| Q8 | CPU | 212.3 | 306.3 | 62.23 | 814.0 |
| Q8 | CUDA 256 MiB | 231.5 | 278.2 | 77.59 | 677.4 |
| Q8 | CUDA auto | 835.1 | 77.9 | 87.75 | 432.7 |

## Build and verification

The 64-bit Windows and Linux builds load the [CUDA Driver API](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EXEC.html) on demand. Use an NVIDIA driver and GPU that can load the embedded PTX 8.7 targeting SM 7.5. The checked-in PTX was compiled with [NVRTC](https://docs.nvidia.com/cuda/nvrtc/index.html) 12.8.93. The source lists an equivalent nvcc command. Only regeneration requires a toolkit. Linux x64 has been cross-published. Live GPU checks so far ran on Windows.

Set `SWITCHYARD_TEST_CUDA=1` on a CUDA host and run `dotnet test -c Release --filter FullyQualifiedName~CudaTests`. The [device tests](../tests/Switchyard.Tests/CudaTests.cs) check QKV and expert kernels against batch execution, small and large transfers, graph replay, mixed precision, full-residency ranking, adaptive swaps across cancelled and completed requests, rolling exchanges under a fixed weight cap, next-token predictions and reuse of prefetched slots after cancellation. The [projection probes](../tests/Switchyard.Tests/CudaProbe.cs) exercise all six matrix types with both activation modes, uneven row and token counts, and an 18 KiB cap fitting one of three synthetic experts. In the original five-format RTX 3080 run, the largest projection error was 1.43 × 10⁻⁶. All five hybrid tokens matched the CPU, with logit errors within 10⁻⁴.

On the dense model above, `Once upon a time` yielded the same first five greedy IDs on CPU, automatic placement and a 12 MiB cap. Across 151,936 logits at each step the maximum absolute difference from CPU was about 0.000020 for FP32 activations and 0.473 for Q8 activations. Use FP32 activations for numerical checks. Q8 can change decisions near ties.
