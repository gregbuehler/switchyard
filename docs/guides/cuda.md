# Experimental CUDA inference

Run a [Qwen3MoE](../architecture/moe.md) GGUF larger than VRAM on a single NVIDIA GPU and the host CPU. The entire packed model still needs to fit in host memory alongside the active KV cache, any [prompt cache](prompt-cache.md) and working buffers. CPU is the default.

```sh
model=models/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf
switchyard plan "$model" --cuda-mib 6144
switchyard serve "$model" --cuda-mib 6144 --threads 8 --activations q8 --prompt-cache-mib 32 --monitor
```

Use `--cuda` to choose a weight budget from free memory on device 0. Either `--cuda-device N` or `--cuda-mib N` enables CUDA too. The latter caps **resident weights, device KV and temporary expert slots** in MiB. The example values reproduce one test. The runtime checks free memory after allocating the context, module and workspace, reserves the larger of 256 MiB or 10% of free memory, and honors any lower user cap. A missing driver, unsupported kernel or inability to fit a single projection group fails startup. `plan` reads metadata only. Check actual residency after loading the model.

See [device attention](../benchmarks/correctness.md#device-attention) for the latest projection and synchronization measurements. Earlier [MoE benchmarks](../benchmarks/archive/moe-performance.md) cover placement and prefill.

## How work is divided

- The [placement code](../../src/Switchyard/Cuda/CudaExecution.cs) tries the vocabulary projection first, then attention and dense feed-forward projections in layer order. It fills remaining space with whole experts, visiting each layer before moving to the next expert ID by default. Groups that do not fit remain on CPU. [Other policies](placement.md) include contiguous layers, frequency and balanced placement. Adaptive placement exchanges experts between requests. Rolling placement exchanges experts during decode.
- The [backend](../../src/Switchyard/Cuda/CudaBackend.cs) stores weights in one aligned allocation with separate device scratch and page-locked host staging buffers. [Kernels](../../src/Switchyard/Cuda/Projection.cu) read [packed weights](../architecture/k-quants.md) including F16, BF16, Q2_K, Q4_0, Q4_1, IQ4_NL, IQ4_XS and self-contained GGML NVFP4 blocks in software and reuse each weight across up to four positions. Q8 activations round in blocks of 32 on device. Products accumulate in FP32.
- By default the CPU handles tokenization, normalization, attention over the KV cache, routing, reduction and sampling. Each mixed layer queues copies and computation for resident experts on one nonblocking stream. Their gate, up, SiLU product and down projections stay on the GPU. CPU experts can run while this work is pending. The [mixed reduction](#combining-cpu-and-gpu-experts) preserves routing rank order. When every selected expert runs on the GPU, it returns one vector per token. The [grouped kernels](../../src/Switchyard/Cuda/CudaGrouped.cs) stage one normalized input per token, fuse gate, up and SiLU, and use a single down launch across resident experts. Prompt processing reuses weights for up to four tokens per tile. Q, K and V can share one launch.
- `bench` and `status --json` expose residency, launches, bytes moved and counts of expert assignments. An assignment is one selected expert for one token at one layer. Counters include warm-up, and transfer counters exclude the initial weight upload. Each service handles one generation at a time. CUDA supports greedy [history lookup](cli.md) with fixed placement. External draft models, native NextN prediction and Metal output require separate execution modes.

### Combining CPU and GPU experts

After the CUDA stream finishes, the CPU reads GPU contributions directly from the pinned transfer buffer. Large batches split this work across the existing CPU workers by token. The next attention block can use the rest of the buffer while expert work is in flight.

For batched prompts, CUDA can also combine consecutive GPU experts **starting at rank zero**. With routes `GPU, GPU, CPU, GPU`, it can send the weighted sum of the first two experts and the last expert separately. The CPU adds its own contribution third and the last GPU contribution fourth. Combining all three GPU results would change FP32 rounding.

[RankPrefix](../../src/Switchyard/Cuda/RankPrefix.cs) picks one length per batch and layer. It maximizes the number of vectors saved across eligible tokens and requires at least 64 KiB of savings for the extra kernel launch. Other tokens keep their individual contributions. This runs automatically on mixed CUDA batches and leaves single-token graph replay unchanged. See [transfer measurements](../benchmarks/mixed-execution.md).

### Large MoE prompts

For long prompts on a discrete NVIDIA GPU, try `--cuda-moe-prefill N`. This experimental path uses large CUDA batches for prompt processing while keeping the ordinary batch size and placement policy for short inputs and generation. The [32K session](../benchmarks/repository-session.md#streamed-moe-prefill) used the following settings on one 10 GiB card.

```sh
switchyard serve "$model" --threads 8 --activations q8 --kv-cache f16 \
  --batch-size 128 --cuda-moe-prefill 8192 --cuda-kv 34816 --cuda-mib 7786 \
  --cuda-placement rolling --cuda-graphs --cuda-flash --monitor
```

- Choose a multiple of 32 from 128 to 8,192 that fits in the CUDA KV window. Start with 2,048 if memory is tight. The flag enables `--cuda-tensor-prefill` and requires FP16 device KV, Q8 activations and a regular batch of at least 16. The CUDA window must exceed 128.
- Use packed Q4_K expert matrices, Q8_0 attention projections, FP32 routers, normalized 128-wide heads with full split-half rotation, and model and expert widths divisible by 256. All attention projections must fit on the GPU. Check the actual tensor types with `plan`. A filename such as Q4_K_M alone cannot establish compatibility.
- Leave `--cuda-prefill-mib`, `--cuda-kv-experts` and `--cuda-routing` off. Layer loops and recurrent models are unsupported. As with other CUDA modes, leave space beyond the weight and KV cap for scratch and the driver.

At load time Switchyard times a private sequence on up to two layers. It compares the regular batch against streamed batches starting at 32 tokens and doubles the size up to the requested maximum. It takes the first size with at least 10% lower median time per token over three samples. If none wins, prefill stays on the regular path. The two staging buffers and scratch remain allocated. This is a startup estimate sensitive to load and expert placement. Set `--cuda-moe-min N` from 32 through the selected batch size to skip the probe and fix the cutoff. Positions outside the CUDA window and short tails use ordinary execution.

With streamed prefill enabled, the [scheduler](../../src/Switchyard/Cuda/MoePrefill.cs) checks how many **new** prompt positions fit inside the device KV window. A cached prefix saves work but still occupies positions in that window. One request can use both execution paths.

```mermaid
flowchart TD
    accTitle: Scheduling a prompt with streamed MoE prefill
    accDescr: Beginning after any cached prefix, the scheduler runs large batches while enough new positions fit inside the GPU KV window. Ordinary prefill handles any remainder. Generation uses the regular placement policy.
    count["Count new tokens inside the GPU window"] --> fit{"At least the cutoff?"}
    fit -->|Yes| batch["Stream one CUDA batch"]
    batch --> count
    fit -->|No| regular["Use regular prefill for any remaining tokens"]
    regular --> decode["Generate the answer"]
```

When sizing `--cuda-kv`, include chat formatting and room for generation. A small overrun can be expensive. In the [context test](../benchmarks/fidelity.md#independent-context-checks), a prompt exceeded the window by 496 positions. Increasing the window and the GPU budget cut that request from 208 s to 15 s and changed one of 64 answers.

#### Projection precision

Add `--cuda-moe-precision f16` to use half-precision operands for the large streamed projections. Keep `--activations q8` for the regular path. Set `--cuda-moe-min 512` to reproduce the better-scoring configuration in the [quality comparison](../benchmarks/fidelity.md#projection-precision). Automatic calibration can choose a different cutoff on each launch. Both modes load the same packed GGUF file.

| Setting | Streamed projections | Ordinary prompt batches and decode |
| --- | --- | --- |
| `q8` (default) | Round activations in groups of 32. Multiply integer fragments with per-group scale and minimum correction. | Q8 activations |
| `f16` | Expand the active weight tiles and activations to FP16. Multiply on Tensor Cores and accumulate in FP32. | Q8 activations |

The [scheduler](../../src/Switchyard/Cuda/MoePrefill.cs) groups assignments by expert. The CPU selects experts from FP32 logits. The [CUDA pipeline](../../src/Switchyard/Cuda/MoePipeline.cs) uses resident weights directly and alternates between two staging buffers for the rest. Each holds up to 16 experts with a pinned host counterpart. A second stream transfers weights while the first executes the previous group. Both [projection paths](../../src/Switchyard/Cuda/MoePrefill.cuh) reduce expert contributions in routing order. Host KV stays available for prefix reuse and fallback.

#### Memory and monitoring

On a model with a resident output projection large enough for both banks, Switchyard uses the first part of that projection for staging. The vocabulary is idle while prefill processes layers. The server restores those bytes from the host weights before releasing the GPU lock, including after cancellation. If the projection is too small or off device, Switchyard reserves dedicated staging inside `--cuda-mib`. On the measured Coder model, sharing saved 81 MiB inside the cap and preserved 32 more resident experts. Device scratch outside the cap at 8,192 positions was 859 MiB for Q8 and 919 MiB for FP16.

Check `switchyard top` or `status --json` for the cutoff, precision and activity. The CUDA fields `moePrefillTokens`, `moePrefillBytes` and `moePrefillGroups` count completed prompt positions, uploaded expert bytes and groups across all layers. `moeSharesOutput` indicates whether the banks share the vocabulary projection. `moeRestoredBytes` counts additional transfers to restore it. Choosing a different precision or placement can change answers.

### Temporary expert uploads

`--cuda-prefill-mib N` reserves N MiB of GPU memory before placing permanent weights, plus an equal amount of pinned host memory. Use a routed model, a non-looping plan and a prompt batch size of 16 to 512. The reservation must hold at least one complete expert. A larger batch increases activation and scratch memory. Moving an expert between CPU and GPU can change rounding, routing and generated tokens. Check the [long-form results](../benchmarks/cuda-experts.md) before enabling this for a workload.

With `--cuda-prefill-mib` alone, the [scheduler](../../src/Switchyard/Cuda/CudaExpertStreaming.cs) counts assignments to CPU experts for each layer of a prompt batch. It stages the most frequently selected experts with at least 16 uses, breaking ties by lower ID. Each slot holds all three projections, including alignment. One contiguous upload on the compute stream precedes the grouped kernels. The slots expire after this layer. Decode uses the original placement.

Watch `streamedExperts`, `streamedAssignments` and `streamedBytes`. They count uploads, the token assignments those uploads served and the bytes transferred including alignment. If the counter stays at zero, the reserved memory can still displace permanent experts. Compare first-token latency and decode separately.

#### Adaptive prefill

Add `--cuda-prefill-adaptive` to the same reservation to let Switchyard skip an upload or reuse a temporary expert. Compare all three configurations with the same prompt, model, placement, KV window and batch size.

```sh
prompt=$(python3 -c "print(' once' * 2048)")
probe_prefill() {
  switchyard bench "$model" "$prompt" --batch-size 512 --threads 8 --activations q8 \
    --cuda-mib 7168 --cuda-kv 4096 --max-tokens 48 --runs 2 --profile "$@"
}
probe_prefill
probe_prefill --cuda-prefill-mib 128
probe_prefill --cuda-prefill-mib 128 --cuda-prefill-adaptive
```

The [adaptive scheduler](../../src/Switchyard/Cuda/AdaptivePrefill.cs) measures CPU work, GPU work, packing into pinned memory and host-to-device transfer for each eligible combination of gate, up and down weight types. It uses real expert weights with synthetic inputs. Two warm-ups precede five timing samples. The medians stay fixed until the next model load. `plan` estimates residency without running calibration.

At each layer Switchyard estimates how much work will remain on the CPU and on the GPU. The estimate includes resident experts, partially occupied four-position GPU tiles and the projections of the next attention block during paired prefill. It ranks candidates by estimated CPU time saved after packing, then compares the predicted finish time of each prefix with doing no uploads. Each new slot needs at least 16 uses. The engine submits each copy as soon as its pinned buffer is ready so the next expert can be packed during the transfer.

The second batch in a [paired prefill](#device-attention) can reuse the first batch's slots in the same layer. Reused slots have no transfer cost and can serve fewer than 16 assignments. A different session or layer cannot reuse these addresses. Permanent placement and decode never use temporary slots.

The scheduler estimates costs. A different calibration, placement or batch size can change where a projection executes and therefore its rounding. Compare token hashes and complete responses as well as latency. The [Q4 and Q6 measurements](../benchmarks/cuda-experts.md#adaptive-prefill) show why output checks matter. The full slot reservation still counts against available VRAM, even when every upload is skipped.

`bench --profile` reports per-format costs and `status --json` exposes the following counters under `cuda`. The counters include inference warm-up and exclude calibration. `top` and `status` show the slot budget and cumulative uploads. Adaptive mode also shows reuse and skip counts.

| Field | Meaning |
| --- | --- |
| `adaptivePrefill`, `prefillCalibrationMs` | Whether the policy is enabled and the time spent measuring costs at load |
| `prefillSkipped` | Eligible candidates left on the CPU, including those beyond slot capacity |
| `prefillReused`, `prefillReusedAssignments` | Slot hits and token assignments served from the preceding batch without another upload |
| `streamedBytes`, `streamedExperts`, `streamedAssignments` | Transferred bytes, new uploads and assignments to those new uploads. Reused assignments are counted separately. |

### Borrowing unused KV space

For a routed model with a large device window, try `--cuda-kv-experts` alongside `--cuda-kv N` and `--batch-size 128`. It requires a batch size of at least 16. Use it separately from `--cuda-prefill-mib`. The [cache](../../src/Switchyard/Cuda/KvExpertCache.cs) shares the existing GPU reservation. It adds one pinned host buffer for uploads, bounded by the smaller of one layer’s KV allocation and four of the largest expert slots.

Each layer fills whole slots from the end of its own KV history. A prompt block can admit a CPU expert with at least 16 assignments. The busiest misses get priority when there is competition for slots. Later batches and prompts may reuse those copies, even if only one token needs them. Decode keeps its normal placement. Prefix restoration and new KV writes evict overlapping slots first. A shorter session can refill that space. No history is truncated.

`switchyard top` shows the bytes currently borrowed, uploads and slot hits. Permanent expert counts exclude these copies. The extra work can hurt when attention already saturates the GPU. Changing the CPU/GPU split can change FP32 rounding and subsequent tokens. Compare output as well as wall time on the same prompts.

### Device routing

`--cuda-routing` places the FP32 router and an address table beside the experts of fully resident layers when space permits. It requires at least one such layer and at most 32 active experts per token. Use a static placement such as `contiguous`. Round-robin can leave all layers partially resident. Preview the budget with `plan` and an explicit `--cuda-mib`.

For a single token, the [router kernel](../../src/Switchyard/Cuda/DeviceRouter.cuh) ranks logits, breaks ties by lower expert ID and builds the input table for the grouped kernels. The host receives the selected IDs and weights for route tracing. Multi-token batches and other layers use host routing. Device reductions can change close scores and generated tokens. `deviceRoutes` counts actual token/layer dispatches.

### Device attention

`--cuda-kv N` enables CUDA and reserves N positions per layer before placing weights. The [implementation](../../src/Switchyard/Cuda/CudaAttention.cs) supports Qwen3 dense and MoE models with head width up to 256, no loop and N within the model context. At least one compatible layer must fit Q, K, V and output projections. With Q8 activations the QKV inputs must share the same rounding policy. Other layers and batches extending past N run host attention. No token is discarded. The host retains a complete history using shared prompt pages and a private suffix.

The GPU applies per-head normalization, split-half RoPE and a tiled causal softmax over the prefix. Projected output and the new K/V rows return together.

**Storage precision.** The default is `--kv-cache f32`. With `--kv-cache f16`, [device history](../../src/Switchyard/Cuda/HalfKv.cuh) and host history both use half the space. The current query still reads its own FP32 key and value. Earlier positions use rounded history, including earlier rows in the same batch. Computation stays in FP32. Restoring a cached prefix transfers half as many bytes. The regular download of new keys, values and projected output stays FP32. Q8 history requires host attention.

**Grouped prefill.** For 128-wide heads the [grouped kernel](../../src/Switchyard/Cuda/GroupedAttention.cuh) can share each key and value load among two or four query heads with the same KV head. Each warp scores two keys. A lane evaluates two partial sums and combines them locally before four half-warp reductions. This preserves each query’s causal mask and summation order, including the last unpaired key. Batches need at least 640 query heads across all positions for pairs and 1,280 for groups of four. If the group size does not divide the number of query heads per KV head, the dispatcher tries a smaller group.

**Ordered decode.** For a single token with 128-wide heads and at least 512 preceding tokens, [device attention](../../src/Switchyard/Cuda/CudaAttention.cs) can score 128-key tiles in parallel. A second kernel starts loading the values for each complete tile before computing its softmax. It still visits scores and accumulates values in context order, rounding the running sum before the next multiply-add. A partial final tile loads only valid positions. Scores occupy the unused end of the existing projection workspace. The fused path handles shorter histories, other head widths, batches and any case where the score tiles exceed the workspace or CUDA grid limit. Both paths use the entire causal prefix. See the [4K benchmark](../benchmarks/coder-longform.md#cuda-with-a-4k-prompt) for measured costs.

**Experimental Tensor Core prefill.** Add `--cuda-tensor-prefill` with `--kv-cache f16`, `--cuda-kv` above 128, a batch size of at least 16 and 128-wide heads. The [kernel](../../src/Switchyard/Cuda/TensorPrefill.cuh) processes 16 query rows for a shared KV head at a time. It splits the history across warps and combines the partial softmax results in FP32. The matrix inputs round to FP16, including queries, attention weights and the current key and value. This can change generated text. Check [numerical and task results](../benchmarks/fidelity.md) before adopting it.

Batches with fewer than 16 new positions or fewer than 128 prior positions use the ordered path. Decode keeps its own kernel. The device scratch allocation accommodates at least two partial results per row for a full batch and reuses existing workspace when available. Check `cuda.tensorPrefillTokens` in server status for the number of token-layer pairs that took this path.

**Experimental Flash-Decoding.** Add `--cuda-flash` with 128-wide heads and a device window of at least 513 positions. Starting at 512 previous positions, the [split kernel](../../src/Switchyard/Cuda/FlashDecode.cuh) computes a maximum, softmax mass and weighted value vector for each 64-key chunk. A second kernel rescales and merges them in a fixed order. This uses the full prefix, but changes floating-point rounding and can alter expert selection and output. It works with either KV precision. If the partial results exceed available scratch or the grid limit, the engine falls back to ordered attention. See the [kernel and model checks](../benchmarks/cuda-attention.md).

To compare on your model, keep the same prompt, GPU budget and thread count. The following runs use an uncached prompt long enough to exercise both paths.

```sh
prompt=$(python3 -c "print(' once' * 4096)")
switchyard bench "$model" "$prompt" --cuda-mib 7168 --cuda-kv 6144 --batch-size 128 --max-tokens 128 --runs 3 --profile
switchyard bench "$model" "$prompt" --cuda-mib 7168 --cuda-kv 6144 --batch-size 128 --max-tokens 128 --runs 3 --profile --cuda-flash
```

Repeat both commands with `--kv-cache f16` to isolate precision. A smaller KV reservation can change which experts fit even under the same GPU budget.

During single-token decode, [CPU read-ahead](../../src/Switchyard/Cpu/ExpertReadAhead.cs) can use the time spent waiting on CUDA to warm likely host experts. Below 1,024 prior positions it runs only with `--cuda-graphs` and considers up to two experts. It requires AVX2, Q8 activations, at least two workers and packed expert weights. At longer contexts it considers up to four experts. Both paths cover at most 2 MiB per worker and 16 MiB per layer. As the KV scan grows, the CPU has more time to retry cache hints that may be dropped under load. The [hint interval](../benchmarks/cpu-bandwidth.md) starts at 32 bytes, falls to 16 bytes at 1,024 prior positions and reaches 8 bytes at 4,096. This changes the number of hints for each cache line while keeping the same weight budget. Wrong guesses can add host memory traffic. The hints leave GPU placement, transfer counters and the final router unchanged. Profile time in `proj` includes this overlap.

For routed models with GPU attention in every layer and at least one expert on the CPU, [paired prefill](../../src/Switchyard/Cuda/CudaPrefill.cs) interleaves two full prompt batches inside the CUDA KV window. In each layer the first batch commits its keys and values before the second batch uses them. During CPU expert evaluation the same CUDA stream can run attention for the other batch after finishing the current expert downloads. The next batch uses spare space in the pinned buffer. If that space is too small or the GPU needs a prefix restored while uploads are pending, attention runs separately. A partial batch and any unpaired final batch follow the usual path.

Pairing adds one batch of host activations. Expert scratch, device workspace and the KV reservation stay the same. The [CUDA prefill test](../../tests/Switchyard.Tests/CudaTests.cs) checks the overlap, the buffer limit, cancellation and exact agreement with processing successive blocks through the prompt cache.

When the GPU still holds a [prompt cache](prompt-cache.md) snapshot, the next session can skip uploading the shared rows. Each layer checks the snapshot identity and shared length. Matching token IDs alone cannot establish that the KV bytes are identical. A different branch, intervening session or invalidated mirror can require a partial or full upload. Check `kvBytes` and `attentionTokens` in CUDA stats. The latter counts token/layer pairs. In `status --json` and task reports, `cuda.flashDecode` records the requested mode. The `flashTokens` and `groupedAttentionTokens` counters count only the token/layer pairs that actually used each kernel, including warm-up. `budget` is the remaining weight budget after reserving KV and temporary expert slots. In profiles, combined attention work is included in `proj`.

On Windows with an RTX 3080, a Qwen3-0.6B Q8_0 run used 1,024 repetitions of ` once`, four CPU threads, FP32 activations and `--cuda-mib 1200 --cuda-kv 1200 --prompt-cache 1100 --runs 3 --max-tokens 8`. With the same model resident, each warm request avoided uploading 224 MiB. Including the cold warm-up, total uploads fell from 918.27 to 246.27 MiB. Median warm request time went from 161.0 to 104.5 ms. At that revision first-token time stayed near 52 ms. [Sharing the host pages directly](../benchmarks/cache-reuse.md#shared-host-pages) subsequently removed that prefix copy. These short repeated prompts isolate transfer cost.

See the [matched runs](../benchmarks/correctness.md#device-attention) before increasing the window. More positions can displace frequently used experts.

### Small inputs and expert uploads

For inputs of at most 64 KiB, a [staging kernel](../../src/Switchyard/Cuda/Projection.cu) reads the mapped page-locked buffer directly and can round Q8 activations in the same launch. It copies tile descriptors and rank weights bit for bit. Larger inputs and systems without a mapped device address use asynchronous copies and a separate rounding kernel when needed. During graph replay the same kernel can write attention and expert results of up to 64 KiB to mapped host memory. The stream still synchronizes before the CPU reads the results. Larger transfers and unmapped buffers use asynchronous copies. Transfer counters include the logical bytes the kernel reads or writes.

The single-token kernels specialize Q8_0, Q3_K, Q4_K and Q6_K projections and expert tiles. Batched Q4_K and Q6_K projections, including QKV and grouped experts, unpack each weight once for up to four positions. Each warp processes a 256-weight block in eight groups of 32, keeping the single-token accumulation order. Gate and up read routed input positions. Down reads the assigned intermediate slots. A partial tile can reuse its first valid input for unused positions and writes only real results. See the [kernel measurements](../benchmarks/residency-and-lookup.md#cuda-prefill). A mixed F32 and quantized projection group still evaluates float matrices with unrounded input.

[Pageable weight uploads](https://docs.nvidia.com/cuda/cuda-driver-api/api-sync-behavior.html) can return before the device copy completes. Each pageable [expert exchange](../../src/Switchyard/Cuda/CudaAdaptive.cs) records an event on the default stream after the three copies. The nonblocking inference stream [waits on that event](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__STREAM.html) before consuming new weights. The initial bulk upload still synchronizes the context.

[Rolling and smoothed placement](placement.md#rolling-placement-for-long-responses), cost-based placement and [predictive prefetch](placement.md#predictive-prefetch) use a separate nonblocking copy stream and up to 24 MiB of pinned host memory. Each exchange packs the gate, up and down matrices into a single upload and reuses the outgoing expert's VRAM slot.

For rolling, smoothed and cost placement, one [background worker](../../src/Switchyard/Cuda/ExpertUploadWorker.cs) packs and submits replacements while decode starts the next token. It starts on the first exchange when the staging buffer holds at least 64 KiB. Smaller buffers use the calling thread. The placement policy still chooses the same experts in the same order. If pinned memory is unavailable or an expert exceeds the buffer limit, the existing pageable upload path applies.

The [transfer queue](../../src/Switchyard/Cuda/CudaPrefetch.cs) protects the first use of a new expert, including graph replay and a later request's prefill. The caller waits until the worker records that expert's event. The compute stream then waits on the event for the actual transfer. Cancellation leaves accepted replacements in place. Before reusing staging memory the backend waits for all submissions and drains the copy stream. Disposal joins the worker before releasing GPU resources.

Predictive prefetch still packs on the calling thread and can skip a batch if the copy stream is busy. Only predictive transfers count toward prefetch statistics.

### Profiling and graphs

For rolling placement, `placement/step` measures foreground scheduling time, including any wait to reuse staging memory. Waiting for a new expert at first use falls under expert execution. Compare [total decode time](../benchmarks/mixed-execution.md#background-expert-uploads) to account for both.

With `--profile`, [CUDA events](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EVENT.html) bracket the resident experts' stream work. The host times submission, the remaining CPU work after submission and the wait at the end of each layer with GPU assignments. With graphs enabled, workers can start dynamically scheduled CPU rows while the calling thread submits GPU experts. That part of CPU execution falls within the submission interval. The stream span can include idle time. The minimum overlap estimate sums the positive remainder after subtracting submission and wait time from each mixed layer's event span. The estimate includes idle periods and cannot establish device utilization. Capture a hardware trace to attribute time to individual transfers and kernels.

`CUDA decode` counts kernels per measured post-first-token step. [Decode windows](../benchmarks/archive/sustained-moe.md) show deltas for measured steps, including all uploads and the time spent changing placement. Aggregate CUDA counters include warm-up and prefill. Graph replays count separately and their constituent kernels still count towards launch totals. `--cuda-graphs` uses [stream capture](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__STREAM.html) and [CUDA Graphs](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__GRAPH.html) for single-token [projections, attention and expert groups](../../src/Switchyard/Cuda/CudaGraphs.cs). Host routing rewrites the pinned descriptors for each selection. Captures are reused by shape and activation rounding policy. Device-routed layers each capture their own router and table. `expertGraphReplays` and `attentionGraphReplays` count subsets of `graphReplays`. Batched prefill stays outside capture.

With `--cuda-kv`, a graph covers the input upload, QKV projection, attention, output projection and result transfer. Each replay reads a new token position and rotation. The ordinary, split and Flash-Decoding paths use separate graphs per layer and activation policy. The split paths round the launch grid up to the next power of two, capped at 65,535 blocks along the tile axis. Extra blocks exit before reading history. The active blocks keep the original offsets and reduction order. This bounds graph count as the context grows. First use of a new grid incurs capture cost. KV restoration, host history updates and fallback beyond the device window still run outside the graph.

## Measurements

See [sustained decode with attention graphs](../benchmarks/cuda-graphs.md), [expert streaming and routing](../benchmarks/cuda-experts.md) and [early Windows CUDA measurements](../benchmarks/cuda-windows.md) for the test setups, results and limitations.

## Build and verification

The 64-bit Windows and Linux builds load the [CUDA Driver API](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__EXEC.html) on demand. Use an NVIDIA driver and GPU that can load the embedded PTX 8.7 targeting SM 7.5. The checked-in PTX was compiled with [NVRTC](https://docs.nvidia.com/cuda/nvrtc/index.html) 12.8.93. The source lists an equivalent nvcc command. Only regeneration requires a toolkit. Linux x64 has been cross-published. Live GPU checks so far ran on Windows.

Set `SWITCHYARD_TEST_CUDA=1` on a CUDA host and run `dotnet test -c Release --filter 'FullyQualifiedName~CudaTests|FullyQualifiedName~CudaAttentionGraphTests|FullyQualifiedName~FlashDecodeTests|FullyQualifiedName~GroupedAttentionTests|FullyQualifiedName~HalfKvTests|FullyQualifiedName~CudaRoutingTests|FullyQualifiedName~ExpertStreamingTests|FullyQualifiedName~AdaptivePrefillTests|FullyQualifiedName~LookupTests'`. The [device tests](../../tests/Switchyard.Tests/CudaTests.cs) check QKV and expert kernels against batch execution, small and large transfers, graph replay, mixed precision, full-residency ranking, adaptive swaps across cancelled and completed requests, rolling exchanges under a fixed weight cap, next-token predictions and reuse of prefetched slots after cancellation. The [projection probes](../../tests/Switchyard.Tests/CudaProbe.cs) exercise the supported matrix types with both activation modes, uneven row and token counts, and an 18 KiB cap fitting one of three synthetic experts. In the original five-format RTX 3080 run, the largest projection error was 1.43 × 10⁻⁶. All five hybrid tokens matched the CPU, with logit errors within 10⁻⁴.

On the [dense Qwen3 fixture](../benchmarks/cuda-windows.md#dense-model-on-windows), `Once upon a time` yielded the same first five greedy IDs on CPU, automatic placement and a 12 MiB cap. Across 151,936 logits at each step the maximum absolute difference from CPU was about 0.000020 for FP32 activations and 0.473 for Q8 activations. Use FP32 activations for numerical checks. Q8 can change decisions near ties.
