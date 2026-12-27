# Switchyard design

Switchyard is a C# inference engine for laptops, desktops, and servers. An application should be able to discover a model, send chat history, stream an answer, and use functions when the model supports them. The same client contract applies whether inference runs on a CPU, on a GPU, or across both. Running a mixture-of-experts (MoE) model larger than device memory is the first hybrid performance goal.

**Current state.** The [CLI and HTTP host](../README.md#serve-and-observe) support raw completion models and [multi-turn Qwen3 chat](../README.md#qwen3-thinking-and-answer-quality) on CPU. The host accepts one active generation. The [experimental Metal benchmark](../README.md#experimental-metal-projection) offloads the vocabulary projection. The switchable Qwen3 adapter supports [function calls](http-api.md#function-calling). [Experimental CUDA serving](cuda.md) places shared projections and whole experts on a single GPU. Optional [device attention](cuda.md#device-attention) shares their memory budget. The [implementation plan](plan.md) gives the evidence required at each step.

## Scope and constraints

- **Runtime ownership.** Implement GGUF loading, tokenization, model execution, CPU kernels, sampling, and placement in C#. Use vendor libraries and device kernels for GPU work. Use llama.cpp as an external reference for correctness and timing only.
- **Execution modes.** The [CLI](cli.md) runs models in process by default. With `--remote` it acts as an HTTP client of an existing service. Either host can use any supported CPU or GPU placement.
- **Initial workload.** Optimize for one interactive user, one loaded model, and one active generation per process. The first HTTP release can run entirely on CPU. Verify CUDA on Windows and Linux from the first GPU milestone.
- **Portability.** Choose placement from the model, available memory, and supported operations. Keep CUDA types behind the execution boundary. ROCm, broader Metal support, multiple GPUs, and concurrent batching are later options.
- **Compatibility.** Target a documented subset of OpenAI Chat Completions. Exercise the contract with raw HTTP requests, an OpenAI SDK, and an independent application. An Anthropic Messages adapter can reuse the same runtime later.

## From a request to a token

The standalone CLI and HTTP host share the [generation session](../src/Switchyard/GenerationSession.cs). Model weights persist across requests. Each request gets its own mutable state so a cancelled turn cannot affect the next one.

| Lifetime | Owner | Responsibilities |
| --- | --- | --- |
| Model | Loader and model implementation | Validate GGUF metadata and tensor shapes, own the weight storage, tokenizer, chat format, and stop token IDs. |
| Model | Execution plan | Resolve target and optional draft operations, assign weights and operations to devices, reserve memory for the configured context, and own device buffers and transfer resources. |
| Request | Generation session | Own token position, target and optional draft key/value (KV) caches, scratch space, sampling state, incremental text decoder, and cancellation. |
| Invocation | CLI or HTTP adapter | Translate input, consume incremental output, and format the final stop reason and usage. |

**CPU buffer ownership.** A [matrix](../src/Switchyard/WeightMatrix.cs) owns either FP32 values or [packed GGUF blocks](k-quants.md). The [loader](../src/Switchyard/Gguf.cs) reads packed matrices directly and expands only the selected token row for embedding lookup. The vocabulary projection can reuse the same matrix. Normalization vectors stay in FP32. The optional expanded loader converts blocks in batches.

**Attention and history.** Each active layer has its own [KV cache](../src/Switchyard/KvCache.cs) ordered by head, position and channel. A first pass commits its keys and values after key normalization and rotation. The current token stays in FP32. A replay uses scratch space and leaves committed history intact. With `--kv-cache f16`, past entries expand into per-worker scratch as needed. Non-finite half entries fail the request.

When a KV head serves an even number of vector-aligned queries, [paired attention](../src/Switchyard/Attention.cs) reads four consecutive positions for both queries together. Other shapes use individual heads. Matrix workers split whole groups for longer histories, preserving the reduction order within each head. See the [timings and score comparisons](attention.md).

**Experimental Metal output.** On Apple silicon, `bench --metal-output` creates a [model-owned Metal projection](../src/Switchyard/Metal/MetalOutput.cs) with its own packed weight copy. The CPU still handles the decoder layers, KV cache, optional activation quantization and greedy selection. Each sample submits one [compute kernel](../src/Switchyard/Metal/Output.metal) through a [native bridge](../src/Switchyard/Metal/Bridge.m) and waits for the full logits. [Sustained decode measurements](sustained-decode.md) include this wait.

**Matrix products.** The [session workspace](../src/Switchyard/CpuMatVec.cs) groups projections that consume the same input. Each worker writes a disjoint range of whole rows for each matrix. The model starts its [workers](../src/Switchyard/CpuWorkers.cs) on the first parallel product. The calling thread handles the first range and waits for all workers before reusing an input. Workers park when idle. Disposing the model stops and joins them. The [kernels](../src/Switchyard/CpuKernels.cs) use AVX2, ARM64 NEON or scalar code. Vector loads require a validated shape and a complete block. Float products can differ by roundoff across kernels. Changing the thread limit preserves the reduction order within each row.

**ARM64 packing.** On little-endian ARM64 with NEON, the loader [interleaves Q8_0 blocks](../src/Switchyard/WeightMatrix.cs) across eight rows at a time. Workers process whole groups, reusing an input block across eight independent sums. Embedding lookup follows the same layout, so tied output weights still share one allocation. The loader keeps row-major storage if the row count is indivisible by eight or if Q8 activations need a scalar dot product. See the [Apple silicon measurements](apple-silicon.md) for load cost and decode speed.

**Optional Q8 input.** Quantize each 32-value activation group once per shared input, using the peak absolute value divided by 127 as the FP32 scale. All-zero groups produce zero codes. Signed products accumulate into int32 before applying both scales. ARM uses the dot-product extension when present and falls back to scalar for this operation. AVX2 widens both operands before the pairwise multiply-add. This option can change logits. The [decode comparison](decode-comparison.md) records speed and numerical checks.

**Load once.** Read the tensor directory before allocating weights. Validate block sizes, offsets, bounds, and required tensors with checked 64-bit arithmetic. Resolve the architecture and a feasible device plan before loading. Keep large weights packed in mapped or bounded storage. A backend can unpack tiles into reusable scratch. Use the existing expanded FP32 path as a small-model reference.

**Prefill.** For chat, render the selected model's template once. Tokenize the complete prompt and check the context budget including requested output. Process the prompt into the session's KV cache. The final prompt position produces the first logits. The [CPU evaluator](../src/Switchyard/BatchForward.cs) batches consecutive positions and shares weight tiles across them. Each position quantizes once per projection group (Q/K/V or gate/up). Commit the block's K/V before attention. Each query reads only earlier positions and uses its own current K/V at FP32 precision. This preserves serial semantics even with FP16 history. Use `--batch-size 1` as the reference. In an MoE layer, group prompt tokens by selected expert and scatter weighted results back to their original positions.

**Decode.** Each [session](../src/Switchyard/GenerationSession.cs) owns its [sampler](../src/Switchyard/Sampler.cs), repetition state, optional seed, KV and UTF-8 decoder. Greedy selection needs no probability buffer. With a small top-k, keep a bounded heap and compute probabilities over the surviving IDs. Strip a leading Qwen3 thinking block before matching user stops. CLI, JSON and SSE consume the same pieces of visible text. Count all sampled tokens against the budget, including reasoning and end markers. Cancellation during prefill or decode discards the session.

**Follow-up turns.** Start each request from its supplied history. The optional [prompt cache](../src/Switchyard/PromptCache.cs) belongs to a single loaded model and shares immutable pages across a [bounded set of entries](prompt-cache.md). Match the key and rendered token IDs, copy the common prefix into request-owned KV and evaluate the suffix. A complete hit restores the final normalized activation. A shorter prompt replays its last token if that activation is unavailable. Publish a prompt only after prefill succeeds. With [continuation caching](prompt-cache.md#completed-answers), a completed direct chat answer may publish a second snapshot. Budget for the active session and temporary overlap of the old and new snapshots. See [measured reuse](prefill.md).

**Reasoning effort.** Derive the [thinking ceiling](cli.md#effort) from the effective output allowance after prompt validation. A large context window alone should never lengthen a response. The Qwen3 adapter can force a short transition and closing token at the ceiling, with both included in usage. A natural early close releases the unused allowance for visible text. Evaluate these policies on correctness, time and generated tokens per successful task.

## HTTP service

The [HTTP API proposal](http-api.md) specifies `GET /v1/models` and `POST /v1/chat/completions`. The host publishes a stable model ID after validation, placement, and warm-up. Clients supply conversation history and generation settings. Paths, memory budgets, and execution plans belong to the host. Deployment remains open.

The HTTP adapter maps messages, function definitions, and options to a request the runtime understands. The model adapter renders its template and parses model-specific output into text and complete function calls. The HTTP adapter serializes those events as JSON or a stream. The client executes any chosen function and returns its result with the next request. Model-specific delimiters stay inside the model adapter. [Example Coder format](https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct)

The service can publish [read-only status snapshots](cli.md#status-snapshots) for local and remote observers. The execution plan supplies effective settings and memory budgets. Runtime counters supply measured utilization. Monitoring remains independent of generation and the OpenAI-compatible API.

## Model support

TinyStories has a 128-token context and serves as the fast smoke fixture. [Qwen3-0.6B Q8_0](../README.md#benchmark-qwen3-06b) is the default CPU benchmark. For text chat, the [Qwen3 adapter](../src/Switchyard/QwenTurn.cs) implements the switchable template in C#, including tool definitions, calls and results. The direct-only Coder template supports text chat. The HTTP host applies it automatically and falls back to one raw user message for completion-only models. Local raw runs preserve the supplied text.

The [dense forward pass](../src/Switchyard/DenseModel.cs) reads key and value lengths from [GGUF metadata](../src/Switchyard/DenseConfig.cs). Qwen3-0.6B has 128 values per head. Its query projection and attention result each span 2,048 values while the residual stream holds 1,024. Apply per-head Q/K RMS normalization before rotating pairs from the two halves of each head. Llama GGUF uses adjacent pairs. [Qwen3 configuration](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/config.json) · [Coder configuration](https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct/blob/main/config.json) · [Attention implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3/modeling_qwen3.py)

| Target | Layers | Residual width | Query heads × width | KV heads × width | Feed-forward |
| --- | ---: | ---: | ---: | ---: | --- |
| Qwen3-0.6B | 28 | 1,024 | 16 × 128 | 8 × 128 | Dense |
| Qwen3-Coder-30B-A3B-Instruct | 48 | 2,048 | 32 × 128 | 4 × 128 | 8 of 128 experts per layer |

Both Qwen [reference GGUFs](plan.md#reference-artifacts) use the `gpt2` tokenizer family with the `qwen2` pre-tokenizer. The [Qwen tokenizer](../src/Switchyard/QwenTokenizer.cs) applies NFC normalization, splits text using the [published pattern](https://huggingface.co/Qwen/Qwen3-0.6B/blob/main/tokenizer.json), and performs byte-level BPE using the GGUF merge ranks and special tokens. The 0.6B model shares its embedding and output matrix. Coder supplies a separate output matrix and requires MoE support.

**Routing belongs to the model.** For Coder, the router scores 128 experts, selects the top eight, and renormalizes their probabilities. Each selected expert applies gate, up, and down projections. Combine the weighted outputs once before the residual addition. Placement determines where those exact experts run. A cache miss must preserve the selected experts and their weights. [Qwen3 MoE implementation](https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_moe/modeling_qwen3_moe.py)

## Optional inference controls

Resolve the target before choosing devices. The default preserves the original layers and routing. A user can explicitly select a different target by reducing the expert count, skipping blocks, or repeating a range with damped updates. Treat layer collapse as a new model artifact. Keep all of these choices outside automatic placement.

Speculative decoding can use a cheaper path through the same weights. Even when the draft uses only GPU-resident experts, the target checks proposals with its full routing policy. Only committed tokens reach clients. The [inference options proposal](inference-options.md) covers plan validation, cache ownership, rollback, and quality checks.

## Execution profiles

Select a feasible execution plan by inspecting the model, supported kernels, available memory, and measured performance. Run the same API and numerical checks for every applicable profile.

| Machine capability | Candidate plan | What to check |
| --- | --- | --- |
| CPU with sufficient RAM | Host weights and CPU kernels | Reference results and request lifecycle without a GPU runtime. |
| GPU with space for weights and working state | Device-resident execution | Correctness, memory headroom, and the cost of full offload. |
| Discrete GPU with partial capacity | Partition layers or experts across host and device | Both devices execute useful work within their budgets. |
| Unified CPU/GPU memory | Share weight storage where supported | Measure shared bandwidth and avoid counting the same memory twice. |

CPU execution comes first, followed by CUDA. Other profiles guide future backend design. The [plan](plan.md#execution-checks) tracks validation on available hardware.

## Memory planning

Compute the expert budget from usable device memory after accounting for non-expert weights placed there, KV at the requested context, temporary buffers, and headroom. Check available host memory for the CPU weights and staging buffers. On shared-memory systems, account for all allocations against the physical pool once. Use measured CPU throughput and transfer costs to choose among feasible placements. [MoE inference survey](moe-survey.md#first-measurements)

### Worked example

The Qwen3-Coder-30B-A3B-Instruct Q4_K_M reference model contains about **16.75 GiB** of packed weights. Expanding 30.53 billion parameters to FP32 would use about **113.7 GiB** before runtime allocations. The file's `Q4_K_M` label describes a mix of encodings. Dispatch by the type of each tensor. [Reference Coder GGUF](https://huggingface.co/ggml-org/Qwen3-Coder-30B-A3B-Instruct-GGUF/blob/main/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf)

| Allocation | Estimate from this artifact |
| --- | ---: |
| 144 expert tensors in `Q4_K` | 15.19 GiB |
| All other tensors in `Q8_0` and `F32` | 1.56 GiB |
| FP16 KV per token, one sequence, 48 layers × 2 × 4 heads × 128 elements × 2 bytes | 96 KiB |
| FP16 KV at 8,192 / 32,768 total positions | 0.75 / 3 GiB |

For example, if **8 GiB** is available for weights and KV after reserving workspace and headroom, placing all non-expert tensors and an 8,192-position FP16 cache on the GPU leaves **5.69 GiB** for experts. At 32,768 positions that drops to **3.44 GiB**. These are planning estimates. Use actual free memory, cache precision, allocation overhead, and measured peaks to size each run. Report the effective context limit and placement. If a plan exceeds the budget, move work to CPU or fail with the required and available bytes.

### Which work to move for this model

One expert's three packed matrices occupy 2.53 MiB (`3 × 2,048 × 768 × 144 bytes / 256 weights`). A single decode step selects 384 layer-specific experts, about **972 MiB** of logical weight reads. Uploading every selected expert on demand could therefore move nearly 1 GiB over PCIe per token. A 2,048-element FP32 hidden vector is only 8 KiB, but exchanging it at every layer can introduce 48 synchronization points. [Q4_K block layout](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h)

The [mixed-precision loader](mixed-precision.md) fixes the encoding of each layer's experts before assigning them to devices. Its selection changes model identity and the size of each expert slot.

The [implemented policies](placement.md) keep KV and attention over the cache on CPU. The [first measurements](moe-performance.md) compare round-robin, contiguous expert groups, frequency, balanced and adaptive placement. The [sustained decode study](sustained-moe.md) measures rolling placement within a response. Experimental [predictive prefetch](placement.md#predictive-prefetch) uses recent selections to move experts before their next use. Extending offload to KV would enable a further comparison under the same VRAM cap.

1. **Contiguous layers.** Split the stack once. Keep each layer's attention, KV, and experts together. This provides a baseline with few device crossings.
2. **GPU attention and fixed experts.** Reserve GPU space for attention and KV. Fill the remaining budget with frequently selected experts from a calibration trace. Run other experts from host RAM on the CPU. For a mixed layer, send one activation and routing data to the CPU, compute both groups concurrently where possible, and return one weighted partial sum. Measure wait time at the join.
3. **Adaptive residency.** Extend the current bounded request-boundary swaps to account for measured copy costs. Compare with fixed placement on held-out prompts. Retain it only if reduced CPU work pays for transfers and synchronization in end-to-end tests.

Prefill can touch most experts in a layer across a batch. Tune it separately from one-token decode. The [benchmark protocol](plan.md#benchmark-protocol) defines the comparison.
