# Runtime architecture

Switchyard is a single .NET application. Its standalone CLI and HTTP service share the same model loader, execution engine and generation sessions. A remote CLI only needs the service root and model ID. The engine has no llama.cpp dependency. Peer captures live in the test project.

## Model support

A [catalog](../../src/Switchyard/Models/ModelArchitecture.cs) resolves the exact GGUF architecture ID into attention layout, feed-forward structure, tensor bindings and a text profile. [ModelConfig](../../src/Switchyard/Models/ModelConfig.cs) reads dimensions and validates the selected layer schedule. [LayerTensors](../../src/Switchyard/Models/LayerTensors.cs) supplies the same named projections to storage accounting, loading, expert selection and CUDA simulation. The family name does not enter the token loop.

The [model support guide](adding-models.md) explains how to add and test a family. The [chat adapter](../../src/Switchyard/Chat/ChatTemplate.cs) owns prompt formatting, tool syntax, reasoning boundaries and whether assistant history can safely share a prefix. A model can provide tokenization and raw completion alone. The HTTP host still accepts one raw user message in that case.

## From a request to a token

The standalone CLI and HTTP host share the [generation session](../../src/Switchyard/Runtime/GenerationSession.cs). Model weights persist across requests. Each request gets its own sampling state and writable token history.

The first token comes from the final prompt activation. In ordinary decoding, each later step feeds the previous token back through the model. A full [prompt cache hit](../guides/prompt-cache.md#storage-and-correctness) can skip prompt evaluation entirely.

```mermaid
sequenceDiagram
    accTitle: How a chat request generates tokens
    accDescr: The CLI or HTTP host starts a session. The session restores any cached prefix and evaluates the remaining prompt. It selects the first token, then feeds each selected token back through the model until a stopping condition is met.
    participant Host as CLI or HTTP host
    participant S as Session
    participant C as Prompt cache
    participant M as Model
    Host->>S: Start chat with full history
    opt Prompt caching enabled
        S->>C: Look up key and token IDs
        C-->>S: Reusable prefix, if any
    end
    opt Prompt tokens remain
        S->>M: Evaluate remaining tokens
        M-->>S: Final prompt activation
    end
    S-->>Host: Visible text from first token, if any
    loop Until a stop or the token limit
        S->>M: Evaluate previous token
        M-->>S: Next activation
        S-->>Host: Visible text from next token, if any
    end
    S-->>Host: Stop reason and usage
```

| Lifetime | Owner | Responsibilities |
| --- | --- | --- |
| Model | Loader and model implementation | Validate GGUF metadata and tensor shapes, own the weight storage, tokenizer, chat format, and stop token IDs. |
| Model | Execution plan | Resolve the selected layers, place weight groups and reserve any device KV mirror. |
| Request | Generation session | Own token position, target and optional draft key/value (KV) caches, scratch space, sampling state, incremental text decoder, and cancellation. |
| Invocation | CLI or HTTP adapter | Translate input, consume incremental output, and format the final stop reason and usage. |

**Load once.** Read the tensor directory before allocating weights. Validate block sizes, offsets, bounds, and required tensors with checked 64-bit arithmetic. The CPU loader retains the selected weights in managed arrays. It keeps quantized weights packed by default. The expanded FP32 path is useful for small-model reference runs. CUDA placement checks available device memory at load time.

**Hybrid models.** [Qwen3.6](qwen35.md) keeps a per-session convolution history and recurrent matrices alongside the KV of the full-attention layers. Its serial prefill updates this state on every token. Prefix reuse stays disabled for this layout. Native prediction checkpoints recurrent state before evaluating speculative tokens.

**Prefill.** For chat, render the selected model's template once. Tokenize the complete prompt and check the context budget including requested output. Process the prompt into the session's KV cache. The final prompt position produces the first logits. The [CPU evaluator](../../src/Switchyard/Runtime/BatchForward.cs) batches consecutive positions and shares weight tiles across them. Each position quantizes once per projection group (Q/K/V or gate/up). Commit the block's K/V before attention. Each query reads only earlier positions and uses its own current K/V at FP32 precision. This preserves serial semantics with FP16 or Q8 history. Use `--batch-size 1` as the reference. In an MoE layer, group prompt tokens by selected expert and scatter weighted results back to their original positions.

**Decode.** Each [session](../../src/Switchyard/Runtime/GenerationSession.cs) owns its [sampler](../../src/Switchyard/Runtime/Sampler.cs), repetition state, optional seed, KV and UTF-8 decoder. Greedy selection needs no probability buffer. With a small top-k, keep a bounded heap and compute probabilities over the surviving IDs. Strip a leading Qwen3 thinking block before matching user stops. CLI, JSON and SSE consume the same pieces of visible text. Count all committed tokens against the budget, including reasoning and end markers. For [structured answers](../guides/structured-output.md), the session filters tokens to leave room for a valid ending and can skip the vocabulary projection on forced steps. Cancellation during prefill or decode discards the session.

**Follow-up turns.** Start each request from its supplied history. The optional [prompt cache](../../src/Switchyard/Runtime/PromptCache.cs) belongs to a single loaded model and shares immutable pages across a [bounded set of entries](../guides/prompt-cache.md). Match the key and rendered token IDs before allocating session KV. Keep a read-only view of the matched pages and allocate writable storage for the suffix. A complete hit restores the final normalized activation. A shorter prompt replays its last token if that activation is unavailable. Publish a prompt only after prefill succeeds. With [continuation caching](../guides/prompt-cache.md#completed-answers), a completed direct chat answer may publish a second snapshot. Budget for the active session and temporary overlap of the old and new snapshots. See [measured reuse](../benchmarks/archive/prefill.md).

**Reasoning effort.** Derive the [thinking ceiling](../guides/cli.md#effort) from the effective output allowance after prompt validation. A large context window alone should never lengthen a response. The Qwen3 adapter can force a short transition and closing token at the ceiling, with both included in usage. A natural early close releases the unused allowance for visible text. Evaluate these policies on correctness, time and generated tokens per successful task.

## HTTP service

The [HTTP API](../guides/http-api.md) specifies `GET /v1/models` and `POST /v1/chat/completions`. The host publishes a stable model ID after validation, placement, and warm-up. Clients supply conversation history and generation settings. Paths, memory budgets, and execution plans belong to the host. The initial service binds to loopback.

The HTTP adapter maps messages, function definitions, and options to a request the runtime understands. The model adapter renders its template and parses model-specific output into text and complete function calls. The HTTP adapter serializes those events as JSON or a stream. The client executes any chosen function and returns its result with the next request. Model-specific delimiters stay inside the model adapter. [Example Coder format](https://huggingface.co/Qwen/Qwen3-Coder-30B-A3B-Instruct)

The service can publish [read-only status snapshots](../guides/cli.md#status-snapshots) for local and remote observers. The execution plan supplies effective settings and memory budgets. Runtime counters supply measured utilization. Monitoring remains independent of generation and the OpenAI-compatible API.

## CPU kernels

**CPU buffer ownership.** A [matrix](../../src/Switchyard/Cpu/WeightMatrix.cs) owns either FP32 values or [packed GGUF blocks](k-quants.md). The [loader](../../src/Switchyard/Gguf/Gguf.cs) reads packed matrices directly and expands only the selected token row for embedding lookup. The vocabulary projection can reuse the same matrix. Normalization vectors stay in FP32. The optional expanded loader converts blocks in batches.

**Attention and history.** Each attention layer's [history](../../src/Switchyard/Runtime/KvHistory.cs) spans shared prefix pages and one private suffix. Each [storage block](../../src/Switchyard/Runtime/KvCache.cs) is ordered by head, position and channel. The score and value passes walk the same slice boundaries and normalize across the logical attention window, even when it crosses pages. A first pass commits its keys and values after key normalization and rotation. The current token stays in FP32. A replay uses scratch space and leaves committed history intact. With `--kv-cache f16` or [`q8`](../guides/long-context.md), each worker expands past entries into scratch as needed. [Q8 history](../../src/Switchyard/Runtime/Q8History.cs) scales each group of up to 32 channels independently by token, head and plane. Prefix pages copy the original codes and scales. Both compressed modes reject non-finite entries.

When a KV head serves an even number of vector-aligned queries, [paired attention](../../src/Switchyard/Runtime/Attention.cs) reads four consecutive positions for both queries together. Other shapes use individual heads. Matrix workers split whole groups for longer histories, preserving the reduction order within each head. See the [timings and score comparisons](../benchmarks/archive/attention.md).

**Experimental Metal output.** On Apple silicon, `bench --metal-output` creates a [model-owned Metal projection](../../src/Switchyard/Metal/MetalOutput.cs) with its own packed weight copy. The CPU still handles the decoder layers, KV cache, optional activation quantization and greedy selection. Each sample submits one [compute kernel](../../src/Switchyard/Metal/Output.metal) through a [native bridge](../../src/Switchyard/Metal/Bridge.m) and waits for the full logits. [Sustained decode measurements](../benchmarks/archive/sustained-decode.md) include this wait.

**Matrix products.** The [session workspace](../../src/Switchyard/Cpu/CpuMatVec.cs) groups projections that consume the same input. Each worker writes a disjoint range of whole rows for each matrix. The model starts its [workers](../../src/Switchyard/Cpu/CpuWorkers.cs) on the first parallel product. The calling thread handles the first range and waits for all workers before reusing an input. Workers park when idle. Disposing the model stops and joins them. The [kernels](../../src/Switchyard/Cpu/CpuKernels.cs) use AVX2, ARM64 NEON or scalar code. Vector loads require a validated shape and a complete block. Float products can differ by roundoff across kernels. Changing the thread limit preserves the reduction order within each row.

**ARM64 packing.** On little-endian ARM64 with NEON, the loader [interleaves Q8_0 blocks](../../src/Switchyard/Cpu/WeightMatrix.cs) across eight rows at a time. Workers process whole groups, reusing an input block across eight independent sums. Embedding lookup follows the same layout, so tied output weights still share one allocation. The loader keeps row-major storage if the row count is indivisible by eight or if Q8 activations need a scalar dot product. See the [Apple silicon measurements](../benchmarks/archive/apple-silicon.md) for load cost and decode speed.

**Optional Q8 input.** Quantize each 32-value activation group once per shared input, using the peak absolute value divided by 127 as the FP32 scale. All-zero groups produce zero codes. Signed products accumulate into int32 before applying both scales. ARM uses the dot-product extension when present and falls back to scalar for this operation. AVX2 widens both operands before the pairwise multiply-add. This option can change logits. The [decode comparison](../benchmarks/archive/decode-comparison.md) records speed and numerical checks.

## Execution profiles

| Mode | Current implementation |
| --- | --- |
| CPU | Default execution with scalar, AVX2 and ARM64 NEON paths. |
| [CUDA](../guides/cuda.md) | Optional placement of projection groups and experts on one GPU. Host memory retains all weights. An optional FP32 or FP16 device KV mirror supports compatible attention. |
| Metal | Experimental vocabulary projection for `bench` on Apple silicon. |

## Memory planning

Compute the expert budget from usable device memory after accounting for non-expert weights placed there, KV at the requested context, temporary buffers, and headroom. Check available host memory for the CPU weights and staging buffers. On shared-memory systems, account for all allocations against the physical pool once. Use measured CPU throughput and transfer costs to choose among feasible placements. [MoE inference survey](../research/moe-survey.md#first-measurements)

### Worked example

The Qwen3-Coder-30B-A3B-Instruct Q4_K_M reference model contains about **16.75 GiB** of packed weights. Expanding 30.53 billion parameters to FP32 would use about **113.7 GiB** before runtime allocations. The file's `Q4_K_M` label describes a mix of encodings. Dispatch by the type of each tensor. [Reference Coder GGUF](https://huggingface.co/ggml-org/Qwen3-Coder-30B-A3B-Instruct-GGUF/blob/main/Qwen3-Coder-30B-A3B-Instruct-Q4_K_M.gguf)

| Allocation | Estimate from this artifact |
| --- | ---: |
| 144 expert tensors in `Q4_K` | 15.19 GiB |
| All other tensors in `Q8_0` and `F32` | 1.56 GiB |
| FP16 KV per token, one sequence, 48 layers × 2 × 4 heads × 128 elements × 2 bytes | 96 KiB |
| FP16 KV at 8,192 / 32,768 total positions | 0.75 / 3 GiB |

The CUDA mirror uses the selected host precision. For this model, 512 positions need 96 MiB of GPU memory at the default FP32 precision or 48 MiB at FP16. The host retains its own copy for cache reuse and attention beyond the device window.

### Which work to move for this model

One expert's three packed matrices occupy 2.53 MiB (`3 × 2,048 × 768 × 144 bytes / 256 weights`). A single decode step selects 384 layer-specific experts, about **972 MiB** of logical weight reads. Uploading every selected expert on demand could therefore move nearly 1 GiB over PCIe per token. A 2,048-element FP32 hidden vector is only 8 KiB, but exchanging it at every layer can introduce 48 synchronization points. [Q4_K block layout](https://github.com/ggml-org/llama.cpp/blob/master/ggml/src/ggml-common.h)

The [mixed-precision loader](../guides/mixed-precision.md) fixes the encoding of each layer's experts before assigning them to devices. Its selection changes model identity and the size of each expert slot.

[Placement policies](../guides/placement.md) decide which experts stay on the device. A prompt batch can touch many more experts than one decode step. Compare prefill and decode separately and use [time per correct answer](../benchmarks/correctness.md) for the full request.
